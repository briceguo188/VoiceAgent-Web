"""Ultra-low-latency local GPU ASR microservice: Qwen3-ASR-0.6B + StaticCache + CUDA Graph.

Runs on CUDA GPU (bf16, ~1.5 GB VRAM, ~150-220ms per utterance, zero silence hallucination).
Listens on http://127.0.0.1:9881.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from transformers.cache_utils import StaticCache

from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import parse_asr_output

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("qwen3-asr-gpu")

MODEL_DIR = os.environ.get("QWEN3_ASR_DIR", str(Path(__file__).resolve().parent.parent / "models" / "qwen3-asr-0.6b"))
MAX_CACHE = 1024
MAX_NEW_TOKENS = 160
EOS_IDS = {151645, 151643}


class CudaGraphQwen3Asr:
    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.device = torch.device("cuda:0")
        self.dtype = torch.bfloat16
        self._lock = threading.Lock()

        t0 = time.perf_counter()
        self.wrapper = Qwen3ASRModel.from_pretrained(
            model_dir,
            dtype=self.dtype,
            device_map="cuda:0",
            attn_implementation="sdpa",
            max_inference_batch_size=1,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        self.thinker = self.wrapper.model.thinker
        self.thinker.eval()

        # Pre-allocate StaticCache + decode step tensors for CUDA Graph capture
        self.cache = StaticCache(
            config=self.thinker.config.text_config,
            max_batch_size=1,
            max_cache_len=MAX_CACHE,
            device=self.device,
            dtype=self.dtype,
        )
        self.g_input_ids = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self.g_cache_pos = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.g_pos_ids = torch.zeros((3, 1, 1), dtype=torch.long, device=self.device)
        self.g_attn_mask = torch.full(
            (1, 1, 1, MAX_CACHE), torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device
        )
        self.g_next_tok = torch.zeros((1,), dtype=torch.long, device=self.device)
        self.graph = self._capture_decode_graph()

        # Warmup end-to-end prefill + decode so first real request is instant
        self.transcribe_f32(np.zeros(16000, dtype=np.float32))
        torch.cuda.synchronize()
        self.vram_mb = int(torch.cuda.memory_allocated() / 1024 / 1024)
        log.info(
            "Qwen3-ASR-0.6B CUDA Graph ready in %.0f ms | GPU=%s | VRAM=%d MB",
            (time.perf_counter() - t0) * 1000,
            torch.cuda.get_device_name(0),
            self.vram_mb,
        )

    @torch.inference_mode()
    def _decode_step(self) -> None:
        emb = self.thinker.get_input_embeddings()(self.g_input_ids)
        out = self.thinker.model(
            attention_mask=self.g_attn_mask,
            position_ids=self.g_pos_ids,
            past_key_values=self.cache,
            inputs_embeds=emb,
            use_cache=True,
            cache_position=self.g_cache_pos,
        )
        self.g_next_tok.copy_(self.thinker.lm_head(out[0][:, -1:, :]).argmax(dim=-1).view(-1))

    def _capture_decode_graph(self) -> torch.cuda.CUDAGraph:
        self.g_cache_pos.fill_(10)
        self.g_pos_ids.fill_(10)
        self.g_attn_mask.fill_(torch.finfo(self.dtype).min)
        self.g_attn_mask[:, :, :, :11] = 0

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._decode_step()
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._decode_step()
        torch.cuda.synchronize()
        return graph

    @torch.inference_mode()
    def transcribe_f32(
        self,
        samples_f32: np.ndarray,
        *,
        context: str = "",
        force_language: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if samples_f32.size < 800:
            return {"text": "", "language": "", "elapsed_ms": 0}

        with self._lock:
            prompt = self.wrapper._build_text_prompt(context=context, force_language=force_language)
            inputs = self.wrapper.processor(text=[prompt], audio=[samples_f32], return_tensors="pt", padding=True)
            input_ids = inputs["input_ids"].to(self.device)
            seq_len = int(input_ids.shape[1])

            # Fallback to eager wrapper for very long utterances (>~35s) exceeding StaticCache
            if seq_len + MAX_NEW_TOKENS >= MAX_CACHE:
                res = self.wrapper.transcribe(
                    audio=(samples_f32, 16000),
                    context=context,
                    language=force_language,
                )
                r0 = res[0]
                text = (r0.text or "").strip()
                lang = (r0.language or "").strip()
                if context and text.rstrip("。.!? ") == context.strip().rstrip("。.!? "):
                    text = ""
                return {
                    "text": text,
                    "language": lang,
                    "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                }

            attn_2d = inputs["attention_mask"].to(self.device)
            input_features = inputs["input_features"].to(self.device, dtype=self.dtype)
            feat_mask = inputs["feature_attention_mask"].to(self.device)

            # In-place zeroing preserves memory pointers captured inside CUDA Graph
            for layer in self.cache.layers:
                if layer.keys is not None:
                    layer.keys.zero_()
                    layer.values.zero_()

            out = self.thinker(
                input_ids=input_ids,
                input_features=input_features,
                attention_mask=attn_2d,
                feature_attention_mask=feat_mask,
                past_key_values=self.cache,
                use_cache=True,
                cache_position=torch.arange(seq_len, device=self.device),
            )
            first_tok = out.logits[:, -1, :].argmax(dim=-1)
            generated: list[int] = []
            tok_id = int(first_tok.item())
            if tok_id not in EOS_IDS:
                generated.append(tok_id)
                self.g_attn_mask.fill_(torch.finfo(self.dtype).min)
                self.g_attn_mask[:, :, :, :seq_len] = 0
                cur_pos = seq_len
                cur_tok = first_tok
                for _ in range(MAX_NEW_TOKENS):
                    if cur_pos >= MAX_CACHE - 1:
                        break
                    self.g_input_ids[0, 0] = cur_tok
                    self.g_cache_pos[0] = cur_pos
                    self.g_pos_ids.fill_(cur_pos)
                    self.g_attn_mask[0, 0, 0, cur_pos] = 0
                    self.graph.replay()
                    tok_id = int(self.g_next_tok.item())
                    if tok_id in EOS_IDS:
                        break
                    generated.append(tok_id)
                    cur_tok = self.g_next_tok
                    cur_pos += 1

            torch.cuda.synchronize()
            raw = self.wrapper.processor.tokenizer.decode(generated, skip_special_tokens=True)
            lang, text = parse_asr_output(raw, user_language=force_language)
            text = (text or "").strip()
            lang = (lang or "").strip()
            # Guard against rare context echo on silence
            if not lang or (context and text.rstrip("。.!? ") == context.strip().rstrip("。.!? ")):
                text = ""
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            return {"text": text, "language": lang, "elapsed_ms": elapsed_ms}


engine: CudaGraphQwen3Asr | None = None
app = FastAPI(title="Qwen3-ASR-0.6B CUDA Graph Server")


@app.on_event("startup")
def _startup() -> None:
    global engine
    engine = CudaGraphQwen3Asr(MODEL_DIR)


@app.get("/health")
def health() -> JSONResponse:
    if engine is None:
        return JSONResponse({"available": False}, status_code=503)
    return JSONResponse(
        {
            "available": True,
            "model": "Qwen3-ASR-0.6B (CUDA Graph bf16)",
            "gpu": torch.cuda.get_device_name(0),
            "vram_mb": engine.vram_mb,
        }
    )


@app.post("/transcribe")
async def transcribe(
    request: Request,
    context: str = Query(default=""),
    language: str = Query(default=""),
    fmt: str = Query(default="f32"),
) -> JSONResponse:
    if engine is None:
        return JSONResponse({"error": "Engine not initialized"}, status_code=503)
    raw = await request.body()
    if not raw:
        return JSONResponse({"text": "", "language": "", "elapsed_ms": 0})
    if fmt == "i16":
        even = len(raw) - (len(raw) % 2)
        arr = np.frombuffer(raw[:even], dtype=np.int16).astype(np.float32) / 32768.0
    else:
        rem = len(raw) - (len(raw) % 4)
        arr = np.frombuffer(raw[:rem], dtype=np.float32).copy()
    force_lang = language.strip() or None
    res = engine.transcribe_f32(arr, context=context.strip(), force_language=force_lang)
    return JSONResponse(res)


if __name__ == "__main__":
    host = os.environ.get("QWEN3_ASR_HOST", "127.0.0.1")
    port = int(os.environ.get("QWEN3_ASR_PORT", "9881"))
    uvicorn.run(app, host=host, port=port, log_level="warning")
