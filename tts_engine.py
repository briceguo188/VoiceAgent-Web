"""Pluggable low-latency streaming TTS engine + clause-level sentence segmenter.

Backends:
  - aniflive: Local AnifLive-TTS TensorRT 11 dual-streaming PCM (~70-160ms TTFA, 32kHz->24kHz)
  - seed-tts: Volcengine Doubao Seed-TTS 3.0 HTTP NDJSON streaming PCM (native 24kHz, selectable voices)
  - edge: Free Edge-TTS streaming fallback (0 VRAM, works before AnifLive TensorRT is built)
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
import urllib.parse
import uuid
import weakref
from pathlib import Path
from typing import Any, AsyncIterator

import edge_tts
import httpx
import miniaudio
import numpy as np

log = logging.getLogger("voice-agent.tts")

TARGET_SAMPLE_RATE = 24000
ANIFLIVE_BASE_URL = "http://127.0.0.1:9880"
ANIFLIVE_SAMPLE_RATE = 32000

SEED_TTS_DEFAULT_HOST = "voice.cn-beijing.volces.com"
SEED_TTS_DEFAULT_MODEL = "doubao-seed-tts-3.0"
SEED_TTS_DEFAULT_VOICE = "multi_female_zhixingnv_v3_uranus_bigtts"

_SEED_ENV_PATHS = (
    Path(__file__).resolve().parent / ".env",
)
_SEED_VOICES_MD_ENV = os.environ.get("VOLCENGINE_TTS_VOICES_MD", "").strip()
_SEED_VOICES_MD = Path(_SEED_VOICES_MD_ENV) if _SEED_VOICES_MD_ENV else None

SEED_TTS_FEATURED_VOICES: list[dict[str, str]] = [
    {
        "id": "multi_female_zhixingnv_v3_uranus_bigtts",
        "name": "知性女声 3.0（女 · 沉稳清晰 · 默认）",
        "gender": "女",
        "group": "精选官方 3.0",
    },
    {
        "id": "multi_female_tianmeixiaoyuan_v3_uranus_bigtts",
        "name": "甜美小源 3.0（女 · 明亮甜美）",
        "gender": "女",
        "group": "精选官方 3.0",
    },
    {
        "id": "ICL_uranus_male_zh_1040_oral_teaching_tob_v3",
        "name": "清朗长卿 3.0（男 · 柔和标准）",
        "gender": "男",
        "group": "精选官方 3.0",
    },
    {
        "id": "ICL_uranus_male_zh_1048_vlog_tob_v3",
        "name": "自然冠群 3.0（男 · 松弛自然）",
        "gender": "男",
        "group": "精选官方 3.0",
    },
]

EDGE_VOICES = [
    {"id": "zh-CN-XiaoxiaoNeural", "name": "晓晓（自然女声）"},
    {"id": "zh-CN-YunxiNeural", "name": "云希（阳光男声）"},
    {"id": "zh-CN-XiaoyiNeural", "name": "晓伊（活泼女声）"},
    {"id": "zh-CN-YunjianNeural", "name": "云健（沉稳男声）"},
    {"id": "en-US-JennyNeural", "name": "Jenny (English)"},
]

_STRONG_BREAK_RE = re.compile(r"[。！？!?;\n]+")
_SOFT_BREAK_RE = re.compile(r"[，,、：:]+")
_CLEAN_SPOKEN_RE = re.compile(r"[*#`~>\[\]]+")
_SPEAKABLE_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

_shared_http: httpx.AsyncClient | None = None
_seed_http: httpx.AsyncClient | None = None
_seed_voices_cache: list[dict[str, str]] | None = None
_aniflive_health_cache: tuple[float, dict[str, Any]] | None = None
_aniflive_locks: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _get_aniflive_lock() -> asyncio.Lock:
    """Process-wide per-event-loop lock preventing concurrent HTTP 429 against single-worker AnifLive-TTS."""
    loop = asyncio.get_running_loop()
    lock = _aniflive_locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _aniflive_locks[loop] = lock
    return lock


def _get_http() -> httpx.AsyncClient:
    global _shared_http
    if _shared_http is None or _shared_http.is_closed:
        _shared_http = httpx.AsyncClient(
            trust_env=False,  # AnifLive is loopback-only: never send speech to an environment proxy.
            timeout=httpx.Timeout(30.0, connect=3.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _shared_http


def _get_seed_http() -> httpx.AsyncClient:
    global _seed_http
    if _seed_http is None or _seed_http.is_closed:
        _seed_http = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _seed_http


def _read_dotenv_map(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except Exception as exc:
        log.warning("Failed to read dotenv %s: %s", path, exc)
    return out


def get_seed_tts_config() -> dict[str, str]:
    merged: dict[str, str] = {}
    for p in reversed(_SEED_ENV_PATHS):
        merged.update(_read_dotenv_map(p))
    for k in (
        "VOLCENGINE_TTS_API_KEY",
        "VOLCENGINE_TTS_BASE_HOST",
        "VOLCENGINE_TTS_DEFAULT_MODEL",
        "VOLCENGINE_TTS_DEFAULT_VOICE",
    ):
        env_v = (os.environ.get(k) or "").strip()
        if env_v:
            merged[k] = env_v
    return {
        "api_key": merged.get("VOLCENGINE_TTS_API_KEY", "").strip(),
        "host": (merged.get("VOLCENGINE_TTS_BASE_HOST") or SEED_TTS_DEFAULT_HOST).strip().rstrip("/"),
        "model_id": (merged.get("VOLCENGINE_TTS_DEFAULT_MODEL") or SEED_TTS_DEFAULT_MODEL).strip(),
        "default_voice": (merged.get("VOLCENGINE_TTS_DEFAULT_VOICE") or SEED_TTS_DEFAULT_VOICE).strip(),
    }


def load_seed_tts_voices() -> list[dict[str, str]]:
    global _seed_voices_cache
    if _seed_voices_cache is not None:
        return _seed_voices_cache

    voices: list[dict[str, str]] = [dict(v) for v in SEED_TTS_FEATURED_VOICES]
    seen = {v["id"] for v in voices}

    if _SEED_VOICES_MD is not None and _SEED_VOICES_MD.is_file():
        try:
            for line in _SEED_VOICES_MD.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.startswith("|"):
                    continue
                cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
                if len(cells) >= 5 and cells[1].endswith("_bigtts"):
                    v_name, v_id, gender, lang = cells[0], cells[1], cells[2], cells[3]
                    if v_id in seen or lang != "中文":
                        continue
                    seen.add(v_id)
                    voices.append(
                        {
                            "id": v_id,
                            "name": f"{v_name}（{gender}）",
                            "gender": gender,
                            "group": "中文预置 3.0 音色",
                        }
                    )
        except Exception as exc:
            log.warning("Failed to parse Seed-TTS voices table: %s", exc)

    _seed_voices_cache = voices
    return voices


def check_seed_tts_health() -> dict[str, Any]:
    cfg = get_seed_tts_config()
    voices = load_seed_tts_voices()
    return {
        "available": bool(cfg["api_key"]),
        "host": cfg["host"],
        "model_id": cfg["model_id"],
        "default_voice": cfg["default_voice"],
        "voice_count": len(voices),
    }


def clean_for_speech(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " 代码已输出到屏幕。", text)
    text = re.sub(r"https?://\S+", "", text)
    text = _CLEAN_SPOKEN_RE.sub("", text)
    # Strip emoji / non-BMP symbols that can yield empty phoneme lists in GPT-SoVITS BERT
    text = "".join(ch for ch in text if ord(ch) < 0x10000)
    text = re.sub(r"\s+", " ", text).strip()
    if not _SPEAKABLE_CHAR_RE.search(text):
        return ""
    return text


def resample_i16_bytes(raw_pcm16: bytes, src_rate: int, dst_rate: int) -> bytes:
    if not raw_pcm16 or src_rate == dst_rate:
        return raw_pcm16
    even_len = len(raw_pcm16) - (len(raw_pcm16) % 2)
    if even_len <= 0:
        return b""
    samples = np.frombuffer(raw_pcm16[:even_len], dtype=np.int16).astype(np.float32)
    dst_len = max(1, int(round(samples.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    out = np.interp(x_new, x_old, samples)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


class ClauseSegmenter:
    """Splits streaming LLM text into low-latency speakable clauses."""

    def __init__(self, first_min_chars: int = 8, normal_min_chars: int = 16) -> None:
        self.buf = ""
        self.emitted_count = 0
        self.first_min_chars = first_min_chars
        self.normal_min_chars = normal_min_chars

    def push(self, delta: str) -> list[str]:
        self.buf += delta
        clauses: list[str] = []
        while True:
            min_len = self.first_min_chars if self.emitted_count == 0 else self.normal_min_chars
            m = _STRONG_BREAK_RE.search(self.buf)
            if m and m.end() >= 4:
                piece = self.buf[: m.end()].strip()
                self.buf = self.buf[m.end() :]
                cleaned = clean_for_speech(piece)
                if cleaned:
                    clauses.append(cleaned)
                    self.emitted_count += 1
                continue
            if len(self.buf) >= min_len:
                ms = _SOFT_BREAK_RE.search(self.buf, pos=max(4, min_len - 4))
                if ms:
                    piece = self.buf[: ms.end()].strip()
                    self.buf = self.buf[ms.end() :]
                    cleaned = clean_for_speech(piece)
                    if cleaned:
                        clauses.append(cleaned)
                        self.emitted_count += 1
                    continue
            if len(self.buf) >= 56:
                piece = self.buf[:48].strip()
                self.buf = self.buf[48:]
                cleaned = clean_for_speech(piece)
                if cleaned:
                    clauses.append(cleaned)
                    self.emitted_count += 1
                continue
            break
        return clauses

    def flush(self) -> str | None:
        cleaned = clean_for_speech(self.buf)
        self.buf = ""
        if cleaned:
            self.emitted_count += 1
            return cleaned
        return None


async def check_aniflive_health(*, force: bool = False) -> dict:
    global _aniflive_health_cache
    now = time.monotonic()
    if not force and _aniflive_health_cache is not None and (now - _aniflive_health_cache[0]) < 8.0:
        return dict(_aniflive_health_cache[1])
    res: dict[str, Any] = {"available": False}
    try:
        r = await _get_http().get(f"{ANIFLIVE_BASE_URL}/health", timeout=0.6)
        if r.status_code == 200:
            res = {"available": True, **r.json()}
    except Exception as exc:
        res = {"available": False, "error": str(exc)}
    _aniflive_health_cache = (now, res)
    return dict(res)


async def cancel_aniflive_stream() -> None:
    try:
        await _get_http().post(f"{ANIFLIVE_BASE_URL}/v1/audio/cancel", timeout=1.0)
    except Exception:
        pass


async def stream_aniflive_pcm(
    text: str,
    *,
    speed: float = 1.0,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[bytes]:
    """True low-latency streaming PCM16 from local AnifLive-TTS TensorRT 11 server."""
    text = clean_for_speech(text)
    if not text:
        return
    if cancel_event and cancel_event.is_set():
        return
    client = _get_http()
    payload = {
        "input": text,
        "text_lang": "auto",
        "stream": True,
        "response_format": "pcm",
        "speed": float(speed),
    }
    async with _get_aniflive_lock():
        if cancel_event and cancel_event.is_set():
            return
        pending = bytearray()
        async with client.stream("POST", f"{ANIFLIVE_BASE_URL}/v1/audio/speech", json=payload) as resp:
            if resp.status_code >= 400:
                body = await resp.aread()
                raise RuntimeError(f"AnifLive-TTS HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:200]}")
            src_rate = int(resp.headers.get("X-Sample-Rate") or ANIFLIVE_SAMPLE_RATE)
            # Keep chunk sizes aligned to 40ms @ src_rate
            chunk_bytes = int(src_rate * 0.04) * 2
            async for raw in resp.aiter_bytes():
                if cancel_event and cancel_event.is_set():
                    return
                if not raw:
                    continue
                pending.extend(raw)
                while len(pending) >= chunk_bytes:
                    slice_raw = bytes(pending[:chunk_bytes])
                    del pending[:chunk_bytes]
                    yield resample_i16_bytes(slice_raw, src_rate, TARGET_SAMPLE_RATE)
            if pending and not (cancel_event and cancel_event.is_set()):
                even = len(pending) - (len(pending) % 2)
                if even > 0:
                    yield resample_i16_bytes(bytes(pending[:even]), src_rate, TARGET_SAMPLE_RATE)


async def stream_seed_tts_pcm(
    text: str,
    *,
    voice: str = SEED_TTS_DEFAULT_VOICE,
    speed: float = 1.0,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[bytes]:
    """Low-latency HTTP NDJSON streaming PCM16 (native 24kHz) via Volcengine Seed-TTS 3.0."""
    text = clean_for_speech(text)
    if not text:
        return

    cfg = get_seed_tts_config()
    api_key = cfg["api_key"]
    if not api_key:
        raise RuntimeError("Seed-TTS 3.0 缺少 VOLCENGINE_TTS_API_KEY（请检查 .env）")

    voice_id = (voice or cfg["default_voice"] or SEED_TTS_DEFAULT_VOICE).strip()
    encoded_voice = urllib.parse.quote(voice_id, safe="")
    url = f"https://{cfg['host']}/api/v3/text-to-speech/{encoded_voice}/streaming"
    speed_val = max(0.5, min(2.0, float(speed or 1.0)))

    payload: dict[str, Any] = {
        "model_id": cfg["model_id"],
        "language_code": "zh",
        "text": text,
        "output_format": {
            "format": "pcm",
            "sample_rate": TARGET_SAMPLE_RATE,
        },
        "voice_settings": {
            "speed": speed_val,
        },
    }
    headers = {
        "X-Api-Key": api_key,
        "Content-Type": "application/json",
        "X-Request-Id": str(uuid.uuid4()),
    }

    frame_bytes = int(TARGET_SAMPLE_RATE * 0.04) * 2  # 40ms @ 24kHz mono int16 = 1920 bytes
    pending = bytearray()
    client = _get_seed_http()

    async with client.stream("POST", url, headers=headers, json=payload) as resp:
        if resp.status_code >= 400:
            body = await resp.aread()
            raise RuntimeError(f"Seed-TTS 3.0 HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:240]}")
        async for raw_line in resp.aiter_lines():
            if cancel_event and cancel_event.is_set():
                return
            line = raw_line.strip()
            if not line:
                continue
            try:
                ev_obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = ev_obj.get("event")
            if ev == "audio":
                b64 = ev_obj.get("audio")
                if not b64:
                    continue
                pending.extend(base64.b64decode(b64))
                while len(pending) >= frame_bytes:
                    if cancel_event and cancel_event.is_set():
                        return
                    chunk = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    yield chunk
            elif ev == "final":
                break
            elif ev == "error":
                err = ev_obj.get("error", ev_obj)
                raise RuntimeError(f"Seed-TTS 3.0 stream error: {err}")

    if pending and not (cancel_event and cancel_event.is_set()):
        even = len(pending) - (len(pending) % 2)
        if even > 0:
            yield bytes(pending[:even])


async def synthesize_edge_pcm(
    text: str,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+8%",
) -> bytes:
    """Synthesize text via Edge-TTS and decode to 24kHz mono Int16 PCM in memory."""
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    mp3_buf = bytearray()
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            mp3_buf.extend(chunk["data"])
    if not mp3_buf:
        return b""

    def _decode() -> bytes:
        decoded = miniaudio.decode(
            bytes(mp3_buf),
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=TARGET_SAMPLE_RATE,
        )
        return bytes(decoded.samples)

    return await asyncio.to_thread(_decode)


async def close_tts_clients() -> None:
    global _shared_http, _seed_http
    for client in (_shared_http, _seed_http):
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
    _shared_http = None
    _seed_http = None


async def stream_clause_pcm(
    text: str,
    *,
    backend: str = "aniflive",
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+8%",
    seed_voice: str = SEED_TTS_DEFAULT_VOICE,
    seed_speed: float = 1.0,
    cancel_event: asyncio.Event | None = None,
) -> AsyncIterator[bytes]:
    yielded = False
    if backend in ("aniflive", "seed-tts"):
        try:
            gen = (
                stream_aniflive_pcm(text, cancel_event=cancel_event)
                if backend == "aniflive"
                else stream_seed_tts_pcm(
                    text,
                    voice=seed_voice,
                    speed=seed_speed,
                    cancel_event=cancel_event,
                )
            )
            async for chunk in gen:
                if chunk:
                    yielded = True
                yield chunk
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if yielded or (cancel_event and cancel_event.is_set()):
                raise
            log.warning("TTS backend %s failed before first chunk (%s) — falling back to Edge-TTS", backend, exc)

    pcm = await synthesize_edge_pcm(text, voice=voice, rate=rate)
    if pcm:
        frame_bytes = int(TARGET_SAMPLE_RATE * 0.04) * 2
        for off in range(0, len(pcm), frame_bytes):
            if cancel_event and cancel_event.is_set():
                return
            yield pcm[off : off + frame_bytes]
