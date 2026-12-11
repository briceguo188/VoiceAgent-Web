"""Local CPU ONNX Silero VAD + SenseVoice ASR + Hotword Replacement.

Uses local ONNX models (configured via SOSV_DIR, default ./models/sosv-int8) with zero GPU VRAM
usage and ~40-120ms latency.
Passes full unattenuated mic audio to Silero VAD so quiet mobile speech is never swallowed,
while exposing structured SenseVoice metadata (emotion, lang, event, RMS, peak) so the server
can cleanly filter silence hallucinations ('I.', 'The.', 'Yeah.') without missing real speech.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import sherpa_onnx

log = logging.getLogger("voice-agent.asr")

QWEN3_ASR_URL = "http://127.0.0.1:9881"
_asr_http: httpx.AsyncClient | None = None


def _get_asr_http() -> httpx.AsyncClient:
    global _asr_http
    if _asr_http is None or _asr_http.is_closed:
        _asr_http = httpx.AsyncClient(
            timeout=httpx.Timeout(12.0, connect=1.5),
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
        )
    return _asr_http


async def close_asr_clients() -> None:
    global _asr_http
    if _asr_http is not None and not _asr_http.is_closed:
        try:
            await _asr_http.aclose()
        except Exception:
            pass
    _asr_http = None


async def check_qwen3_asr_health() -> dict:
    try:
        r = await _get_asr_http().get(f"{QWEN3_ASR_URL}/health", timeout=1.2)
        if r.status_code == 200:
            return {"available": True, **r.json()}
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    return {"available": False}


async def transcribe_qwen3_gpu(
    samples_f32: np.ndarray,
    *,
    hotwords: dict[str, str] | None = None,
    extra_terms: list[str] | None = None,
) -> AsrResult | None:
    """Call local Qwen3-ASR-0.6B CUDA-Graph server on 127.0.0.1:9881 (~160-220ms, zero hallucination)."""
    if samples_f32.size < 800:
        return None
    seg_sec = float(samples_f32.size) / 16000.0
    seg_rms = float(np.sqrt(np.mean(samples_f32 * samples_f32)))
    seg_peak = float(np.max(np.abs(samples_f32)))

    terms: list[str] = ["DeepSeek", "TensorRT", "AnifLive"]
    if extra_terms:
        for t in extra_terms:
            if t and t not in terms:
                terms.append(t)
    if hotwords:
        for dst in hotwords.values():
            if dst and dst not in terms:
                terms.append(dst)
    context_str = ", ".join(terms[:24])

    t0 = time.perf_counter()
    try:
        pcm_f32_bytes = np.ascontiguousarray(samples_f32, dtype=np.float32).tobytes()
        r = await _get_asr_http().post(
            f"{QWEN3_ASR_URL}/transcribe",
            params={"context": context_str, "fmt": "f32"},
            content=pcm_f32_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        if r.status_code != 200:
            return None
        data = r.json()
    except Exception as exc:
        log.debug("Qwen3-ASR GPU unavailable (%s), will fallback to SenseVoice", exc)
        return None

    elapsed_ms = int(data.get("elapsed_ms") or ((time.perf_counter() - t0) * 1000))
    raw = str(data.get("text") or "").strip()
    lang = str(data.get("language") or "").strip() or None
    clean = raw
    if hotwords:
        for src, dst in hotwords.items():
            if src and dst:
                clean = clean.replace(src, dst)
    return AsrResult(
        text=clean,
        raw_text=raw,
        emotion=None,
        emotion_raw="QWEN3_OK" if clean else "EMO_UNKNOWN",
        language=lang,
        event="SPEECH" if clean else "NOSPEECH",
        elapsed_ms=elapsed_ms,
        seg_sec=seg_sec,
        seg_rms=seg_rms,
        seg_peak=seg_peak,
    )

SOSV_DIR = Path(os.environ.get("SOSV_DIR", str(Path(__file__).resolve().parent / "models" / "sosv-int8")))
SILERO_VAD_PATH = SOSV_DIR / "silero_vad.onnx"
SENSEVOICE_MODEL_PATH = SOSV_DIR / "sensevoice" / "model.int8.onnx"
SENSEVOICE_TOKENS_PATH = SOSV_DIR / "sensevoice" / "tokens.txt"

_TAG_RE = re.compile(r"<\|([^|]+)\|>")
_EMOTION_MAP = {
    "HAPPY": "开心",
    "SAD": "低落",
    "ANGRY": "生气",
    "NEUTRAL": "平静",
    "FEARFUL": "紧张",
    "DISGUSTED": "厌恶",
    "SURPRISED": "惊讶",
}
_NON_SPEECH_EVENTS = {"NOSPEECH", "BGM", "APPLAUSE", "COUGH", "SNEEZE", "CRY", "LAUGHTER"}


@dataclass
class AsrResult:
    text: str
    raw_text: str
    emotion: str | None
    emotion_raw: str | None
    language: str | None
    event: str | None
    elapsed_ms: int
    seg_sec: float = 0.0
    seg_rms: float = 0.0
    seg_peak: float = 0.0


class LocalAsrEngine:
    """Thread-safe shared SenseVoice int8 ONNX recognizer (supports 'zh' and 'auto' modes)."""

    def __init__(self, num_threads: int = 4) -> None:
        if not SENSEVOICE_MODEL_PATH.is_file():
            raise FileNotFoundError(f"SenseVoice model not found: {SENSEVOICE_MODEL_PATH}")
        if not SILERO_VAD_PATH.is_file():
            raise FileNotFoundError(f"Silero VAD model not found: {SILERO_VAD_PATH}")
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self._recognizers: dict[str, sherpa_onnx.OfflineRecognizer] = {}
        self._get_recognizer("zh")

    def _get_recognizer(self, language: str = "zh") -> sherpa_onnx.OfflineRecognizer:
        lang = "auto" if language == "auto" else "zh"
        rec = self._recognizers.get(lang)
        if rec is not None:
            return rec
        with self._lock:
            rec = self._recognizers.get(lang)
            if rec is None:
                t0 = time.perf_counter()
                rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(SENSEVOICE_MODEL_PATH),
                    tokens=str(SENSEVOICE_TOKENS_PATH),
                    num_threads=self.num_threads,
                    use_itn=True,
                    language=lang,
                    provider="cpu",
                )
                self._recognizers[lang] = rec
                log.info(
                    "Loaded SenseVoice int8 ONNX (lang=%s) in %.0f ms (CPU, 0 VRAM)",
                    lang,
                    (time.perf_counter() - t0) * 1000,
                )
            return rec

    def create_vad(
        self,
        threshold: float = 0.50,
        min_silence_duration: float = 0.55,
        min_speech_duration: float = 0.22,
    ) -> sherpa_onnx.VoiceActivityDetector:
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = str(SILERO_VAD_PATH)
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_duration)
        cfg.silero_vad.min_speech_duration = float(min_speech_duration)
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = 16000
        cfg.num_threads = 1
        cfg.provider = "cpu"
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)

    @staticmethod
    def _strip_tag(val: str | None) -> str | None:
        if not val:
            return None
        m = _TAG_RE.search(val)
        return (m.group(1) if m else val).strip().upper() or None

    def transcribe(
        self,
        samples_f32: np.ndarray,
        sample_rate: int = 16000,
        hotwords: dict[str, str] | None = None,
        language: str = "zh",
    ) -> AsrResult:
        t0 = time.perf_counter()
        seg_sec = float(samples_f32.size) / float(sample_rate) if samples_f32.size else 0.0
        seg_rms = float(np.sqrt(np.mean(samples_f32 * samples_f32))) if samples_f32.size else 0.0
        seg_peak = float(np.max(np.abs(samples_f32))) if samples_f32.size else 0.0

        rec = self._get_recognizer(language)
        stream = rec.create_stream()
        stream.accept_waveform(sample_rate, samples_f32.tolist())
        rec.decode_stream(stream)
        r = stream.result
        raw = (r.text or "").strip()
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        emo_raw = self._strip_tag(getattr(r, "emotion", None))
        lang_raw = self._strip_tag(getattr(r, "lang", None))
        event_raw = self._strip_tag(getattr(r, "event", None))

        for tag in _TAG_RE.findall(raw):
            up = tag.upper()
            if up in _EMOTION_MAP or up == "EMO_UNKNOWN":
                emo_raw = emo_raw or up
            elif up in ("ZH", "EN", "YUE", "JA", "KO"):
                lang_raw = lang_raw or up
            elif up in _NON_SPEECH_EVENTS or up == "SPEECH":
                event_raw = event_raw or up

        emotion = _EMOTION_MAP.get(emo_raw or "")
        lang_out = lang_raw.lower() if lang_raw else None

        clean = _TAG_RE.sub("", raw).strip()
        if hotwords:
            for src, dst in hotwords.items():
                if src and dst:
                    clean = clean.replace(src, dst)

        return AsrResult(
            text=clean,
            raw_text=raw,
            emotion=emotion,
            emotion_raw=emo_raw,
            language=lang_out,
            event=event_raw,
            elapsed_ms=elapsed_ms,
            seg_sec=seg_sec,
            seg_rms=seg_rms,
            seg_peak=seg_peak,
        )


class StreamingVadSession:
    """Per-connection 16kHz PCM VAD & partial/final ASR state machine."""

    def __init__(
        self,
        asr: LocalAsrEngine,
        threshold: float = 0.50,
        min_silence_duration: float = 0.55,
    ) -> None:
        self.asr = asr
        self.threshold = threshold
        self.min_silence_duration = min_silence_duration
        self.vad = asr.create_vad(
            threshold=threshold,
            min_silence_duration=min_silence_duration,
        )
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._speech_buf: list[np.ndarray] = []
        self._speech_samples = 0
        self.in_speech = False
        self._speech_start_ts = 0.0
        self._last_partial_ts = 0.0
        self._barge_in_fired = False
        self._barge_in_loud_frames = 0
        self._preroll: list[np.ndarray] = []
        self._dc_x1 = 0.0
        self._dc_y1 = 0.0
        self._quiet_speech_frames = 0

    def reset(self) -> None:
        self.vad.reset()
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._speech_buf.clear()
        self._speech_samples = 0
        self.in_speech = False
        self._barge_in_fired = False
        self._barge_in_loud_frames = 0
        self._preroll.clear()
        self._dc_x1 = 0.0
        self._dc_y1 = 0.0
        self._quiet_speech_frames = 0

    def flush(self) -> list[np.ndarray]:
        """Force-finalize whatever is still buffered (used when the audio stream stops).

        A device that stops sending frames (manual listening mode, ``listen.stop``, a network
        gap) never delivers the trailing silence the VAD needs to close a segment, so the
        utterance would stay pending forever. Returns the finalized speech segments.
        """
        out: list[np.ndarray] = []

        def _take(seg: np.ndarray) -> None:
            if seg.size < int(16000 * 0.18):
                return
            rms = float(np.sqrt(np.mean(seg * seg)))
            peak = float(np.max(np.abs(seg)))
            if rms >= 0.0025 or peak >= 0.012:
                out.append(seg)

        try:
            self.vad.flush()
        except Exception:
            pass
        while not self.vad.empty():
            _take(np.array(self.vad.front.samples, dtype=np.float32))
            self.vad.pop()
        if not out and self.in_speech and self._speech_buf and self._speech_samples >= int(16000 * 0.18):
            _take(np.concatenate(self._speech_buf))
        self.reset()
        return out

    def reconfigure(self, threshold: float, min_silence_duration: float) -> None:
        self.threshold = threshold
        self.min_silence_duration = min_silence_duration
        self.vad = self.asr.create_vad(
            threshold=threshold,
            min_silence_duration=min_silence_duration,
        )
        self.reset()

    def feed_pcm16(self, raw_bytes: bytes, *, assistant_speaking: bool = False) -> dict:
        """Feed 16kHz mono Int16 PCM bytes directly to Silero VAD; returns events dict."""
        events: dict = {
            "rms": 0.0,
            "speech_started": False,
            "barge_in": False,
            "partial_audio": None,
            "final_segments": [],
        }
        if not raw_bytes:
            return events

        i16 = np.frombuffer(raw_bytes, dtype=np.int16)
        if i16.size == 0:
            return events
        f32 = i16.astype(np.float32) / 32768.0
        raw_rms = float(np.sqrt(np.mean(f32 * f32)))
        events["rms"] = min(1.0, raw_rms * 3.8)

        data = np.concatenate([self._pcm_tail, f32]) if self._pcm_tail.size else f32
        win = 512
        pos = 0
        now = time.monotonic()

        while pos + win <= data.size:
            frame = data[pos : pos + win]
            pos += win
            # Remove tiny DC offset that can make Silero VAD latch onto silent mobile mic streams
            vad_frame = frame - float(np.mean(frame))
            frame_rms = float(np.sqrt(np.mean(vad_frame * vad_frame)))
            self.vad.accept_waveform(vad_frame)
            detected = self.vad.is_speech_detected()

            if detected:
                if not self.in_speech:
                    self.in_speech = True
                    self._speech_start_ts = now
                    self._last_partial_ts = now
                    self._barge_in_fired = False
                    self._barge_in_loud_frames = 0
                    self._quiet_speech_frames = 0
                    self._speech_buf = list(self._preroll)
                    self._speech_samples = sum(c.size for c in self._speech_buf)
                    events["speech_started"] = True
                self._speech_buf.append(frame)
                self._speech_samples += frame.size

                # Guard against Silero VAD getting latched on dead silence (rms < 0.0015 for > 3s)
                if frame_rms < 0.0015:
                    self._quiet_speech_frames += 1
                    if self._quiet_speech_frames >= 95:  # ~3.0s of near-zero silence
                        self.vad.reset()
                        self.in_speech = False
                        self._barge_in_fired = False
                        self._barge_in_loud_frames = 0
                        self._quiet_speech_frames = 0
                        self._speech_buf.clear()
                        self._speech_samples = 0
                        continue
                else:
                    self._quiet_speech_frames = 0

                # Only fire barge-in when assistant is actually speaking AND voice energy is real (never rms=0)
                if assistant_speaking:
                    if frame_rms >= 0.018:
                        self._barge_in_loud_frames += 1
                    if not self._barge_in_fired and self._barge_in_loud_frames >= 8:
                        self._barge_in_fired = True
                        events["barge_in"] = True
            else:
                self._preroll.append(frame)
                if len(self._preroll) > 8:  # ~256ms preroll
                    self._preroll.pop(0)
                if self.in_speech:
                    self._speech_buf.append(frame)
                    self._speech_samples += frame.size

            while not self.vad.empty():
                seg = np.array(self.vad.front.samples, dtype=np.float32)
                self.vad.pop()
                if seg.size >= int(16000 * 0.18):
                    seg_rms = float(np.sqrt(np.mean(seg * seg)))
                    seg_peak = float(np.max(np.abs(seg)))
                    # Only discard dead digital silence; let ASR hallucination filter handle noise words
                    if seg_rms >= 0.0025 or seg_peak >= 0.012:
                        events["final_segments"].append(seg)
                self.in_speech = False
                self._barge_in_fired = False
                self._barge_in_loud_frames = 0
                self._speech_buf.clear()
                self._speech_samples = 0

        self._pcm_tail = data[pos:]

        if (
            self.in_speech
            and not events["final_segments"]
            and self._speech_samples >= int(16000 * 0.38)
            and (now - self._last_partial_ts) >= 0.45
        ):
            self._last_partial_ts = now
            events["partial_audio"] = np.concatenate(self._speech_buf)

        return events
