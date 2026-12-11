"""Multi-member family speaker identification via sherpa-onnx ERes2NetV2 (CPU, 0 VRAM).

Uses Alibaba 3D-Speaker ERes2NetV2 Chinese speaker verification ONNX model
(`3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx`) running on CPU (~25-50ms)
concurrently with GPU ASR + Jev so it adds zero VRAM and zero perceived wait.

How to enroll family members:
  Option 1: Place 1-3 short voice clips (3-6s, wav/mp3/flac/ogg) per person under:
      ./models/speakers/<成员姓名>/*.wav
      (or a single file ./models/speakers/<成员姓名>.wav)
  Option 2: POST audio bytes to `/api/speakers/enroll?name=<成员姓名>`
"""
from __future__ import annotations

import logging
import os
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import miniaudio
import numpy as np
import sherpa_onnx

log = logging.getLogger("voice-agent.speaker")

_ROOT = Path(__file__).resolve().parent
DEFAULT_SPEAKER_MODEL = Path(
    os.environ.get(
        "SPEAKER_MODEL_PATH",
        str(_ROOT / "models" / "speaker" / "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx"),
    )
)
DEFAULT_SPEAKERS_DIR = Path(os.environ.get("SPEAKERS_DIR", str(_ROOT / "models" / "speakers")))
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}


@dataclass
class SpeakerResult:
    name: str | None = None
    score: float = 0.0
    all_scores: dict[str, float] = field(default_factory=dict)
    elapsed_ms: int = 0
    enrolled_count: int = 0


def _decode_audio_to_16k_f32(path_or_bytes: Path | bytes) -> np.ndarray:
    """Decode wav/mp3/flac/ogg into 16kHz mono float32 numpy array."""
    if isinstance(path_or_bytes, Path) and path_or_bytes.suffix.lower() == ".wav":
        try:
            with wave.open(str(path_or_bytes), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2 and raw:
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != 16000 and arr.size > 0:
                    dst_len = max(1, int(round(arr.size * 16000 / sr)))
                    arr = np.interp(
                        np.linspace(0.0, 1.0, dst_len, endpoint=False),
                        np.linspace(0.0, 1.0, arr.size, endpoint=False),
                        arr,
                    ).astype(np.float32)
                return arr
        except Exception:
            pass

    if isinstance(path_or_bytes, Path):
        decoded = miniaudio.decode_file(
            str(path_or_bytes),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=16000,
        )
    else:
        decoded = miniaudio.decode(
            path_or_bytes,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=16000,
        )
    return np.asarray(decoded.samples, dtype=np.float32)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm) if norm > 1e-8 else vec


class FamilySpeakerEngine:
    """Thread-safe multi-member speaker identification using ERes2NetV2 ONNX on CPU."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_SPEAKER_MODEL,
        speakers_dir: Path | str = DEFAULT_SPEAKERS_DIR,
        num_threads: int = 4,
    ) -> None:
        self.model_path = Path(model_path)
        self.speakers_dir = Path(speakers_dir)
        self.num_threads = num_threads
        self._lock = threading.Lock()
        self._extractor: sherpa_onnx.SpeakerEmbeddingExtractor | None = None
        # name -> {"clips": list[np.ndarray], "centroid": np.ndarray, "files": list[str]}
        self._profiles: dict[str, dict[str, Any]] = {}
        self.speakers_dir.mkdir(parents=True, exist_ok=True)
        self._init_extractor()
        if self._extractor is not None:
            self.reload_profiles()

    def _init_extractor(self) -> None:
        if not self.model_path.is_file():
            log.warning("Speaker model not found (speaker ID disabled): %s", self.model_path)
            return
        t0 = time.perf_counter()
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=self.num_threads,
            debug=False,
            provider="cpu",
        )
        if not cfg.validate():
            log.error("Invalid SpeakerEmbeddingExtractorConfig for %s", self.model_path)
            return
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        log.info(
            "Loaded Speaker model %s (dim=%d, CPU, 0 VRAM) in %.0f ms",
            self.model_path.name,
            self._extractor.dim,
            (time.perf_counter() - t0) * 1000,
        )

    @property
    def available(self) -> bool:
        return self._extractor is not None

    def extract_embedding(self, samples_f32: np.ndarray, sample_rate: int = 16000) -> np.ndarray | None:
        if self._extractor is None or samples_f32.size < int(sample_rate * 0.45):
            return None
        stream = self._extractor.create_stream()
        stream.accept_waveform(sample_rate=sample_rate, waveform=samples_f32.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return _l2_normalize(emb)

    def reload_profiles(self) -> dict[str, Any]:
        """Scan `speakers_dir` and build normalized voiceprints for every family member."""
        if self._extractor is None:
            return self.status()
        self.speakers_dir.mkdir(parents=True, exist_ok=True)
        new_profiles: dict[str, dict[str, Any]] = {}

        def _add_file(member: str, fpath: Path) -> None:
            try:
                wav = _decode_audio_to_16k_f32(fpath)
                emb = self.extract_embedding(wav, 16000)
                if emb is None:
                    log.warning("Speaker clip too short/invalid, skipped: %s", fpath)
                    return
                entry = new_profiles.setdefault(member, {"clips": [], "files": []})
                entry["clips"].append(emb)
                entry["files"].append(fpath.name)
            except Exception as exc:
                log.warning("Failed to load speaker clip %s: %s", fpath, exc)

        for item in sorted(self.speakers_dir.iterdir()):
            if item.is_dir():
                member = item.name.strip()
                if not member or member.startswith("."):
                    continue
                for fpath in sorted(item.iterdir()):
                    if fpath.is_file() and fpath.suffix.lower() in _AUDIO_EXTS:
                        _add_file(member, fpath)
            elif item.is_file() and item.suffix.lower() in _AUDIO_EXTS:
                member = item.stem.strip()
                if member:
                    _add_file(member, item)

        for member, entry in new_profiles.items():
            centroid = _l2_normalize(np.mean(np.stack(entry["clips"], axis=0), axis=0))
            entry["centroid"] = centroid

        with self._lock:
            self._profiles = new_profiles

        log.info(
            "Loaded %d family speaker profiles from %s: %s",
            len(new_profiles),
            self.speakers_dir,
            {k: len(v["clips"]) for k, v in new_profiles.items()},
        )
        return self.status()

    def enroll_audio_bytes(self, name: str, audio_bytes: bytes, ext: str = ".wav") -> dict[str, Any]:
        """Save a new enrollment clip for `name` and refresh embeddings immediately."""
        clean_name = "".join(c for c in name.strip() if c not in r'\/:*?"<>|').strip(". ")[:24]
        if not clean_name or clean_name in (".", ".."):
            raise ValueError("成员名称不能为空或包含非法路径字符")
        if self._extractor is None:
            raise RuntimeError("声纹模型未加载")
        wav = _decode_audio_to_16k_f32(audio_bytes)
        if wav.size < 16000:
            raise ValueError("录音过短，请至少录制 1.5 秒以上清晰语音")
        emb = self.extract_embedding(wav, 16000)
        if emb is None:
            raise ValueError("无法提取有效声纹，请重试")

        member_dir = self.speakers_dir / clean_name
        member_dir.mkdir(parents=True, exist_ok=True)
        suffix = ext if ext.startswith(".") else f".{ext}"
        if suffix.lower() not in _AUDIO_EXTS:
            suffix = ".wav"
        fname = f"clip_{int(time.time())}{suffix}"
        out_path = member_dir / fname
        out_path.write_bytes(audio_bytes)
        return self.reload_profiles()

    def identify(
        self,
        samples_f32: np.ndarray,
        sample_rate: int = 16000,
        threshold: float = 0.52,
    ) -> SpeakerResult:
        """Identify speaker against all enrolled family profiles."""
        with self._lock:
            profiles = dict(self._profiles)
        if self._extractor is None or not profiles:
            return SpeakerResult(enrolled_count=len(profiles))
        if samples_f32.size < int(sample_rate * 0.6):
            return SpeakerResult(enrolled_count=len(profiles))

        t0 = time.perf_counter()
        emb = self.extract_embedding(samples_f32, sample_rate)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        if emb is None:
            return SpeakerResult(elapsed_ms=elapsed_ms, enrolled_count=len(profiles))

        scores: dict[str, float] = {}
        best_name: str | None = None
        best_score = -1.0

        for member, entry in profiles.items():
            # Blend centroid similarity + max individual clip similarity for robustness across moods/mics
            c_sim = float(np.dot(emb, entry["centroid"]))
            max_sim = max(float(np.dot(emb, clip_emb)) for clip_emb in entry["clips"])
            score = 0.65 * c_sim + 0.35 * max_sim
            scores[member] = round(score, 3)
            if score > best_score:
                best_score = score
                best_name = member

        matched = best_name if best_score >= threshold else None
        return SpeakerResult(
            name=matched,
            score=round(best_score, 3),
            all_scores=scores,
            elapsed_ms=elapsed_ms,
            enrolled_count=len(profiles),
        )

    def status(self) -> dict[str, Any]:
        with self._lock:
            members = {k: len(v["clips"]) for k, v in self._profiles.items()}
        return {
            "available": self._extractor is not None,
            "model": self.model_path.name,
            "speakers_dir": str(self.speakers_dir),
            "members": members,
            "count": len(members),
        }
