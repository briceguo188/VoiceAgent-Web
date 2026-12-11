"""Minimal ctypes binding to libopus for the xiaozhi device bridge.

Only what the bridge needs:
  * decode 16 kHz mono Opus packets coming from the device (uplink)
  * encode 24 kHz mono PCM into Opus packets for the device (downlink)

Raw Opus packets only (xiaozhi binary protocol v1). The DLL is located from
``OPUS_LIBRARY_PATH``, from the ``pyogg`` wheel (which bundles ``opus.dll``) or from
the usual system library names.
"""
from __future__ import annotations

import ctypes
import logging
import os
from ctypes import POINTER, byref, c_char_p, c_int, c_int16, c_uint8, c_void_p

log = logging.getLogger("voice-agent.opus")

OPUS_OK = 0
OPUS_APPLICATION_VOIP = 2048
OPUS_APPLICATION_AUDIO = 2049
OPUS_SET_BITRATE_REQUEST = 4002
OPUS_SET_COMPLEXITY_REQUEST = 4010

_lib: ctypes.CDLL | None = None


def _candidate_paths() -> list[str]:
    out: list[str] = []
    env = (os.environ.get("OPUS_LIBRARY_PATH") or "").strip()
    if env:
        out.append(env)
    try:
        import pyogg  # optional: only used to locate the bundled libopus

        base = os.path.dirname(os.path.abspath(pyogg.__file__))
        for name in ("opus.dll", "libopus.dll", "libopus.so.0", "libopus.0.dylib"):
            out.append(os.path.join(base, name))
    except Exception:
        pass
    out += ["opus.dll", "libopus.dll", "libopus.so.0", "libopus.0.dylib"]
    return out


def libopus() -> ctypes.CDLL:
    """Load (once) and return the libopus shared library with typed signatures."""
    global _lib
    if _lib is not None:
        return _lib
    last: Exception | None = None
    for path in _candidate_paths():
        try:
            lib = ctypes.CDLL(path)
        except OSError as exc:
            last = exc
            continue
        try:
            lib.opus_encoder_create.restype = c_void_p
            lib.opus_encoder_create.argtypes = [c_int, c_int, c_int, POINTER(c_int)]
            lib.opus_encode.restype = c_int
            lib.opus_encode.argtypes = [c_void_p, POINTER(c_int16), c_int, POINTER(c_uint8), c_int]
            lib.opus_encoder_destroy.restype = None
            lib.opus_encoder_destroy.argtypes = [c_void_p]
            lib.opus_encoder_ctl.restype = c_int
            lib.opus_encoder_ctl.argtypes = [c_void_p, c_int, c_int]
            lib.opus_decoder_create.restype = c_void_p
            lib.opus_decoder_create.argtypes = [c_int, c_int, POINTER(c_int)]
            lib.opus_decode.restype = c_int
            lib.opus_decode.argtypes = [c_void_p, c_char_p, c_int, POINTER(c_int16), c_int, c_int]
            lib.opus_decoder_destroy.restype = None
            lib.opus_decoder_destroy.argtypes = [c_void_p]
            lib.opus_get_version_string.restype = c_char_p
            lib.opus_get_version_string.argtypes = []
        except AttributeError as exc:
            last = exc
            continue
        _lib = lib
        try:
            version = lib.opus_get_version_string().decode("ascii", "ignore")
        except Exception:
            version = "?"
        log.info("libopus loaded from %s (%s)", path, version)
        return lib
    raise RuntimeError(f"libopus not found, tried {_candidate_paths()}: {last}")


class OpusEncoder:
    """Single-stream Opus encoder (Int16 PCM in, raw Opus packet out)."""

    def __init__(
        self,
        sample_rate: int,
        channels: int = 1,
        *,
        application: int = OPUS_APPLICATION_VOIP,
        bitrate: int | None = None,
        complexity: int | None = None,
    ) -> None:
        lib = libopus()
        err = c_int(0)
        self._st = lib.opus_encoder_create(sample_rate, channels, application, byref(err))
        if not self._st or err.value != OPUS_OK:
            raise RuntimeError(f"opus_encoder_create failed: {err.value}")
        self.sample_rate = sample_rate
        self.channels = channels
        self._out = (c_uint8 * 4000)()
        self._closed = False
        if bitrate:
            lib.opus_encoder_ctl(self._st, OPUS_SET_BITRATE_REQUEST, int(bitrate))
        if complexity is not None:
            lib.opus_encoder_ctl(self._st, OPUS_SET_COMPLEXITY_REQUEST, int(complexity))

    def encode(self, pcm16: bytes, frame_samples: int) -> bytes:
        if self._closed:
            raise RuntimeError("encoder closed")
        if len(pcm16) != frame_samples * 2 * self.channels:
            raise ValueError(f"expected {frame_samples} samples, got {len(pcm16) // 2 // self.channels}")
        buf = (c_int16 * (frame_samples * self.channels)).from_buffer_copy(pcm16)
        nbytes = libopus().opus_encode(self._st, buf, frame_samples, self._out, len(self._out))
        if nbytes < 0:
            raise RuntimeError(f"opus_encode failed: {nbytes}")
        return ctypes.string_at(self._out, nbytes)

    def close(self) -> None:
        if not self._closed and self._st:
            self._closed = True
            try:
                libopus().opus_encoder_destroy(self._st)
            except Exception:
                pass
            self._st = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass


class OpusDecoder:
    """Single-stream Opus decoder (raw Opus packet in, Int16 PCM out)."""

    def __init__(self, sample_rate: int, channels: int = 1) -> None:
        lib = libopus()
        err = c_int(0)
        self._st = lib.opus_decoder_create(sample_rate, channels, byref(err))
        if not self._st or err.value != OPUS_OK:
            raise RuntimeError(f"opus_decoder_create failed: {err.value}")
        self.sample_rate = sample_rate
        self.channels = channels
        self.max_frame = sample_rate * 120 // 1000  # libopus accepts up to 120 ms per call
        self._out = (c_int16 * (self.max_frame * channels))()
        self._closed = False

    def decode(self, packet: bytes | None) -> bytes:
        """Decode one packet. ``None``/empty triggers packet-loss concealment."""
        if self._closed:
            raise RuntimeError("decoder closed")
        data = packet if packet else None
        n = libopus().opus_decode(self._st, data, len(packet or b""), self._out, self.max_frame, 0)
        if n < 0:
            raise RuntimeError(f"opus_decode failed: {n}")
        return ctypes.string_at(self._out, n * 2 * self.channels)

    def close(self) -> None:
        if not self._closed and self._st:
            self._closed = True
            try:
                libopus().opus_decoder_destroy(self._st)
            except Exception:
                pass
            self._st = None

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass


def selftest() -> None:
    """Encode 1 s of 440 Hz tone at 16 kHz and decode it back (used by the startup check)."""
    import math
    import struct

    rate, frame = 16000, 960
    enc = OpusEncoder(rate, 1, bitrate=24000, complexity=5)
    dec = OpusDecoder(rate, 1)
    pcm = b"".join(
        struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / rate))) for i in range(frame)
    )
    pkt = enc.encode(pcm, frame)
    out = dec.decode(pkt)
    enc.close()
    dec.close()
    if len(out) != len(pcm):
        raise RuntimeError(f"opus round-trip length mismatch: {len(out)} != {len(pcm)}")
    return None
