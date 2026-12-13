"""Xiaozhi (小智) device bridge for VoiceAgent-Web.

Runs on its own LAN port (default 8441) so the ESP32 device never needs a TLS certificate:

  POST /xiaozhi/ota/              device bootstrap: WebSocket URL + token + server time
                                   (no ``mqtt`` and no ``activation`` -> pure WebSocket, no broker)
  GET  /ws/xiaozhi                xiaozhi WebSocket protocol (Opus audio + JSON state messages)
  GET  /xiaozhi/sim               browser device simulator (token required)
  GET  /api/xiaozhi/config        simulator bootstrap (token required)
  POST /api/xiaozhi/emoji         push an emotion to every attached device (token required)
  GET  /xiaozhi/emoji/{name}.png  the 64 px emoji pack used by the firmware

A device session reuses the whole VoiceAgent-Web pipeline (Silero VAD -> Qwen3-ASR / Jev /
3D-Speaker -> L1 fast skills -> DSH agent -> streaming TTS) by subclassing ``VoiceSession``
and translating its internal events into the xiaozhi wire protocol.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import json
import logging
import os
import random
import secrets
import shutil
import socket
import struct
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import numpy as np
from aiohttp import WSMsgType, web

from jev_router import cached_display_weather
from music_bridge import DSH_MUSIC_BASE, _normalize_lyric_lines, online_quality
from opus_codec import OpusDecoder, OpusEncoder
from server import (
    VoiceSession,
    apply_settings_and_refresh_weather,
    handle_info,
    load_or_create_lan_token,
)
from tts_engine import TARGET_SAMPLE_RATE
from xiaozhi_art import MusicArt

log = logging.getLogger("voice-agent.xiaozhi")

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SIM_HTML = STATIC_DIR / "xiaozhi_sim.html"
CONSOLE_HTML = STATIC_DIR / "console.html"
EMOJI_DIR = STATIC_DIR / "emoji"
TOKEN_PATH = ROOT / ".xiaozhi_token"
DEVICES_PATH = ROOT / ".xiaozhi_devices"

XIAOZHI_PORT = int(os.environ.get("VOICE_AGENT_XIAOZHI_PORT", "8441"))
XIAOZHI_HOST = os.environ.get("VOICE_AGENT_XIAOZHI_HOST", "0.0.0.0")
TIMEZONE_OFFSET_MIN = 480  # UTC+8
DOWNLINK_RATE = TARGET_SAMPLE_RATE  # 24 kHz, what the TTS engines produce
UPLINK_RATE = 16000  # what Silero VAD / ASR expect
FRAME_MS = 60
PRE_BUFFER_FRAMES = 2  # first frames go out immediately for low first-packet latency
TAIL_GUARD_S = 0.24  # wait for the device to drain before tts.stop

# The device's notification player pulls an Ogg Opus stream for each track or resume point.
FFMPEG_BIN = shutil.which("ffmpeg") or ""
MUSIC_SAMPLE_RATE = 24000
MUSIC_FRAME_MS = 60
MUSIC_BITRATE = "64k"
MUSIC_MAX_POSITION_MS = 86_400_000
MUSIC_LEGACY_INTERRUPT_WINDOW_S = 2.0
MUSIC_KEEPALIVE_S = 60.0
FIRMWARE_BIN = Path(os.environ.get("XIAOZHI_FIRMWARE_PATH", str(ROOT / "firmware" / "xiaozhi.bin")))
ASSETS_BIN = Path(os.environ.get("XIAOZHI_ASSETS_PATH", str(ROOT / "firmware" / "generated_assets.bin")))
_MUSIC_CACHE: dict[tuple[str, str, str], bytes] = {}
_MUSIC_CACHE_TRACK_LIMIT = 6 * 1024 * 1024
_MUSIC_ART = MusicArt()
_MUSIC_BOOKMARKS = web.AppKey("music_bookmarks", dict)

# Timed subtitles: the local TTS engines return audio only (no word timestamps), so the adapter
# measures each clause's real audio length and spreads the characters over it by weight.
SUB_LEAD_S = 0.12  # the device buffers 2 frames before it speaks, so the text leads a little
SUB_EMIT_GAP_S = 0.09
_SUB_PUNCT_WEIGHT = {
    "，": 1.2, ",": 1.0, "、": 0.9, "；": 1.4, ";": 1.2, "：": 1.2, ":": 1.0,
    "。": 2.0, "！": 2.0, "？": 2.0, "!": 1.8, "?": 1.8, "…": 1.2, "—": 1.0,
    " ": 0.25, "\n": 0.6,
}
_SUB_PUNCT = frozenset("，。！？、；：,.!?;:…—~")


def _char_weight(ch: str) -> float:
    if ch in _SUB_PUNCT_WEIGHT:
        return _SUB_PUNCT_WEIGHT[ch]
    code = ord(ch)
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF:
        return 1.0
    if ch.isdigit():
        return 1.0
    if ch.isalpha():
        return 0.45
    return 0.3


def _subtitle_plan(text: str) -> tuple[list[float], float]:
    """Cumulative weight after each character, plus the total weight of the clause."""
    cum: list[float] = []
    total = 0.0
    for ch in text:
        total += _char_weight(ch)
        cum.append(total)
    return cum, total


# Device MCP: the device is the MCP server, this adapter is the MCP client.
MCP_NEW_VERSION = "2026-07-28"
MCP_OLD_VERSION = "2024-11-05"


class McpError(Exception):
    def __init__(self, code: Any, message: Any, data: Any = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.data = data


def _mcp_meta() -> dict[str, Any]:
    return {
        "io.modelcontextprotocol/protocolVersion": MCP_NEW_VERSION,
        "io.modelcontextprotocol/clientInfo": {"name": "voice-agent-web", "version": "1.0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }

# The emoji pack compiled into the firmware (managed_components/78__xiaozhi-fonts,
# noto-color-emoji_64) - the server only ever sends names from this list.
DEVICE_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "laughing",
    "funny",
    "sad",
    "angry",
    "crying",
    "loving",
    "embarrassed",
    "surprised",
    "shocked",
    "thinking",
    "winking",
    "cool",
    "relaxed",
    "delicious",
    "kissy",
    "confident",
    "sleepy",
    "silly",
    "confused",
)

EMOTION_TEXT: dict[str, str] = {
    "neutral": "U0001F610",
    "happy": "U0001F600",
    "laughing": "U0001F606",
    "funny": "U0001F61C",
    "sad": "U0001F614",
    "angry": "U0001F620",
    "crying": "U0001F62D",
    "loving": "U0001F60D",
    "embarrassed": "U0001F633",
    "surprised": "U0001F62E",
    "shocked": "U0001F631",
    "thinking": "U0001F914",
    "winking": "U0001F609",
    "cool": "U0001F60E",
    "relaxed": "U0001F60C",
    "delicious": "U0001F60B",
    "kissy": "U0001F618",
    "confident": "U0001F60F",
    "sleepy": "U0001F634",
    "silly": "U0001F92A",
    "confused": "U0001F615",
}

# ASR / Jev labels (Chinese + SenseVoice tags) -> device emotion names
_EMOTION_ALIASES: dict[str, str] = {
    "neutral": "neutral",
    "calm": "neutral",
    "平静": "neutral",
    "happy": "happy",
    "joy": "happy",
    "高兴": "happy",
    "开心": "happy",
    "laughing": "laughing",
    "笑": "laughing",
    "大笑": "laughing",
    "sad": "sad",
    "悲伤": "sad",
    "难过": "sad",
    "angry": "angry",
    "愤怒": "angry",
    "生气": "angry",
    "fearful": "shocked",
    "fear": "shocked",
    "恐惧": "shocked",
    "害怕": "shocked",
    "disgusted": "confused",
    "厌恶": "confused",
    "surprised": "surprised",
    "惊讶": "surprised",
    "thinking": "thinking",
    "思考": "thinking",
}


def map_emotion(raw: Any) -> str | None:
    """Map an ASR/Jev emotion label to a device emotion name (None when unknown)."""
    if not raw:
        return None
    key = str(raw).strip().lower()
    if key in DEVICE_EMOTIONS:
        return key
    return _EMOTION_ALIASES.get(key)


def load_or_create_token() -> str:
    env_tok = (os.environ.get("VOICE_AGENT_XIAOZHI_TOKEN") or "").strip()
    if len(env_tok) >= 16:
        return env_tok
    if TOKEN_PATH.is_file():
        saved = TOKEN_PATH.read_text(encoding="utf-8", errors="ignore").strip()
        if len(saved) >= 16:
            return saved
    tok = secrets.token_urlsafe(24)
    try:
        TOKEN_PATH.write_text(tok, encoding="utf-8")
    except Exception:
        pass
    return tok


def load_allowed_devices() -> set[str] | None:
    """Return the device allowlist, or None when no allowlist file exists."""
    if not DEVICES_PATH.is_file():
        return None
    out: set[str] = set()
    for line in DEVICES_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        item = line.split("#", 1)[0].strip().lower()
        if item:
            out.add(item)
    return out


def device_allowed(device_id: str) -> bool:
    allow = load_allowed_devices()
    if allow is None:
        return os.environ.get("VOICE_AGENT_XIAOZHI_ALLOW_ANY", "").strip().lower() in ("1", "true", "yes")
    return (device_id or "").strip().lower() in allow


def _is_private(ip: str) -> bool:
    parts = ip.split(".")
    try:
        a, b = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return False
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)


def _local_ips() -> list[str]:
    out: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and not ip.startswith("169.254."):
                out.add(ip)
    except Exception:
        pass
    return sorted(out)


def _local_ip(peer_ip: str | None = None) -> str:
    """Best LAN address to hand to a device: the interface that routes to ``peer_ip`` when known.

    The host also carries virtual adapters (proxy TUN, Hyper-V switch), so a plain hostname lookup
    can return an address the device cannot reach.
    """
    if peer_ip and _is_private(peer_ip):
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect((peer_ip, 80))
                ip = probe.getsockname()[0]
            finally:
                probe.close()
            if ip and not ip.startswith("127."):
                return ip
        except Exception:
            pass

    def rank(ip: str) -> tuple[int, str]:
        if ip.startswith("192.168."):
            return (0, ip)
        if ip.startswith("10."):
            return (1, ip)
        if ip.startswith("198.18.") or ip.startswith("198.19."):
            return (9, ip)  # benchmark range used by proxy TUN adapters
        if _is_private(ip):
            return (2, ip)
        return (5, ip)

    ips = _local_ips()
    return sorted(ips, key=rank)[0] if ips else "127.0.0.1"


def _strip_binary_header(data: bytes, version: int) -> bytes | None:
    """Return the Opus payload of a binary protocol v2/v3 frame (v1 is already raw)."""
    if version <= 1:
        return data
    if version == 2:
        if len(data) < 16:
            return None
        size = int.from_bytes(data[12:16], "little")
        return data[16 : 16 + size] if size else data[16:]
    if version == 3:
        if len(data) < 4:
            return None
        size = int.from_bytes(data[2:4], "little")
        return data[4 : 4 + size] if size else data[4:]
    return data


def _wrap_binary_header(payload: bytes, version: int, ts_ms: int) -> bytes:
    if version <= 1:
        return payload
    if version == 2:
        return struct.pack("<HHIII", 2, 0, 0, ts_ms & 0xFFFFFFFF, len(payload)) + payload
    if version == 3:
        return struct.pack("<BBH", 0, 0, len(payload)) + payload
    return payload


def _resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    if src_rate == dst_rate or not pcm:
        return pcm
    src = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    n_out = max(1, int(round(src.size * dst_rate / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, src.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    out = np.interp(x_new, x_old, src)
    return np.clip(out, -32768, 32767).astype(np.int16).tobytes()


class XiaoZhiSession(VoiceSession):
    """A ``VoiceSession`` whose wire protocol is the xiaozhi device protocol."""

    def __init__(
        self,
        ws: web.WebSocketResponse,
        rt,
        *,
        device_id: str = "",
        client_id: str = "",
        simulator: bool = False,
        up_format: str = "opus",
        down_format: str = "opus",
        up_rate: int = UPLINK_RATE,
        frame_ms: int = FRAME_MS,
        proto_version: int = 1,
    ) -> None:
        super().__init__(ws, rt)
        self.device_id = device_id
        self.client_id = client_id
        self.simulator = simulator
        self.peer_ip = ""
        self.up_format = up_format
        self.down_format = down_format
        self.up_rate = up_rate
        self.frame_ms = max(10, min(120, int(frame_ms or FRAME_MS)))
        self.proto_version = int(proto_version or 1)
        self.frame_samples = DOWNLINK_RATE * self.frame_ms // 1000
        self.frame_bytes = self.frame_samples * 2
        self._decoder = OpusDecoder(up_rate, 1) if up_format == "opus" else None
        self._encoder = (
            OpusEncoder(DOWNLINK_RATE, 1, bitrate=32000, complexity=5) if down_format == "opus" else None
        )
        self._pcm_tail = bytearray()
        self._out_q: asyncio.Queue[tuple[int, bytes | None, int]] = asyncio.Queue()
        self._pump_task: asyncio.Task | None = asyncio.create_task(self._out_pump())
        self._pump_next = 0.0
        self._pump_sent = 0
        self._tts_open = False
        # 逐字字幕：每个分句一条记录，音频帧发出时按进度把文字逐步放出去
        self._subs: list[dict[str, Any]] = []
        self._sub_tag = 0
        self._sub_sec_per_w = 0.2
        # 真机音乐：曲目队列与待下发任务（等本轮播报结束再让设备开始播放）
        self._music_tracks: list[dict[str, Any]] = []
        self._music_index = 0
        self._music_pending: str | None = None
        self._music_is_playlist = False
        self._music_version = 0
        self._music_absolute_time = False
        self._music_player_id = ""
        self._music_state = "idle"
        self._music_position_ms = 0
        self._music_stream_offset_ms = 0
        self._music_stopped_at: float | None = None
        self._music_lyrics_task: asyncio.Task | None = None
        self._exit_await_listen = False
        self._listen_mode = "auto"
        # 设备 MCP（设备是 MCP 服务端，这里是客户端）
        self.mcp_enabled = False
        self.mcp_ready = False
        self.mcp_version = ""
        self.mcp_tools: list[dict[str, Any]] = []
        self._mcp_id = 10000
        self._mcp_pending: dict[int, asyncio.Future] = {}
        self._mcp_task: asyncio.Task | None = None
        self._last_rx_mono = time.monotonic()
        self._watch_task: asyncio.Task | None = asyncio.create_task(self._rx_watchdog())
        self.emotion = "neutral"
        self.stats = {"rx_frames": 0, "tx_frames": 0, "rx_bytes": 0, "tx_bytes": 0, "tts_sessions": 0}

    # ── wire helpers ──────────────────────────────────────────────────────────
    async def _send(self, payload: dict[str, Any]) -> bool:
        if self.ws.closed:
            return False
        try:
            await self.ws.send_str(json.dumps(payload, ensure_ascii=False))
            return True
        except Exception:
            return False

    async def _send_binary(self, data: bytes) -> bool:
        if self.ws.closed:
            return False
        try:
            await self.ws.send_bytes(data)
            return True
        except Exception:
            return False

    async def send_json(self, payload: dict[str, Any]) -> None:
        """Translate internal VoiceAgent-Web events into xiaozhi messages.

        The web simulator additionally receives every internal event as ``va.event`` so it can
        render thinking / tool / subagent states that the device protocol has no field for.
        """
        etype = str(payload.get("type") or "")
        if self.simulator and etype != "audio.level":
            if etype == "music.play":
                payload = {**payload, "tracks": [_attach_music_art(t) for t in payload.get("tracks", []) if isinstance(t, dict)]}
            await self._send({"type": "va.event", "event": payload})
            if etype.startswith("music."):
                return
        handler = getattr(self, "_on_" + etype.replace(".", "_"), None)
        if handler is not None:
            try:
                await handler(payload)
            except Exception as exc:  # never let a translation error kill the voice loop
                log.warning("xiaozhi event translation failed (%s): %s", etype, exc)

    async def _set_emotion(self, emotion: str | None) -> None:
        name = (emotion or "").strip().lower()
        if name not in DEVICE_EMOTIONS:
            name = "neutral"
        if name == self.emotion:
            return
        self.emotion = name
        await self._send({"type": "llm", "emotion": name, "text": EMOTION_TEXT.get(name, "")})

    async def push_emotion(self, emotion: str) -> None:
        """External emotion push (simulator / debug endpoint) - bypasses the dedup cache."""
        self.emotion = ""
        await self._set_emotion(emotion)

    # ── internal event -> xiaozhi message ─────────────────────────────────────
    def _wants_partial_asr(self) -> bool:
        return bool(self.simulator)

    async def _on_input_partial(self, p: dict[str, Any]) -> None:
        # Never push unverified partial SenseVoice text to the real hardware screen before Qwen3-ASR + Jev approve it.
        if not self.simulator:
            return
        text = str(p.get("text") or "").strip()
        if text:
            await self._send({"type": "stt", "text": text})

    async def _on_input_finalized(self, p: dict[str, Any]) -> None:
        text = str(p.get("text") or "").strip()
        if text:
            await self._send({"type": "stt", "text": text})
        user_emo = map_emotion(p.get("emotion"))
        await self._set_emotion(user_emo if user_emo not in (None, "neutral") else "thinking")

    async def _on_assistant_thinking(self, p: dict[str, Any]) -> None:
        await self._set_emotion("thinking")

    async def _on_tool_event(self, p: dict[str, Any]) -> None:
        if str(p.get("phase") or "") == "call" and not self._tts_open:
            await self._set_emotion("thinking")

    async def _on_speech_start(self, p: dict[str, Any]) -> None:
        if not self._tts_open:
            self._tts_open = True
            self.stats["tts_sessions"] += 1
            self._pump_sent = 0
            self._pump_next = 0.0
            await self._send({"type": "tts", "state": "start"})
            if self.emotion in ("neutral", "thinking"):
                await self._set_emotion("happy")

    async def _on_speech_sentence(self, p: dict[str, Any]) -> None:
        """A new clause starts: its text is revealed later, paced by the audio frames going out."""
        text = str(p.get("text") or "").strip()
        if not text:
            return
        self._sub_close_current()
        cum, total = _subtitle_plan(text)
        total = max(total, 0.001)
        self._sub_tag += 1
        self._subs.append(
            {
                "tag": self._sub_tag,
                "text": text,
                "cum": cum,
                "total": total,
                "est": total * self._sub_sec_per_w,
                "frames_q": 0,
                "frames_s": 0,
                "dur": None,
                "revealed": 0,
                "last_emit": 0.0,
            }
        )

    async def _on_speech_stream_done(self, p: dict[str, Any]) -> None:
        gen = self.turn_gen
        if self._pcm_tail:
            frame = bytes(self._pcm_tail).ljust(self.frame_bytes, b"\x00")
            self._pcm_tail.clear()
            await self._enqueue_frame(frame, gen)
        self._sub_close_current()
        self._out_q.put_nowait((gen, None, -1))

    def _is_playback_active(self) -> bool:
        return bool(self._tts_open or super()._is_playback_active())

    async def _on_speech_cancel(self, p: dict[str, Any]) -> None:
        # Drop every queued frame: the device must stop talking immediately.
        while not self._out_q.empty():
            try:
                self._out_q.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._pcm_tail.clear()
        self._subs.clear()
        self._pump_sent = 0
        self._pump_next = 0.0
        reason = str(p.get("reason") or "")
        if self._tts_open:
            self._tts_open = False
            msg: dict[str, Any] = {"type": "tts", "state": "stop"}
            if reason in ("barge_in", "wake_word_detected", "abort", "call_end"):
                msg["immediate"] = True
            await self._send(msg)
        if reason in ("barge_in", "wake_word_detected", "abort", "call_end"):
            self._music_pending = None
            self._exit_pending = False
            self._exit_await_listen = False
        await self._set_emotion("neutral")

    async def _on_error(self, p: dict[str, Any]) -> None:
        await self._set_emotion("confused")

    async def _on_conversation_ended(self, p: dict[str, Any]) -> None:
        await self._set_emotion("neutral")

    # ── timed subtitles ───────────────────────────────────────────────────────
    def _sub_close_current(self) -> None:
        """The clause just finished streaming, so its real audio length is known now."""
        if not self._subs:
            return
        item = self._subs[-1]
        if item["dur"] is None:
            item["dur"] = item["frames_q"] * self.frame_ms / 1000.0
            if item["dur"] > 0.05:
                self._sub_sec_per_w = 0.7 * self._sub_sec_per_w + 0.3 * (item["dur"] / item["total"])

    @staticmethod
    def _sub_reveal_count(item: dict[str, Any], frac: float) -> int:
        text = item["text"]
        limit = frac * item["total"] + 1e-6
        n = 0
        for i, c in enumerate(item["cum"]):
            if c <= limit:
                n = i + 1
            else:
                break
        n = max(1, n)
        # never end the visible line on a hanging comma / period
        while n < len(text) and text[n] in _SUB_PUNCT:
            n += 1
        return n

    async def _sub_advance(self, tag: int) -> None:
        """One audio frame of clause `tag` just went out: reveal the text up to that point."""
        if not self._subs:
            return
        item = self._subs[0]
        if item["tag"] != tag:
            return
        frame_sec = self.frame_ms / 1000.0
        item["frames_s"] += 1
        played = item["frames_s"] * frame_sec + SUB_LEAD_S
        if item["dur"] is not None:
            frac = min(1.0, played / max(item["dur"], 0.05))
        else:
            # still synthesizing: do not show the whole clause before its length is known
            total = max(item["est"], item["frames_q"] * frame_sec)
            frac = min(0.85, played / max(total, 0.05))
        n = self._sub_reveal_count(item, frac)
        now = time.monotonic()
        if n > item["revealed"] and (now - item["last_emit"] >= SUB_EMIT_GAP_S or n >= len(item["text"])):
            item["revealed"] = n
            item["last_emit"] = now
            await self._send({"type": "tts", "state": "sentence_start", "text": item["text"][:n]})
        if item["dur"] is not None and item["frames_s"] >= item["frames_q"]:
            if item["revealed"] < len(item["text"]):
                await self._send({"type": "tts", "state": "sentence_start", "text": item["text"]})
            self._subs.pop(0)

    # ── device MCP (device = MCP server, this adapter = MCP client) ───────────
    async def mcp_warmup(self) -> None:
        """Discover the protocol version once per connection and cache the whole tool catalog."""
        self.mcp_enabled = True
        try:
            version = await self._mcp_discover()
            if version == MCP_OLD_VERSION:
                await self._mcp_request(
                    "initialize",
                    {
                        "protocolVersion": MCP_OLD_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "voice-agent-web", "version": "1.0"},
                    },
                    new_meta=False,
                    timeout=6.0,
                )
                await self._mcp_notify("notifications/initialized", {})
            tools = await self._mcp_list_tools(version)
        except Exception as exc:
            log.warning("device MCP warmup failed on %s: %s", self.device_id, exc)
            self.mcp_ready = False
            return
        self.mcp_version = version
        self.mcp_tools = tools
        self.mcp_ready = True
        log.info(
            "device MCP ready on %s (%s): %d tools [%s]",
            self.device_id,
            version,
            len(tools),
            ", ".join(str(t.get("name") or "") for t in tools),
        )

    async def _mcp_discover(self) -> str:
        try:
            res = await self._mcp_request("server/discover", {}, timeout=6.0)
        except McpError as exc:
            if exc.code == -32601:
                return MCP_OLD_VERSION
            raise
        versions = res.get("supportedVersions")
        if isinstance(versions, list):
            if MCP_NEW_VERSION in versions:
                return MCP_NEW_VERSION
            if MCP_OLD_VERSION in versions:
                return MCP_OLD_VERSION
        return MCP_NEW_VERSION

    async def _mcp_list_tools(self, version: str) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        for _ in range(20):
            params: dict[str, Any] = {"withUserTools": True}
            if cursor:
                params["cursor"] = cursor
            res = await self._mcp_request(
                "tools/list", params, new_meta=(version == MCP_NEW_VERSION), timeout=8.0
            )
            tools.extend(t for t in (res.get("tools") or []) if isinstance(t, dict))
            cursor = res.get("nextCursor")
            if not cursor:
                break
        return tools

    async def mcp_call(
        self, name: str, arguments: dict[str, Any] | None = None, *, timeout: float = 20.0
    ) -> dict[str, Any]:
        if not self.mcp_ready:
            raise McpError(-32000, "设备 MCP 尚未就绪")
        return await self._mcp_request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            new_meta=(self.mcp_version == MCP_NEW_VERSION),
            timeout=timeout,
        )

    async def _mcp_request(
        self, method: str, params: dict[str, Any], *, new_meta: bool = True, timeout: float = 8.0
    ) -> dict[str, Any]:
        self._mcp_id += 1
        rid = self._mcp_id
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": rid,
            "method": method,
            "params": dict(params or {}),
        }
        if new_meta:
            payload["params"]["_meta"] = _mcp_meta()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._mcp_pending[rid] = fut
        try:
            await self._send({"type": "mcp", "payload": payload})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._mcp_pending.pop(rid, None)

    async def _mcp_notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send({"type": "mcp", "payload": {"jsonrpc": "2.0", "method": method, "params": params or {}}})

    async def on_mcp_payload(self, payload: Any) -> None:
        """Device -> client JSON-RPC traffic: responses, requests such as ping, and notifications."""
        if not isinstance(payload, dict):
            return
        method = payload.get("method")
        rid = payload.get("id")
        if method:
            if rid is None:
                if str(method) in ("notifications/tools/list_changed", "tools/list_changed") and self.mcp_ready:
                    asyncio.create_task(self._mcp_refresh())
                return
            if str(method) == "ping":
                await self._send({"type": "mcp", "payload": {"jsonrpc": "2.0", "id": rid, "result": {}}})
            else:
                await self._send(
                    {
                        "type": "mcp",
                        "payload": {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "error": {"code": -32601, "message": f"method not found: {method}"},
                        },
                    }
                )
            return
        fut = self._mcp_pending.get(rid) if isinstance(rid, int) else None
        if fut is None or fut.done():
            return
        err = payload.get("error")
        if isinstance(err, dict):
            fut.set_exception(McpError(err.get("code"), err.get("message"), err.get("data")))
        else:
            res = payload.get("result")
            fut.set_result(res if isinstance(res, dict) else {})

    async def _mcp_refresh(self) -> None:
        try:
            self.mcp_tools = await self._mcp_list_tools(self.mcp_version)
            log.info("device MCP catalog refreshed on %s: %d tools", self.device_id, len(self.mcp_tools))
        except Exception as exc:
            log.debug("device MCP refresh failed: %s", exc)

    # ── music on the real device ──────────────────────────────────────────────
    async def _on_music_play(self, p: dict[str, Any]) -> None:
        tracks = p.get("tracks") if isinstance(p.get("tracks"), list) else []
        unique = {}
        for track in tracks:
            if isinstance(track, dict) and track.get("provider") and track.get("id"):
                unique.setdefault((str(track["provider"]), str(track["id"])), track)
        if not unique:
            return
        self._music_tracks = list(unique.values())
        self._music_is_playlist = p.get("playlist") is True
        if self._music_is_playlist:
            random.shuffle(self._music_tracks)
        self._music_index = 0
        await self._queue_music_start()

    def _forget_music_player(self) -> None:
        self._music_player_id = ""
        if self._music_lyrics_task:
            self._music_lyrics_task.cancel()
            self._music_lyrics_task = None

    async def _on_music_control(self, p: dict[str, Any]) -> None:
        action = str(p.get("action") or "").strip().lower()
        if action in ("pause", "stop"):
            self._music_pending = None
            player_id = self._music_player_id
            if action == "stop":
                self._forget_music_player()
                self._music_state = "stopped"
                self._music_position_ms = 0
                self._music_stopped_at = None
            if self._music_version >= 2:
                if player_id:
                    await self._send({"type": "music", "state": action, "player_id": player_id})
            else:
                await self._send({"type": "music", "state": "stop"})
        elif action in ("play", "resume") and self._music_tracks:
            if self._music_pending is None:
                self._music_pending = "resume"
            await self._flush_pending_music()
        elif action in ("next", "previous") and self._music_tracks:
            self._step_music(1 if action == "next" else -1)
            await self._queue_music_start()

    def _step_music(self, step: int) -> None:
        index = self._music_index + step
        if self._music_is_playlist and index == len(self._music_tracks) and index > 1:
            last_track = self._music_tracks[-1]
            random.shuffle(self._music_tracks)
            if self._music_tracks[0] is last_track:
                other = random.randrange(1, index)
                self._music_tracks[0], self._music_tracks[other] = self._music_tracks[other], last_track
        self._music_index = index % len(self._music_tracks)

    def _is_speech_turn_busy(self) -> bool:
        if self._tts_open or not self._out_q.empty():
            return True
        if getattr(self, "fg_busy", False):
            return True
        active = getattr(self, "active_turn", None)
        if active is not None and not getattr(active, "done", True):
            return True
        tts_task = getattr(self, "_active_tts_task", None)
        if tts_task is not None and not tts_task.done():
            return True
        return False

    async def _finish_exit_to_clock(self, gen: int, *, delay_s: float = 0.1) -> None:
        """Close the device WebSocket cleanly after playback drains so firmware returns to the clock screen."""
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        if gen != self.turn_gen or not self._exit_pending or self.ws.closed:
            return
        self._exit_pending = False
        self._exit_await_listen = False
        self.call_active = False
        log.info("Device %s goodbye finished — closing WS to return to clock screen", self.device_id or "device")
        try:
            await self.ws.close(code=1000, message=b"goodbye")
        except Exception:
            pass

    async def on_turn_audio_idle(self) -> None:
        if self.ws.closed:
            return
        if self._exit_pending and not getattr(self, "_exit_await_listen", False) and not self._is_speech_turn_busy():
            gen = self.turn_gen
            t = asyncio.create_task(self._finish_exit_to_clock(gen, delay_s=0.15))
            self.bg_tasks.add(t)
            t.add_done_callback(self.bg_tasks.discard)
            return
        await self._flush_pending_music()

    async def _queue_music_start(self) -> None:
        self._music_pending = "play"
        self._music_position_ms = 0
        self._music_stopped_at = None
        if self._music_player_id and self._is_speech_turn_busy():
            player_id = self._music_player_id
            self._forget_music_player()
            self._music_state = "stopped"
            control = {"type": "music", "state": "stop"}
            if self._music_version >= 2:
                control["player_id"] = player_id
            await self._send(control)
        await self._flush_pending_music()

    async def _flush_pending_music(self) -> None:
        if (self.simulator or self.ws.closed or self._exit_pending or self._music_pending is None
                or self._is_speech_turn_busy()):
            return
        resume = self._music_pending == "resume"
        self._music_pending = None
        if resume and self._music_version >= 2 and self._music_player_id:
            await self._send({"type": "music", "state": "resume", "player_id": self._music_player_id})
            return
        start_ms = 0
        if resume and self._music_state in ("interrupted", "paused", "error"):
            start_ms = self._music_position_ms
        track = self._music_tracks[self._music_index]
        await self._send_music_start(track, start_ms=start_ms)

    async def _send_music_start(self, track: dict[str, Any], *, start_ms: int = 0) -> None:
        provider = str(track.get("provider") or "").strip()
        track_id = str(track.get("id") or "").strip()
        if not provider or not track_id:
            return
        title = str(track.get("title") or "未知歌曲")
        artist = str(track.get("artist") or "未知歌手")
        params = {"provider": provider, "id": track_id, "token": load_or_create_token()}
        if provider != "local":
            params["quality"] = online_quality(track.get("requested_quality"))
        if start_ms:
            params["start_ms"] = str(start_ms)
        qs = urllib.parse.urlencode(params)
        audio_url = f"http://{_local_ip(self.peer_ip)}:{XIAOZHI_PORT}/xiaozhi/music/stream?{qs}"
        player_id = uuid.uuid4().hex[:24]
        self._forget_music_player()
        self._music_player_id = player_id
        self._music_state = "loading"
        self._music_position_ms = start_ms
        self._music_stream_offset_ms = 0 if self._music_absolute_time else start_ms
        subtitles = [] if self._music_version >= 2 else await _fetch_lyric_subtitles(provider, track_id, title, artist)
        if self._music_player_id != player_id:
            return
        duration_ms = int(track.get("duration_sec") or 0) * 1000
        info = {"title": title[:96], "artist": artist[:96],
                "duration_ms": max(0, duration_ms - self._music_stream_offset_ms)}
        if self._music_absolute_time and start_ms:
            info["start_ms"] = start_ms
        if self._music_version >= 2:
            info.update(player_id=player_id, cover_id=_MUSIC_ART.register(track), lyrics_pending=True)
        sent = await self._send({"type": "music", "state": "play", "audio_url": audio_url,
                                 "subtitles": subtitles, "music": info})
        if sent and self._music_version >= 2 and self._music_player_id == player_id:
            self._music_lyrics_task = asyncio.create_task(
                self._send_music_lyrics(player_id, provider, track_id, title, artist, self._music_stream_offset_ms)
            )

    async def _send_music_lyrics(
        self, player_id: str, provider: str, track_id: str, title: str, artist: str, offset_ms: int,
    ) -> None:
        try:
            async with asyncio.timeout(8):
                lines = await _fetch_lyric_subtitles(provider, track_id, title, artist)
        except TimeoutError:
            lines = []
        if self._music_player_id == player_id:
            if offset_ms:
                shifted = []
                current = None
                for line in lines:
                    start = line["start_ms"] - offset_ms
                    if start < 0:
                        current = {**line, "start_ms": 0}
                    else:
                        shifted.append({**line, "start_ms": start})
                if current and (not shifted or shifted[0]["start_ms"] > 0):
                    shifted.insert(0, current)
                lines = shifted
            await self._send({"type": "music", "state": "lyrics", "player_id": player_id, "subtitles": lines})

    async def on_music_status(self, payload: dict[str, Any]) -> None:
        """Acknowledge actual playback on this socket; never treat client values as URLs."""
        if self._music_version < 2 or not self._music_player_id or payload.get("player_id") != self._music_player_id:
            return
        status = payload.get("state")
        if status not in ("loading", "playing", "paused", "interrupted", "ended", "stopped", "error"):
            return
        position = payload.get("position_ms")
        if type(position) is int and 0 <= position <= MUSIC_MAX_POSITION_MS:
            self._music_position_ms = min(MUSIC_MAX_POSITION_MS, position + self._music_stream_offset_ms)
        if status == "stopped":
            if payload.get("interrupted") is True:
                status = "interrupted"
            elif not self._music_absolute_time:
                # Older firmware reports a wake as `stopped` immediately before `listen.detect`.
                self._music_stopped_at = time.monotonic()
                if self._tts_open:
                    status = "interrupted"
        self._music_state = status
        if status in ("interrupted", "ended", "stopped", "error"):
            self._forget_music_player()
        if status == "ended":
            if self._music_is_playlist:
                self._step_music(1)
            await self._queue_music_start()
        elif status == "error" and self._music_is_playlist and len(self._music_tracks) > 1:
            self._music_tracks.pop(self._music_index)
            if self._music_index == len(self._music_tracks):
                self._music_index -= 1
                self._step_music(1)
            await self._queue_music_start()

    # ── audio ─────────────────────────────────────────────────────────────────
    async def send_pcm(self, pcm_bytes: bytes, gen: int) -> None:
        """Queue 24 kHz PCM as 60 ms Opus frames; the pump paces them at real time."""
        if self.ws.closed or gen != self.turn_gen or not pcm_bytes:
            return
        self._pcm_tail.extend(pcm_bytes)
        while len(self._pcm_tail) >= self.frame_bytes:
            frame = bytes(self._pcm_tail[: self.frame_bytes])
            del self._pcm_tail[: self.frame_bytes]
            await self._enqueue_frame(frame, gen)

    async def _enqueue_frame(self, frame: bytes, gen: int) -> None:
        try:
            packet = self._encoder.encode(frame, self.frame_samples) if self._encoder else frame
        except Exception as exc:
            log.warning("opus encode failed: %s", exc)
            return
        item = self._subs[-1] if self._subs else None
        tag = 0
        if item is not None:
            item["frames_q"] += 1
            tag = item["tag"]
        self._out_q.put_nowait((gen, packet, tag))
        self._record_pcm_sent(len(frame))

    async def _out_pump(self) -> None:
        """Send queued frames: 2 frames immediately, then one frame every ``frame_ms``."""
        frame_sec = self.frame_ms / 1000.0
        try:
            while True:
                gen, packet, tag = await self._out_q.get()
                if packet is None:
                    if gen == self.turn_gen and self._tts_open:
                        await asyncio.sleep(TAIL_GUARD_S)
                        if gen == self.turn_gen and self._tts_open and self._out_q.empty():
                            self._tts_open = False
                            self._pump_sent = 0
                            self._pump_next = 0.0
                            if self.play_stream_done:
                                self._mark_playback_idle()
                            await self._send({"type": "tts", "state": "stop"})
                            # Firmware locally resets its face to neutral when returning to Listening.
                            self.emotion = "neutral"
                            if self._exit_pending and not self._is_speech_turn_busy():
                                if self.simulator or self._listen_mode == "realtime":
                                    t = asyncio.create_task(self._finish_exit_to_clock(gen, delay_s=0.6))
                                else:
                                    # Wait for firmware to finish draining speaker playback and send `listen.start`
                                    # before closing WS; closing earlier races with SendStartListening() and causes
                                    # firmware SendText() to raise SERVER_ERROR (white alert screen with X).
                                    self._exit_await_listen = True
                                    t = asyncio.create_task(self._finish_exit_to_clock(gen, delay_s=4.5))
                                self.bg_tasks.add(t)
                                t.add_done_callback(self.bg_tasks.discard)
                            elif self._music_pending is not None:
                                await asyncio.sleep(0.2)
                                if gen == self.turn_gen:
                                    await self._flush_pending_music()
                    continue
                if gen != self.turn_gen or self.ws.closed:
                    continue
                now = time.monotonic()
                if self._pump_sent >= PRE_BUFFER_FRAMES:
                    delay = self._pump_next - now
                    if delay > 0:
                        await asyncio.sleep(delay)
                    now = time.monotonic()
                    if gen != self.turn_gen or self.ws.closed:
                        continue
                wire = _wrap_binary_header(packet, self.proto_version, int(time.time() * 1000))
                if await self._send_binary(wire):
                    self.stats["tx_frames"] += 1
                    self.stats["tx_bytes"] += len(wire)
                    await self._sub_advance(tag)
                self._pump_sent += 1
                self._pump_next = max(self._pump_next, now) + frame_sec
        except asyncio.CancelledError:
            return

    async def handle_audio_frame(self, data: bytes) -> None:
        """Device audio (Opus or raw PCM16) -> 16 kHz PCM -> VAD/ASR pipeline."""
        if not data or self._exit_pending:
            return
        payload = _strip_binary_header(data, self.proto_version)
        if payload is None:
            return
        self.stats["rx_frames"] += 1
        self.stats["rx_bytes"] += len(data)
        self._last_rx_mono = time.monotonic()
        try:
            pcm = self._decoder.decode(payload) if self._decoder else payload
        except Exception as exc:
            log.debug("opus decode failed: %s", exc)
            return
        if self.up_rate != UPLINK_RATE:
            pcm = _resample_pcm16(pcm, self.up_rate, UPLINK_RATE)
        if pcm:
            await self.handle_pcm_frame(pcm)

    # ── device control messages ───────────────────────────────────────────────
    async def on_listen(self, state: str, mode: str = "auto", text: str = "") -> None:
        if state in ("detect", "start") and self._music_stopped_at is not None:
            recently_stopped = time.monotonic() - self._music_stopped_at <= MUSIC_LEGACY_INTERRUPT_WINDOW_S
            if self._music_state == "stopped" and recently_stopped:
                self._music_state = "interrupted"
            self._music_stopped_at = None
        if state == "detect":
            log.info("Wake word detected on %s: %s", self.device_id or "device", text or "(none)")
            self._exit_pending = False
            self._exit_await_listen = False
            self.call_active = True
        elif state == "start":
            if mode:
                self._listen_mode = mode
            if self._exit_pending:
                if getattr(self, "_exit_await_listen", False):
                    # Device just drained goodbye audio and completed SendStartListening() cleanly;
                    # close WS now so firmware transitions cleanly to kDeviceStateIdle (clock screen) with no error.
                    log.info("Device %s drained goodbye audio (listen.start) — closing WS cleanly", self.device_id or "device")
                    gen = self.turn_gen
                    t = asyncio.create_task(self._finish_exit_to_clock(gen, delay_s=0.1))
                    self.bg_tasks.add(t)
                    t.add_done_callback(self.bg_tasks.discard)
                return
            self.call_active = True
            self.vad.reset()
            # Firmware locally sets neutral emotion on entering Listening; keep dedup cache aligned.
            self.emotion = "neutral"
            log.info("Device %s started listening (mode=%s)", self.device_id or "device", mode)
        elif state == "stop":
            self.call_active = False
            log.info("Device %s stopped listening", self.device_id or "device")
            # The device will not send the trailing silence, so close any pending utterance now.
            await self._flush_pending_speech()

    async def _flush_pending_speech(self) -> None:
        try:
            segs = self.vad.flush()
        except Exception as exc:
            log.debug("VAD flush failed: %s", exc)
            return
        for seg in segs:
            log.info("Flushing pending speech (%.2fs) after the audio stream stopped", seg.size / 16000.0)
            await self.send_json({"type": "vad.state", "speaking": False})
            self.last_audio_idle_mono = time.monotonic()
            self.arbiter_wakeup.set()
            task = asyncio.create_task(self._handle_final_speech(seg))
            self.bg_tasks.add(task)
            task.add_done_callback(self.bg_tasks.discard)

    async def _rx_watchdog(self) -> None:
        """Close a pending utterance when the device stops sending audio without saying so."""
        last_keepalive = time.monotonic()
        try:
            while True:
                await asyncio.sleep(0.3)
                now = time.monotonic()
                if self.vad.in_speech and now - self._last_rx_mono > 0.7:
                    await self._flush_pending_speech()
                if (self._music_version >= 2 and now - last_keepalive >= MUSIC_KEEPALIVE_S
                        and (self._music_player_id or self._music_state == "interrupted")):
                    # A JSON frame refreshes the device's audio-channel deadline.
                    await self._send({"type": "music", "state": "keepalive"})
                    last_keepalive = now
        except asyncio.CancelledError:
            return

    async def abort(self, reason: str = "wake_word_detected") -> None:
        """Device asked to stop talking (barge-in / wake word / button)."""
        log.info("Abort from %s (%s)", self.device_id or "device", reason)
        await self.cancel_current_output(reason=reason, cancel_dsh=True)
        self.vad.reset()

    async def simulate_text(self, text: str) -> None:
        """Simulator extension: run a user turn from typed text (no microphone needed)."""
        self.call_active = True
        await self.start_user_turn(user_text=text)

    async def close(self) -> None:
        for task in (self._pump_task, self._watch_task, self._mcp_task, self._music_lyrics_task):
            if task and not task.done():
                task.cancel()
        for fut in list(self._mcp_pending.values()):
            if not fut.done():
                fut.cancel()
        self._mcp_pending.clear()
        self._subs.clear()
        for codec in (self._encoder, self._decoder):
            if codec is not None:
                try:
                    codec.close()
                except Exception:
                    pass
        await super().close()


# ── HTTP / WebSocket handlers ──────────────────────────────────────────────────


def _standby_context(settings: dict[str, Any]) -> dict[str, Any]:
    now = time.time()
    try:
        offset = int(os.environ.get("XIAOZHI_UTC_OFFSET_MIN", str(TIMEZONE_OFFSET_MIN)))
        if not -720 <= offset <= 840:
            offset = TIMEZONE_OFFSET_MIN
    except ValueError:
        offset = TIMEZONE_OFFSET_MIN
    zone = os.environ.get("XIAOZHI_TIMEZONE", "")
    if zone:
        try:
            offset = int(datetime.fromtimestamp(now, timezone.utc).astimezone(ZoneInfo(zone)).utcoffset().total_seconds() // 60)
        except (ZoneInfoNotFoundError, ValueError):
            pass
    try:
        night_end = max(0, min(22, int(os.environ.get("XIAOZHI_NIGHT_END_HOUR", "7"))))
    except ValueError:
        night_end = 7
    return {"timestamp": int(now * 1000), "timezone_offset": offset,
            "night_start": 23, "night_end": night_end, "night_brightness": 10,
            "weather": cached_display_weather(settings.get("default_city", ""))}


async def handle_standby(request: web.Request) -> web.Response:
    # Reads only already-cached weather. No sensor geolocation, third-party request
    # or voice-model initialization is performed on a display refresh.
    return web.json_response(_standby_context(request.app["rt"].settings),
                             headers={"Cache-Control": "no-store"})


async def handle_ota(request: web.Request) -> web.Response:
    if request.method == "GET":
        return web.json_response({"ok": True, "service": "voice-agent-xiaozhi", "port": XIAOZHI_PORT})
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    device_id = (request.headers.get("Device-Id") or str(body.get("mac_address") or "")).strip().lower()
    client_id = (request.headers.get("Client-Id") or str(body.get("uuid") or "")).strip()
    if not device_allowed(device_id):
        log.warning(
            "OTA rejected: device %s is not listed in %s",
            device_id or "(no Device-Id)",
            DEVICES_PATH.name,
        )
        return web.json_response({"error": "device not allowed"}, status=403)

    app_info = body.get("application") if isinstance(body.get("application"), dict) else {}
    version = str(app_info.get("version") or "0.0.0")
    board = body.get("board") if isinstance(body.get("board"), dict) else {}
    proto = body.get("protocol") if isinstance(body.get("protocol"), dict) else {}
    features = proto.get("features") if isinstance(proto.get("features"), dict) else {}
    host = request.headers.get("Host") or f"{_local_ip(request.remote)}:{XIAOZHI_PORT}"
    ws_url = f"ws://{host}/ws/xiaozhi"
    log.info(
        "OTA bootstrap: device=%s client=%s fw=%s board=%s ip=%s features=%s -> %s",
        device_id or "?",
        client_id or "?",
        version,
        board.get("type") or request.headers.get("User-Agent", "?"),
        request.remote,
        ",".join(sorted(features)) or "-",
        ws_url,
    )
    standby = _standby_context(request.app["rt"].settings)
    firmware = {"version": version, "url": ""}
    return web.json_response(
        {
            "websocket": {"url": ws_url, "token": request.app["xz_token"], "version": 1,
                          "standby_url": f"http://{host}/api/xiaozhi/standby"},
            "server_time": {"timestamp": standby["timestamp"], "timezone_offset": standby["timezone_offset"]},
            "firmware": firmware,
        }
    )


async def handle_ota_activate(request: web.Request) -> web.Response:
    # The bridge never asks for activation; answer 200 so a stray client stops polling.
    return web.json_response({"message": "Device activated", "device_id": 0})


async def handle_ws_xiaozhi(request: web.Request) -> web.WebSocketResponse:
    rt = request.app["rt"]
    ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    device_id = (request.headers.get("Device-Id") or request.query.get("device_id") or "").strip()
    client_id = (request.headers.get("Client-Id") or "").strip()
    peer = request.remote or "unknown"

    hello: dict[str, Any] = {}
    try:
        first = await asyncio.wait_for(ws.receive(), timeout=10.0)
        if first.type == WSMsgType.TEXT:
            hello = json.loads(first.data or "{}")
    except (asyncio.TimeoutError, json.JSONDecodeError):
        hello = {}
    except Exception:
        hello = {}
    if not isinstance(hello, dict) or str(hello.get("type") or "") != "hello":
        log.warning("xiaozhi WS from %s closed: first message was not hello", peer)
        await ws.close(code=1002, message=b"hello required")
        return ws

    audio = hello.get("audio_params") if isinstance(hello.get("audio_params"), dict) else {}
    up_format = str(audio.get("format") or "opus").lower()
    if up_format not in ("opus", "pcm"):
        up_format = "opus"
    up_rate = int(audio.get("sample_rate") or UPLINK_RATE)
    frame_ms = int(audio.get("frame_duration") or FRAME_MS)
    features = hello.get("features") if isinstance(hello.get("features"), dict) else {}
    simulator = bool(features.get("simulator"))
    proto_version = int(hello.get("version") or 1)
    if not simulator and not device_allowed(device_id):
        log.warning("xiaozhi WS rejected: device %s not in allowlist", device_id or "(none)")
        await ws.close(code=1008, message=b"device not allowed")
        return ws

    session = XiaoZhiSession(
        ws,
        rt,
        device_id=device_id or ("simulator" if simulator else "unknown"),
        client_id=client_id,
        simulator=simulator,
        up_format=up_format,
        down_format=up_format,
        up_rate=up_rate,
        frame_ms=frame_ms,
        proto_version=proto_version,
    )
    session.peer_ip = peer if peer != "unknown" else ""
    session._music_version = 2 if features.get("music_ui") is True else 0
    session._music_absolute_time = features.get("music_seek") is True
    bookmarks = request.app[_MUSIC_BOOKMARKS]
    music_key = (device_id.lower(), client_id) if device_id and client_id and not simulator else None
    bookmark = bookmarks.pop(music_key, None) if music_key is not None else None
    if bookmark:
        (session._music_tracks, session._music_index,
         session._music_is_playlist, session._music_position_ms) = bookmark
        session._music_state = "interrupted"
    rt.ensure_housekeeping()
    rt.attached_sessions.add(session)
    try:
        session.conversation = await rt.ensure_active_conversation()
    except Exception as exc:
        log.warning("conversation attach failed: %s", exc)

    log.info(
        "Xiaozhi client connected: %s (%s) up=%s/%dHz frame=%dms v%d simulator=%s",
        session.device_id,
        peer,
        up_format,
        up_rate,
        session.frame_ms,
        proto_version,
        simulator,
    )
    await session._send(
        {
            "type": "hello",
            "transport": "websocket",
            "session_id": uuid.uuid4().hex,
            "audio_params": {
                "format": session.down_format,
                "sample_rate": DOWNLINK_RATE,
                "channels": 1,
                "frame_duration": session.frame_ms,
            },
        }
    )
    if bool(features.get("mcp")):
        session._mcp_task = asyncio.create_task(session.mcp_warmup())

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                await session.handle_audio_frame(msg.data)
            elif msg.type == WSMsgType.TEXT:
                try:
                    cmd = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(cmd, dict):
                    continue
                ctype = str(cmd.get("type") or "")
                if ctype == "listen":
                    await session.on_listen(
                        str(cmd.get("state") or ""),
                        str(cmd.get("mode") or "auto"),
                        str(cmd.get("text") or ""),
                    )
                elif ctype == "abort":
                    await session.abort(str(cmd.get("reason") or "abort"))
                elif ctype == "sim.text":
                    if session.simulator:
                        text = str(cmd.get("text") or "").strip()
                        if text:
                            await session.simulate_text(text)
                elif ctype == "sim.emotion":
                    if session.simulator:
                        await session.push_emotion(str(cmd.get("emotion") or "neutral"))
                elif ctype == "mcp":
                    await session.on_mcp_payload(cmd.get("payload"))
                elif ctype == "music.status":
                    await session.on_music_status(cmd)
                elif ctype == "hello":
                    pass
                else:
                    log.debug("xiaozhi: unhandled message type %r", ctype)
            elif msg.type == WSMsgType.ERROR:
                break
    finally:
        if music_key is not None and session._music_tracks and session._music_state in ("interrupted", "paused"):
            bookmarks[music_key] = (session._music_tracks, session._music_index,
                                    session._music_is_playlist, session._music_position_ms)
            if len(bookmarks) > 32:
                bookmarks.pop(next(iter(bookmarks)))
        await session.close()
        log.info(
            "Xiaozhi client disconnected: %s (%s) rx=%d frames tx=%d frames",
            session.device_id,
            peer,
            session.stats["rx_frames"],
            session.stats["tx_frames"],
        )
    return ws


async def handle_console_page(request: web.Request) -> web.Response:
    if not CONSOLE_HTML.is_file():
        return web.Response(text="console page missing", status=404)
    return web.Response(
        text=CONSOLE_HTML.read_text(encoding="utf-8"),
        content_type="text/html",
        charset="utf-8",
        headers={"Cache-Control": "no-store"},
    )


async def handle_console_state(request: web.Request) -> web.Response:
    """Everything the console needs in one call: service health, settings, options, devices."""
    rt = request.app["rt"]
    resp = await handle_info(request)
    try:
        info = json.loads(resp.body.decode("utf-8"))
    except Exception:
        info = {}
    devices = [
        {
            "device_id": s.device_id,
            "simulator": s.simulator,
            "mcp_enabled": s.mcp_enabled,
            "mcp_ready": s.mcp_ready,
            "mcp_version": s.mcp_version,
            "music_state": s._music_state,
            "music_position_ms": s._music_position_ms,
            "tools": [
                {"name": t.get("name"), "description": t.get("description"), "input_schema": t.get("inputSchema")}
                for t in s.mcp_tools
            ],
        }
        for s in _xz_sessions(rt)
    ]
    token = str(request.app.get("xz_token") or load_or_create_token())
    lan_ip = _local_ip(next((s.peer_ip for s in _xz_sessions(rt) if not s.simulator and s.peer_ip), None))
    return web.json_response(
        {
            "ok": True,
            "info": info,
            "devices": devices,
            "lan_ip": lan_ip,
            "port": XIAOZHI_PORT,
            "console_url": f"http://{lan_ip}:{XIAOZHI_PORT}/console",
            "https_url": f"https://{lan_ip}:8443/console",
            "firmware_url": f"http://{lan_ip}:{XIAOZHI_PORT}/xiaozhi/firmware/xiaozhi.bin?token={token}",
            "assets_url": f"http://{lan_ip}:{XIAOZHI_PORT}/xiaozhi/firmware/assets.bin?token={token}",
            "emotions": list(DEVICE_EMOTIONS),
        }
    )


async def handle_console_settings(request: web.Request) -> web.Response:
    """Apply a settings patch for every attached session (TTS / ASR / LLM / VAD ...)."""
    rt = request.app["rt"]
    try:
        body = await request.json()
    except Exception:
        body = {}
    patch = body.get("patch") if isinstance(body, dict) and isinstance(body.get("patch"), dict) else body
    if not isinstance(patch, dict) or not patch:
        return web.json_response({"ok": False, "error": "缺少 patch"}, status=400)
    model_changed = apply_settings_and_refresh_weather(rt, patch)
    vad_changed = "vad_threshold" in patch or "vad_silence_s" in patch
    applied = 0
    for sess in list(getattr(rt, "attached_sessions", ())):
        if vad_changed and hasattr(sess, "vad"):
            try:
                sess.vad.reconfigure(float(rt.settings["vad_threshold"]), float(rt.settings["vad_silence_s"]))
            except Exception as exc:
                log.warning("VAD reconfigure failed: %s", exc)
        if model_changed and hasattr(sess, "sync_dsh_model_selection"):
            try:
                await sess.sync_dsh_model_selection()
            except Exception as exc:
                log.warning("DSH model sync failed: %s", exc)
        applied += 1
    return web.json_response({"ok": True, "settings": rt.settings, "model_changed": model_changed, "sessions": applied})


async def handle_console_speakers(request: web.Request) -> web.Response:
    rt = request.app["rt"]
    status = await asyncio.to_thread(rt.speaker.status)
    return web.json_response({"ok": True, **status})


async def handle_console_speaker_enroll(request: web.Request) -> web.Response:
    """Enroll one clip: raw audio body + ?name=<成员名>&ext=.wav (same contract as /api/speakers/enroll)."""
    from server import handle_speakers_enroll

    return await handle_speakers_enroll(request)


async def handle_console_speaker_delete(request: web.Request) -> web.Response:
    """Delete every clip of one member and refresh the voiceprint profiles."""
    rt = request.app["rt"]
    try:
        body = await request.json()
    except Exception:
        body = {}
    name = str((body or {}).get("name") or "").strip() if isinstance(body, dict) else ""
    if not name:
        return web.json_response({"ok": False, "error": "缺少成员名"}, status=400)
    base = Path(str(rt.speaker.speakers_dir)).resolve()
    member_dir = (base / name).resolve()
    member_file = (base / f"{name}.wav").resolve()
    removed: list[str] = []
    if member_dir.is_dir() and member_dir.parent == base:
        for item in sorted(member_dir.iterdir()):
            if item.is_file():
                item.unlink()
                removed.append(item.name)
        try:
            member_dir.rmdir()
        except OSError:
            pass
    elif member_file.is_file() and member_file.parent == base:
        member_file.unlink()
        removed.append(member_file.name)
    else:
        return web.json_response({"ok": False, "error": "没有这个成员的声纹"}, status=404)
    status = await asyncio.to_thread(rt.speaker.reload_profiles)
    log.info("speaker profile removed: %s (%d clips)", name, len(removed))
    return web.json_response({"ok": True, "removed": removed, **status})


async def handle_sim_page(request: web.Request) -> web.Response:
    if not SIM_HTML.is_file():
        return web.Response(text="simulator page missing", status=404)
    return web.Response(
        text=SIM_HTML.read_text(encoding="utf-8"),
        content_type="text/html",
        charset="utf-8",
        headers={"Cache-Control": "no-store"},
    )


async def handle_face_js(request: web.Request) -> web.Response:
    path = STATIC_DIR / "xiaozhi_face.js"
    if not path.is_file():
        return web.Response(text="// face renderer missing", content_type="application/javascript")
    return web.Response(
        text=path.read_text(encoding="utf-8"),
        content_type="application/javascript",
        charset="utf-8",
        headers={"Cache-Control": "no-store"},
    )


async def handle_emoji_png(request: web.Request) -> web.StreamResponse:
    name = str(request.match_info.get("name") or "").strip().lower()
    if name not in DEVICE_EMOTIONS:
        raise web.HTTPNotFound(text="unknown emoji")
    path = EMOJI_DIR / f"{name}.png"
    if not path.is_file():
        raise web.HTTPNotFound(text="emoji asset missing")
    return web.FileResponse(path, headers={"Cache-Control": "public, max-age=86400"})


async def handle_config(request: web.Request) -> web.Response:
    hostname = (request.headers.get("Host") or f"{_local_ip()}:{XIAOZHI_PORT}").split(":")[0]
    allow = load_allowed_devices()
    return web.json_response(
        {
            "ok": True,
            "token": request.app["xz_token"],
            "ws_url": f"ws://{hostname}:{XIAOZHI_PORT}/ws/xiaozhi",
            "ota_url": f"http://{hostname}:{XIAOZHI_PORT}/xiaozhi/ota/",
            "port": XIAOZHI_PORT,
            "device_id": "simulator",
            "standby": _standby_context(request.app["rt"].settings),
            "emotions": list(DEVICE_EMOTIONS),
            "emotion_text": EMOTION_TEXT,
            "emoji_base": "/xiaozhi/emoji/",
            "strict_devices": allow is not None,
            "devices": sorted(allow) if allow is not None else None,
        }
    )


async def handle_emotion_broadcast(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        body = {}
    emotion = str((body or {}).get("emotion") or "").strip().lower()
    if emotion not in DEVICE_EMOTIONS:
        return web.json_response({"ok": False, "error": f"unknown emotion {emotion!r}"}, status=400)
    rt = request.app["rt"]
    pushed = 0
    for sess in list(rt.attached_sessions):
        if isinstance(sess, XiaoZhiSession) and not sess.ws.closed:
            await sess.push_emotion(emotion)
            pushed += 1
    return web.json_response({"ok": True, "emotion": emotion, "devices": pushed})


_PUBLIC_OTA_PATHS = frozenset({"/xiaozhi/ota", "/xiaozhi/ota/", "/xiaozhi/ota/activate", "/healthz"})


@web.middleware
async def xiaozhi_auth_middleware(request: web.Request, handler):
    path = request.path
    if path in _PUBLIC_OTA_PATHS:
        return await handler(request)
    expected = str(request.app.get("xz_token") or "")
    if not expected:
        return web.json_response({"ok": False, "error": "服务端访问令牌未初始化"}, status=500)
    supplied = (request.query.get("token") or "").strip()
    if not supplied:
        auth = (request.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
    if not supplied:
        supplied = (request.cookies.get("xz_token") or "").strip()
    if not supplied or not secrets.compare_digest(supplied, expected):
        return web.json_response(
            {"ok": False, "error": "需要小智访问令牌：?token=... 或 Authorization: Bearer"},
            status=401,
        )
    resp = await handler(request)
    if request.query.get("token") and isinstance(resp, web.StreamResponse) and not resp.prepared:
        resp.set_cookie("xz_token", expected, httponly=True, samesite="Lax", max_age=86400 * 30)
    return resp


async def _fetch_lyric_subtitles(provider: str, track_id: str, title: str, artist: str) -> list[dict[str, Any]]:
    """Lyric lines as notification subtitles (``start_ms`` + text) for the device music screen."""
    lines: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(f"{DSH_MUSIC_BASE}/online/lyric", params={"provider": provider, "id": track_id})
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    lines = _normalize_lyric_lines(data)
            if not lines and title:
                r2 = await client.get(
                    f"{DSH_MUSIC_BASE}/online/best-lyric",
                    params={"provider": provider, "id": track_id, "title": title, "artist": artist},
                )
                if r2.status_code == 200:
                    d2 = r2.json()
                    match = d2.get("match") if isinstance(d2, dict) else None
                    if isinstance(match, dict):
                        lines = _normalize_lyric_lines(match)
    except Exception as exc:
        log.debug("lyric fetch failed for %s/%s: %s", provider, track_id, exc)
    out: list[dict[str, Any]] = []
    for item in lines[:256]:
        text = str(item.get("text") or "").strip()
        try:
            t = float(item.get("time_sec") or 0)
        except (ValueError, TypeError, OverflowError):
            continue
        if text and 0 <= t < 86400:
            out.append({"start_ms": int(t * 1000), "text": text[:60]})
    return sorted(out, key=lambda item: item["start_ms"])


async def _transcode_ogg_opus(
    upstream_url: str, *, start_ms: int = 0, cached: bytes | None = None,
) -> AsyncIterator[bytes]:
    """Stream one track as mono 24 kHz Ogg Opus (60 ms packets) for the device's player."""
    # Output seeking also works for providers that don't support input seeking over HTTP.
    seek = ["-ss", f"{start_ms / 1000:.3f}"] if start_ms else []
    proc = await asyncio.create_subprocess_exec(
        FFMPEG_BIN,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        "pipe:0",
        *seek,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(MUSIC_SAMPLE_RATE),
        "-c:a",
        "libopus",
        "-b:a",
        MUSIC_BITRATE,
        "-vbr",
        "on",
        "-frame_duration",
        str(MUSIC_FRAME_MS),
        "-application",
        "audio",
        "-f",
        "ogg",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )

    async def _feed() -> None:
        assert proc.stdin is not None
        try:
            if cached is not None:
                for offset in range(0, len(cached), 65536):
                    proc.stdin.write(cached[offset : offset + 65536])
                    await proc.stdin.drain()
                return
            async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=8.0), follow_redirects=True) as client:
                async with client.stream("GET", upstream_url) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes(65536):
                        proc.stdin.write(chunk)
                        await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # FFmpeg stopped reading; check its exit code below.
        finally:
            proc.stdin.close()

    feed = asyncio.create_task(_feed())
    try:
        assert proc.stdout is not None
        while True:
            data = await proc.stdout.read(16384)
            if not data:
                break
            yield data
        if await proc.wait() != 0:
            raise RuntimeError("FFmpeg could not transcode the music stream")
        await feed
    finally:
        feed.cancel()
        try:
            await feed
        except (asyncio.CancelledError, Exception):
            pass
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.communicate()


async def _safe_write_eof(request: web.Request, resp: web.StreamResponse) -> None:
    if request.transport is None or request.transport.is_closing():
        return
    try:
        await resp.write_eof()
    except (ConnectionResetError, asyncio.CancelledError, RuntimeError):
        pass
    except Exception:
        pass


async def handle_music_stream(request: web.Request) -> web.StreamResponse:
    """Mono Ogg Opus stream of one track, pulled by the device's music/notification player."""
    provider = (request.query.get("provider") or "").strip()
    track_id = (request.query.get("id") or "").strip()
    if not provider or not track_id:
        return web.json_response({"ok": False, "error": "missing provider or id"}, status=400)
    try:
        start_ms = int(request.query.get("start_ms", "0"))
    except ValueError:
        start_ms = -1
    if not 0 <= start_ms <= MUSIC_MAX_POSITION_MS:
        return web.json_response({"ok": False, "error": "invalid start_ms"}, status=400)
    quality = online_quality(request.query.get("quality"))
    key = (provider, track_id, quality)
    resp = web.StreamResponse(
        status=200,
        headers={"Content-Type": "audio/ogg", "Cache-Control": "no-store", "Accept-Ranges": "none"},
    )
    await resp.prepare(request)
    cached = _MUSIC_CACHE.get(key)
    if cached and not start_ms:
        try:
            await resp.write(cached)
        except (ConnectionResetError, asyncio.CancelledError):
            return resp
        await _safe_write_eof(request, resp)
        return resp
    if not FFMPEG_BIN:
        log.error("ffmpeg not found on PATH: cannot transcode music for the device")
        await _safe_write_eof(request, resp)
        return resp
    if provider == "local":
        upstream = f"{DSH_MUSIC_BASE}/stream?" + urllib.parse.urlencode({"path": track_id})
    else:
        upstream = f"{DSH_MUSIC_BASE}/online/stream?" + urllib.parse.urlencode(
            {"provider": provider, "id": track_id, "quality": quality})
    buf = bytearray() if not start_ms else None
    client_gone = False
    gen = _transcode_ogg_opus(upstream, start_ms=start_ms, cached=cached)
    try:
        async for chunk in gen:
            if buf is not None:
                if len(buf) + len(chunk) <= _MUSIC_CACHE_TRACK_LIMIT:
                    buf.extend(chunk)
                else:
                    buf = None
            await resp.write(chunk)
    except (ConnectionResetError, asyncio.CancelledError) as exc:
        client_gone = True
        log.debug("music stream closed by peer for %s: %s", key, exc)
    except Exception as exc:
        if request.transport is None or request.transport.is_closing():
            client_gone = True
            log.debug("music stream interrupted after peer closed for %s: %s", key, exc)
        else:
            log.warning("music transcode failed for %s: %s", key, exc)
    else:
        if buf:
            _MUSIC_CACHE[key] = bytes(buf)
            while len(_MUSIC_CACHE) > 2:
                _MUSIC_CACHE.pop(next(iter(_MUSIC_CACHE)))
    finally:
        try:
            await gen.aclose()
        except Exception:
            pass
    if not client_gone:
        await _safe_write_eof(request, resp)
    return resp


def _attach_music_art(track: dict[str, Any]) -> dict[str, Any]:
    ticket = _MUSIC_ART.register(track)
    return {**track, "art_url": f"/xiaozhi/music/art/{ticket}.jpg" if ticket else ""}


async def handle_music_art(request: web.Request) -> web.Response:
    art = await _MUSIC_ART.get(request.match_info.get("ticket", ""))
    if not art:
        return web.Response(status=404, headers={"Cache-Control": "no-store"})
    return web.Response(body=art, content_type="image/jpeg",
                        headers={"Cache-Control": "private, max-age=1800", "X-Content-Type-Options": "nosniff"})


async def handle_music_push(request: web.Request) -> web.Response:
    """Push a song or an account playlist directly to device sessions."""
    from music_bridge import resolve_music_playlist, resolve_playable_tracks

    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    query = str(body.get("query") or "").strip()
    source = str(body.get("source") or "").strip()
    playlist = str(body.get("playlist") or "").strip()
    device_id = str(body.get("device_id") or "").strip()
    if playlist:
        resolved = await resolve_music_playlist(playlist, preferred_source=source)
    elif query:
        resolved = await resolve_playable_tracks(query, preferred_source=source, limit=8)
    else:
        return web.json_response({"ok": False, "error": "missing query or playlist"}, status=400)
    tracks = resolved.get("tracks") if isinstance(resolved.get("tracks"), list) else []
    if not resolved.get("ok") or not tracks:
        return web.json_response(
            {"ok": False, "error": str(resolved.get("error") or "未找到可播放的曲目")}, status=404
        )
    rt = request.app["rt"]
    pushed = 0
    for sess in _xz_sessions(rt):
        if (not device_id and sess.simulator) or (device_id and sess.device_id != device_id):
            continue
        await sess.send_json({"type": "music.play", "tracks": tracks, "playlist": bool(playlist)})
        pushed += 1
    payload = {"ok": True, "devices": pushed, "tracks": len(tracks)}
    if playlist:
        payload["playlist"] = resolved["name"]
    else:
        payload.update(first=str(tracks[0].get("title") or ""), artist=str(tracks[0].get("artist") or ""))
    return web.json_response(payload)


async def handle_firmware(request: web.Request) -> web.StreamResponse:
    """Serve the locally built firmware so the device can upgrade itself over WiFi."""
    if not FIRMWARE_BIN.is_file():
        return web.Response(text="firmware not built", status=404)
    return web.FileResponse(FIRMWARE_BIN, headers={"Cache-Control": "no-store"})


async def handle_assets_bin(request: web.Request) -> web.StreamResponse:
    """Serve the locally built assets package (emoji / font / wake-word model)."""
    if not ASSETS_BIN.is_file():
        return web.Response(text="assets not built", status=404)
    return web.FileResponse(ASSETS_BIN, headers={"Cache-Control": "no-store"})


def _to_pinyin(text: str) -> str:
    """Chinese text -> space-separated toneless pinyin syllables (MultiNet wake word format)."""
    try:
        from pypinyin import lazy_pinyin
    except Exception:
        return ""
    out: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            out.extend(lazy_pinyin(ch))
    return " ".join(p for p in out if p)


async def handle_console_wake_word(request: web.Request) -> web.Response:
    """Set the device's voice wake word from the console (accepts Chinese text or pinyin)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    device_id = str(body.get("device_id") or "").strip()
    text = str(body.get("text") or "").strip()
    pinyin = str(body.get("pinyin") or "").strip().lower()
    if not text and not pinyin:
        return web.json_response({"ok": False, "error": "请填写唤醒词"}, status=400)
    if not pinyin:
        pinyin = _to_pinyin(text)
        if not pinyin:
            return web.json_response(
                {"ok": False, "error": "无法把这几个字转成拼音，请直接填拼音（音节用空格分开）"}, status=400
            )
    args: dict[str, Any] = {"pinyin": pinyin, "text": text or pinyin}
    if body.get("threshold") is not None:
        try:
            args["threshold"] = max(1, min(99, int(body["threshold"])))
        except (TypeError, ValueError):
            pass
    rt = request.app["rt"]
    ready = [s for s in _xz_sessions(rt) if s.mcp_ready]
    if device_id:
        ready = [s for s in ready if s.device_id == device_id]
    if not ready:
        return web.json_response({"ok": False, "error": "没有已连接且完成 MCP 发现的设备"}, status=409)
    if len(ready) > 1:
        return web.json_response({"ok": False, "error": "有多台设备在线，请指定 device_id"}, status=409)
    sess = ready[0]
    try:
        result = await sess.mcp_call("self.wake_word.set", args)
    except McpError as exc:
        return web.json_response({"ok": False, "error": f"设备 MCP 错误 {exc.code}: {exc.message}"}, status=502)
    except Exception as exc:
        return web.json_response({"ok": False, "error": f"设备 MCP 调用失败: {exc}"}, status=502)
    text_out = "\n".join(
        str(c.get("text") or "")
        for c in (result.get("content") or [])
        if isinstance(c, dict) and c.get("type") == "text"
    )
    if result.get("isError") or text_out.startswith("invalid"):
        return web.json_response({"ok": False, "error": text_out or "设备拒绝了唤醒词"}, status=400)
    log.info("wake word set on %s: %s (%s)", sess.device_id, pinyin, args["text"])
    return web.json_response(
        {"ok": True, "device_id": sess.device_id, "pinyin": pinyin, "text": args["text"], "reboot": True}
    )


def _xz_sessions(rt) -> list["XiaoZhiSession"]:
    return [
        s
        for s in list(getattr(rt, "attached_sessions", ()))
        if isinstance(s, XiaoZhiSession) and not s.ws.closed
    ]


async def handle_mcp_devices(request: web.Request) -> web.Response:
    """List online devices and their cached MCP tool catalogs (used by the DSH tools)."""
    rt = request.app["rt"]
    devices = []
    for s in _xz_sessions(rt):
        devices.append(
            {
                "device_id": s.device_id,
                "simulator": s.simulator,
                "mcp_enabled": s.mcp_enabled,
                "mcp_ready": s.mcp_ready,
                "mcp_version": s.mcp_version,
                "tools": [
                    {
                        "name": t.get("name"),
                        "description": t.get("description"),
                        "input_schema": t.get("inputSchema"),
                    }
                    for t in s.mcp_tools
                ],
            }
        )
    return web.json_response({"ok": True, "devices": devices})


async def handle_mcp_call(request: web.Request) -> web.Response:
    """Call one device MCP tool over the device WebSocket and return its result."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    name = str(body.get("name") or body.get("tool") or "").strip()
    args = body.get("arguments")
    if not isinstance(args, dict):
        args = {}
    device_id = str(body.get("device_id") or "").strip()
    if not name:
        return web.json_response({"ok": False, "error": "缺少工具名 name"}, status=400)
    rt = request.app["rt"]
    ready = [s for s in _xz_sessions(rt) if s.mcp_ready]
    if device_id:
        ready = [s for s in ready if s.device_id == device_id]
    if not ready:
        return web.json_response(
            {
                "ok": False,
                "error": "没有已连接且完成 MCP 发现的设备（先唤醒设备，或打开网页模拟器）",
                "devices": [s.device_id for s in _xz_sessions(rt)],
            },
            status=409,
        )
    if len(ready) > 1:
        return web.json_response(
            {"ok": False, "error": "有多台设备在线，请指定 device_id", "devices": [s.device_id for s in ready]},
            status=409,
        )
    sess = ready[0]
    try:
        result = await sess.mcp_call(name, args)
    except McpError as exc:
        return web.json_response(
            {"ok": False, "device_id": sess.device_id, "error": f"设备 MCP 错误 {exc.code}: {exc.message}"},
            status=502,
        )
    except Exception as exc:
        return web.json_response(
            {"ok": False, "device_id": sess.device_id, "error": f"设备 MCP 调用失败: {exc}"}, status=502
        )
    text = "\n".join(
        str(c.get("text") or "")
        for c in (result.get("content") or [])
        if isinstance(c, dict) and c.get("type") == "text"
    )
    return web.json_response(
        {
            "ok": True,
            "device_id": sess.device_id,
            "tool": name,
            "is_error": bool(result.get("isError")),
            "text": text,
            "result": result,
        }
    )


def register_xiaozhi_routes(app: web.Application, *, device_endpoints: bool = False) -> None:
    """Mount the simulator/debug routes (and, on the LAN port, the device endpoints)."""
    if "xz_token" not in app:
        app["xz_token"] = load_or_create_token()
    app.router.add_get("/xiaozhi/sim", handle_sim_page)
    app.router.add_get("/console", handle_console_page)
    app.router.add_get("/api/console/state", handle_console_state)
    app.router.add_post("/api/console/settings", handle_console_settings)
    app.router.add_get("/api/console/speakers", handle_console_speakers)
    app.router.add_post("/api/console/speakers/enroll", handle_console_speaker_enroll)
    app.router.add_post("/api/console/speakers/delete", handle_console_speaker_delete)
    app.router.add_get("/xiaozhi/face.js", handle_face_js)
    app.router.add_get("/xiaozhi/emoji/{name}.png", handle_emoji_png)
    app.router.add_get("/api/xiaozhi/config", handle_config)
    app.router.add_get("/api/xiaozhi/standby", handle_standby)
    app.router.add_post("/api/xiaozhi/emoji", handle_emotion_broadcast)
    app.router.add_get("/api/xiaozhi/mcp/devices", handle_mcp_devices)
    app.router.add_post("/api/xiaozhi/mcp/call", handle_mcp_call)
    app.router.add_get("/xiaozhi/music/stream", handle_music_stream)
    app.router.add_get("/xiaozhi/music/art/{ticket}.jpg", handle_music_art)
    app.router.add_get("/xiaozhi/firmware/xiaozhi.bin", handle_firmware)
    app.router.add_get("/xiaozhi/firmware/assets.bin", handle_assets_bin)
    app.router.add_post("/api/console/device/wake_word", handle_console_wake_word)
    app.router.add_post("/api/xiaozhi/music/play", handle_music_push)
    if device_endpoints:
        app[_MUSIC_BOOKMARKS] = {}
        app.router.add_post("/xiaozhi/ota/", handle_ota)
        app.router.add_get("/xiaozhi/ota/", handle_ota)
        app.router.add_post("/xiaozhi/ota", handle_ota)
        app.router.add_post("/xiaozhi/ota/activate", handle_ota_activate)
        app.router.add_get("/ws/xiaozhi", handle_ws_xiaozhi)


def create_xiaozhi_app(rt) -> web.Application:
    """The LAN-facing app: device OTA + WebSocket, plus the simulator UI."""
    app = web.Application(middlewares=[xiaozhi_auth_middleware])
    app["rt"] = rt
    app["xz_token"] = load_or_create_token()
    register_xiaozhi_routes(app, device_endpoints=True)

    async def _home(_request: web.Request) -> web.StreamResponse:
        raise web.HTTPFound("/xiaozhi/sim")

    app.router.add_get("/", _home)

    async def _health(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "service": "voice-agent-xiaozhi"})

    app.router.add_get("/healthz", _health)
    allow = load_allowed_devices()
    if allow is None:
        if os.environ.get("VOICE_AGENT_XIAOZHI_ALLOW_ANY", "").strip().lower() in ("1", "true", "yes"):
            log.warning(
                "VOICE_AGENT_XIAOZHI_ALLOW_ANY is enabled without %s: any LAN device may bootstrap.",
                DEVICES_PATH.name,
            )
        else:
            log.info(
                "No %s file found: hardware OTA/WS connections are denied by default. "
                "Create %s (one device MAC per line) to authorize your ESP32 device(s).",
                DEVICES_PATH.name,
                DEVICES_PATH.name,
            )
    else:
        log.info("Xiaozhi device allowlist (%d device(s) configured)", len(allow))
    return app
