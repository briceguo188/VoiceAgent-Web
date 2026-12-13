"""VoiceAgent-Web: Standalone Dual-Port (HTTP 8440 + HTTPS 8443) Personal Voice Agent Server.

DSH-Native Voice Architecture:
  - Agent Runtime: Genuine DeepSeek Harness (`dsh-agent-loop`) via in-process `dsh-voice-bridge`
    on `127.0.0.1:3080`:
      * Foreground (`voice-foreground` preset, default `deepseek-official` / `deepseek-flash` / `off`)
      * Background Shadow (`voice-shadow` preset, `deepseek-official` / `deepseek-flash` / `max`, `maxDepth: 2`)
      * Full `dsh-mnemon` layered memory, `dsh-music-panel` (`music_control`), DSH skills, tools & deliverables
  - Fast Voice Pipeline:
      * L1 0ms local fast skills (time/date + cached favorite cities weather)
      * 3-way parallel audio wrap-up: Qwen3-ASR (GPU) + Jev Q8 (GPU) + 3D-Speaker (CPU)
      * Pluggable low-latency streaming TTS: AnifLive-TTS TRT / Doubao Seed-TTS 3.0 / Edge-TTS
      * Speech Arbiter (P0 barge-in > P1 foreground > P2 timers > P3 shadow reports)
      * Built-in music player proxy (`/api/music/*`) backed by `dsh-music-panel` for real playback
"""
from __future__ import annotations

import asyncio
import datetime
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import ssl
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


def _load_local_dotenv() -> None:
    """Load key=value entries from project `.env` into os.environ (without overriding existing env)."""
    env_file = Path(__file__).resolve().parent / ".env"
    if not env_file.is_file():
        return
    try:
        for raw in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


_load_local_dotenv()

from aiohttp import WSMsgType, web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from asr_vad import (
    LocalAsrEngine,
    StreamingVadSession,
    check_qwen3_asr_health,
    close_asr_clients,
    transcribe_qwen3_gpu,
)
from jev_router import (
    FastSkillResult,
    JevAnalysis,
    analyze_audio_jev,
    check_jev_health,
    close_jev_clients,
    get_cached_default_weather,
    normalize_favorite_cities,
    parse_device_control_command,
    prewarm_favorite_weathers,
    should_ignore_utterance,
    try_exit_voice_fast_skill,
    try_favorite_fast_skill,
    try_music_control_fast_skill,
)
from llm_agent import (
    DEFAULT_CWD,
    DEFAULT_PRESET,
    DSH_WEB_ORIGIN,
    MODEL_PROFILES,
    DshBridgeClient,
    capture_pc_screen_base64,
    load_skills_summary,
    resolve_dsh_route,
)
from conversation_store import Conversation, ConversationStore, build_recap
from memory_digest import DIGEST_DELAY_S, run_memory_digest
from music_bridge import (
    close_music_clients,
    drain_dsh_music_control_queue,
    get_music_providers,
    handle_music_cover_proxy,
    handle_music_local_cover,
    handle_music_local_stream,
    handle_music_online_lyrics,
    handle_music_online_stream,
    handle_music_providers,
    handle_music_search,
    parse_music_playlist_request,
    resolve_music_playlist,
    resolve_playable_tracks,
)
from speaker_id import FamilySpeakerEngine, SpeakerResult
from tts_engine import (
    EDGE_VOICES,
    SEED_TTS_DEFAULT_VOICE,
    TARGET_SAMPLE_RATE,
    ClauseSegmenter,
    cancel_aniflive_stream,
    check_aniflive_health,
    check_seed_tts_health,
    close_tts_clients,
    load_seed_tts_voices,
    stream_clause_pcm,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("voice-agent")

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SETTINGS_PATH = ROOT / "settings.json"
CERT_PATH = ROOT / "cert.pem"
KEY_PATH = ROOT / "key.pem"
CERT_META_PATH = ROOT / "cert-ips.json"
LAN_TOKEN_PATH = ROOT / ".lan_token"


def load_or_create_lan_token() -> str:
    env_tok = (os.environ.get("VOICE_AGENT_LAN_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    if LAN_TOKEN_PATH.is_file():
        saved = LAN_TOKEN_PATH.read_text(encoding="utf-8", errors="ignore").strip()
        if len(saved) >= 16:
            return saved
    tok = secrets.token_urlsafe(24)
    try:
        LAN_TOKEN_PATH.write_text(tok, encoding="utf-8")
    except Exception:
        pass
    return tok


def _is_loopback_peer(remote: str | None) -> bool:
    if not remote:
        return False
    ip = remote.strip().lower()
    if ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"):
        return True
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False

IDLE_ANNOUNCE_COOLDOWN_S = 0.65


def list_local_ipv4s() -> list[str]:
    ips: set[str] = {"127.0.0.1"}
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("169.254."):
                ips.add(ip)
    except OSError:
        pass
    extra = os.environ.get("VOICE_AGENT_IPS", "")
    for item in extra.split(","):
        item = item.strip()
        if item:
            ips.add(item)
    return sorted(ips)


def ensure_tls_cert(ips: list[str]) -> tuple[Path, Path]:
    cert_meta_version = 2  # v2: <=365d validity + KeyUsage + ExtendedKeyUsage(serverAuth)
    if CERT_PATH.exists() and KEY_PATH.exists() and CERT_META_PATH.exists():
        try:
            old = json.loads(CERT_META_PATH.read_text(encoding="utf-8"))
            if (
                isinstance(old, dict)
                and old.get("version") == cert_meta_version
                and set(ips).issubset(set(old.get("ips") or []))
            ):
                cert_obj = x509.load_pem_x509_certificate(CERT_PATH.read_bytes())
                now_utc = datetime.datetime.now(datetime.timezone.utc)
                if cert_obj.not_valid_after_utc > now_utc + datetime.timedelta(days=14):
                    return CERT_PATH, KEY_PATH
        except Exception:
            pass
    log.info("Generating compliant 365-day self-signed HTTPS certificate for: %s", ", ".join(ips))
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "VoiceAgent-Web"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Personal Voice Agent"),
        ]
    )
    sans: list[x509.GeneralName] = [x509.DNSName("localhost")]
    for ip_str in ips:
        try:
            sans.append(x509.IPAddress(ipaddress.ip_address(ip_str)))
        except ValueError:
            sans.append(x509.DNSName(ip_str))
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(hours=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=False,
                crl_sign=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    KEY_PATH.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    CERT_PATH.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    CERT_META_PATH.write_text(
        json.dumps({"version": cert_meta_version, "ips": ips}, indent=2),
        encoding="utf-8",
    )
    return CERT_PATH, KEY_PATH


def load_settings() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "llm_profile": "deepseek-official-flash",
        "reasoning_mode": "off",  # off | low | medium | high (legacy fast/deep mapped cleanly)
        "shadow_reasoning_effort": "max",  # configured in DSH voice-shadow preset (max)
        "tts_backend": "aniflive",
        "seed_voice": SEED_TTS_DEFAULT_VOICE,
        "seed_speed": 1.0,
        "edge_voice": "zh-CN-XiaoxiaoNeural",
        "edge_rate": "+8%",
        "music_output_mode": "in_page",  # in_page | dsh_panel
        "barge_in": True,
        "echo_guard": "smart",  # smart | mute_while_speaking
        "asr_backend": "qwen3-gpu",  # qwen3-gpu | sensevoice-cpu
        "asr_language": "zh",
        "vad_threshold": 0.58,
        "vad_silence_s": 0.55,
        "hotwords": {},
        "shadow_announce_mode": "auto_idle",  # auto_idle | chime_only | silent
        "shadow_chime": True,
        "default_city": "北京",
        "favorite_cities": ["北京", "上海"],
        "fast_skills_enabled": True,
        "jev_enabled": True,
        "jev_ignore_enabled": True,
        "jev_ignore_threshold": 0.45,
        "jev_emotion_threshold": 0.85,
        "speaker_enabled": True,
        "speaker_threshold": 0.52,
    }
    if SETTINGS_PATH.is_file():
        try:
            saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                defaults.update(saved)
        except Exception:
            pass
    # Normalize legacy profile/reasoning names seamlessly
    if defaults.get("llm_profile") not in MODEL_PROFILES:
        defaults["llm_profile"] = "deepseek-official-flash"
    if defaults.get("reasoning_mode") == "deep":
        defaults["reasoning_mode"] = "low"
    elif defaults.get("reasoning_mode") == "fast":
        defaults["reasoning_mode"] = "off"
    return defaults


def save_settings(cfg: dict[str, Any]) -> None:
    SETTINGS_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class SubagentCard:
    id: str
    parent_session_id: str
    depth: int = 1
    provider: str = "spawn"
    label: str = "后台影子任务"
    model: str = "deepseek-flash"
    reasoning_effort: str = "max"
    state: str = "thinking"  # thinking | drafting | tool | done | aborted | error
    preview: str = "后台高思考影子代理已启动…"
    closing_message: str = ""
    deliverables: list[dict[str, str]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    started_ts: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    elapsed_ms: int = 0
    stop_reason: str = ""

    def to_public_dict(self) -> dict[str, Any]:
        running = self.state in ("thinking", "drafting", "tool")
        elapsed = int((time.monotonic() - self.started_mono) * 1000) if running else self.elapsed_ms
        return {
            "id": self.id,
            "job_id": self.id,
            "parent_session_id": self.parent_session_id,
            "depth": self.depth,
            "provider": self.provider,
            "title": self.label,
            "label": self.label,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "state": self.state,
            "preview": self.preview,
            "closing_message": self.closing_message,
            "detail_markdown": self.closing_message,
            "deliverables": self.deliverables,
            "tools": self.tools[-10:],
            "started_ts": self.started_ts,
            "elapsed_ms": elapsed,
            "stop_reason": self.stop_reason,
        }


@dataclass
class ProactiveItem:
    priority: int  # 0=manual replay, 1=timer, 2=deferred shadow report
    kind: str  # "timer" | "shadow"
    text: str
    subagent_id: str = ""
    title: str = ""
    enqueued_mono: float = field(default_factory=time.monotonic)


@dataclass
class ActiveDshTurn:
    turn_id: str
    gen: int
    asr_ms: int
    t_start: float
    cancel_ev: asyncio.Event
    is_settlement: bool = False
    speak_live: bool = True
    deferred_for_arbiter: bool = False
    started_bubble: bool = False
    llm_ttft_ms: int | None = None
    step_index: int = 0
    step_had_text: bool = False
    visible_chunks: list[str] = field(default_factory=list)
    segmenter: ClauseSegmenter = field(default_factory=lambda: ClauseSegmenter(first_min_chars=8, normal_min_chars=16))
    tts_queue: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    player_task: asyncio.Task | None = None
    done: bool = False


class SharedRuntime:
    """Process-wide state shared by every WebSocket client (engines, settings, conversation)."""

    def __init__(self) -> None:
        self.settings = load_settings()
        self.weather_settings_changed = asyncio.Event()
        self.dsh = DshBridgeClient()
        self.asr = LocalAsrEngine(num_threads=4)
        self.speaker = FamilySpeakerEngine(num_threads=4)
        self.skills = load_skills_summary()
        # Conversations are owned by the server: every client (re)attaches to the same one
        # until it has been idle for 30 minutes.
        self.conversations = ConversationStore()
        self.active_conversation: Conversation | None = None
        self.attached_sessions: set = set()
        self.last_prompt_session: Any = None
        self.last_prompt_mono: float = 0.0
        self.bg_tasks: set[asyncio.Task] = set()
        self.digest_running: set[str] = set()
        self._housekeeping_started = False
        log.info("Loaded %d local skills (DSH bridge=%s)", len(self.skills), self.dsh.base_url)

    def ensure_housekeeping(self) -> None:
        """Start the idle-expiry / memory-digest scheduler (requires a running event loop)."""
        if self._housekeeping_started:
            return
        self._housekeeping_started = True
        task = asyncio.create_task(self._housekeeping_loop())
        self.bg_tasks.add(task)
        task.add_done_callback(self.bg_tasks.discard)

    async def _housekeeping_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(20)
                conv = self.active_conversation
                if conv is not None and self.conversations.is_expired(conv):
                    log.info(
                        "Conversation %s idle for more than %.0f min — archiving",
                        conv.id,
                        self.conversations.idle_timeout_s / 60,
                    )
                    await self.end_conversation(conv, reason="idle_timeout")
                await self._dispatch_due_digests()
            except asyncio.CancelledError:
                return
            except Exception as exc:
                log.warning("Housekeeping error: %s", exc)

    async def ensure_active_conversation(self) -> Conversation:
        conv = self.active_conversation or self.conversations.active()
        if conv is not None and self.conversations.is_expired(conv):
            await self.end_conversation(conv, reason="idle_timeout")
            conv = None
        if conv is None:
            conv = self.conversations.create()
            log.info("Started new conversation %s", conv.id)
        self.active_conversation = conv
        return conv

    async def end_conversation(self, conv: Conversation | None, *, reason: str) -> None:
        """Archive a conversation, release its DSH session and schedule the memory digest."""
        if conv is None or not conv.is_active:
            return
        conv.ended_ts = time.time()
        conv.end_reason = reason
        dsh_sid = conv.dsh_session_id
        conv.dsh_session_id = None
        conv.needs_recap = False
        if self.active_conversation is conv:
            self.active_conversation = None
        self.conversations.save(conv)

        for sess in list(self.attached_sessions):
            if sess.conversation is conv:
                await sess.on_conversation_ended(reason)

        if dsh_sid:
            await self.dsh.dispose_session(dsh_sid)

        if any(m.get("role") == "user" for m in conv.messages):
            conv.memory = {
                "status": "scheduled",
                "ts": time.time(),
                "due_ts": time.time() + DIGEST_DELAY_S,
            }
            self.conversations.save(conv)
            log.info(
                "Conversation %s ended (%s) — memory digest scheduled in %.0f min",
                conv.id,
                reason,
                DIGEST_DELAY_S / 60,
            )
        else:
            conv.memory = {"status": "skipped", "ts": time.time(), "text": "本次会话没有用户发言，无需沉淀"}
            self.conversations.save(conv)

    async def _dispatch_due_digests(self) -> None:
        for conv in self.conversations.due_digests():
            if conv.id in self.digest_running:
                continue
            self.digest_running.add(conv.id)
            task = asyncio.create_task(self._run_digest(conv))
            self.bg_tasks.add(task)
            task.add_done_callback(self.bg_tasks.discard)

    async def _run_digest(self, conv: Conversation) -> None:
        try:
            await run_memory_digest(
                dsh=self.dsh,
                settings=self.settings,
                conv=conv,
                store=self.conversations,
            )
        finally:
            self.digest_running.discard(conv.id)


class VoiceSession:
    """Manages one live WebSocket voice session backed by a genuine DSH agent session."""

    _exit_pending: bool = False

    def __init__(self, ws: web.WebSocketResponse, rt: SharedRuntime) -> None:
        self.ws = ws
        self.rt = rt
        self.vad = StreamingVadSession(
            rt.asr,
            threshold=float(rt.settings["vad_threshold"]),
            min_silence_duration=float(rt.settings["vad_silence_s"]),
        )
        self.turn_gen = 0
        self.fg_busy = False
        self.is_speaking = False
        self.active_play_id: str | None = None
        self.play_stream_done = True
        self.play_start_mono = 0.0
        self.play_bytes_sent = 0
        self.play_estimated_end_mono = 0.0
        self.last_audio_idle_mono = time.monotonic()

        # Genuine DSH session & SSE event pump
        self.dsh_session_id: str | None = None
        self.dsh_preset: str = DEFAULT_PRESET
        self.dsh_tools_count: int = 0
        self.dsh_sse_stop = asyncio.Event()
        self.dsh_sse_ready = asyncio.Event()
        self.dsh_sse_task: asyncio.Task | None = None
        self.dsh_session_lock = asyncio.Lock()
        self._last_weather_injected: str = ""

        # Active foreground/settlement turn state
        self.active_turn: ActiveDshTurn | None = None
        self._active_tts_task: asyncio.Task | None = None
        self.pending_user_turn_id: str | None = None
        self.pending_user_asr_ms: int = 0
        self.pending_user_t0: float = 0.0
        self.active_fast_task: asyncio.Task | None = None
        self.active_fast_cancel: asyncio.Event | None = None
        self.proactive_speech_task: asyncio.Task | None = None
        self.proactive_cancel_event: asyncio.Event | None = None

        self.tts_lock = asyncio.Lock()
        self.partial_busy = False
        self.last_rms_ts = 0.0
        self.last_screen_image: str | None = None
        self.last_announced_speaker: str | None = None

        # Subagent tree (depth 1 Shadow + depth 2 Grandchildren) & proactive arbiter
        self.subagents: dict[str, SubagentCard] = {}
        self.subagent_order: list[str] = []
        self.proactive_queue: list[ProactiveItem] = []
        self.arbiter_wakeup = asyncio.Event()
        self.bg_tasks: set[asyncio.Task] = set()
        self.arbiter_task = asyncio.create_task(self._arbiter_loop())

        # Server-owned conversation this client is attached to (survives refresh / other devices)
        self.conversation: Conversation | None = None
        self.call_active = False
        self.quiet_until_mono = 0.0
        self._exit_pending = False

    async def on_turn_audio_idle(self) -> None:
        """Hook called when a foreground turn ends without emitting a TTS stream."""
        if self._exit_pending:
            self._exit_pending = False
            self.call_active = False
            await self.send_json({"type": "voice.exit", "reason": "user_exit"})
        return

    async def send_json(self, payload: dict[str, Any]) -> None:
        if not self.ws.closed:
            try:
                await self.ws.send_json(payload)
            except Exception:
                pass

    # ── DSH Session Lifecycle & SSE Pump ──────────────────────────────────────

    async def ensure_dsh_session(self) -> str:
        async with self.dsh_session_lock:
            conv = await self.rt.ensure_active_conversation()
            self.conversation = conv
            bound = conv.dsh_session_id
            if bound and self.dsh_session_id == bound and self.dsh_sse_task and not self.dsh_sse_task.done():
                if await self.rt.dsh.session_exists(bound):
                    return bound
                # `dsh web` restarted: the bound session is gone, so rebind to a fresh one
                log.info("DSH session %s no longer exists — rebinding", bound)
                self._invalidate_dsh_session()
                bound = None

            cfg = self.rt.settings
            provider, model, effort = resolve_dsh_route(
                str(cfg.get("llm_profile") or "deepseek-official-flash"),
                str(cfg.get("reasoning_mode") or "low"),
            )
            resumed = False
            if bound and await self.rt.dsh.session_exists(bound):
                # Re-attach to the still-alive DSH session: the full context survives a page
                # refresh or a connection from another device.
                session_id = bound
                preset = self.dsh_preset
                tools_count = conv.dsh_tools_count or self.dsh_tools_count
                resumed = True
                try:
                    await self.rt.dsh.select_model(
                        session_id,
                        provider=provider,
                        model=model,
                        reasoning_effort=effort,
                    )
                except Exception as exc:
                    log.debug("Failed to sync model on re-attached DSH session %s: %s", session_id, exc)
            else:
                created = await self.rt.dsh.create_session(
                    provider=provider,
                    model=model,
                    reasoning_effort=effort,
                    preset=DEFAULT_PRESET,
                    cwd=DEFAULT_CWD,
                )
                session_id = str(created["sessionId"])
                preset = str(created.get("preset") or DEFAULT_PRESET)
                tools_count = len(created.get("tools") or [])
                conv.dsh_session_id = session_id
                conv.dsh_tools_count = tools_count
                if conv.messages:
                    # The DSH runtime lost its session (restart): carry a recap on the next turn.
                    conv.needs_recap = True
                self.rt.conversations.save(conv)

            self.dsh_session_id = session_id
            self.dsh_preset = preset
            self.dsh_tools_count = tools_count
            self._last_weather_injected = ""
            self.dsh_sse_stop = asyncio.Event()
            self.dsh_sse_ready = asyncio.Event()
            self.dsh_sse_task = asyncio.create_task(self._dsh_event_loop(session_id, self.dsh_sse_stop))
            try:
                await asyncio.wait_for(self.dsh_sse_ready.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                log.warning("Timed out waiting for DSH SSE bridge.ready (%s)", session_id)
            log.info(
                "%s DSH session %s for conversation %s (preset=%s, %d tools)",
                "Re-attached to" if resumed else "Bound VoiceSession to",
                session_id,
                conv.id,
                preset,
                tools_count,
            )
            await self.send_json(
                {
                    "type": "dsh.session",
                    "session_id": session_id,
                    "preset": preset,
                    "provider": provider,
                    "model": model,
                    "reasoning_effort": effort,
                    "tools_count": tools_count,
                    "resumed": resumed,
                }
            )
            return session_id

    def _invalidate_dsh_session(self) -> None:
        """Forget a DSH session the runtime no longer holds (e.g. after a `dsh web` restart)."""
        conv = self.conversation or self.rt.active_conversation
        if conv is not None and conv.dsh_session_id and conv.dsh_session_id == self.dsh_session_id:
            conv.dsh_session_id = None
            try:
                self.rt.conversations.save(conv)
            except Exception:
                pass
        self.dsh_session_id = None
        self.dsh_sse_stop.set()
        if self.dsh_sse_task and not self.dsh_sse_task.done():
            self.dsh_sse_task.cancel()
        self.dsh_sse_task = None

    async def _dsh_event_loop(self, session_id: str, stop_ev: asyncio.Event) -> None:
        while not self.ws.closed and not stop_ev.is_set() and self.dsh_session_id == session_id:
            try:
                async for ev in self.rt.dsh.stream_events(session_id, stop_ev):
                    if stop_ev.is_set() or self.ws.closed or self.dsh_session_id != session_id:
                        return
                    await self._dispatch_dsh_event(ev)
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if stop_ev.is_set() or self.ws.closed:
                    return
                if "session not found" in str(exc).lower():
                    log.warning("DSH session %s is gone — stopping the SSE pump", session_id)
                    return
                log.warning("DSH SSE disconnected (%s): %s — retrying in 1.5s", session_id, exc)
                await asyncio.sleep(1.5)

    def _start_active_turn_tts(self, turn: ActiveDshTurn) -> None:
        if not turn.speak_live or turn.player_task is not None:
            return
        play_id = f"{'sh' if turn.is_settlement else 'fg'}-{turn.turn_id}"
        kind = "shadow" if turn.is_settlement else "foreground"
        cfg = self.rt.settings

        async def _player() -> None:
            started_speech = False
            async with self.tts_lock:
                try:
                    while True:
                        clause = await turn.tts_queue.get()
                        if clause is None:
                            break
                        if turn.gen != self.turn_gen or turn.cancel_ev.is_set():
                            continue
                        t_clause = time.perf_counter()
                        backend = await self._resolve_tts_backend()
                        await self.send_json(
                            {
                                "type": "speech.sentence",
                                "turn_id": turn.turn_id,
                                "play_id": play_id,
                                "kind": kind,
                                "text": clause,
                            }
                        )
                        try:
                            async for chunk in stream_clause_pcm(
                                clause,
                                backend=backend,
                                voice=cfg["edge_voice"],
                                rate=cfg.get("edge_rate", "+8%"),
                                seed_voice=cfg.get("seed_voice", SEED_TTS_DEFAULT_VOICE),
                                seed_speed=float(cfg.get("seed_speed", 1.0)),
                                cancel_event=turn.cancel_ev,
                            ):
                                if turn.gen != self.turn_gen or turn.cancel_ev.is_set():
                                    break
                                if not chunk:
                                    continue
                                if not started_speech:
                                    started_speech = True
                                    self._begin_playback_tracking(play_id)
                                    tts_ttfa_ms = int((time.perf_counter() - t_clause) * 1000)
                                    total_ttfa_ms = int((time.perf_counter() - turn.t_start) * 1000) + turn.asr_ms
                                    await self.send_json(
                                        {
                                            "type": "speech.start",
                                            "turn_id": turn.turn_id,
                                            "play_id": play_id,
                                            "kind": kind,
                                            "backend": backend,
                                        }
                                    )
                                    await self.send_json(
                                        {
                                            "type": "metrics",
                                            "asr_ms": turn.asr_ms,
                                            "llm_ttft_ms": turn.llm_ttft_ms,
                                            "tts_ttfa_ms": tts_ttfa_ms,
                                            "total_ttfa_ms": total_ttfa_ms,
                                        }
                                    )
                                await self.send_pcm(chunk, turn.gen)
                        except asyncio.CancelledError:
                            break
                        except Exception as exc:
                            log.warning("TTS clause failed (%s): %s", backend, exc)
                            await self.send_json({"type": "error", "message": f"TTS ({backend}) 合成失败: {exc}"})
                finally:
                    if self._active_tts_task is turn.player_task:
                        self._active_tts_task = None
                    if started_speech and turn.gen == self.turn_gen and not turn.cancel_ev.is_set():
                        self._mark_stream_done(play_id)
                        await self.send_json(
                            {
                                "type": "speech.stream_done",
                                "turn_id": turn.turn_id,
                                "play_id": play_id,
                                "kind": kind,
                            }
                        )
                    elif not started_speech:
                        await self.on_turn_audio_idle()

        turn.player_task = asyncio.create_task(_player())
        self._active_tts_task = turn.player_task
        self.bg_tasks.add(turn.player_task)
        turn.player_task.add_done_callback(self.bg_tasks.discard)

    def _owns_dsh_audio_output(self, *, initiated_here: bool = False) -> bool:
        """Decide whether this socket should synthesize TTS / execute DSH music commands.

        Prevents an idle browser monitoring tab (call_active=False) from racing with an active
        ESP32 hardware session for AnifLive-TTS (HTTP 429) or double-playing music while keeping
        live text, tool events, and shadow cards synced in every connected UI.
        """
        if initiated_here:
            return True
        owner = getattr(self.rt, "last_prompt_session", None)
        if owner is self:
            return True
        other_owner_alive = (
            owner is not None
            and owner is not self
            and owner in self.rt.attached_sessions
            and not owner.ws.closed
        )
        if not other_owner_alive:
            return True
        return bool(self.call_active)

    def _begin_dsh_turn(self, *, is_settlement: bool = False) -> ActiveDshTurn:
        initiated_here = bool(not is_settlement and self.pending_user_turn_id)
        if initiated_here:
            tid = self.pending_user_turn_id
            asr_ms = self.pending_user_asr_ms
            t0 = self.pending_user_t0 or time.perf_counter()
            self.pending_user_turn_id = None
            self.pending_user_asr_ms = 0
        else:
            tid = uuid.uuid4().hex[:8]
            asr_ms = 0
            t0 = time.perf_counter()

        speak_live = self._owns_dsh_audio_output(initiated_here=initiated_here)
        deferred = False
        if is_settlement and speak_live:
            announce_mode = self.rt.settings.get("shadow_announce_mode", "auto_idle")
            if announce_mode != "auto_idle":
                speak_live = False
            elif self.vad.in_speech or self._is_playback_active():
                # Avoid talking over user speech; let arbiter speak the finished summary cleanly
                speak_live = False
                deferred = True

        turn = ActiveDshTurn(
            turn_id=tid,
            gen=self.turn_gen,
            asr_ms=asr_ms,
            t_start=t0,
            cancel_ev=asyncio.Event(),
            is_settlement=is_settlement,
            speak_live=speak_live,
            deferred_for_arbiter=deferred,
        )
        self.active_turn = turn
        self.fg_busy = True
        if speak_live:
            self._start_active_turn_tts(turn)
        return turn

    async def _dispatch_dsh_event(self, ev: dict[str, Any]) -> None:
        etype = str(ev.get("type") or "")

        if etype == "bridge.ready":
            self.dsh_sse_ready.set()
            return

        if etype == "turn.start":
            # Wait until `turn.settlement` or first `assistant.delta` / `tool.call` to distinguish user vs settlement
            if self.pending_user_turn_id:
                self._begin_dsh_turn(is_settlement=False)
            return

        if etype == "turn.settlement":
            # Shadow subagent settled and woke Foreground up to report the result!
            if self.active_turn is None or self.active_turn.done:
                self._begin_dsh_turn(is_settlement=True)
            else:
                self.active_turn.is_settlement = True
                announce_mode = self.rt.settings.get("shadow_announce_mode", "auto_idle")
                if announce_mode != "auto_idle":
                    self.active_turn.speak_live = False
            return

        if etype == "assistant.step_start":
            if self.active_turn is None or self.active_turn.done:
                self._begin_dsh_turn(is_settlement=False)
            turn = self.active_turn
            assert turn is not None
            if turn.step_had_text:
                turn.visible_chunks.append("\n")
                await self.send_json({"type": "assistant.delta", "turn_id": turn.turn_id, "delta": "\n"})
            turn.step_index += 1
            turn.step_had_text = False
            return

        if etype == "assistant.reasoning":
            if self.active_turn and not self.active_turn.done:
                await self.send_json(
                    {
                        "type": "assistant.thinking",
                        "turn_id": self.active_turn.turn_id,
                        "delta": str(ev.get("delta") or ""),
                    }
                )
            return

        if etype == "assistant.delta":
            delta = str(ev.get("delta") or "")
            if not delta:
                return
            if self.active_turn is None or self.active_turn.done:
                self._begin_dsh_turn(is_settlement=False)
            turn = self.active_turn
            assert turn is not None
            if turn.gen != self.turn_gen or turn.cancel_ev.is_set():
                return
            if not turn.started_bubble:
                turn.started_bubble = True
                turn.llm_ttft_ms = int((time.perf_counter() - turn.t_start) * 1000)
                await self.send_json(
                    {
                        "type": "assistant.start",
                        "turn_id": turn.turn_id,
                        "kind": "shadow_report" if turn.is_settlement else "foreground",
                    }
                )
            turn.step_had_text = True
            turn.visible_chunks.append(delta)
            await self.send_json({"type": "assistant.delta", "turn_id": turn.turn_id, "delta": delta})
            if turn.speak_live:
                for clause in turn.segmenter.push(delta):
                    turn.tts_queue.put_nowait(clause)
            return

        if etype == "tool.call":
            if self.active_turn is None or self.active_turn.done:
                self._begin_dsh_turn(is_settlement=False)
            turn = self.active_turn
            assert turn is not None
            await self.send_json(
                {
                    "type": "tool.event",
                    "phase": "call",
                    "turn_id": turn.turn_id,
                    "kind": "shadow_report" if turn.is_settlement else "foreground",
                    "call_id": ev.get("callId", ""),
                    "name": ev.get("name", ""),
                    "arguments": str(ev.get("arguments") or "")[:300],
                }
            )
            return

        if etype == "tool.result":
            tid = self.active_turn.turn_id if self.active_turn else ""
            tkind = "shadow_report" if (self.active_turn and self.active_turn.is_settlement) else "foreground"
            await self.send_json(
                {
                    "type": "tool.event",
                    "phase": "result",
                    "turn_id": tid,
                    "kind": tkind,
                    "call_id": ev.get("callId", ""),
                    "name": ev.get("name", ""),
                    "is_error": bool(ev.get("isError", False)),
                    "output": str(ev.get("output") or "")[:400],
                }
            )
            return

        if etype == "turn.end":
            turn = self.active_turn
            if turn is not None and not turn.done:
                turn.done = True
                full_text = "".join(turn.visible_chunks).strip()
                if turn.speak_live and turn.gen == self.turn_gen and not turn.cancel_ev.is_set():
                    last_clause = turn.segmenter.flush()
                    if last_clause:
                        turn.tts_queue.put_nowait(last_clause)
                await turn.tts_queue.put(None)
                if turn.started_bubble or full_text:
                    if not turn.started_bubble:
                        await self.send_json(
                            {
                                "type": "assistant.start",
                                "turn_id": turn.turn_id,
                                "kind": "shadow_report" if turn.is_settlement else "foreground",
                            }
                        )
                    await self.send_json(
                        {
                            "type": "assistant.done",
                            "turn_id": turn.turn_id,
                            "text": full_text,
                            "kind": "shadow_report" if turn.is_settlement else "foreground",
                            "reason": ev.get("reason", "completed"),
                        }
                    )
                    if full_text:
                        self._record(
                            "assistant",
                            full_text,
                            kind="shadow_report" if turn.is_settlement else "foreground",
                        )
                if turn.deferred_for_arbiter and full_text:
                    self.proactive_queue.append(
                        ProactiveItem(priority=2, kind="shadow", title="影子助手汇报", text=full_text)
                    )
                self.active_turn = None
            self.fg_busy = False
            if not self.is_speaking:
                self.last_audio_idle_mono = time.monotonic()
            self.arbiter_wakeup.set()
            if self._active_tts_task is None or self._active_tts_task.done():
                await self.on_turn_audio_idle()
            return

        if etype == "agent.error":
            msg = str(ev.get("message") or "DSH Agent 推理出错")
            log.error("DSH agent error: %s", msg)
            await self.send_json({"type": "error", "message": f"DSH 推理错误: {msg}"})
            if self.active_turn and not self.active_turn.done:
                self.active_turn.done = True
                await self.active_turn.tts_queue.put(None)
                self.active_turn = None
            self.fg_busy = False
            self.arbiter_wakeup.set()
            if self._active_tts_task is None or self._active_tts_task.done():
                await self.on_turn_audio_idle()
            return

        if etype == "music.command":
            if not self._owns_dsh_audio_output():
                return
            t = asyncio.create_task(self._handle_music_command(ev))
            self.bg_tasks.add(t)
            t.add_done_callback(self.bg_tasks.discard)
            return

        if etype == "timer.created":
            sec = max(5, min(86400, int(ev.get("seconds") or 60)))
            label = str(ev.get("label") or "提醒").strip()[:32] or "提醒"
            await self.send_json({"type": "timer.created", "seconds": sec, "label": label})
            t = asyncio.create_task(self._timer_worker(sec, label))
            self.bg_tasks.add(t)
            t.add_done_callback(self.bg_tasks.discard)
            return

        if etype == "deliverable.created":
            await self.send_json(
                {
                    "type": "deliverable.created",
                    "agent_id": ev.get("agentId", ""),
                    "deliverables": ev.get("deliverables") or [],
                }
            )
            return

        # ── Live Subagent Tree (Depth 1 Shadow + Depth 2 Grandchildren) ──────
        if etype == "subagent.start":
            cid = str(ev.get("id") or "")
            if not cid:
                return
            existing = self.subagents.get(cid)
            if existing is not None:
                existing.state = "thinking"
                existing.started_mono = time.monotonic()
                new_label = str(ev.get("label") or "").strip()
                if new_label and new_label != "后台影子任务":
                    existing.label = new_label
                existing.preview = "影子子代理已唤醒，继续处理追问…"
                card = existing
                ev_kind = "progress"
            else:
                card = SubagentCard(
                    id=cid,
                    parent_session_id=str(ev.get("parentSessionId") or ""),
                    depth=int(ev.get("depth") or 1),
                    provider=str(ev.get("provider") or "spawn"),
                    label=str(ev.get("label") or "后台影子任务"),
                    model=str(ev.get("model") or "deepseek-v4.1-flash"),
                    reasoning_effort=str(ev.get("reasoningEffort") or "max"),
                    state="thinking",
                    preview="后台高思考影子代理已启动（max 思考）…",
                )
                self.subagents[cid] = card
                if cid not in self.subagent_order:
                    self.subagent_order.append(cid)
                ev_kind = "created"
            await self.send_json({"type": "shadow.update", "job": card.to_public_dict(), "event": ev_kind})
            return

        if etype == "subagent.progress":
            cid = str(ev.get("id") or "")
            card = self.subagents.get(cid)
            if card:
                card.state = str(ev.get("stage") or "thinking")
                new_label = str(ev.get("label") or "").strip()
                if new_label:
                    card.label = new_label
                prev = str(ev.get("preview") or "").strip()
                if prev:
                    card.preview = prev
                await self.send_json({"type": "shadow.update", "job": card.to_public_dict(), "event": "progress"})
            return

        if etype == "subagent.tool":
            cid = str(ev.get("id") or "")
            card = self.subagents.get(cid)
            if card:
                phase = str(ev.get("phase") or "call")
                tname = str(ev.get("name") or "")
                if phase == "call":
                    card.state = "tool"
                    card.preview = f"正在调用工具：{tname}"
                    card.tools.append({"name": tname, "phase": "call", "args": str(ev.get("arguments") or "")[:120]})
                else:
                    card.tools.append({"name": tname, "phase": "result", "is_error": bool(ev.get("isError", False))})
                await self.send_json({"type": "shadow.update", "job": card.to_public_dict(), "event": "progress"})
            return

        if etype == "subagent.end":
            cid = str(ev.get("id") or "")
            card = self.subagents.get(cid)
            if card is None:
                card = SubagentCard(
                    id=cid,
                    parent_session_id=str(ev.get("parentSessionId") or ""),
                    depth=int(ev.get("depth") or 1),
                    label=str(ev.get("label") or "后台影子任务"),
                )
                self.subagents[cid] = card
                self.subagent_order.append(cid)
            stop_reason = str(ev.get("stopReason") or "completed")
            card.stop_reason = stop_reason
            card.state = "done" if stop_reason == "completed" else ("aborted" if stop_reason == "aborted" else "error")
            card.closing_message = str(ev.get("closingMessage") or "")
            card.deliverables = list(ev.get("deliverables") or card.deliverables)
            card.elapsed_ms = int(ev.get("elapsedMs") or int((time.monotonic() - card.started_mono) * 1000))
            card.preview = (card.closing_message[:140] + "…") if len(card.closing_message) > 140 else (card.closing_message or "任务已完成")
            await self.send_json(
                {
                    "type": "shadow.update",
                    "job": card.to_public_dict(),
                    "event": "ready",
                    "play_chime": bool(self.rt.settings.get("shadow_chime", True)) and card.depth == 1,
                }
            )
            if card.closing_message:
                self._record("shadow", f"【{card.label}】{card.closing_message}", agent_id=cid)
            return

    # ── Music Playback Dispatch (Real dsh-music-panel Audio) ──────────────────

    async def _handle_music_command(self, ev: dict[str, Any]) -> None:
        action = str(ev.get("action") or "").strip().lower()
        query = str(ev.get("query") or "").strip()
        source = str(ev.get("source") or "").strip()
        output_mode = str(self.rt.settings.get("music_output_mode") or "in_page")
        log.info("MUSIC COMMAND [%s]: action=%s query=%r source=%r", output_mode, action, query, source)

        if output_mode == "dsh_panel":
            await self.send_json(
                {
                    "type": "music.notice",
                    "message": f"音乐指令已发往 DSH WebUI 面板：{action} {query}".strip(),
                }
            )
            return

        # Drain dsh-music-panel pending control queue so an open DSH WebUI tab won't double-play
        await drain_dsh_music_control_queue()

        if action == "play" and query:
            await self.send_json({"type": "music.loading", "query": query, "source": source})
            resolved = await resolve_playable_tracks(query, preferred_source=source, limit=8)
            if resolved.get("ok") and resolved.get("tracks"):
                await self.send_json(
                    {
                        "type": "music.play",
                        "query": query,
                        "provider": resolved.get("provider", source or "netease"),
                        "tracks": resolved["tracks"],
                    }
                )
            else:
                await self.send_json(
                    {
                        "type": "music.error",
                        "query": query,
                        "message": str(resolved.get("error") or f"未找到可播放的「{query}」"),
                    }
                )
        elif action in ("play", "pause", "next", "previous"):
            await self.send_json({"type": "music.control", "action": action})

    # ── Audio & Playback State Tracking ───────────────────────────────────────

    def _begin_playback_tracking(self, play_id: str) -> None:
        now = time.monotonic()
        self.is_speaking = True
        self.active_play_id = play_id
        self.play_stream_done = False
        self.play_start_mono = now
        self.play_bytes_sent = 0
        self.play_estimated_end_mono = now + 0.5

    def _record_pcm_sent(self, nbytes: int) -> None:
        self.play_bytes_sent += nbytes
        audio_sec = self.play_bytes_sent / float(TARGET_SAMPLE_RATE * 2)
        self.play_estimated_end_mono = max(
            self.play_estimated_end_mono,
            self.play_start_mono + audio_sec + 0.45,
        )

    def _mark_stream_done(self, play_id: str) -> None:
        if self.active_play_id == play_id:
            self.play_stream_done = True
            self.arbiter_wakeup.set()

    def _mark_playback_idle(self, play_id: str | None = None, *, interrupted: bool = False) -> None:
        if play_id is None or self.active_play_id == play_id:
            self.is_speaking = False
            self.active_play_id = None
            self.play_stream_done = True
            self.play_estimated_end_mono = 0.0
            self.last_audio_idle_mono = time.monotonic()
            self.arbiter_wakeup.set()

    def _is_playback_active(self) -> bool:
        if not self.is_speaking:
            return False
        if not self.play_stream_done:
            return True
        if time.monotonic() < self.play_estimated_end_mono:
            return True
        self._mark_playback_idle()
        return False

    def _is_channel_busy(self) -> bool:
        if self.fg_busy:
            return True
        if self.vad.in_speech:
            return True
        if self.proactive_speech_task is not None and not self.proactive_speech_task.done():
            return True
        if self._is_playback_active():
            return True
        return False

    async def send_pcm(self, pcm_bytes: bytes, gen: int) -> None:
        if self.ws.closed or gen != self.turn_gen or not pcm_bytes:
            return
        frame_bytes = int(TARGET_SAMPLE_RATE * 0.04) * 2
        for offset in range(0, len(pcm_bytes), frame_bytes):
            if self.ws.closed or gen != self.turn_gen:
                return
            frame = pcm_bytes[offset : offset + frame_bytes]
            try:
                await self.ws.send_bytes(frame)
                self._record_pcm_sent(len(frame))
            except Exception:
                return
            await asyncio.sleep(0)

    async def cancel_current_output(
        self,
        reason: str = "barge_in",
        *,
        cancel_dsh: bool = True,
        await_dsh: bool = False,
    ) -> None:
        """P0 preemption: stops active foreground/proactive speech immediately without killing shadow subagents."""
        self.turn_gen += 1
        was_speaking = self.is_speaking
        had_active_dsh = bool(self.active_turn is not None or self.fg_busy or self.pending_user_turn_id)
        if self.active_turn is not None:
            self.active_turn.cancel_ev.set()
            self.active_turn.done = True
            self.active_turn.tts_queue.put_nowait(None)
            if self.active_turn.player_task and not self.active_turn.player_task.done():
                self.active_turn.player_task.cancel()
            self.active_turn = None
        self._active_tts_task = None
        if self.active_fast_cancel is not None:
            self.active_fast_cancel.set()
        if self.active_fast_task is not None and not self.active_fast_task.done():
            self.active_fast_task.cancel()
        if self.proactive_cancel_event is not None:
            self.proactive_cancel_event.set()
        if self.proactive_speech_task is not None and not self.proactive_speech_task.done():
            self.proactive_speech_task.cancel()
        self.fg_busy = False
        self.pending_user_turn_id = None
        self._exit_pending = False
        self._mark_playback_idle(interrupted=True)
        if cancel_dsh and had_active_dsh and self.dsh_session_id:
            if await_dsh:
                await self.rt.dsh.cancel(self.dsh_session_id, keep_inbox=False)
            else:
                t = asyncio.create_task(self.rt.dsh.cancel(self.dsh_session_id, keep_inbox=False))
                self.bg_tasks.add(t)
                t.add_done_callback(self.bg_tasks.discard)
        if was_speaking and self.rt.settings.get("tts_backend") == "aniflive":
            t2 = asyncio.create_task(cancel_aniflive_stream())
            self.bg_tasks.add(t2)
            t2.add_done_callback(self.bg_tasks.discard)
        await self.send_json({"type": "speech.cancel", "reason": reason})

    def _record(self, role: str, text: str, **meta: Any) -> None:
        """Append one message to the server-owned conversation transcript."""
        conv = self.conversation
        if conv is None or not text:
            return
        try:
            self.rt.conversations.append_message(conv, role, text, **meta)
        except Exception as exc:
            log.debug("Conversation append failed: %s", exc)

    async def end_call(self) -> None:
        """User hung up: stop every ongoing and queued speech immediately."""
        self.call_active = False
        dropped = len(self.proactive_queue)
        self.proactive_queue.clear()
        self.quiet_until_mono = time.monotonic() + 2.5
        await self.cancel_current_output(reason="call_end", cancel_dsh=True)
        log.info("Call ended by user: speech interrupted (dropped %d queued announcement(s))", dropped)

    async def on_conversation_ended(self, reason: str) -> None:
        """The shared conversation was archived (idle timeout / new conversation): detach cleanly."""
        await self.cancel_current_output(reason=f"conversation_{reason}", cancel_dsh=False)
        self.dsh_session_id = None
        self.dsh_sse_stop.set()
        if self.dsh_sse_task and not self.dsh_sse_task.done():
            self.dsh_sse_task.cancel()
        self.subagents.clear()
        self.subagent_order.clear()
        self.proactive_queue.clear()
        self.last_screen_image = None
        self._last_weather_injected = ""
        self.vad.reset()
        await self.send_json({"type": "conversation.ended", "reason": reason})

    # ── VAD / ASR / Jev / 3D-Speaker Audio Pipeline ───────────────────────────

    def _wants_partial_asr(self) -> bool:
        """Whether this session displays intermediate SenseVoice partials."""
        return True

    async def handle_pcm_frame(self, raw_bytes: bytes) -> None:
        playback_active = self._is_playback_active()
        if self.rt.settings.get("echo_guard") == "mute_while_speaking":
            if playback_active or (time.monotonic() - self.last_audio_idle_mono) < 0.24:
                if self.vad.in_speech:
                    self.vad.reset()
                    await self.send_json({"type": "vad.state", "speaking": False})
                return

        events = self.vad.feed_pcm16(raw_bytes, assistant_speaking=playback_active)
        now = time.monotonic()
        if now - self.last_rms_ts >= 0.09:
            self.last_rms_ts = now
            await self.send_json({"type": "audio.level", "mic": round(events["rms"], 3)})

        if events["speech_started"]:
            await self.send_json({"type": "vad.state", "speaking": True})

        if events["barge_in"] and self.rt.settings.get("barge_in", True) and playback_active:
            log.info("P0 Barge-in triggered by user speech (rms=%.3f)", events["rms"])
            await self.cancel_current_output(reason="barge_in", cancel_dsh=True)

        if events["partial_audio"] is not None and not self.partial_busy and self._wants_partial_asr():
            self.partial_busy = True
            audio = events["partial_audio"]
            task = asyncio.create_task(self._run_partial_asr(audio))
            self.bg_tasks.add(task)
            task.add_done_callback(self.bg_tasks.discard)

        for seg in events["final_segments"]:
            await self.send_json({"type": "vad.state", "speaking": False})
            self.last_audio_idle_mono = time.monotonic()
            self.arbiter_wakeup.set()
            task = asyncio.create_task(self._handle_final_speech(seg))
            self.bg_tasks.add(task)
            task.add_done_callback(self.bg_tasks.discard)

    async def _run_partial_asr(self, audio_f32) -> None:
        try:
            res = await asyncio.to_thread(
                self.rt.asr.transcribe,
                audio_f32,
                16000,
                self.rt.settings.get("hotwords") or {},
                self.rt.settings.get("asr_language", "zh"),
            )
            if res.text and not self._is_noise_hallucination(res):
                await self.send_json({"type": "input.partial", "text": res.text})
        except Exception as exc:
            log.debug("Partial ASR error: %s", exc)
        finally:
            self.partial_busy = False

    @staticmethod
    def _is_noise_hallucination(res) -> bool:
        if res.event in ("NOSPEECH", "BGM", "APPLAUSE", "COUGH", "SNEEZE", "CRY", "LAUGHTER"):
            return True
        clean_chars = re.sub(r"[\s\.,!?;:'\"，。！？；：、\-_~…]+", "", res.text or "")
        if not clean_chars:
            return True
        if res.seg_rms < 0.0045 and res.seg_peak < 0.022:
            return True
        single_noise_cjk = frozenset(
            "嗯啊呃额哦唉唔哈哼嘶嘘咩喂哎诶呀耶噢呵嘿哇哟呢吗吧的了我你他它这那"
        )
        exact_filler_phrases = frozenset(
            {
                "哎呀", "哎呦", "哎呦呦", "哦哟", "嗯哼", "啊呀",
                "乖乖", "乖乖乖",
                "好了好了", "好了好了好了", "好了好了好了好了",
            }
        )
        if len(clean_chars) == 1 and clean_chars in single_noise_cjk:
            return True
        if len(clean_chars) >= 2 and len(set(clean_chars)) == 1 and clean_chars[0] in single_noise_cjk:
            return True
        if clean_chars in exact_filler_phrases:
            return True
        cjk_count = len(re.findall(r"[\u4e00-\u9fff]", clean_chars))
        if cjk_count >= 2:
            return False
        low = clean_chars.lower()
        filler_tokens = {
            "i", "the", "a", "an", "yeah", "yes", "no", "you", "it", "its", "uh", "um",
            "oh", "ah", "eh", "hmm", "mm", "so", "and", "or", "to", "of", "in", "on", "is",
            "that", "this", "what", "well", "hey",
            "그", "ん", "嗯", "啊", "呃", "哦", "唉", "唔", "额",
        }
        emo_raw = str(res.emotion_raw or "")
        emo_unknown = (not emo_raw) or emo_raw in ("EMO_UNKNOWN", "QWEN3_OK") or emo_raw.startswith("JEV_Neutral")
        if low in filler_tokens:
            if emo_unknown or res.seg_rms < 0.025 or res.seg_sec < 0.85:
                return True
        if len(clean_chars) <= 2 and emo_unknown and re.fullmatch(r"[A-Za-z가-힣ぁ-んァ-ヶ]+", clean_chars):
            return True
        return False

    async def _handle_final_speech(self, seg_f32) -> None:
        backend = self.rt.settings.get("asr_backend", "qwen3-gpu")
        hotwords = self.rt.settings.get("hotwords") or {}
        jev_enabled = bool(self.rt.settings.get("jev_enabled", True))
        speaker_enabled = bool(self.rt.settings.get("speaker_enabled", True)) and self.rt.speaker.available
        speaker_thr = float(self.rt.settings.get("speaker_threshold", 0.52))
        used_engine = "sensevoice-cpu"

        async def _run_asr():
            nonlocal used_engine
            out = None
            if backend == "qwen3-gpu":
                out = await transcribe_qwen3_gpu(seg_f32, hotwords=hotwords)
                if out is not None:
                    used_engine = "qwen3-gpu"
            if out is None:
                out = await asyncio.to_thread(
                    self.rt.asr.transcribe,
                    seg_f32,
                    16000,
                    hotwords,
                    self.rt.settings.get("asr_language", "zh"),
                )
            return out

        async def _run_jev():
            return await analyze_audio_jev(seg_f32, 16000) if jev_enabled else None

        async def _run_speaker():
            if not speaker_enabled:
                return None
            return await asyncio.to_thread(self.rt.speaker.identify, seg_f32, 16000, speaker_thr)

        try:
            res, jev, spk = await asyncio.gather(_run_asr(), _run_jev(), _run_speaker())
        except Exception as exc:
            log.error("Final ASR error: %s", exc)
            await self.send_json({"type": "error", "message": f"语音识别失败: {exc}"})
            return

        emo_thr = float(self.rt.settings.get("jev_emotion_threshold", 0.85))
        if jev is not None and not res.emotion and jev.emotion:
            if jev.emotion == "平静" or jev.emotion_prob >= emo_thr:
                res.emotion = jev.emotion
            res.emotion_raw = f"JEV_{jev.emotion_raw}({jev.emotion_prob:.2f})"

        if not res.text or self._is_noise_hallucination(res):
            log.info(
                "ASR ignored [noise_filter] (rms=%.4f, peak=%.4f, text=%r)",
                res.seg_rms,
                res.seg_peak,
                res.text or "",
            )
            await self.send_json({"type": "input.ignored", "reason": "noise_filter", "text": res.text or ""})
            return

        if should_ignore_utterance(
            res.text,
            jev,
            ignore_enabled=bool(self.rt.settings.get("jev_ignore_enabled", True)),
            ignore_threshold=float(self.rt.settings.get("jev_ignore_threshold", 0.45)),
        ):
            ignore_p = round(1.0 - jev.engaged_prob, 3) if jev else 0.0
            log.info(
                "ASR ignored [jev_ignore] (eng=%.2f, ign=%.2f, rms=%.4f, text=%r)",
                jev.engaged_prob if jev else -1.0,
                ignore_p,
                res.seg_rms,
                res.text,
            )
            await self.send_json({"type": "input.ignored", "reason": "jev_ignore", "text": res.text, "prob": ignore_p})
            return

        log.info(
            "ASR [%s] (%d ms, emo=%s, jev_eng=%.2f, rms=%.4f, spk=%s): %s",
            used_engine,
            res.elapsed_ms,
            res.emotion or res.emotion_raw,
            jev.engaged_prob if jev else -1.0,
            res.seg_rms,
            (spk.name if spk else None) or "-",
            res.text,
        )
        await self.start_user_turn(
            user_text=res.text,
            emotion=res.emotion,
            speaker=spk.name if spk else None,
            speaker_score=spk.score if spk else 0.0,
            asr_ms=res.elapsed_ms,
            attach_screen=False,
            jev=jev,
        )

    # ── User Turn Routing (L1 Fast Skills -> DSH Foreground Agent) ────────────

    def _find_mcp_device_session(self) -> Any | None:
        """Locate the MCP-ready Xiaozhi device session for L1 direct volume/brightness control."""
        if getattr(self, "mcp_ready", False) and not self.ws.closed:
            return self
        ready = [
            s
            for s in list(self.rt.attached_sessions)
            if getattr(s, "mcp_ready", False) and not s.ws.closed
        ]
        return ready[0] if len(ready) == 1 else None

    @staticmethod
    def _extract_mcp_text(result: dict[str, Any] | None) -> str:
        if not isinstance(result, dict):
            return ""
        return "\n".join(
            str(c.get("text") or "")
            for c in (result.get("content") or [])
            if isinstance(c, dict) and c.get("type") == "text"
        ).strip()

    async def _try_device_control_fast_skill(
        self,
        user_text: str,
        *,
        fast_skills_enabled: bool,
    ) -> FastSkillResult | None:
        cmd = parse_device_control_command(user_text, fast_skills_enabled=fast_skills_enabled)
        if cmd is None:
            return None
        dev = self._find_mcp_device_session()
        if dev is None:
            return None
        target = cmd["target"]
        mode = cmd["mode"]
        raw_val = int(cmd["value"])
        if target == "volume":
            tool_name, arg_key, section, lo, hi, default_cur = (
                "self.audio_speaker.set_volume", "volume", "audio_speaker", 0, 100, 50
            )
        else:
            tool_name, arg_key, section, lo, hi, default_cur = (
                "self.screen.set_brightness", "brightness", "screen", 5, 100, 75
            )
        if mode == "delta":
            cur = default_cur
            try:
                status_res = await dev.mcp_call("self.get_device_status", {}, timeout=4.0)
                status_txt = self._extract_mcp_text(status_res)
                if status_txt:
                    parsed = json.loads(status_txt)
                    sec_obj = parsed.get(section) if isinstance(parsed, dict) else None
                    if isinstance(sec_obj, dict) and isinstance(sec_obj.get(arg_key), (int, float)):
                        cur = int(round(float(sec_obj[arg_key])))
            except Exception as exc:
                log.debug("L1 get_device_status fallback (%s): %s", target, exc)
            new_val = max(lo, min(hi, cur + raw_val))
        else:
            new_val = max(0, min(100, raw_val))

        try:
            res = await dev.mcp_call(tool_name, {arg_key: new_val}, timeout=5.0)
            if isinstance(res, dict) and res.get("isError"):
                log.warning("L1 device MCP %s returned error: %s", tool_name, res)
                return None
        except Exception as exc:
            log.warning("L1 device MCP %s failed: %s", tool_name, exc)
            return None

        log.info("L1 device control [%s] -> %s(%s=%d)", dev.device_id, tool_name, arg_key, new_val)
        if target == "volume":
            if new_val == 0:
                reply = "好的，已静音。"
            elif new_val == 100:
                reply = "好的，音量已调到最大。"
            else:
                reply = f"好的，音量已调到百分之{new_val}。"
        else:
            if new_val == 100:
                reply = "好的，屏幕亮度已调到最亮。"
            elif new_val <= 10:
                reply = f"好的，屏幕亮度已调低到百分之{new_val}。"
            else:
                reply = f"好的，屏幕亮度已调到百分之{new_val}。"
        return FastSkillResult(skill="device_control", reply=reply)

    async def start_user_turn(
        self,
        *,
        user_text: str,
        emotion: str | None = None,
        speaker: str | None = None,
        speaker_score: float = 0.0,
        asr_ms: int = 0,
        attach_screen: bool = False,
        focus_job_id: str | None = None,
        jev: JevAnalysis | None = None,
        display_text: str | None = None,
    ) -> None:
        self.rt.last_prompt_session = self
        self.rt.last_prompt_mono = time.monotonic()

        if not attach_screen and display_text is None and any(
            kw in user_text for kw in ("看一眼屏幕", "看看屏幕", "看一下屏幕", "看我屏幕", "屏幕上")
        ):
            attach_screen = True

        default_city = str(self.rt.settings.get("default_city") or "北京")
        fav_cities = normalize_favorite_cities(
            self.rt.settings.get("favorite_cities"),
            default_city=default_city,
        )
        fast_enabled = bool(self.rt.settings.get("fast_skills_enabled", True))
        fast_res: FastSkillResult | None = None
        plain_turn = not attach_screen and not focus_job_id and display_text is None
        playlist_request = None
        if plain_turn and hasattr(self, "_music_tracks") and not self.simulator:
            playlist_request = parse_music_playlist_request(user_text)
        if playlist_request is not None:
            fast_res = FastSkillResult(skill="music_playlist", reply="")
        elif plain_turn and fast_enabled:
            # 1. Direct hardware MCP controls (volume / brightness) -> ~30ms instead of 4 LLM steps
            fast_res = await self._try_device_control_fast_skill(user_text, fast_skills_enabled=fast_enabled)
            # 2. Direct music playback controls (pause / stop / resume / next / previous)
            if fast_res is None:
                mc_res = try_music_control_fast_skill(user_text, fast_skills_enabled=fast_enabled)
                if mc_res is not None:
                    mc_act = str((mc_res.action or {}).get("action") or "")
                    # For resume/next/prev on hardware, only intercept if a track/player is loaded;
                    # otherwise let LLM recall the last song from conversation memory.
                    is_hw = hasattr(self, "_music_tracks")
                    has_loaded = bool(getattr(self, "_music_tracks", None) or getattr(self, "_music_player_id", ""))
                    if mc_act in ("pause", "stop") or not is_hw or has_loaded:
                        fast_res = mc_res
            # 3. Jev-verified exit voice interaction -> say goodbye and return to standby clock screen
            if fast_res is None:
                fast_res = await try_exit_voice_fast_skill(
                    user_text,
                    jev=jev,
                    fast_skills_enabled=fast_enabled,
                )
            # 4. Time/date & prewarmed favorite-city weather
            if fast_res is None:
                fast_res = await try_favorite_fast_skill(
                    user_text,
                    jev=jev,
                    default_city=default_city,
                    favorite_cities=fav_cities,
                    fast_skills_enabled=fast_enabled,
                )

        await self.cancel_current_output(reason="new_turn", cancel_dsh=True, await_dsh=True)
        gen = self.turn_gen
        conv = await self.rt.ensure_active_conversation()
        self.conversation = conv
        recap_prefix = ""
        if conv.needs_recap and conv.messages:
            recap_prefix = build_recap(conv)
            conv.needs_recap = False
            self.rt.conversations.save(conv)

        inject_speaker: str | None = None
        if speaker and speaker != self.last_announced_speaker:
            inject_speaker = speaker
            self.last_announced_speaker = speaker

        if fast_res is not None:
            turn_id = uuid.uuid4().hex[:8]
            cancel_ev = asyncio.Event()
            self.active_fast_cancel = cancel_ev
            self.fg_busy = True
            await self.send_json(
                {
                    "type": "input.finalized",
                    "turn_id": turn_id,
                    "text": user_text,
                    "emotion": emotion,
                    "speaker": speaker,
                    "speaker_score": speaker_score,
                    "asr_ms": asr_ms,
                    "has_screen": False,
                    "fast_skill": fast_res.skill,
                }
            )
            self._record("user", user_text, speaker=speaker, emotion=emotion)
            if playlist_request is not None:
                name, source = playlist_request
                resolved = await resolve_music_playlist(name, preferred_source=source)
                if gen != self.turn_gen or cancel_ev.is_set() or self.ws.closed:
                    return
                if resolved.get("ok"):
                    await self.send_json({"type": "music.play", "tracks": resolved["tracks"], "playlist": True})
                    fast_res.reply = f"好，随机播放歌单「{resolved['name']}」。"
                else:
                    fast_res.reply = resolved["error"]
            elif fast_res.skill == "music_control" and fast_res.action:
                mc_act = str(fast_res.action.get("action") or "")
                if mc_act == "stop" and not hasattr(self, "_music_tracks"):
                    mc_act = "pause"
                if mc_act:
                    log.info("L1 music_control action=%s", mc_act)
                    await self.send_json({"type": "music.control", "action": mc_act})
            elif fast_res.skill == "exit_voice":
                log.info("L1 exit_voice armed via Jev (will return to clock after goodbye TTS)")
                self._exit_pending = True
                if hasattr(self, "_music_pending"):
                    self._music_pending = None
            self.active_fast_task = asyncio.create_task(
                self._run_fast_local_reply(
                    gen=gen,
                    turn_id=turn_id,
                    reply_text=fast_res.reply,
                    asr_ms=asr_ms,
                    cancel_ev=cancel_ev,
                )
            )
            return

        image_url: str | None = None
        screen_error: str | None = None
        if attach_screen:
            try:
                image_url, w, h = await asyncio.to_thread(capture_pc_screen_base64, 1280)
                self.last_screen_image = image_url
                await self.send_json({"type": "screen.captured", "image": image_url, "width": w, "height": h})
            except Exception as exc:
                log.warning("Screen capture failed: %s", exc)
                screen_error = "当前无法截取电脑屏幕（电脑可能处于锁屏或熄屏状态）"
                await self.send_json({"type": "error", "message": screen_error})

        turn_id = uuid.uuid4().hex[:8]
        await self.send_json(
            {
                "type": "input.finalized",
                "turn_id": turn_id,
                "text": display_text if display_text is not None else user_text,
                "emotion": emotion,
                "speaker": speaker,
                "speaker_score": speaker_score,
                "asr_ms": asr_ms,
                "has_screen": image_url is not None,
                "focus_job_id": focus_job_id,
            }
        )
        self._record(
            "user",
            display_text if display_text is not None else user_text,
            speaker=speaker,
            emotion=emotion,
        )

        # Build clean user prompt with minimal fresh runtime context
        tags: list[str] = []
        if inject_speaker:
            tags.append(f"说话人:{inject_speaker}")
        if emotion and emotion != "平静":
            tags.append(f"语气:{emotion}")
        prompt_text = f"[{' | '.join(tags)}] {user_text}" if tags else user_text
        if recap_prefix:
            prompt_text = (
                "[此前对话记录（DSH 运行时已重启，历史上下文未恢复，仅供延续话题参考，不要复述）]\n"
                f"{recap_prefix}\n\n{prompt_text}"
            )

        default_weather = get_cached_default_weather(default_city)
        if not default_weather:
            tw = asyncio.create_task(prewarm_favorite_weathers(fav_cities, default_city=default_city))
            self.bg_tasks.add(tw)
            tw.add_done_callback(self.bg_tasks.discard)
        elif default_weather != self._last_weather_injected:
            self._last_weather_injected = default_weather
            prompt_text = (
                f"[默认所在城市({default_city})实时气象参考：{default_weather.replace(chr(10), '；')}]\n"
                f"{prompt_text}"
            )

        if screen_error:
            prompt_text = f"{prompt_text}\n[系统说明：{screen_error}，请直接如实告知用户]"
        if focus_job_id and focus_job_id in self.subagents:
            sc = self.subagents[focus_job_id]
            prompt_text = f"[针对影子子代理 {sc.id}「{sc.label}」追问] {prompt_text}"

        self.pending_user_turn_id = turn_id
        self.pending_user_asr_ms = asr_ms
        self.pending_user_t0 = time.perf_counter()
        self.fg_busy = True

        try:
            sid = await self.ensure_dsh_session()
            await self.rt.dsh.send_prompt(sid, text=prompt_text, image_data_url=image_url, mode="followup")
        except Exception as exc:
            if "session not found" in str(exc).lower():
                # `dsh web` restarted between turns: rebind once and send the prompt again
                self._invalidate_dsh_session()
                try:
                    sid = await self.ensure_dsh_session()
                    await self.rt.dsh.send_prompt(sid, text=prompt_text, image_data_url=image_url, mode="followup")
                    exc = None
                except Exception as retry_exc:
                    exc = retry_exc
            if exc is not None:
                self.fg_busy = False
                self.pending_user_turn_id = None
                log.error("Failed to dispatch prompt to DSH: %s", exc)
                await self.send_json({"type": "error", "message": f"DSH 桥接不可用，请确认 dsh web 正在运行: {exc}"})

    async def submit_direct_shadow(self, *, text: str, attach_screen: bool = False) -> None:
        """Delegate explicitly through Foreground's genuine DSH `subagent` tool (voice-shadow preset, max effort)."""
        wrapped = (
            "请立即调用 `subagent` 工具将以下任务委派给后台高思考影子子代理执行，"
            "你自己不要长篇分析，只需用 1～2 句自然口语确认已交给后台影子助手处理：\n"
            f"{text}"
        )
        await self.start_user_turn(
            user_text=wrapped,
            attach_screen=attach_screen,
            display_text=f"【影子任务】{text}",
        )

    async def interrupt_subagent(self, child_id: str) -> None:
        if not self.dsh_session_id or not child_id:
            return
        try:
            await self.rt.dsh.interrupt_subagent(self.dsh_session_id, child_id)
            card = self.subagents.get(child_id)
            if card:
                card.state = "aborted"
                card.preview = "已请求中断该影子子代理"
                await self.send_json({"type": "shadow.update", "job": card.to_public_dict(), "event": "cancelled"})
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"中断子代理失败: {exc}"})

    async def message_subagent(self, child_id: str, text: str) -> None:
        if not self.dsh_session_id or not child_id or not text:
            return
        try:
            await self.rt.dsh.message_subagent(self.dsh_session_id, child_id, text)
            card = self.subagents.get(child_id)
            if card:
                card.state = "thinking"
                card.preview = f"已追加指令：{text[:60]}"
                await self.send_json({"type": "shadow.update", "job": card.to_public_dict(), "event": "progress"})
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"向子代理发送消息失败: {exc}"})

    async def request_manual_shadow_speak(self, child_id: str) -> None:
        card = self.subagents.get(child_id)
        if not card or not card.closing_message:
            return
        # Extract concise plain spoken excerpt (or ask user to follow up)
        plain = re.sub(r"```[\s\S]*?```", "", card.closing_message)
        plain = re.sub(r"[#*`~>\[\]|]+", "", plain)
        plain = re.sub(r"\s+", " ", plain).strip()[:220]
        if not plain:
            return
        await self.cancel_current_output(reason="manual_shadow_speak", cancel_dsh=False)
        self.proactive_queue.append(
            ProactiveItem(priority=0, kind="shadow", subagent_id=child_id, title=card.label, text=plain)
        )
        self.arbiter_wakeup.set()

    async def sync_dsh_model_selection(self) -> None:
        if not self.dsh_session_id:
            return
        cfg = self.rt.settings
        provider, model, effort = resolve_dsh_route(
            str(cfg.get("llm_profile") or "deepseek-official-flash"),
            str(cfg.get("reasoning_mode") or "low"),
        )
        try:
            await self.rt.dsh.select_model(
                self.dsh_session_id,
                provider=provider,
                model=model,
                reasoning_effort=effort,
            )
            await self.send_json(
                {
                    "type": "dsh.session",
                    "session_id": self.dsh_session_id,
                    "preset": self.dsh_preset,
                    "provider": provider,
                    "model": model,
                    "reasoning_effort": effort,
                    "tools_count": self.dsh_tools_count,
                }
            )
        except Exception as exc:
            log.warning("Failed to update live DSH model selection: %s", exc)

    # ── L1 Fast Local Reply TTS ───────────────────────────────────────────────

    async def _resolve_tts_backend(self) -> str:
        backend = self.rt.settings.get("tts_backend", "aniflive")
        if backend == "aniflive":
            health = await check_aniflive_health()
            if not health.get("available"):
                return "edge"
        elif backend == "seed-tts":
            if not check_seed_tts_health().get("available"):
                return "edge"
        return backend

    async def _run_fast_local_reply(
        self,
        *,
        gen: int,
        turn_id: str,
        reply_text: str,
        asr_ms: int,
        cancel_ev: asyncio.Event,
    ) -> None:
        t_turn = time.perf_counter()
        cfg = self.rt.settings
        play_id = f"fg-{turn_id}"
        started_speech = False
        try:
            await self.send_json({"type": "assistant.start", "turn_id": turn_id, "kind": "fast"})
            await self.send_json({"type": "assistant.delta", "turn_id": turn_id, "delta": reply_text})
            await self.send_json({"type": "assistant.done", "turn_id": turn_id, "text": reply_text, "kind": "fast"})
            self._record("assistant", reply_text, kind="fast")

            async with self.tts_lock:
                if gen != self.turn_gen or cancel_ev.is_set():
                    return
                backend = await self._resolve_tts_backend()
                t_clause = time.perf_counter()
                await self.send_json(
                    {"type": "speech.sentence", "turn_id": turn_id, "play_id": play_id, "kind": "fast", "text": reply_text}
                )
                async for chunk in stream_clause_pcm(
                    reply_text,
                    backend=backend,
                    voice=cfg["edge_voice"],
                    rate=cfg.get("edge_rate", "+8%"),
                    seed_voice=cfg.get("seed_voice", SEED_TTS_DEFAULT_VOICE),
                    seed_speed=float(cfg.get("seed_speed", 1.0)),
                    cancel_event=cancel_ev,
                ):
                    if gen != self.turn_gen or cancel_ev.is_set():
                        break
                    if not chunk:
                        continue
                    if not started_speech:
                        started_speech = True
                        self._begin_playback_tracking(play_id)
                        tts_ttfa_ms = int((time.perf_counter() - t_clause) * 1000)
                        total_ttfa_ms = int((time.perf_counter() - t_turn) * 1000) + asr_ms
                        await self.send_json(
                            {
                                "type": "speech.start",
                                "turn_id": turn_id,
                                "play_id": play_id,
                                "kind": "foreground",
                                "backend": backend,
                            }
                        )
                        await self.send_json(
                            {
                                "type": "metrics",
                                "asr_ms": asr_ms,
                                "llm_ttft_ms": 0,
                                "tts_ttfa_ms": tts_ttfa_ms,
                                "total_ttfa_ms": total_ttfa_ms,
                            }
                        )
                    await self.send_pcm(chunk, gen)
                if started_speech and gen == self.turn_gen and not cancel_ev.is_set():
                    self._mark_stream_done(play_id)
                    await self.send_json(
                        {
                            "type": "speech.stream_done",
                            "turn_id": turn_id,
                            "play_id": play_id,
                            "kind": "foreground",
                        }
                    )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            log.warning("Fast local reply TTS failed: %s", exc)
            await self.send_json({"type": "error", "message": f"本地快回复播报失败: {exc}"})
        finally:
            if gen == self.turn_gen:
                self.fg_busy = False
                if not self.is_speaking:
                    self.last_audio_idle_mono = time.monotonic()
                self.arbiter_wakeup.set()
                await self.on_turn_audio_idle()

    # ── Timers & Proactive Speech Arbiter ─────────────────────────────────────

    async def _timer_worker(self, seconds: int, label: str) -> None:
        try:
            await asyncio.sleep(seconds)
            if self.ws.closed:
                return
            notice = f"定时提醒到了：{label}"
            await self.send_json({"type": "timer.fired", "label": label, "text": notice})
            self.proactive_queue.append(ProactiveItem(priority=1, kind="timer", title=label, text=notice))
            self.arbiter_wakeup.set()
        except asyncio.CancelledError:
            pass

    async def _arbiter_loop(self) -> None:
        try:
            while not self.ws.closed:
                if not self.proactive_queue:
                    self.arbiter_wakeup.clear()
                    await self.arbiter_wakeup.wait()
                    continue
                if time.monotonic() < self.quiet_until_mono:
                    # The user just hung up: never start speaking again right after that.
                    await asyncio.sleep(0.2)
                    continue
                if self._is_channel_busy():
                    await asyncio.sleep(0.22)
                    continue

                self.proactive_queue.sort(key=lambda x: (x.priority, x.enqueued_mono))
                nxt = self.proactive_queue[0]
                if nxt.priority > 0:
                    required_gap = 0.35 if nxt.kind == "timer" else IDLE_ANNOUNCE_COOLDOWN_S
                    idle_for = time.monotonic() - self.last_audio_idle_mono
                    if idle_for < required_gap:
                        await asyncio.sleep(min(required_gap - idle_for + 0.02, 0.22))
                        continue
                    if self._is_channel_busy():
                        continue

                item = self.proactive_queue.pop(0)
                self.proactive_cancel_event = asyncio.Event()
                self.proactive_speech_task = asyncio.create_task(
                    self._speak_proactive_item(item, self.proactive_cancel_event)
                )
                try:
                    await self.proactive_speech_task
                except asyncio.CancelledError:
                    pass
                finally:
                    self.proactive_speech_task = None
        except asyncio.CancelledError:
            pass

    async def _speak_proactive_item(self, item: ProactiveItem, cancel_ev: asyncio.Event) -> None:
        gen = self.turn_gen
        cfg = self.rt.settings
        play_id = f"pro-{item.kind}-{uuid.uuid4().hex[:6]}"
        segmenter = ClauseSegmenter(first_min_chars=8, normal_min_chars=18)
        clauses = segmenter.push(item.text)
        tail = segmenter.flush()
        if tail:
            clauses.append(tail)
        if not clauses:
            return

        started = False
        interrupted = False
        async with self.tts_lock:
            try:
                backend = await self._resolve_tts_backend()
                for clause in clauses:
                    if gen != self.turn_gen or cancel_ev.is_set() or self.ws.closed:
                        interrupted = True
                        break
                    await self.send_json(
                        {"type": "speech.sentence", "turn_id": play_id, "play_id": play_id, "kind": item.kind, "text": clause}
                    )
                    async for chunk in stream_clause_pcm(
                        clause,
                        backend=backend,
                        voice=cfg["edge_voice"],
                        rate=cfg.get("edge_rate", "+8%"),
                        seed_voice=cfg.get("seed_voice", SEED_TTS_DEFAULT_VOICE),
                        seed_speed=float(cfg.get("seed_speed", 1.0)),
                        cancel_event=cancel_ev,
                    ):
                        if gen != self.turn_gen or cancel_ev.is_set() or self.ws.closed:
                            interrupted = True
                            break
                        if not chunk:
                            continue
                        if not started:
                            started = True
                            self._begin_playback_tracking(play_id)
                            await self.send_json(
                                {
                                    "type": "speech.start",
                                    "turn_id": play_id,
                                    "play_id": play_id,
                                    "kind": item.kind,
                                    "backend": backend,
                                }
                            )
                        await self.send_pcm(chunk, gen)
                    if interrupted:
                        break
            except asyncio.CancelledError:
                interrupted = True
            except Exception as exc:
                log.warning("Proactive TTS failed: %s", exc)
            finally:
                if started and not interrupted and gen == self.turn_gen:
                    self._mark_stream_done(play_id)
                    await self.send_json(
                        {
                            "type": "speech.stream_done",
                            "turn_id": play_id,
                            "play_id": play_id,
                            "kind": item.kind,
                        }
                    )

    async def reset_session(self) -> None:
        """Start a brand-new conversation: archive the current one (memory digest follows)."""
        conv = self.conversation or self.rt.active_conversation
        await self.cancel_current_output(reason="reset", cancel_dsh=False)
        if conv is not None and conv.is_active:
            await self.rt.end_conversation(conv, reason="manual_reset")
        else:
            await self.on_conversation_ended("manual_reset")
        try:
            await self.ensure_dsh_session()
        except Exception as exc:
            log.warning("Re-creating DSH session after reset failed: %s", exc)
        new_conv = self.conversation
        await self.send_json(
            {
                "type": "session.reset.ok",
                "reason": "manual_reset",
                "conversation": new_conv.to_public() if new_conv is not None else None,
            }
        )

    async def close(self) -> None:
        self.rt.attached_sessions.discard(self)
        await self.cancel_current_output(reason="disconnect", cancel_dsh=True)
        self.dsh_session_id = None
        self.dsh_sse_stop.set()
        if self.dsh_sse_task and not self.dsh_sse_task.done():
            self.dsh_sse_task.cancel()
        if self.arbiter_task and not self.arbiter_task.done():
            self.arbiter_task.cancel()
        for t in list(self.bg_tasks):
            if not t.done():
                t.cancel()
        # The conversation and its DSH session outlive this socket, so a refresh or another
        # device resumes the same dialogue; they are released when the conversation ends.
        conv = self.conversation
        if conv is not None and conv.is_active:
            self.rt.conversations.touch(conv)


# ── HTTP & WebSocket Handlers ─────────────────────────────────────────────────

async def handle_index(request: web.Request) -> web.Response:
    return web.Response(
        text=(STATIC_DIR / "index.html").read_text(encoding="utf-8"),
        content_type="text/html",
        charset="utf-8",
    )


async def handle_info(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    aniflive, qwen3_asr, jev_router, dsh_health, music_info = await asyncio.gather(
        check_aniflive_health(),
        check_qwen3_asr_health(),
        check_jev_health(),
        rt.dsh.check_health(),
        get_music_providers(),
    )
    return web.json_response(
        {
            "settings": rt.settings,
            "llm_profiles": list(MODEL_PROFILES.values()),
            "edge_voices": EDGE_VOICES,
            "seed_voices": load_seed_tts_voices(),
            "seed_tts": check_seed_tts_health(),
            "aniflive": aniflive,
            "qwen3_asr": qwen3_asr,
            "jev_router": jev_router,
            "dsh": dsh_health,
            "dsh_web_origin": DSH_WEB_ORIGIN,
            "music": music_info,
            "speakers": rt.speaker.status(),
            "skills": rt.skills,
            "asr_model": "Qwen3-ASR-0.6B (CUDA Graph) + SenseVoice-Int8",
            "vad_model": "Silero-VAD (ONNX CPU)",
            "jev_model": "Qwen-Audio-3.1-Jev-Tiny (Q8 CUDA)",
            "speaker_model": "3D-Speaker ERes2NetV2 (ONNX CPU, 0 VRAM)",
            "target_tts_rate": TARGET_SAMPLE_RATE,
        }
    )


async def handle_conversations_list(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    return web.json_response(
        {
            "ok": True,
            "active_id": rt.active_conversation.id if rt.active_conversation else None,
            "idle_timeout_s": rt.conversations.idle_timeout_s,
            "digest_delay_s": DIGEST_DELAY_S,
            "items": rt.conversations.list_public(),
        }
    )


async def handle_conversation_detail(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    conv = rt.conversations.get(str(request.match_info.get("id") or ""))
    if conv is None:
        return web.json_response({"ok": False, "error": "会话不存在"}, status=404)
    return web.json_response({"ok": True, "conversation": conv.to_public(with_messages=True)})


ALLOWED_SETTING_KEYS = (
    "llm_profile",
    "reasoning_mode",
    "tts_backend",
    "seed_voice",
    "seed_speed",
    "edge_voice",
    "edge_rate",
    "music_output_mode",
    "barge_in",
    "echo_guard",
    "asr_backend",
    "asr_language",
    "vad_threshold",
    "vad_silence_s",
    "hotwords",
    "shadow_announce_mode",
    "shadow_chime",
    "default_city",
    "favorite_cities",
    "fast_skills_enabled",
    "jev_enabled",
    "jev_ignore_enabled",
    "jev_ignore_threshold",
    "jev_emotion_threshold",
    "speaker_enabled",
    "speaker_threshold",
)


def _clamp_float(val: Any, lo: float, hi: float, fallback: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return fallback
    if not (num == num):  # NaN guard
        return fallback
    return round(max(lo, min(hi, num)), 3)


def apply_validated_settings_patch(cfg: dict[str, Any], patch: dict[str, Any]) -> bool:
    """Validate/coerce settings updates in-place; returns True if live DSH model/effort changed."""
    if not isinstance(patch, dict):
        return False
    model_changed = False
    for k, v in patch.items():
        if k not in ALLOWED_SETTING_KEYS:
            continue
        prev = cfg.get(k)
        if k == "llm_profile":
            s = str(v or "").strip()
            if s in MODEL_PROFILES:
                cfg[k] = s
                if prev != s:
                    model_changed = True
        elif k == "reasoning_mode":
            s = str(v or "").strip().lower()
            if s in ("off", "low", "medium", "high"):
                cfg[k] = s
                if prev != s:
                    model_changed = True
        elif k == "tts_backend":
            s = str(v or "").strip()
            if s in ("aniflive", "seed-tts", "edge"):
                cfg[k] = s
        elif k == "seed_speed":
            cfg[k] = _clamp_float(v, 0.5, 2.0, float(prev or 1.0))
        elif k == "vad_threshold":
            cfg[k] = _clamp_float(v, 0.1, 0.95, float(prev or 0.5))
        elif k == "vad_silence_s":
            cfg[k] = _clamp_float(v, 0.2, 2.5, float(prev or 0.55))
        elif k in ("jev_ignore_threshold", "jev_emotion_threshold", "speaker_threshold"):
            cfg[k] = _clamp_float(v, 0.1, 0.99, float(prev or 0.52))
        elif k == "music_output_mode":
            s = str(v or "").strip()
            if s in ("in_page", "dsh_panel"):
                cfg[k] = s
        elif k == "echo_guard":
            s = str(v or "").strip()
            if s in ("smart", "mute_while_speaking"):
                cfg[k] = s
        elif k == "asr_backend":
            s = str(v or "").strip()
            if s in ("qwen3-gpu", "sensevoice-cpu"):
                cfg[k] = s
        elif k == "shadow_announce_mode":
            s = str(v or "").strip()
            if s in ("auto_idle", "chime_only", "silent"):
                cfg[k] = s
        elif k in (
            "barge_in",
            "shadow_chime",
            "fast_skills_enabled",
            "jev_enabled",
            "jev_ignore_enabled",
            "speaker_enabled",
        ):
            cfg[k] = bool(v)
        elif k == "hotwords":
            if isinstance(v, dict):
                cfg[k] = {str(hk)[:32]: str(hv)[:64] for hk, hv in v.items() if str(hk).strip()}
        elif k == "favorite_cities":
            if isinstance(v, list):
                cleaned = [str(c).strip()[:24] for c in v if str(c).strip()]
                if cleaned:
                    cfg[k] = cleaned[:10]
        elif k in ("seed_voice", "edge_voice", "edge_rate", "asr_language", "default_city"):
            s = str(v or "").strip()[:120]
            if s:
                cfg[k] = s
    # Keep read-only shadow preset effort invariant
    cfg["shadow_reasoning_effort"] = "max"
    return model_changed


async def handle_speakers_get(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    return web.json_response(rt.speaker.status())


async def handle_speakers_reload(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    status = await asyncio.to_thread(rt.speaker.reload_profiles)
    return web.json_response({"ok": True, **status})


async def handle_speakers_enroll(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    name = (request.query.get("name") or "").strip()
    ext = (request.query.get("ext") or ".wav").strip()
    data = await request.read()
    if not name or not data:
        return web.json_response({"ok": False, "error": "请提供 ?name=成员名 并在请求体附带音频文件"}, status=400)
    try:
        status = await asyncio.to_thread(rt.speaker.enroll_audio_bytes, name, data, ext)
        return web.json_response({"ok": True, **status})
    except Exception as exc:
        return web.json_response({"ok": False, "error": str(exc)}, status=400)


def apply_settings_and_refresh_weather(rt: SharedRuntime, patch: dict[str, Any]) -> bool:
    old_location = (rt.settings.get("default_city"), rt.settings.get("favorite_cities"))
    model_changed = apply_validated_settings_patch(rt.settings, patch)
    save_settings(rt.settings)
    if old_location != (rt.settings.get("default_city"), rt.settings.get("favorite_cities")):
        rt.weather_settings_changed.set()
    return model_changed


async def handle_settings_post(request: web.Request) -> web.Response:
    rt: SharedRuntime = request.app["rt"]
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid JSON"}, status=400)
    if not isinstance(body, dict):
        return web.json_response({"ok": False, "error": "expected object"}, status=400)
    apply_settings_and_refresh_weather(rt, body)
    return web.json_response({"ok": True, "settings": rt.settings})


async def handle_ws_voice(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=4 * 1024 * 1024)
    await ws.prepare(request)
    rt: SharedRuntime = request.app["rt"]
    session = VoiceSession(ws, rt)
    peer = request.remote or "unknown"
    rt.ensure_housekeeping()
    rt.attached_sessions.add(session)
    log.info("Voice client connected: %s", peer)

    conv = await rt.ensure_active_conversation()
    session.conversation = conv
    await session.send_json(
        {
            "type": "session.ready",
            "uplink_rate": 16000,
            "downlink_rate": TARGET_SAMPLE_RATE,
            "settings": rt.settings,
            "skills_count": len(rt.skills),
            "conversation": {
                **conv.to_public(with_messages=True),
                "resumed": bool(conv.messages),
                "idle_timeout_s": rt.conversations.idle_timeout_s,
            },
        }
    )

    # Eagerly establish genuine DSH foreground session on connect
    try:
        await session.ensure_dsh_session()
    except Exception as exc:
        log.warning("Initial DSH session setup deferred (%s)", exc)
        await session.send_json({"type": "error", "message": f"DSH 运行时未就绪（请确认 dsh web 3080 在线）: {exc}"})

    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                await session.handle_pcm_frame(msg.data)
            elif msg.type == WSMsgType.TEXT:
                try:
                    cmd = json.loads(msg.data)
                except json.JSONDecodeError:
                    continue
                ctype = cmd.get("type")
                if ctype == "text.send":
                    text = str(cmd.get("text") or "").strip()
                    if text:
                        await session.start_user_turn(
                            user_text=text,
                            attach_screen=bool(cmd.get("attach_screen", False)),
                            focus_job_id=cmd.get("focus_job_id") or None,
                        )
                elif ctype == "shadow.submit":
                    text = str(cmd.get("text") or "").strip()
                    if text:
                        await session.submit_direct_shadow(
                            text=text,
                            attach_screen=bool(cmd.get("attach_screen", False)),
                        )
                elif ctype in ("shadow.cancel", "subagent.interrupt"):
                    jid = str(cmd.get("job_id") or cmd.get("child_id") or "").strip()
                    if jid:
                        await session.interrupt_subagent(jid)
                elif ctype == "subagent.message":
                    jid = str(cmd.get("child_id") or cmd.get("job_id") or "").strip()
                    text = str(cmd.get("text") or "").strip()
                    if jid and text:
                        await session.message_subagent(jid, text)
                elif ctype == "shadow.speak":
                    jid = str(cmd.get("job_id") or "").strip()
                    if jid:
                        await session.request_manual_shadow_speak(jid)
                elif ctype == "music.play_query":
                    q = str(cmd.get("query") or "").strip()
                    src = str(cmd.get("source") or "").strip()
                    if q:
                        t = asyncio.create_task(
                            session._handle_music_command({"action": "play", "query": q, "source": src})
                        )
                        session.bg_tasks.add(t)
                        t.add_done_callback(session.bg_tasks.discard)
                elif ctype == "playback.ended":
                    play_id = str(cmd.get("play_id") or "").strip() or None
                    session._mark_playback_idle(play_id)
                elif ctype == "screen.ask":
                    text = str(cmd.get("text") or "帮我看一下当前电脑屏幕上的内容，简明说下重点。").strip()
                    await session.start_user_turn(user_text=text, attach_screen=True)
                elif ctype == "speech.interrupt":
                    await session.cancel_current_output(reason="manual", cancel_dsh=True)
                elif ctype == "call.end":
                    await session.end_call()
                elif ctype == "call.start":
                    session.call_active = True
                elif ctype == "session.reset":
                    await session.reset_session()
                elif ctype == "config.update":
                    patch = cmd.get("settings") or {}
                    model_changed = apply_validated_settings_patch(rt.settings, patch)
                    save_settings(rt.settings)
                    if "vad_threshold" in patch or "vad_silence_s" in patch:
                        session.vad.reconfigure(
                            float(rt.settings["vad_threshold"]),
                            float(rt.settings["vad_silence_s"]),
                        )
                    if model_changed:
                        await session.sync_dsh_model_selection()
                    await session.send_json({"type": "config.updated", "settings": rt.settings})
                elif ctype == "ping":
                    await session.send_json({"type": "pong", "ts": cmd.get("ts")})
            elif msg.type == WSMsgType.ERROR:
                break
    finally:
        await session.close()
        log.info("Voice client disconnected: %s", peer)
    return ws


def _is_loopback_host(host_header: str | None) -> bool:
    raw = (host_header or "").strip().lower()
    if not raw:
        return False
    if raw.startswith("["):
        hostname = raw.split("]", 1)[0].lstrip("[")
    else:
        hostname = raw.split(":", 1)[0]
    return hostname in ("127.0.0.1", "localhost", "::1")


def _origin_matches_host(origin: str | None, host_header: str | None) -> bool:
    if not origin:
        return True
    try:
        parsed = urlsplit(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        return parsed.netloc.lower() == (host_header or "").strip().lower()
    except ValueError:
        return False


@web.middleware
async def lan_auth_middleware(request: web.Request, handler):
    host_header = request.headers.get("Host") or ""
    origin = request.headers.get("Origin")
    if origin and not _origin_matches_host(origin, host_header):
        return web.json_response({"ok": False, "error": "跨源请求被拒绝"}, status=403)
    if _is_loopback_peer(request.remote):
        if _is_loopback_host(host_header):
            return await handler(request)
        return web.json_response({"ok": False, "error": "拒绝非回环 Host 访问本地回环接口"}, status=403)
    expected = str(request.app.get("lan_token") or "")
    if not expected:
        return web.json_response({"ok": False, "error": "服务端局域网令牌未初始化"}, status=500)
    q_tok = (request.query.get("token") or "").strip()
    c_tok = (request.cookies.get("va_lan_token") or "").strip()
    h_tok = (request.headers.get("X-Voice-Token") or "").strip()
    auth = (request.headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        h_tok = auth[7:].strip()
    supplied = q_tok or h_tok or c_tok
    if not supplied or not secrets.compare_digest(supplied, expected):
        return web.json_response(
            {"ok": False, "error": "局域网访问需要令牌，请在请求头携带 X-Voice-Token 或首次使用 ?token=<.lan_token内容> 打开"},
            status=401,
        )
    resp = await handler(request)
    if q_tok and secrets.compare_digest(q_tok, expected) and isinstance(resp, web.StreamResponse) and not resp.prepared:
        resp.set_cookie(
            "va_lan_token",
            expected,
            httponly=True,
            samesite="Lax",
            secure=request.secure,
            max_age=86400 * 30,
        )
    return resp


def create_app(rt: SharedRuntime | None = None, *, lan_token: str | None = None) -> web.Application:
    app = web.Application(middlewares=[lan_auth_middleware])
    app["rt"] = rt or SharedRuntime()
    app["lan_token"] = lan_token if lan_token is not None else load_or_create_lan_token()

    async def _on_cleanup(a: web.Application) -> None:
        runtime: SharedRuntime = a["rt"]
        await runtime.dsh.close()
        await close_music_clients()
        await close_tts_clients()
        await close_asr_clients()
        await close_jev_clients()

    app.on_cleanup.append(_on_cleanup)

    app.router.add_get("/", handle_index)
    app.router.add_get("/api/info", handle_info)
    app.router.add_post("/api/settings", handle_settings_post)
    app.router.add_get("/api/conversations", handle_conversations_list)
    app.router.add_get("/api/conversations/{id}", handle_conversation_detail)
    app.router.add_get("/api/speakers", handle_speakers_get)
    app.router.add_post("/api/speakers/reload", handle_speakers_reload)
    app.router.add_post("/api/speakers/enroll", handle_speakers_enroll)

    # Real Music Player Proxy Routes (backed by dsh-music-panel on 127.0.0.1:3080)
    app.router.add_get("/api/music/providers", handle_music_providers)
    app.router.add_get("/api/music/search", handle_music_search)
    app.router.add_get("/api/music/online/stream", handle_music_online_stream)
    app.router.add_get("/api/music/local/stream", handle_music_local_stream)
    app.router.add_get("/api/music/local/cover", handle_music_local_cover)
    app.router.add_get("/api/music/online/lyrics", handle_music_online_lyrics)
    app.router.add_get("/api/music/cover-proxy", handle_music_cover_proxy)

    app.router.add_get("/ws/voice", handle_ws_voice)

    # Xiaozhi device simulator + emoji/debug routes (the device endpoints live on the LAN port)
    try:
        from xiaozhi_adapter import register_xiaozhi_routes

        register_xiaozhi_routes(app)
    except Exception as exc:
        log.warning("Xiaozhi routes unavailable: %s", exc)
    return app


async def _run_dual_servers(
    app: web.Application, host: str, http_port: int, https_port: int, ssl_ctx: ssl.SSLContext
) -> None:
    # The LAN bootstrap URL may contain a token; never log request lines or Referer.
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    https_site = web.TCPSite(runner, host, https_port, ssl_context=ssl_ctx)
    # Bind cleartext HTTP strictly to loopback 127.0.0.1 (never exposed to LAN)
    http_site = web.TCPSite(runner, "127.0.0.1", http_port)
    await https_site.start()
    await http_site.start()
    rt: SharedRuntime = app["rt"]
    rt.ensure_housekeeping()

    xz_runner: web.AppRunner | None = None
    try:
        from xiaozhi_adapter import XIAOZHI_HOST, XIAOZHI_PORT, create_xiaozhi_app

        xz_runner = web.AppRunner(create_xiaozhi_app(rt), access_log=None)
        await xz_runner.setup()
        await web.TCPSite(xz_runner, XIAOZHI_HOST, XIAOZHI_PORT).start()
    except Exception as exc:
        xz_runner = None
        log.error("Xiaozhi bridge failed to start on port %d: %s", XIAOZHI_PORT, exc)

    async def _weather_refresh_loop() -> None:
        while True:
            rt.weather_settings_changed.clear()
            try:
                await prewarm_favorite_weathers(
                    rt.settings.get("favorite_cities"),
                    default_city=str(rt.settings.get("default_city") or "北京"),
                )
            except Exception:
                pass
            try:
                await asyncio.wait_for(rt.weather_settings_changed.wait(), timeout=600)
            except TimeoutError:
                pass

    refresh_task = asyncio.create_task(_weather_refresh_loop())
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        refresh_task.cancel()
        await runner.cleanup()
        if xz_runner is not None:
            await xz_runner.cleanup()


def main() -> None:
    https_port = int(os.environ.get("VOICE_AGENT_PORT", "8443"))
    http_port = int(os.environ.get("VOICE_AGENT_HTTP_PORT", "8440"))
    host = os.environ.get("VOICE_AGENT_HOST", "0.0.0.0")
    ips = list_local_ipv4s()
    cert_path, key_path = ensure_tls_cert(ips)
    lan_token = load_or_create_lan_token()

    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(str(cert_path), str(key_path))

    log.info("==========================================================")
    log.info("  VoiceAgent-Web (DSH-Native + Real Music + Seed-TTS 3.0)")
    log.info("  Local PC (HTTP) : http://127.0.0.1:%d", http_port)
    for ip in ips:
        if ip != "127.0.0.1":
            log.info("  LAN / Mobile    : https://%s:%d/  (token stored in %s)", ip, https_port, LAN_TOKEN_PATH.name)
    log.info("  DSH Host Bridge : %s", DSH_WEB_ORIGIN)
    log.info("==========================================================")

    try:
        from xiaozhi_adapter import XIAOZHI_PORT

        lan_ip = next((ip for ip in ips if ip.startswith("192.168.")), None) or (ips[0] if ips else "127.0.0.1")
        log.info("  Xiaozhi bridge  : http://%s:%d/xiaozhi/ota/ (device) | /xiaozhi/sim (web simulator)", lan_ip, XIAOZHI_PORT)
    except Exception as exc:
        log.warning("Xiaozhi bridge not configured: %s", exc)

    rt = SharedRuntime()
    app = create_app(rt=rt, lan_token=lan_token)
    asyncio.run(_run_dual_servers(app, host, http_port, https_port, ssl_ctx))


if __name__ == "__main__":
    main()
