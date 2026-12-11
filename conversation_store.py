"""Persistent conversation store for VoiceAgent-Web.

A *conversation* is one logical dialogue between the user and the foreground DSH agent. It is
owned by the server, not by a browser tab, so it survives page refreshes and re-connections
from other devices: the DSH session stays bound to the conversation and every new WebSocket
client simply re-attaches to it.

A conversation ends when it has been idle for `IDLE_TIMEOUT_S` (default 30 minutes) or when
the user explicitly starts a new one. Ended conversations are archived as JSON under
`sessions/` and stay browsable through the WebUI history tab; ending a conversation is also
what triggers the post-session memory digest agent (`memory_digest.py`).
"""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("voice-agent.conversations")

ROOT = Path(__file__).resolve().parent
SESSIONS_DIR = ROOT / "sessions"

IDLE_TIMEOUT_S = 30 * 60  # 30 minutes without activity -> conversation ends
MAX_MESSAGES = 2000  # keep archived files bounded
PUBLIC_MESSAGE_LIMIT = 300


@dataclass
class Conversation:
    id: str
    created_ts: float
    last_active_ts: float
    ended_ts: float | None = None
    end_reason: str = ""
    dsh_session_id: str | None = None
    dsh_tools_count: int = 0
    title: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    # {"status": pending|running|done|skipped|error, "ts": float, "text"/"error": str}
    memory: dict[str, Any] = field(default_factory=lambda: {"status": "pending"})
    # True when the bound DSH session was lost (dsh web restarted) and the next user turn
    # should carry a short recap so the agent can keep following the conversation.
    needs_recap: bool = False

    @property
    def is_active(self) -> bool:
        return self.ended_ts is None

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "created_ts": self.created_ts,
            "last_active_ts": self.last_active_ts,
            "ended_ts": self.ended_ts,
            "end_reason": self.end_reason,
            "dsh_session_id": self.dsh_session_id,
            "dsh_tools_count": self.dsh_tools_count,
            "title": self.title,
            "messages": self.messages,
            "memory": self.memory,
            "needs_recap": self.needs_recap,
        }

    @classmethod
    def from_json(cls, data: Any) -> "Conversation | None":
        if not isinstance(data, dict) or not data.get("id"):
            return None
        try:
            messages = data.get("messages")
            memory = data.get("memory")
            return cls(
                id=str(data["id"]),
                created_ts=float(data.get("created_ts") or time.time()),
                last_active_ts=float(data.get("last_active_ts") or time.time()),
                ended_ts=float(data["ended_ts"]) if data.get("ended_ts") else None,
                end_reason=str(data.get("end_reason") or ""),
                dsh_session_id=(str(data["dsh_session_id"]) if data.get("dsh_session_id") else None),
                dsh_tools_count=int(data.get("dsh_tools_count") or 0),
                title=str(data.get("title") or ""),
                messages=[m for m in messages if isinstance(m, dict)] if isinstance(messages, list) else [],
                memory=memory if isinstance(memory, dict) else {"status": "pending"},
                needs_recap=bool(data.get("needs_recap", False)),
            )
        except (TypeError, ValueError) as exc:
            log.warning("Skipping malformed conversation record: %s", exc)
            return None

    def to_public(self, *, with_messages: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "created_ts": self.created_ts,
            "last_active_ts": self.last_active_ts,
            "ended_ts": self.ended_ts,
            "end_reason": self.end_reason,
            "active": self.is_active,
            "message_count": len(self.messages),
            "memory_status": str(self.memory.get("status") or "pending"),
            "memory_ts": self.memory.get("ts"),
            "memory_due_ts": self.memory.get("due_ts"),
        }
        if with_messages:
            out["messages"] = self.messages[-PUBLIC_MESSAGE_LIMIT:]
            out["memory"] = self.memory
        return out


def build_recap(conv: Conversation, limit: int = 1600) -> str:
    """Compact transcript recap used when the bound DSH session was lost."""
    lines: list[str] = []
    for m in conv.messages[-24:]:
        role = m.get("role")
        who = "用户" if role == "user" else "助手" if role == "assistant" else "影子子代理"
        text = re.sub(r"\s+", " ", str(m.get("text") or "")).strip()
        if text:
            lines.append(f"{who}：{text[:220]}")
    out = "\n".join(lines)
    return out[-limit:] if len(out) > limit else out


class ConversationStore:
    """JSON-file backed store; one file per conversation under `sessions/`."""

    def __init__(self, directory: Path = SESSIONS_DIR, idle_timeout_s: float = IDLE_TIMEOUT_S) -> None:
        self.dir = Path(directory)
        self.idle_timeout_s = idle_timeout_s
        self._items: dict[str, Conversation] = {}
        self._load()

    def _load(self) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning("Cannot create sessions dir %s: %s", self.dir, exc)
            return
        for path in sorted(self.dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("Skipping unreadable conversation file %s: %s", path.name, exc)
                continue
            conv = Conversation.from_json(data)
            if conv is None:
                continue
            if conv.memory.get("status") == "running":
                # The digest agent died with the previous server process.
                conv.memory = {
                    "status": "error",
                    "ts": time.time(),
                    "error": "服务重启，记忆提炼被中断",
                }
            self._items[conv.id] = conv
        log.info("Loaded %d archived conversation(s) from %s", len(self._items), self.dir)

    def _path(self, conv_id: str) -> Path:
        return self.dir / f"{conv_id}.json"

    def save(self, conv: Conversation) -> None:
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self._path(conv.id).with_suffix(".json.tmp")
            tmp.write_text(json.dumps(conv.to_json(), ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self._path(conv.id))
        except OSError as exc:
            log.warning("Failed to persist conversation %s: %s", conv.id, exc)

    def create(self) -> Conversation:
        now = time.time()
        conv = Conversation(
            id=f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}",
            created_ts=now,
            last_active_ts=now,
        )
        self._items[conv.id] = conv
        self.save(conv)
        return conv

    def get(self, conv_id: str) -> Conversation | None:
        return self._items.get(conv_id)

    def active(self) -> Conversation | None:
        candidates = [c for c in self._items.values() if c.is_active]
        return max(candidates, key=lambda c: c.last_active_ts) if candidates else None

    def is_expired(self, conv: Conversation, now: float | None = None) -> bool:
        if not conv.is_active:
            return False
        return ((now or time.time()) - conv.last_active_ts) > self.idle_timeout_s

    def touch(self, conv: Conversation) -> None:
        conv.last_active_ts = time.time()
        self.save(conv)

    def append_message(self, conv: Conversation, role: str, text: str, **meta: Any) -> None:
        text = (text or "").strip()
        if not text:
            return
        now = time.time()
        # Deduplicate near-simultaneous identical entries written by multiple clients attached to the same DSH SSE stream.
        for prev in reversed(conv.messages[-4:]):
            if (now - float(prev.get("ts") or 0.0)) > 5.0:
                break
            if prev.get("role") == role and prev.get("text") == text:
                return
        msg: dict[str, Any] = {"role": role, "text": text, "ts": now}
        for key, value in meta.items():
            if value not in (None, "", 0):
                msg[key] = value
        conv.messages.append(msg)
        if len(conv.messages) > MAX_MESSAGES:
            conv.messages = conv.messages[-MAX_MESSAGES:]
        if role == "user" and not conv.title:
            conv.title = re.sub(r"\s+", " ", text)[:28]
        conv.last_active_ts = now
        self.save(conv)

    def due_digests(self, now: float | None = None) -> list[Conversation]:
        """Ended conversations whose scheduled memory digest is due to start."""
        ts = now or time.time()
        out: list[Conversation] = []
        for conv in self._items.values():
            mem = conv.memory
            if conv.is_active or mem.get("status") != "scheduled":
                continue
            try:
                due = float(mem.get("due_ts") or 0)
            except (TypeError, ValueError):
                due = 0.0
            if due <= ts:
                out.append(conv)
        return out

    def list_public(self, limit: int = 200) -> list[dict[str, Any]]:
        items = sorted(self._items.values(), key=lambda c: c.created_ts, reverse=True)
        return [c.to_public() for c in items[:limit]]
