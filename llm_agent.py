"""DeepSeek Harness (DSH) Bridge Client for VoiceAgent-Web.

All agent execution (foreground fast voice assistant + background deep-thinking Shadow
subagents with maxDepth=2, dsh-mnemon memory, dsh-music-panel music_control, DSH skills,
filesystem/pwsh/web tools, and deliverables) runs strictly on genuine `dsh-agent-loop`
inside the local `dsh web` host via the `dsh-voice-bridge` Cordis plugin.

Zero custom LLM agent loops exist in this module.
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from PIL import Image, ImageGrab

log = logging.getLogger("voice-agent.dsh")

USER_HOME = Path.home()
DSH_HOME = Path(os.environ.get("DSH_HOME", str(USER_HOME / ".dsh")))
DSH_WEB_ORIGIN = os.environ.get("DSH_WEB_ORIGIN", "http://127.0.0.1:3080").rstrip("/")
DSH_BRIDGE_BASE = os.environ.get("DSH_BRIDGE_URL", f"{DSH_WEB_ORIGIN}/voice-bridge").rstrip("/")

DEFAULT_PRESET = "voice-foreground"
DEFAULT_CWD = os.environ.get("VOICE_AGENT_CWD", str(Path(__file__).resolve().parent))
DSH_DEFAULT_PROVIDER = os.environ.get("DSH_DEFAULT_PROVIDER", "deepseek-official").strip() or "deepseek-official"
DSH_DEFAULT_MODEL = os.environ.get("DSH_DEFAULT_MODEL", "deepseek-flash").strip() or "deepseek-flash"

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "deepseek-official-flash": {
        "id": "deepseek-official-flash",
        "name": "DeepSeek Flash (默认)",
        "provider": DSH_DEFAULT_PROVIDER,
        "model": DSH_DEFAULT_MODEL,
        "supports_vision": True,
        "supports_reasoning": True,
    },
    "deepseek-official-pro": {
        "id": "deepseek-official-pro",
        "name": "DeepSeek Pro",
        "provider": DSH_DEFAULT_PROVIDER,
        "model": os.environ.get("DSH_PRO_MODEL", "deepseek-v4-pro").strip() or "deepseek-v4-pro",
        "supports_vision": False,
        "supports_reasoning": True,
    },
}


def resolve_dsh_route(profile_id: str, reasoning_mode: str = "low") -> tuple[str, str, str]:
    """Map VoiceAgent-Web settings to DSH `(provider, model, reasoningEffort)`."""
    prof = MODEL_PROFILES.get(profile_id) or MODEL_PROFILES["deepseek-official-flash"]
    mode = (reasoning_mode or "low").strip().lower()
    if mode in ("fast", "off", "none"):
        effort = "off"
    elif mode in ("deep", "low"):
        effort = "low"
    elif mode in ("medium", "high", "max"):
        effort = mode
    else:
        effort = "low"
    return str(prof["provider"]), str(prof["model"]), effort


def load_skills_summary() -> list[dict[str, str]]:
    """Discover local skills from ~/.dsh/skills, ~/.agents/skills, ~/.claude/skills for UI display."""
    seen: set[str] = set()
    skills: list[dict[str, str]] = []
    roots = [
        ("dsh", DSH_HOME / "skills"),
        ("agents", USER_HOME / ".agents" / "skills"),
        ("claude", USER_HOME / ".claude" / "skills"),
    ]
    for source, root in roots:
        if not root.is_dir():
            continue
        for item in sorted(root.iterdir()):
            if not item.is_dir() or item.name in seen:
                continue
            skill_md = item / "SKILL.md"
            desc = ""
            if skill_md.is_file():
                try:
                    head = skill_md.read_text(encoding="utf-8", errors="ignore")[:800]
                    for line in head.splitlines():
                        if line.lower().startswith("description:"):
                            desc = line.split(":", 1)[1].strip().strip('"').strip("'")[:120]
                            break
                except Exception:
                    pass
            seen.add(item.name)
            skills.append({"name": item.name, "source": source, "description": desc, "path": str(item)})
    return skills


def capture_pc_screen_base64(max_edge: int = 1280) -> tuple[str, int, int]:
    """Capture PC desktop screenshot and return `(data_url, width, height)`."""
    img = ImageGrab.grab(all_screens=False)
    w, h = img.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=78)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", img.width, img.height


class DshBridgeClient:
    """Async HTTP + SSE client for the in-process `dsh-voice-bridge` Cordis plugin."""

    def __init__(self, base_url: str = DSH_BRIDGE_BASE) -> None:
        self.base_url = base_url.rstrip("/")
        self._http: httpx.AsyncClient | None = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=4.0),
                limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            )
        return self._http

    async def check_health(self) -> dict[str, Any]:
        try:
            r = await self._client().get(f"{self.base_url}/health", timeout=2.5)
            if r.status_code == 200:
                data = r.json()
                return {"available": bool(data.get("ok")), **data}
            return {"available": False, "error": f"HTTP {r.status_code}"}
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    async def create_session(
        self,
        *,
        provider: str = DSH_DEFAULT_PROVIDER,
        model: str = DSH_DEFAULT_MODEL,
        reasoning_effort: str = "low",
        preset: str = DEFAULT_PRESET,
        cwd: str = DEFAULT_CWD,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "reasoningEffort": reasoning_effort,
            "preset": preset,
            "cwd": cwd,
        }
        if session_id:
            payload["sessionId"] = session_id
        r = await self._client().post(f"{self.base_url}/session/create", json=payload, timeout=15.0)
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            raise RuntimeError(f"DSH session create failed: {data.get('error') or r.status_code}")
        return data

    async def select_model(
        self,
        session_id: str,
        *,
        provider: str,
        model: str,
        reasoning_effort: str,
    ) -> dict[str, Any]:
        r = await self._client().post(
            f"{self.base_url}/session/{session_id}/model",
            json={
                "provider": provider,
                "model": model,
                "reasoningEffort": reasoning_effort,
            },
            timeout=8.0,
        )
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            raise RuntimeError(f"DSH select_model failed: {data.get('error') or r.status_code}")
        return data

    async def send_prompt(
        self,
        session_id: str,
        *,
        text: str,
        image_data_url: str | None = None,
        mode: str = "followup",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"text": text, "mode": mode}
        if image_data_url:
            payload["imageBase64"] = image_data_url
        r = await self._client().post(
            f"{self.base_url}/session/{session_id}/prompt",
            json=payload,
            timeout=15.0,
        )
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            raise RuntimeError(f"DSH prompt failed: {data.get('error') or r.status_code}")
        return data

    async def session_exists(self, session_id: str) -> bool:
        """True when the bridge still holds this session (i.e. `dsh web` was not restarted)."""
        try:
            r = await self._client().get(f"{self.base_url}/session/{session_id}/subagents", timeout=4.0)
            return r.status_code == 200
        except Exception as exc:
            log.debug("DSH session probe failed for %s: %s", session_id, exc)
            return False

    async def cancel(self, session_id: str, *, keep_inbox: bool = False) -> None:
        try:
            await self._client().post(
                f"{self.base_url}/session/{session_id}/cancel",
                json={"keepInbox": keep_inbox},
                timeout=4.0,
            )
        except Exception as exc:
            log.debug("DSH cancel failed for %s: %s", session_id, exc)

    async def list_subagents(self, session_id: str) -> list[dict[str, Any]]:
        try:
            r = await self._client().get(f"{self.base_url}/session/{session_id}/subagents", timeout=5.0)
            if r.status_code == 200:
                data = r.json()
                return list(data.get("subagents") or [])
        except Exception:
            pass
        return []

    async def interrupt_subagent(self, session_id: str, child_id: str) -> dict[str, Any]:
        r = await self._client().post(
            f"{self.base_url}/session/{session_id}/subagent/interrupt",
            json={"childId": child_id},
            timeout=6.0,
        )
        return r.json()

    async def message_subagent(self, session_id: str, child_id: str, text: str) -> dict[str, Any]:
        r = await self._client().post(
            f"{self.base_url}/session/{session_id}/subagent/message",
            json={"childId": child_id, "text": text},
            timeout=10.0,
        )
        data = r.json()
        if r.status_code >= 400 or not data.get("ok"):
            raise RuntimeError(f"DSH subagent message failed: {data.get('error') or r.status_code}")
        return data

    async def dispose_session(self, session_id: str) -> None:
        try:
            await self._client().post(f"{self.base_url}/session/{session_id}/dispose", json={}, timeout=5.0)
        except Exception:
            pass

    async def close(self) -> None:
        if self._http is not None and not self._http.is_closed:
            try:
                await self._http.aclose()
            except Exception:
                pass
        self._http = None

    async def stream_events(
        self,
        session_id: str,
        stop_event: asyncio.Event,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield parsed SSE events from `GET /voice-bridge/session/:id/events`."""
        url = f"{self.base_url}/session/{session_id}/events"
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0)) as sse_client:
            async with sse_client.stream("GET", url, headers={"Accept": "text/event-stream"}) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(f"DSH SSE HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')[:200]}")
                async for line in resp.aiter_lines():
                    if stop_event.is_set():
                        return
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if not raw:
                        continue
                    try:
                        yield json.loads(raw)
                    except json.JSONDecodeError:
                        continue
