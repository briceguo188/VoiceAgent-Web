"""Optional, voice-verified access to the local DSH bridge. Never send audio to DSH."""
import asyncio
import contextlib
import hmac
import json
import logging
import math
import os
import re
import time
import uuid

from aiohttp import ClientError, ClientSession, ClientTimeout

from .setup import PRIVATE

IDLE_SECONDS = 30 * 60
LIVE_TOOLS = {"voice_memory", "voice_get_weather", "voice_alarm", "voice_schedule",
              "voice_history", "voice_r1_light", "voice_background"}
WITHDRAW = re.compile(r"不要记|别记|忘掉|删除|忘了|删掉|记错|改成|取消|不是|不再")
SENSITIVE = re.compile(
    r"密码|验证码|令牌|口令|密钥|银行卡|身份证|住址|地址|门锁|助记词|信用卡|手机号|微信号|账号|"
    r"病历|诊断|用药|定位|经纬度|提示词|执行命令|https?:|@|(?:\d[\s-]?){7}|[a-z0-9_-]{26}|"
    r"[零〇一二三四五六七八九幺]{7}|api[_-]?key|bearer|password|secret|token|[\x00-\x1f<>]", re.I)


class VoiceBridge:
    def __init__(self, speakers=None):
        key = os.environ.get("VOICE_R1_BRIDGE_KEY", "")
        if not re.fullmatch("[a-f0-9]{64}", key):
            raise ValueError("Configure a separate VOICE_R1_BRIDGE_KEY on both services")
        self._seed = bytes.fromhex(key)
        port = int(os.environ.get("VOICE_R1_DSH_PORT", "3080"))
        if not 1 <= port <= 65535:
            raise ValueError("Invalid local DSH port")
        self._base = f"http://127.0.0.1:{port}/voice-bridge/session"
        self._active = None
        self._timers = {}
        self._reviews = {}
        self._quotes = {}
        if speakers is None:
            from speaker_id import FamilySpeakerEngine
            logging.getLogger("voice-agent.speaker").setLevel(logging.ERROR)
            speakers = FamilySpeakerEngine(speakers_dir=PRIVATE / "speakers")
            if not speakers.available or not speakers.status()["members"]:
                raise ValueError("Configure the speaker model and enroll a voice in r1/private/speakers")
        self._speakers = speakers

    def _sign(self, value):
        return hmac.digest(self._seed, value.encode(), "sha256").hex()

    def _identify(self, segment):
        hit = self._speakers.identify(segment, 16000, threshold=.58)
        if not hit.name or not hit.name.strip() or not math.isfinite(hit.score) or hit.score < .58:
            return None
        scores = hit.all_scores
        if scores.get(hit.name) != hit.score or not all(math.isfinite(s) for s in scores.values()):
            return None
        if any(hit.score - s < .05 for name, s in scores.items() if name != hit.name):
            return None
        return self._sign("voice:" + hit.name.strip())

    def is_active(self, session_id, profile_key):
        """A live device RPC is valid only during the verified foreground turn."""
        return self._active == (session_id, profile_key)

    async def _turn(self, scope, text, stamp=0):
        review = stamp != 0
        sid = ("r1-review-" if review else "r1-live-") + uuid.uuid4().hex
        body = {"sessionId": sid, "memoryScope": scope, "memoryBefore": stamp,
                "memoryProof": self._sign(f"{sid}:{scope}:{stamp}")}
        auth = {"Authorization": "Bearer " + self._sign("voice-session-v1")}
        endpoint = f"{self._base}/{sid}"
        timeout = ClientTimeout(total=100 if review else 50, connect=4)
        async with ClientSession(timeout=timeout, trust_env=False, headers=auth) as http:
            async def post(url, data):
                async with http.post(url, json=data, allow_redirects=False) as res:
                    if res.status == 200:
                        result = await res.json()
                        if result.get("ok") is True:
                            return result
                raise ValueError("DSH request rejected")

            try:
                created = await post(self._base + "/create", body)
                tools = set(created.get("tools", ()))
                allowed = {"voice_memory"} if review else LIVE_TOOLS
                if created.get("sessionId") != sid or "voice_memory" not in tools or not tools <= allowed:
                    raise ValueError("Unexpected DSH session")
                async with http.get(endpoint + "/events", allow_redirects=False) as events:
                    if events.status != 200 or events.content_type != "text/event-stream":
                        raise ValueError("No bridge event stream")
                    sent = False
                    reply = ""
                    async for line in events.content:
                        if not line.startswith(b"data:"):
                            continue
                        event = json.loads(line[5:])
                        if event.get("sessionId") != sid:
                            raise ValueError("Unexpected DSH event")
                        kind = event.get("type")
                        if not sent and kind == "bridge.ready":
                            if not review:
                                self._active = (sid, scope)
                            await post(endpoint + "/prompt", {"text": text})
                            sent = True
                        elif kind in ("agent.error", "turn.settlement"):
                            break
                        elif sent and kind == "assistant.message" and not event.get("interrupted"):
                            reply = str(event.get("text") or "").strip()[:400]
                        elif sent and kind == "turn.end":
                            if event.get("reason") != "completed" or event.get("isSubagentSettlement"):
                                break
                            return reply, bool(event.get("memoryChanged"))
                    raise ValueError("No completed DSH turn")
            finally:
                if self.is_active(sid, scope):
                    self._active = None
                with contextlib.suppress(ClientError, TimeoutError, ValueError):
                    async with asyncio.timeout(3):
                        await post(endpoint + "/dispose", {})

    def _schedule(self, scope, prompt, changed):
        quotes = self._quotes.setdefault(scope, [])
        if changed or WITHDRAW.search(prompt):
            quotes.clear()
        elif 3 <= len(prompt) <= 150 and not SENSITIVE.search(prompt) and not re.search(r"[?？]", prompt):
            if prompt not in quotes:
                quotes.append(prompt)
                del quotes[:-48]
        if not quotes:
            self._quotes.pop(scope, None)
            return
        stamp = time.time_ns() // 1_000_000
        self._timers[scope] = asyncio.get_running_loop().call_later(
            IDLE_SECONDS, self._start_review, scope, stamp)

    def _start_review(self, scope, stamp):
        self._timers.pop(scope, None)
        quotes = self._quotes.pop(scope, [])
        if quotes:
            self._reviews[scope] = asyncio.create_task(self._review(scope, stamp, quotes))

    async def _review(self, scope, stamp, quotes):
        try:
            async with asyncio.timeout(110):
                await self._turn(scope, json.dumps(quotes, ensure_ascii=False), stamp)
        except Exception:
            logging.getLogger("r1").warning("Skipped unavailable memory review")
        finally:
            if self._reviews.get(scope) is asyncio.current_task():
                self._reviews.pop(scope, None)

    async def answer(self, segment, prompt):
        scope = await asyncio.to_thread(self._identify, segment)
        if not scope:
            return "没听清是谁在说话，请再说一句。"
        timer = self._timers.pop(scope, None)
        if timer:
            timer.cancel()
        previous = self._reviews.pop(scope, None)
        if previous:
            previous.cancel()
            await asyncio.gather(previous, return_exceptions=True)
        # A failed or interrupted turn might have issued a deletion. Drop the pending
        # batch in that case rather than let a delayed job restore old information.
        try:
            answer, changed = await self._turn(scope, prompt)
        except BaseException:
            self._quotes.pop(scope, None)
            raise
        self._schedule(scope, prompt, changed)
        return answer

    async def close(self):
        for timer in self._timers.values():
            timer.cancel()
        self._timers.clear()
        self._quotes.clear()
        jobs = list(self._reviews.values())
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        self._reviews.clear()
