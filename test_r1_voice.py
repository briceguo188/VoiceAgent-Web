"""Synthetic DSH and speaker matches only; no model or household data."""
import asyncio
import hmac
import json
import os
import secrets
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web

from r1.voice import IDLE_SECONDS, VoiceBridge


class VoiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.speakers = Mock()
        self.speakers.identify.return_value = SimpleNamespace(
            name="one", score=.8, all_scores={"one": .8, "two": .42})
        self.seed = secrets.token_bytes(32)
        with patch.dict(os.environ, VOICE_R1_BRIDGE_KEY=self.seed.hex(), VOICE_R1_DSH_PORT="3080"):
            self.voice = VoiceBridge(self.speakers)
        self.addAsyncCleanup(self.voice.close)

    async def test_unverified_or_ambiguous_never_sends_text(self):
        self.voice._turn = AsyncMock()
        for name, score, other in ((None, .7, .5), ("one", .55, .5), ("one", .8, .78),
                                   ("one", .8, float("nan")), ("one", float("inf"), .1)):
            self.speakers.identify.return_value = SimpleNamespace(
                name=name, score=score, all_scores={"one": score, "two": other})
            self.assertIn("再说一句", await self.voice.answer(None, "我是谁"))
        self.voice._turn.assert_not_awaited()
        self.assertEqual(self.voice._timers, {})

    async def test_idle_reset_filter_one_shot_and_withdrawal(self):
        self.assertEqual(IDLE_SECONDS, 1800)
        self.voice._turn = mock = AsyncMock(return_value=("ok", False))
        await self.voice.answer(None, "我喜欢橙子")
        scope, = self.voice._timers
        old = self.voice._timers[scope]
        await self.voice.answer(None, "我的验证码是多少")
        self.assertTrue(old.cancelled())
        self.assertAlmostEqual(self.voice._timers[scope].when() - asyncio.get_running_loop().time(), 1800, delta=2)
        self.assertEqual(mock.await_count, 2)
        self.voice._timers[scope].cancel()
        self.voice._start_review(scope, 123)
        job = self.voice._reviews[scope]
        self.voice._start_review(scope, 123)
        await job
        self.assertEqual(mock.await_count, 3)
        key, text, stamp = mock.await_args.args
        self.assertEqual((key, json.loads(text), stamp), (scope, ["我喜欢橙子"], 123))
        self.assertFalse(self.voice._reviews)
        for withdrawal, changed in (("请忘掉水果", False), ("更正为梨", True)):
            mock.return_value = ("ok", False)
            await self.voice.answer(None, "我喜欢橙子")
            mock.return_value = ("ok", changed)
            await self.voice.answer(None, withdrawal)
            self.assertFalse(self.voice._timers)
            self.assertFalse(self.voice._quotes)

    async def test_loopback_lease_scope_and_no_review_control(self):
        app = web.Application()
        current = {}
        seen = []

        def sign(s):
            return hmac.digest(self.seed, s.encode(), "sha256").hex()

        async def route(request):
            self.assertEqual(request.headers["Authorization"], "Bearer " + sign("voice-session-v1"))
            action = request.match_info["action"]
            seen.append(action)
            if action == "create":
                body = await request.json()
                sid = body["sessionId"]
                scope = body["memoryScope"]
                self.assertEqual(scope, sign("voice:one"))
                expected = sign(f"{sid}:{scope}:{body['memoryBefore']}")
                self.assertEqual(body["memoryProof"], expected)
                current.update(sid=sid, scope=scope, done=asyncio.Event())
                return web.json_response({"ok": True, "sessionId": sid, "tools": ["voice_memory"]})
            sid = current["sid"]
            self.assertEqual(request.match_info["sid"], sid)
            if action == "events":
                sse = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await sse.prepare(request)

                async def send(kind, **attrs):
                    event = {"sessionId": sid, "type": kind, **attrs}
                    await sse.write(("data: " + json.dumps(event) + "\n\n").encode())

                await send("bridge.ready")
                await current["done"].wait()
                await send("assistant.message", text="reply")
                await send("turn.end", reason="completed", memoryChanged=True)
                return sse
            if action == "prompt":
                self.assertEqual(self.voice.is_active(sid, current["scope"]), sid.startswith("r1-live-"))
                self.assertFalse(self.voice.is_active(sid, "a" * 64))
                current["done"].set()
            if action == "dispose":
                self.assertFalse(self.voice.is_active(sid, current["scope"]))
            return web.json_response({"ok": True})

        app.router.add_post("/voice-bridge/session/{action}", route)
        app.router.add_route("*", "/voice-bridge/session/{sid}/{action}", route)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        self.voice._base = f"http://127.0.0.1:{runner.addresses[0][1]}/voice-bridge/session"
        async with asyncio.timeout(5):
            self.assertEqual(await self.voice.answer(None, "记住我喜欢橙子"), "reply")
            self.assertFalse(self.voice._timers)
            await self.voice._turn(sign("voice:one"), '["喜欢橙子"]', 1)
        self.assertEqual(seen, ["create", "events", "prompt", "dispose"] * 2)


if __name__ == "__main__":
    unittest.main()
