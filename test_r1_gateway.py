"""Run from the repository root. No LAN, voice samples, vendor binaries or chat API needed."""
import asyncio
import logging
from pathlib import Path
import secrets
import ssl
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import aiohttp
from aiohttp import web
import numpy as np

from r1 import gateway, setup


class Detector:
    def __init__(self, speech):
        self.speech = speech

    def feed_pcm16(self, pcm):
        self.speech.received.append(pcm)
        return {"final_segments": [pcm]}


class FakeSpeech:
    def __init__(self):
        self.received = []
        self.hold = asyncio.Event()
        self.hold.set()

    def detector(self):
        return Detector(self)

    async def answer(self, segment):
        await self.hold.wait()
        return "sample"

    async def chunks(self, answer):
        yield bytes(1920)


class UnitTests(unittest.TestCase):
    def test_gain_and_int16_headroom(self):
        source = gateway.ArrayLevel()
        for value in (100, -32768, 32767, 0, -2222):
            buf = np.full(640, value, dtype="<i2").tobytes()
            out = np.frombuffer(source.process(buf), dtype="<i2")
            self.assertLessEqual(abs(int(out[0])), 29000)
            if value == 100:
                self.assertEqual(out[0], 404)
            if value == 0:
                self.assertFalse(out.any())

    def test_no_external_default_or_weak_credentials(self):
        for host in ("0.0.0.0", "203.0.113.1", "localhost", "::"):
            with self.assertRaises(ValueError):
                setup.validate_address(host)
        for secret in ("", "short", "g" * 64):
            with self.assertRaises(ValueError):
                gateway.application(secret)
        for url in ("http://example.org/v1", "https://user@example.org/x",
                    "https://example.org/?key=example", "file:///tmp", "http://localhost/v1"):
            with self.assertRaises(ValueError):
                gateway.Speech.endpoint(url)
        self.assertEqual(gateway.Speech.endpoint("http://127.0.0.1:9000/chat").port, 9000)

    def test_local_tts_ignores_proxy(self):
        import tts_engine
        with patch("tts_engine._shared_http", None), patch("tts_engine.httpx.AsyncClient") as new:
            tts_engine._get_http()
            self.assertIs(new.call_args.kwargs["trust_env"], False)

    def test_gateway_disables_request_line_logging(self):
        with patch("sys.argv", ["r1.gateway"]), patch.object(gateway, "configure",
                   return_value=(None, "127.0.0.1", 8445, None)), patch.object(web, "run_app") as run:
            gateway.main()
            self.assertIsNone(run.call_args.kwargs["access_log"])


class Loopback(unittest.IsolatedAsyncioTestCase):
    async def start(self, speech=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name) / "private"
        setup.initialize(folder, "127.0.0.1")
        with self.assertRaises(FileExistsError):
            setup.initialize(folder, "127.0.0.1")
        self.headers = {"Authorization": "Bearer " + (folder / "pair").read_text("ascii")}
        self.tls = ssl.create_default_context(cafile=str(folder / "gateway.pem"))
        app, host, _, server_tls = gateway.configure(folder, speech)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, host, 0, ssl_context=server_tls)
        await site.start()
        self.url = f"https://{host}:{runner.addresses[0][1]}/r1"
        self.client = aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=5))
        self.addAsyncCleanup(self.client.close)

    async def connect(self):
        ws = await self.client.ws_connect(self.url, headers=self.headers, ssl=self.tls)
        self.addAsyncCleanup(ws.close)
        return ws

    async def test_auth_and_diagnostics(self):
        await self.start()
        for path, headers in [
            ("", {}), ("", {"Authorization": "Bearer " + secrets.token_hex(32)}),
            ("?token=invalid", self.headers), ("", {**self.headers, "Origin": "https://example.org"}),
        ]:
            async with self.client.get(self.url + path, headers=headers, ssl=self.tls) as response:
                self.assertEqual(response.status, 401)
        ws = await self.connect()
        self.assertEqual(await ws.receive_json(timeout=3), {"type": "session.ready", "uplink": False})
        with self.assertRaises(aiohttp.WSServerHandshakeError) as conflict:
            await self.connect()
        self.assertEqual(conflict.exception.status, 409)
        await ws.send_json({"type": "wake", "turn": 1})
        self.assertEqual((await ws.receive_json(timeout=3))["type"], "awake")
        await ws.send_bytes(bytes(1280))
        await ws.send_json({"type": "wake", "turn": 2})
        self.assertEqual(await ws.receive_json(timeout=3), {"type": "awake", "turn": 2})

    async def test_no_plaintext_even_on_loopback(self):
        from aiohttp.test_utils import TestClient, TestServer
        token = secrets.token_hex(32)
        async with TestClient(TestServer(gateway.application(token))) as client:
            async with client.get("/r1", headers={"Authorization": "Bearer " + token}) as response:
                self.assertEqual(response.status, 401)

    async def test_live_audio_gate_interrupt_and_fallback(self):
        speech = FakeSpeech()
        speech.hold.clear()
        await self.start(speech)
        ws = await self.connect()
        self.assertTrue((await ws.receive_json(timeout=3))["uplink"])
        pcm = np.full(640, 100, dtype="<i2").tobytes()
        await ws.send_bytes(pcm)  # no wake
        await ws.send_json({"type": "text.send", "text": "ignored"})
        await ws.send_json({"type": "mic.status", "mode": "4mic-aec"})
        await ws.send_json({"type": "wake", "turn": 1})
        self.assertEqual((await ws.receive_json(timeout=3))["type"], "awake")
        await ws.send_bytes(b"x")
        await ws.send_bytes(pcm)
        self.assertEqual(await ws.receive_json(timeout=3), {"type": "turn.accepted", "turn": 1})
        await ws.send_bytes(pcm)  # one segment only
        await ws.send_json({"type": "mic.status", "mode": "sw-aec"})
        await ws.send_json({"type": "wake", "turn": 2})
        self.assertEqual(await ws.receive_json(timeout=3), {"type": "awake", "turn": 2})
        self.assertEqual(len(speech.received), 1)
        self.assertEqual(np.frombuffer(speech.received[0], dtype="<i2")[0], 404)
        speech.hold.set()
        await ws.send_json({"type": "sleep", "turn": 1})  # stale turn
        await ws.send_bytes(pcm)
        for kind in ("turn.accepted", "speech.start"):
            self.assertEqual(await ws.receive_json(timeout=3), {"type": kind, "turn": 2})
        self.assertEqual(await ws.receive_bytes(timeout=3), bytes(1920))
        self.assertEqual(await ws.receive_json(timeout=3), {"type": "speech.stream_done", "turn": 2})
        self.assertEqual(speech.received[1:], [pcm])

    async def test_time_and_sample_limits(self):
        speech = FakeSpeech()
        session = gateway.Session(None, speech)
        for until, remaining in ((0, 1280), (float("inf"), 100)):
            session.detector = speech.detector()
            session.until = until
            session.remaining = remaining
            await session.frame(bytes(1280))
            self.assertIsNone(session.detector)
        self.assertFalse(speech.received)

    async def test_original_web_and_esp32_do_not_log_query_or_referer(self):
        import server
        import xiaozhi_adapter as xz
        ready = asyncio.Event()
        runners, real = [], web.AppRunner

        def collect(app, **kwargs):
            runner = real(app, **kwargs)
            runners.append(runner)
            return runner

        async def test_route(request):
            return web.Response(text="ok")

        def make():
            app = web.Application()
            app.router.add_get("/", test_route)
            return app

        app = make()
        app["rt"] = SimpleNamespace(ensure_housekeeping=lambda: None, settings={},
                                    weather_settings_changed=asyncio.Event())

        async def no_weather(*args, **kwargs):
            ready.set()

        canary = secrets.token_hex(16)
        with patch.object(web, "AppRunner", side_effect=collect), \
                patch.object(xz, "XIAOZHI_HOST", "127.0.0.1"), patch.object(xz, "XIAOZHI_PORT", 0), \
                patch.object(xz, "create_xiaozhi_app", side_effect=lambda rt: make()), \
                patch.object(server, "prewarm_favorite_weathers", no_weather), \
                self.assertNoLogs("aiohttp.access", logging.INFO):
            task = asyncio.create_task(server._run_dual_servers(app, "127.0.0.1", 0, 0, None))
            try:
                await asyncio.wait_for(ready.wait(), timeout=5)
                self.assertEqual(len(runners), 2)
                async with aiohttp.ClientSession(trust_env=False) as client:
                    for runner in runners:
                        for host, port in runner.addresses:
                            url = f"http://{host}:{port}/?token={canary}"
                            async with client.get(url, headers={"Referer": url}) as response:
                                self.assertEqual(response.status, 200)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
