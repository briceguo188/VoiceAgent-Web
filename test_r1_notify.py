"""Loopback-only, synthetic controller and R1 sessions. No microphones or real TTS."""
import asyncio
import secrets
import time
import unittest
from types import SimpleNamespace

from aiohttp.test_utils import TestClient, TestServer
from r1.gateway import Session
from r1.notify import controller, key_for, notice


class NotificationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.frames = []
        self.done = asyncio.Event()
        self.s = Session(SimpleNamespace(closed=False, send_json=self.frame, send_bytes=self.frame),
                         SimpleNamespace(chunks=self.chunks, dsh=SimpleNamespace(
                             is_active=lambda sid, owner: (sid, owner) == ("active", "authorized"))))
        key = secrets.token_hex(32)
        self.headers = {"Host": "127.0.0.1:18746", "Authorization": "Bearer " + key_for(key)}
        self.client = TestClient(TestServer(controller(lambda: self.s, key), host="127.0.0.1"))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.args = dict(id=secrets.token_hex(6), label="起身活动", due=int(time.time() * 1000))

    async def frame(self, packet):
        self.frames.append(packet)
        if isinstance(packet, dict) and packet["type"] == "alarm.stream_done":
            self.done.set()

    async def chunks(self, label):
        if label == "提醒你，起身活动。":
            yield b"\0\0"

    async def post(self, kind, headers=None, **kwargs):
        response = await self.client.post("/control", headers=headers if headers is not None else self.headers,
                                          json={"kind": kind, **kwargs})
        await response.read()
        return response.status

    async def test_offline_client_then_paired_no_agent_no_new_turn(self):
        self.assertEqual(await self.post("announce", args=self.args), 409)
        await self.s.command({"type": "alarm.ready", "version": 1})
        self.assertEqual(await self.post("announce", args=self.args), 200)
        self.assertEqual(await self.post("announce", args=self.args), 409)
        pump = asyncio.create_task(self.s.announce_loop())
        try:
            await asyncio.wait_for(self.done.wait(), 2)
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
        self.assertEqual(self.frames, [{"type": "alarm.start", "turn": 0},
                                       b"\0\0", {"type": "alarm.stream_done", "turn": 0}])
        self.assertIsNone(self.s.detector)

    async def test_origin_auth_active_profile_and_expiry(self):
        for headers in ({}, {**self.headers, "Origin": "https://example.org"},
                        {**self.headers, "Host": "example.org"}):
            self.assertEqual(await self.post("announce", headers=headers, args=self.args), 401)
        self.assertEqual(await self.post("light", sessionId="active", profile="other", args={}), 403)
        self.assertEqual(await self.post("light", sessionId="active", profile="authorized",
                                         args={"action": "get"}), 200)
        self.assertEqual(await self.post("shell", args=self.args), 400)
        self.assertIsNone(notice(self.args, self.args["due"] + 90000))
        self.assertIsNone(notice({**self.args, "label": "<invalid>"}, self.args["due"]))
        self.assertFalse(self.frames)

