import asyncio
import unittest
from types import SimpleNamespace
from r1.ring import handle_light, describe, light_result, light_ready, UNKNOWN, UNSUPPORTED
from r1.gateway import Session


class RingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sent = []
        self.ws = SimpleNamespace(closed=False, send_json=self.send)
        self.s = Session(self.ws, None)

    async def send(self, packet):
        self.sent.append(packet)
        await self.s.command(dict(type="light.result", request_id="not-my-request", status="unsupported"))
        reply = dict(type="light.result", request_id=packet["request_id"],
                     status="policy" if packet["action"] == "get" else "submitted",
                     mode="off" if packet["action"] == "off" else "auto",
                     quiet_start="22:00", quiet_end="08:00", quiet=True, target_on=False)
        await self.s.command(reply)
        await self.s.command(reply)

    async def test_protocol(self):
        await self.s.command(dict(type="light.ready", version=1, supported=True))
        self.assertIn("夜间关闭", await handle_light(self.s, {"action":"on"}))
        self.assertIn("持续关闭", await handle_light(self.s, {"action":"off"}))
        self.assertIn("当前彩灯策略", await handle_light(self.s, {"action":"get"}))
        self.assertIn("已提交", await handle_light(self.s, {"action":"auto"}))
        self.assertEqual(4, len(set(p["request_id"] for p in self.sent)))
        self.assertTrue(all(p["type"] == "light.request" for p in self.sent))
        self.assertFalse(self.s._light_pending)

    async def test_client_and_arguments(self):
        self.assertEqual(UNSUPPORTED, await handle_light(self.s, {"action":"on"}))
        for version, support in [(True, True), (1, "yes"), (2, True), (1, False)]:
            light_ready(self.s, {"version":version, "supported":support})
            self.assertEqual(UNSUPPORTED, await handle_light(self.s, {"action":"on"}))
        light_ready(self.s, {"version":1, "supported":True})
        for args in (None, [], {"action": "off", "id":"other"}, {"action":"set"},
                     {"action":"configure", "quiet_start":"20:00", "quiet_end":"20:00"},
                     {"action":"configure", "quiet_start":"08:00", "quiet_end":"24:00"}):
            self.assertIn("参数有误", await handle_light(self.s,args))
        self.assertFalse(self.sent)

    async def test_no_false_success(self):
        self.assertEqual(UNKNOWN, describe({"action":"on"}, {"status":"submitted",
            "mode":"auto", "quiet_start":"22:00","quiet_end":"08:00","quiet":True,"target_on":True}))
        self.assertEqual(UNSUPPORTED, describe({"action":"off"}, {"status":"unsupported"}))
        light_ready(self.s, {"version":1, "supported":True})
        self.ws.send_json = lambda packet: asyncio.sleep(20)
        task = asyncio.create_task(handle_light(self.s, {"action":"off"}))
        await asyncio.sleep(0)
        self.assertIn("重复", await handle_light(self.s, {"action":"off"}))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.s._light_pending)
        light_result(self.s, {"request_id": []})
