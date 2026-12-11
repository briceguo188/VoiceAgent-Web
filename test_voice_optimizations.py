import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import asr_vad
import conversation_store
import jev_router
import music_bridge
import server
import tts_engine
import xiaozhi_adapter


class DummyWs:
    def __init__(self) -> None:
        self.closed = False
        self.close_args: tuple | None = None
        self.sent: list[dict] = []

    async def send_json(self, payload: dict) -> None:
        self.sent.append(payload)

    async def send_str(self, data: str) -> None:
        self.sent.append(json.loads(data))

    async def send_bytes(self, data: bytes) -> None:
        pass

    async def close(self, code: int = 1000, message: bytes = b"") -> None:
        self.closed = True
        self.close_args = (code, message)


class TestJevAndFastSkills(unittest.IsolatedAsyncioTestCase):
    def test_should_ignore_utterance_all_lengths(self) -> None:
        # Short noise / side-talk (<=10 chars): threshold 0.45 -> engaged <= 0.55 ignored
        self.assertTrue(
            jev_router.should_ignore_utterance(
                "那没有啊",
                jev_router.JevAnalysis(engaged_prob=0.54),
                ignore_threshold=0.45,
            )
        )
        self.assertFalse(
            jev_router.should_ignore_utterance(
                "把音量调到最大",
                jev_router.JevAnalysis(engaged_prob=0.96),
                ignore_threshold=0.45,
            )
        )
        # >10 chars NO LONGER bypassed: threshold = 0.45 + 0.10 = 0.55 -> engaged <= 0.45 ignored
        self.assertTrue(
            jev_router.should_ignore_utterance(
                "哎呦呦，你干嘛把下巴下面夹，哦哦哦",
                jev_router.JevAnalysis(engaged_prob=0.40),
                ignore_threshold=0.45,
            )
        )
        self.assertFalse(
            jev_router.should_ignore_utterance(
                "帮我播放一首轻音乐吧，我想放松一下",
                jev_router.JevAnalysis(engaged_prob=0.91),
                ignore_threshold=0.45,
            )
        )
        # Direct "小智" wake address gets extra safety margin (+0.25)
        self.assertFalse(
            jev_router.should_ignore_utterance(
                "小智，帮我查一下",
                jev_router.JevAnalysis(engaged_prob=0.40),
                ignore_threshold=0.45,
            )
        )

    async def test_exit_voice_fast_skill_with_jev(self) -> None:
        jev_ok = jev_router.JevAnalysis(engaged_prob=0.95, wav_b64="AAAA")

        with patch.object(jev_router, "jev_classify_exit_voice", AsyncMock(return_value=(True, 0.92))):
            for phrase in (
                "好了，你退下吧",
                "退下吧",
                "退出语音",
                "切回时钟界面",
                "回到时钟吧",
                "没事了，你先休息吧",
                "拜拜",
                "再见，小智",
                "先这样吧，不用了",
                "回去待机吧",
                "晚安，退下吧",
            ):
                res = await jev_router.try_exit_voice_fast_skill(phrase, jev=jev_ok)
                self.assertIsNotNone(res, f"Expected exit_voice for {phrase!r}")
                assert res is not None
                self.assertEqual(res.skill, "exit_voice")

            # Must NOT trigger on music/device/chat/questions/self-resting statements
            for neg in (
                "好的，暂停音乐吧",
                "把音乐关掉",
                "播放一首轻音乐",
                "把音量调到最大",
                "好的",
                "谢谢你",
                "忙完活了，终于可以休息了",
                "怎么退出语音界面",
                "时钟界面怎么显示天气的",
            ):
                res = await jev_router.try_exit_voice_fast_skill(neg, jev=jev_ok)
                self.assertIsNone(res, f"Unexpected exit_voice for {neg!r}")

        # Jev veto prevents exit when audio isn't an exit request
        with patch.object(jev_router, "jev_classify_exit_voice", AsyncMock(return_value=(False, 0.20))):
            self.assertIsNone(await jev_router.try_exit_voice_fast_skill("退下吧", jev=jev_ok))

        # Soft phrase without Jev audio (typed text) must not fire
        self.assertIsNone(await jev_router.try_exit_voice_fast_skill("不用了", jev=None))
        # Explicit command without Jev audio (typed text) still fires
        res_typed = await jev_router.try_exit_voice_fast_skill("切回时钟界面", jev=None)
        self.assertIsNotNone(res_typed)
        assert res_typed is not None
        self.assertIn("时钟", res_typed.reply)

    def test_music_control_fast_skill(self) -> None:
        cases = {
            "暂停": "pause",
            "好的，暂停音乐吧": "pause",
            "把白噪音关掉": "stop",
            "别放了": "stop",
            "不要放白噪音了": "stop",
            "继续播放": "play",
            "继续音乐": "play",
            "接着放刚才那首歌": "play",
            "继续播放刚才的音乐": "play",
            "下一首": "next",
            "切歌": "next",
            "上一首": "previous",
        }
        for txt, expected in cases.items():
            res = jev_router.try_music_control_fast_skill(txt)
            self.assertIsNotNone(res, f"Expected music control for {txt!r}")
            assert res is not None
            self.assertEqual(res.action["action"], expected)

        for neg in ("给我放一首歌吧", "把音量调到最大", "怎么暂停音乐", "暂停一下，顺便查下天气", "关"):
            self.assertIsNone(jev_router.try_music_control_fast_skill(neg), f"Unexpected match for {neg!r}")

    def test_device_control_parser(self) -> None:
        self.assertEqual(jev_router.parse_chinese_int_0_100("百分之八十五"), 85)
        self.assertEqual(jev_router.parse_chinese_int_0_100("一百"), 100)
        self.assertEqual(jev_router.parse_chinese_int_0_100("十"), 10)
        self.assertEqual(jev_router.parse_chinese_int_0_100("一半"), 50)
        self.assertEqual(jev_router.parse_chinese_int_0_100("0"), 0)

        self.assertEqual(
            jev_router.parse_device_control_command("把音量调到最大。"),
            {"target": "volume", "mode": "set", "value": 100},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("量调到百分之八十五吧。"),
            {"target": "volume", "mode": "set", "value": 85},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("大声一点"),
            {"target": "volume", "mode": "delta", "value": 15},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("声音小一点"),
            {"target": "volume", "mode": "delta", "value": -15},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("静音"),
            {"target": "volume", "mode": "set", "value": 0},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("屏幕调暗一点"),
            {"target": "brightness", "mode": "delta", "value": -20},
        )
        self.assertEqual(
            jev_router.parse_device_control_command("亮度调到30"),
            {"target": "brightness", "mode": "set", "value": 30},
        )
        for neg in ("现在音量是多少", "声音为什么这么小", "帮我看一下屏幕", "把音量调到最大，然后放首歌"):
            self.assertIsNone(jev_router.parse_device_control_command(neg), f"Unexpected match for {neg!r}")

    def test_noise_hallucination_filter(self) -> None:
        def _res(text: str, rms: float = 0.03, peak: float = 0.1, emo_raw: str = "JEV_Neutral(0.99)") -> asr_vad.AsrResult:
            return asr_vad.AsrResult(
                text=text, raw_text=text, emotion="平静", emotion_raw=emo_raw,
                language="zh", event="SPEECH", elapsed_ms=100, seg_sec=1.0, seg_rms=rms, seg_peak=peak,
            )

        for noise in ("咩？", "我。", "嗯嗯", "啊啊啊", "好了，好了，好了，好了。", "I", "Yeah"):
            self.assertTrue(server.VoiceSession._is_noise_hallucination(_res(noise)), f"Expected filter on {noise!r}")
        self.assertTrue(server.VoiceSession._is_noise_hallucination(_res("把音量调到最大", rms=0.003, peak=0.015)))
        for valid in ("暂停", "好的", "把音量调到最大", "北京天气怎么样"):
            self.assertFalse(server.VoiceSession._is_noise_hallucination(_res(valid)), f"Wrongly filtered {valid!r}")


class TestConcurrencyAndMultiClient(unittest.IsolatedAsyncioTestCase):
    def test_conversation_store_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = conversation_store.ConversationStore(directory=Path(tmp))
            conv = store.create()
            store.append_message(conv, "assistant", "音乐暂停了。", kind="foreground")
            store.append_message(conv, "assistant", "音乐暂停了。", kind="foreground")
            self.assertEqual(len(conv.messages), 1)
            store.append_message(conv, "user", "继续播放")
            self.assertEqual(len(conv.messages), 2)

    async def test_aniflive_lock_serializes_concurrent_streams(self) -> None:
        active = 0
        max_active = 0

        class FakeResp:
            status_code = 200
            headers = {"X-Sample-Rate": "24000"}

            async def __aenter__(self):
                nonlocal active, max_active
                active += 1
                max_active = max(max_active, active)
                await asyncio.sleep(0.03)
                return self

            async def __aexit__(self, *args):
                nonlocal active
                active -= 1

            async def aiter_bytes(self):
                yield b"\x00\x00" * 960
                await asyncio.sleep(0.02)

        class FakeClient:
            def stream(self, *args, **kwargs):
                return FakeResp()

        with patch.object(tts_engine, "_get_http", return_value=FakeClient()):
            async def _consume(txt: str) -> int:
                total = 0
                async for ch in tts_engine.stream_aniflive_pcm(txt):
                    total += len(ch)
                return total

            r1, r2 = await asyncio.gather(_consume("第一句"), _consume("第二句"))
            self.assertGreater(r1, 0)
            self.assertGreater(r2, 0)
            self.assertEqual(max_active, 1)

    async def test_dual_client_ownership_and_model_sync(self) -> None:
        dsh_mock = SimpleNamespace(
            session_exists=AsyncMock(return_value=True),
            select_model=AsyncMock(return_value={"ok": True}),
            stream_events=None,
        )
        rt = SimpleNamespace(
            settings={
                "llm_profile": "deepseek-official-flash",
                "reasoning_mode": "off",
                "vad_threshold": 0.58,
                "vad_silence_s": 0.55,
                "shadow_announce_mode": "auto_idle",
            },
            dsh=dsh_mock,
            attached_sessions=set(),
            last_prompt_session=None,
            ensure_active_conversation=AsyncMock(
                return_value=conversation_store.Conversation(
                    id="c1", created_ts=1.0, last_active_ts=1.0, dsh_session_id="voice-1", dsh_tools_count=59
                )
            ),
            conversations=SimpleNamespace(save=lambda c: None),
        )

        browser = object.__new__(server.VoiceSession)
        browser.ws = DummyWs()
        browser.rt = rt
        browser.call_active = False
        browser.dsh_session_id = None
        browser.dsh_preset = "voice-foreground"
        browser.dsh_tools_count = 0
        browser.dsh_session_lock = asyncio.Lock()
        browser.dsh_sse_task = None
        browser.dsh_sse_stop = asyncio.Event()
        browser.dsh_sse_ready = asyncio.Event()
        browser._last_weather_injected = ""

        hw = object.__new__(xiaozhi_adapter.XiaoZhiSession)
        hw.ws = DummyWs()
        hw.rt = rt
        hw.call_active = True
        hw.simulator = False

        rt.attached_sessions.update({browser, hw})
        rt.last_prompt_session = hw

        # Hardware owns audio; idle browser mirrors UI without competing for TTS/music
        self.assertTrue(hw._owns_dsh_audio_output(initiated_here=True))
        self.assertFalse(browser._owns_dsh_audio_output(initiated_here=False))
        # If browser initiates its own turn, it speaks
        self.assertTrue(browser._owns_dsh_audio_output(initiated_here=True))

        # Hardware suppresses unverified partial ASR
        self.assertFalse(hw._wants_partial_asr())
        await hw._on_input_partial({"text": "杂音"})
        self.assertEqual(hw.ws.sent, [])

        # Re-attaching to an existing DSH session syncs model selection to deepseek-official-flash
        async def _fake_event_loop(sid, stop_ev):
            browser.dsh_sse_ready.set()

        browser._dsh_event_loop = _fake_event_loop
        sid = await browser.ensure_dsh_session()
        self.assertEqual(sid, "voice-1")
        dsh_mock.select_model.assert_awaited_once_with(
            "voice-1",
            provider="deepseek-official",
            model="deepseek-flash",
            reasoning_effort="off",
        )

    async def test_xiaozhi_exit_closes_ws_after_tts_stop(self) -> None:
        ws = DummyWs()
        sess = object.__new__(xiaozhi_adapter.XiaoZhiSession)
        sess.ws = ws
        sess.device_id = "test-dev"
        sess.simulator = False
        sess.turn_gen = 1
        sess.fg_busy = False
        sess.active_turn = None
        sess._active_tts_task = None
        sess._tts_open = False
        sess._out_q = asyncio.Queue()
        sess._music_pending = None
        sess._music_stopped_at = None
        sess._exit_pending = True
        sess._exit_await_listen = True
        sess.call_active = True
        sess.bg_tasks = set()

        # Once firmware drains goodbye audio and sends listen.start, server schedules clean WS close
        await sess.on_listen("start", "auto", "")
        await asyncio.sleep(0.16)
        self.assertTrue(ws.closed)
        self.assertEqual(ws.close_args, (1000, b"goodbye"))
        self.assertFalse(sess._exit_pending)
        self.assertFalse(sess._exit_await_listen)

        # Wake-word detect cancels pending exit before close fires
        ws2 = DummyWs()
        sess.ws = ws2
        sess._exit_pending = True
        sess._exit_await_listen = True
        await sess.on_listen("detect", "auto", "你好小智")
        self.assertFalse(sess._exit_pending)
        self.assertFalse(sess._exit_await_listen)
        await sess._finish_exit_to_clock(gen=1, delay_s=0.01)
        self.assertFalse(ws2.closed)

    async def test_xiaozhi_realtime_barge_in_immediate_stop_and_exit(self) -> None:
        ws = DummyWs()
        sess = object.__new__(xiaozhi_adapter.XiaoZhiSession)
        sess.ws = ws
        sess.device_id = "test-dev"
        sess.simulator = False
        sess.turn_gen = 1
        sess.fg_busy = False
        sess.active_turn = None
        sess._active_tts_task = None
        sess._tts_open = True
        sess.is_speaking = False
        sess.play_stream_done = True
        sess.play_estimated_end_mono = 0.0
        sess._out_q = asyncio.Queue()
        sess._out_q.put_nowait((1, b"pkt", 1))
        sess._pcm_tail = bytearray(b"\x01\x02")
        sess._subs = [{"tag": 1}]
        sess._pump_sent = 3
        sess._pump_next = 1.0
        sess._music_pending = None
        sess._music_stopped_at = None
        sess._exit_pending = False
        sess._exit_await_listen = False
        sess._listen_mode = "auto"
        sess.emotion = "happy"
        sess.call_active = True
        sess.bg_tasks = set()
        sess.frame_ms = 60
        sess.proto_version = 1
        sess.stats = {"rx_frames": 0, "tx_frames": 0, "rx_bytes": 0, "tx_bytes": 0, "tts_sessions": 0}
        sess.arbiter_wakeup = asyncio.Event()
        sess.vad = SimpleNamespace(reset=lambda: None)

        # _tts_open keeps playback active for barge-in even if estimated end already elapsed
        self.assertTrue(sess._is_playback_active())

        # Server-side barge_in sends tts.stop with immediate=True and flushes queued audio
        await sess._on_speech_cancel({"reason": "barge_in"})
        self.assertFalse(sess._tts_open)
        self.assertTrue(sess._out_q.empty())
        sent_objs = [json.loads(s) if isinstance(s, str) else s for s in ws.sent]
        self.assertIn({"type": "tts", "state": "stop", "immediate": True}, sent_objs)

        # Realtime listening mode records mode="realtime" and closes cleanly on exit without awaiting listen.start
        ws.sent.clear()
        await sess.on_listen("start", "realtime", "")
        self.assertEqual(sess._listen_mode, "realtime")
        sess._tts_open = True
        sess._exit_pending = True
        sess.play_stream_done = True
        sess._out_q.put_nowait((1, None, -1))
        pump_task = asyncio.create_task(sess._out_pump())
        try:
            await asyncio.sleep(xiaozhi_adapter.TAIL_GUARD_S + 0.75)
        finally:
            pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
        self.assertTrue(ws.closed)
        self.assertEqual(ws.close_args, (1000, b"goodbye"))
        self.assertFalse(sess._exit_await_listen)
        sent_objs = [json.loads(s) if isinstance(s, str) else s for s in ws.sent]
        self.assertIn({"type": "tts", "state": "stop"}, sent_objs)


if __name__ == "__main__":
    unittest.main()
