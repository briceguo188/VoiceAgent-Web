"""Cover boundary and acknowledged device playback tests; no live users or providers."""
import asyncio
import io
import json
import unittest
import wave
from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, quote, urlsplit
from types import SimpleNamespace

import httpx
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import music_bridge
import xiaozhi_adapter as bridge
from xiaozhi_art import ART_MAX, MusicArt, _thumbnail


def track(album="fixture"):
    source = quote("https://p1.music.126.net/"+album+".png", safe="")
    return {"provider":"netease","id":album,"title":"测试曲目","artist":"测试歌手",
            "duration_sec":20,"cover_url":"/api/music/cover-proxy?url="+source}


def png(size=(430,270)):
    out=io.BytesIO()
    Image.new("RGBA",size,(35,145,121,255)).save(out,"PNG")
    return out.getvalue()


def device_runtime():
    return SimpleNamespace(
        settings={"vad_threshold": 0.5, "vad_silence_s": 0.5},
        asr=SimpleNamespace(create_vad=lambda **_: SimpleNamespace(reset=lambda: None)),
        attached_sessions=set(), ensure_housekeeping=lambda: None,
        ensure_active_conversation=AsyncMock(return_value=None),
    )


class MusicMediaTests(unittest.IsolatedAsyncioTestCase):
    async def test_art_route_scaling_auth_missing_and_cache(self):
        store=MusicArt()
        fetch=AsyncMock(return_value=png())
        with patch.object(bridge,"load_or_create_token",return_value="art-test"), \
             patch.object(bridge,"_MUSIC_ART",store), patch("xiaozhi_art._read_cover",fetch):
            async with TestClient(TestServer(bridge.create_xiaozhi_app(object()))) as client:
                t=bridge._attach_music_art(track())
                self.assertTrue(t["art_url"].endswith(".jpg"))
                self.assertEqual((await client.get(t["art_url"])).status,401)
                auth={"Authorization":"Bearer art-test"}
                for _ in range(2):
                    r=await client.get(t["art_url"],headers=auth)
                    self.assertEqual(r.status,200)
                    self.assertEqual(r.content_type,"image/jpeg")
                    body=await r.read()
                    self.assertLessEqual(len(body),ART_MAX)
                    with Image.open(io.BytesIO(body)) as thumb:
                        self.assertEqual(thumb.size,(128,128))
                        self.assertEqual(thumb.format,"JPEG")
                        self.assertFalse(thumb.info.get("progressive"))
                fetch.assert_awaited_once()
                missing="/xiaozhi/music/art/"+"0"*24+".jpg"
                self.assertEqual((await client.get(missing,headers=auth)).status,404)
                for tr in [{"cover_url":"https://example.test/cover.png"},
                           {"cover_url":"/api/music/cover-proxy?url="+quote("https://example.test/cover.png",safe="")},
                           {"cover_url":"/api/music/local/cover?path=other","provider":"local","id":"not-that-path"}]:
                    self.assertEqual(bridge._attach_music_art(tr)["art_url"],"")
                self.assertIsNone(_thumbnail(png((3073,1))))

    async def test_device_round_trip_and_stale_track(self):
        s=object.__new__(bridge.XiaoZhiSession)
        s.simulator=False
        s.peer_ip="127.0.0.1"
        s._music_version=2
        s._music_absolute_time=False
        s._music_pending=None
        s._music_player_id=""
        s._music_lyrics_task=None
        s._tts_open=False
        s._out_q=asyncio.Queue()
        messages=[]
        class Wire:
            closed = False
            async def send_str(self,data):
                messages.append(json.loads(data))
        s.ws=Wire()
        s.device_id="music-test"
        hold=asyncio.Event()
        async def lyrics(provider,id,*args):
            if id=="first": await hold.wait()
            return [{"start_ms":1400,"text":"同步歌词测试"}]
        with patch.object(bridge,"_MUSIC_ART",MusicArt()), patch.object(bridge,"_fetch_lyric_subtitles",lyrics), \
            patch.object(bridge,"load_or_create_token",return_value="fixture"), patch.object(bridge,"_local_ip",return_value="127.0.0.1"):
            await s._on_music_play({"tracks":[track("first"),track("second")]})
            self.assertEqual(messages[0]["state"],"play")
            id1=messages[0]["music"]["player_id"]
            self.assertTrue(messages[0]["music"]["cover_id"])
            self.assertEqual(messages[0]["subtitles"],[])
            await asyncio.sleep(0)  # Let old lyrics block; the next track must supersede it.
            await s._on_music_control({"action":"pause"})
            self.assertEqual(messages[-1],{"type":"music","state":"pause","player_id":id1})
            self.assertEqual(s._music_state,"loading")
            await s.on_music_status({"player_id":id1,"state":"paused","position_ms":1830})
            self.assertEqual((s._music_state,s._music_position_ms),("paused",1830))
            await s._on_music_control({"action":"play"})
            self.assertEqual(messages[-1]["state"],"resume")
            await s.on_music_status({"player_id":id1,"state":"playing","position_ms":1830})
            self.assertEqual((s._music_state,s._music_position_ms),("playing",1830))
            await s._on_music_control({"action":"next"})
            id2=messages[-1]["music"]["player_id"]
            self.assertNotEqual(id1,id2)
            await s.on_music_status({"player_id":id1,"state":"ended","position_ms":1830})
            self.assertEqual(s._music_player_id,id2)
            hold.set()
            await s._music_lyrics_task
            self.assertEqual(messages[-1],{"type":"music","state":"lyrics","player_id":id2,
                                           "subtitles":[{"start_ms":1400,"text":"同步歌词测试"}]})
            self.assertFalse(any(m.get("state")=="lyrics" and m.get("player_id")==id1 for m in messages))


    async def test_real_websocket_sends_async_lyrics_after_play(self):
        """Use the mounted WebSocket and HTTP entry points with no real hardware or provider."""
        rt=device_runtime()
        auth={"Authorization":"Bearer art-test"}
        expected=[{"start_ms":1400,"text":"合成测试歌词"}]
        with patch.object(bridge,"load_or_create_token",return_value="art-test"), \
             patch.object(bridge,"load_allowed_devices",return_value={"wire-fixture"}), \
             patch.object(bridge,"_MUSIC_ART",MusicArt()), \
             patch.object(bridge,"_fetch_lyric_subtitles",AsyncMock(return_value=expected)), \
             patch("music_bridge.resolve_playable_tracks",AsyncMock(return_value={"ok":True,"tracks":[track()]})):
            async with TestClient(TestServer(bridge.create_xiaozhi_app(rt))) as client:
                async with client.ws_connect("/ws/xiaozhi",headers={**auth,"Device-Id":"wire-fixture"}) as ws:
                    await ws.send_json({"type":"hello","version":1,"features":{"music_ui":True},
                                        "audio_params":{"format":"pcm","sample_rate":16000}})
                    self.assertEqual((await ws.receive_json(timeout=3))["type"],"hello")
                    result=await client.post("/api/xiaozhi/music/play", headers=auth,
                                             json={"device_id":"wire-fixture","query":"测试"})
                    self.assertEqual((await result.json())["devices"],1)
                    play=await ws.receive_json(timeout=3)
                    lyric=await ws.receive_json(timeout=3)
                    self.assertEqual(play["state"],"play")
                    self.assertEqual(len(play["music"]["cover_id"]),24)
                    self.assertEqual(lyric,{"type":"music","state":"lyrics",
                        "player_id":play["music"]["player_id"],"subtitles":expected})

    async def test_music_deferred_during_active_turn_and_flushed_after_tts_or_silent_turn(self):
        s=object.__new__(bridge.XiaoZhiSession)
        s.simulator=False
        s.peer_ip="127.0.0.1"
        s._music_version=2
        s._music_absolute_time=False
        s._music_pending=None
        s._music_player_id=""
        s._music_lyrics_task=None
        s._tts_open=False
        s._out_q=asyncio.Queue()
        s.fg_busy=True
        s.active_turn=SimpleNamespace(done=False)
        s._active_tts_task=None
        s.turn_gen=1
        s.emotion="neutral"
        s.stats={"rx_frames":0,"tx_frames":0,"rx_bytes":0,"tx_bytes":0,"tts_sessions":0}
        s._subs=[]
        s._pump_sent=0
        s._pump_next=0.0
        s.frame_ms=60
        s.proto_version=1
        messages=[]
        class Wire:
            closed=False
            async def send_str(self,data):
                messages.append(json.loads(data))
            async def send_bytes(self,data):
                pass
        s.ws=Wire()
        s.device_id="defer-test"
        with patch.object(bridge,"_MUSIC_ART",MusicArt()), \
             patch.object(bridge,"_fetch_lyric_subtitles",AsyncMock(return_value=[])), \
             patch.object(bridge,"load_or_create_token",return_value="fixture"), \
             patch.object(bridge,"_local_ip",return_value="127.0.0.1"):
            # Tool emits music.play BEFORE TTS starts while foreground turn is still busy.
            await s._on_music_play({"tracks":[track("sleep")]})
            self.assertEqual(messages,[])
            self.assertIsNotNone(s._music_pending)
            # Silent turn finishes without TTS: on_turn_audio_idle must still launch music.
            s.fg_busy=False
            s.active_turn=None
            await s.on_turn_audio_idle()
            await asyncio.sleep(0.05)
            self.assertTrue(any(m.get("type")=="music" and m.get("state")=="play" for m in messages))
            if s._music_lyrics_task:
                await s._music_lyrics_task

    async def test_emotion_cache_resets_on_listen_start(self):
        s=object.__new__(bridge.XiaoZhiSession)
        s.device_id="emo-test"
        s.call_active=False
        s._music_stopped_at=None
        s.vad=SimpleNamespace(reset=lambda:None)
        s.emotion="happy"
        messages=[]
        class Wire:
            closed=False
            async def send_str(self,data):
                messages.append(json.loads(data))
        s.ws=Wire()
        await s.on_listen("start","auto","")
        self.assertEqual(s.emotion,"neutral")
        await s._set_emotion("happy")
        self.assertEqual(len(messages),1)
        self.assertEqual(messages[0]["emotion"],"happy")

    async def test_wake_then_resume_twice_and_repeat_the_selected_song(self):
        subtitles = [{"start_ms": 1000, "text": "已唱"}, {"start_ms": 7000, "text": "下一句"}]
        for absolute_time in (False, True):
            with self.subTest(absolute_time=absolute_time):
                ws = SimpleNamespace(closed=False, send_str=AsyncMock())
                s = bridge.XiaoZhiSession(ws, device_runtime(), up_format="pcm", down_format="pcm")
                self.addAsyncCleanup(s.close)
                s._music_version = 2
                s._music_absolute_time = absolute_time

                def last_message():
                    return json.loads(ws.send_str.await_args.args[0])

                with patch.object(bridge, "load_or_create_token", return_value="fixture"), \
                     patch.object(bridge, "_local_ip", return_value="127.0.0.1"), \
                     patch.object(bridge, "_fetch_lyric_subtitles", AsyncMock(return_value=subtitles)):
                    await s._on_music_play({"tracks": [track("chosen"), track("search-result")]})
                    for device_pos, expected in ((4800, 4800), (6000 if absolute_time else 1200, 6000)):
                        player_id = s._music_player_id
                        await s.on_music_status({"player_id": player_id, "state": "stopped",
                                                 "position_ms": device_pos, "interrupted": absolute_time})
                        await s.on_listen("detect", text="你好小智")
                        self.assertEqual((s._music_state, s._music_position_ms), ("interrupted", expected))
                        s.fg_busy = True
                        await s._on_music_control({"action": "play"})
                        self.assertEqual(s._music_player_id, "")
                        s.fg_busy = False
                        await s.on_turn_audio_idle()
                        resumed = last_message()
                        params = parse_qs(urlsplit(resumed["audio_url"]).query)
                        self.assertEqual(params["id"], ["chosen"])
                        self.assertEqual(params["start_ms"], [str(expected)])
                        self.assertEqual(resumed["music"].get("start_ms", 0), expected if absolute_time else 0)
                        await s._music_lyrics_task
                        self.assertEqual(last_message()["subtitles"], subtitles if absolute_time else [
                            {"start_ms": 0, "text": "已唱"}, {"start_ms": 7000 - expected, "text": "下一句"},
                        ])

                    await s.on_music_status({"player_id": s._music_player_id, "state": "ended", "position_ms": 20000})
                    params = parse_qs(urlsplit(last_message()["audio_url"]).query)
                    self.assertEqual(params["id"], ["chosen"])
                    self.assertNotIn("start_ms", params)
                    done_id = s._music_player_id
                    await s._on_music_control({"action": "stop"})
                    await s.on_music_status({"player_id": done_id, "state": "ended", "position_ms": 20000})
                    self.assertEqual(last_message(), {"type": "music", "state": "stop", "player_id": done_id})

    async def test_voice_playlist_pages_shuffle_and_skip_an_unavailable_song(self):
        calls = []

        def dsh_reply(request):
            calls.append((request.url.path, dict(request.url.params)))
            if request.url.path.endswith("/my-playlists"):
                return httpx.Response(200, json={"playlists": [{"id": "1", "name": "通勤"}]})
            if request.url.params.get("offset") == "0":
                return httpx.Response(200, json={"songs": [{"id": "a"}, {"id": "b"}],
                                                 "hasMore": True, "nextOffset": 2})
            return httpx.Response(200, json={"songs": [{"id": "a"}, {"id": "c"},
                                                       {"id": "blocked", "noCopyright": True}]})

        rt = device_runtime()
        rt.ensure_active_conversation.return_value = SimpleNamespace(needs_recap=False, is_active=False)
        ws = SimpleNamespace(closed=False, send_str=AsyncMock())
        s = bridge.XiaoZhiSession(ws, rt, up_format="pcm", down_format="pcm")
        self.addAsyncCleanup(s.close)
        s._music_version = 2
        async with httpx.AsyncClient(transport=httpx.MockTransport(dsh_reply)) as client:
            with patch.object(music_bridge, "_get_http", return_value=client), \
                 patch.object(bridge, "load_or_create_token", return_value="fixture"), \
                 patch.object(bridge, "_local_ip", return_value="127.0.0.1"), \
                 patch.object(bridge, "_fetch_lyric_subtitles", AsyncMock(return_value=[])), \
                 patch.object(bridge.random, "shuffle", side_effect=list.reverse), \
                 patch.object(bridge.random, "randrange", return_value=1), \
                 patch.object(s, "_record"), patch.object(s, "_run_fast_local_reply", new_callable=AsyncMock) as reply:
                await s.start_user_turn(user_text="随机播放我在QQ音乐上的歌单《通勤》")
                await s.active_fast_task
                self.assertEqual(reply.await_args.kwargs["reply_text"], "好，随机播放歌单「通勤」。")
                s.fg_busy = False
                await s.on_turn_audio_idle()

                def playing_track():
                    message = json.loads(ws.send_str.await_args.args[0])
                    return parse_qs(urlsplit(message["audio_url"]).query)["id"][0]

                first_round = []
                for _ in range(3):
                    first_round.append(playing_track())
                    await s.on_music_status({"player_id": s._music_player_id, "state": "ended"})
                self.assertEqual(first_round, ["c", "b", "a"])
                self.assertNotEqual(playing_track(), first_round[-1])
                failed = playing_track()
                await s.on_music_status({"player_id": s._music_player_id, "state": "error"})
                self.assertNotEqual(playing_track(), failed)
                self.assertNotIn(failed, [row["id"] for row in s._music_tracks])
        self.assertEqual([params["offset"] for path, params in calls if path.endswith("/playlist-songs")], ["0", "2"])
        self.assertEqual({params["provider"] for _, params in calls}, {"qq"})

    async def test_interrupted_music_survives_reopening_the_device_connection(self):
        rt = device_runtime()
        auth = {"Authorization": "Bearer fixture", "Device-Id": "wire-test", "Client-Id": "same-client"}
        hello = {"type": "hello", "features": {"music_ui": True, "music_seek": True},
                 "audio_params": {"format": "pcm"}}
        with patch.object(bridge, "load_or_create_token", return_value="fixture"), \
             patch.object(bridge, "load_allowed_devices", return_value={"wire-test"}), \
             patch.object(bridge, "_fetch_lyric_subtitles", AsyncMock(return_value=[])):
            async with TestClient(TestServer(bridge.create_xiaozhi_app(rt))) as client:
                async with client.ws_connect("/ws/xiaozhi", headers=auth) as ws:
                    await ws.send_json(hello)
                    self.assertEqual((await ws.receive_json(timeout=3))["type"], "hello")
                    session = next(iter(rt.attached_sessions))
                    await session._on_music_play({"tracks": [track("reconnect")]})
                    play = await ws.receive_json(timeout=3)
                    await ws.send_json({"type": "music.status", "player_id": play["music"]["player_id"],
                                        "state": "stopped", "interrupted": True, "position_ms": 5100})
                    await ws.send_json({"type": "mcp", "payload": {"jsonrpc": "2.0", "method": "ping", "id": 1}})
                    while (await ws.receive_json(timeout=3))["type"] != "mcp":
                        pass
                async with client.ws_connect("/ws/xiaozhi", headers=auth) as ws:
                    await ws.send_json(hello)
                    self.assertEqual((await ws.receive_json(timeout=3))["type"], "hello")
                    session = next(iter(rt.attached_sessions))
                    await session._on_music_control({"action": "resume"})
                    self.assertEqual((await ws.receive_json(timeout=3))["music"]["start_ms"], 5100)

    @unittest.skipUnless(bridge.FFMPEG_BIN, "FFmpeg is required for the media seek regression")
    async def test_http_resume_audio_starts_at_requested_timestamp_with_or_without_cache(self):
        rate = bridge.MUSIC_SAMPLE_RATE
        time_axis = np.arange(rate * 2) / rate
        samples = np.concatenate([np.sin(2 * np.pi * hz * time_axis) for hz in (440, 880)])
        wav = io.BytesIO()
        with wave.open(wav, "wb") as writer:
            writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            writer.writeframes((12000 * samples).astype("<i2").tobytes())
        requests = []

        async def upstream(request):
            requests.append(request.query["path"])
            return web.Response(body=wav.getvalue(), content_type="audio/wav")

        source = web.Application()
        source.router.add_get("/stream", upstream)
        async with TestServer(source) as dsh, TestClient(TestServer(bridge.create_xiaozhi_app(object()))) as client:
            with patch.object(bridge, "DSH_MUSIC_BASE", str(dsh.make_url("/").origin())), \
                 patch.object(bridge, "_MUSIC_CACHE", {}):
                auth = {"Authorization": "Bearer " + client.app["xz_token"]}
                url = "/xiaozhi/music/stream?provider=local&id="
                full = await (await client.get(url + "cached", headers=auth)).read()
                for track_id in ("cached", "uncached"):
                    response = await client.get(url + track_id + "&start_ms=2250", headers=auth)
                    proc = await asyncio.create_subprocess_exec(
                        bridge.FFMPEG_BIN, "-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1",
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    )
                    pcm, _ = await proc.communicate(await response.read())
                    self.assertEqual(proc.returncode, 0)
                    decoded = np.frombuffer(pcm, dtype="<i2")
                    self.assertAlmostEqual(len(decoded) / 48000, 1.75, delta=0.06)
                    peak = np.argmax(np.abs(np.fft.rfft(decoded[:12000]))) * 4
                    self.assertAlmostEqual(peak, 880, delta=4)
                self.assertEqual(await (await client.get(url + "cached", headers=auth)).read(), full)
                self.assertEqual(requests, ["cached", "uncached"])
                self.assertEqual((await client.get(url + "cached&start_ms=-1", headers=auth)).status, 400)
