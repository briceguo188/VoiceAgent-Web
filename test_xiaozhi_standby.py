"""Offline, isolated tests for the real small-screen routes. Never contacts a board.
Run: .venv/Scripts/python -B -m unittest test_xiaozhi_standby -v
Set XIAOZHI_PREVIEW_DIR to save screenshots of the simulator with synthetic data.
"""
import asyncio
import base64
import json
import io
import wave

from PIL import Image, ImageDraw
from aiohttp import web
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import ClientSession
from aiohttp.test_utils import TestClient, TestServer

import jev_router as jev
import server as service
import xiaozhi_adapter as bridge


class StandbyTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def weather_sample(code=3):
        # Same units and representative overcast numbers as the Hangzhou upstream response.
        return {"current":{"weather_code":code,"temperature_2m":7.8,
                           "apparent_temperature":4.8,"relative_humidity_2m":76}}

    async def asyncSetUp(self):
        self.city = "测试城"
        self.key = "12.00,34.00"
        self.rt = SimpleNamespace(
            settings={"default_city": self.city, "favorite_cities": [self.city], "shadow_reasoning_effort": "max"},
            weather_settings_changed=asyncio.Event(),
        )
        self.raw = {self.key: (time.monotonic(), self.weather_sample(2))}
        for stub in (patch.object(bridge, "load_or_create_token", return_value="ui-test"),
                     patch.object(bridge, "load_allowed_devices", return_value={"simulator"}),
                     patch.dict(jev._favorite_coords_cache, {self.city: (12,34)}, clear=True),
                     patch.dict(jev._weather_raw_cache,self.raw,clear=True),
                     patch.dict(os.environ, {"XIAOZHI_NIGHT_END_HOUR":"7","XIAOZHI_TIMEZONE":"","XIAOZHI_UTC_OFFSET_MIN":"480"})):
            stub.start(); self.addCleanup(stub.stop)
        self.app=bridge.create_xiaozhi_app(self.rt)
        self.app.router.add_get("/media-fixture/audio.wav", self.fixture_audio)
        self.app.router.add_get("/media-fixture/cover.jpg", self.fixture_cover)
        self.app.router.add_get("/media-fixture/lyrics", self.fixture_lyrics)
        self.server=TestServer(self.app,host="127.0.0.1")
        self.client=TestClient(self.server)
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        port=patch.object(bridge,"XIAOZHI_PORT",self.server.port)
        port.start(); self.addCleanup(port.stop)

    async def fixture_audio(self,_):
        out=io.BytesIO()
        with wave.open(out,"wb") as wav:
            wav.setparams((1,2,8000,0,"NONE","not compressed"))
            wav.writeframes(bytes(8000*2*12))
        return web.Response(body=out.getvalue(),content_type="audio/wav")

    async def fixture_cover(self,_):
        im=Image.new("RGB",(128,128),"#163735")
        d=ImageDraw.Draw(im)
        d.ellipse((17,15,111,109),fill="#9fe7cf")
        d.polygon([(0,111),(42,52),(82,90),(108,56),(128,82),(128,128),(0,128)],fill="#264c50")
        d.polygon([(0,113),(21,84),(67,108),(101,79),(128,112),(128,128),(0,128)],fill="#497c76")
        d.ellipse((91,18,105,32),fill="#f4cea0")
        out=io.BytesIO();im.save(out,"JPEG")
        return web.Response(body=out.getvalue(),content_type="image/jpeg")

    async def fixture_lyrics(self,_):
        return web.json_response({"ok":True,"lines":[{"time_sec":0,"text":"月光落下，城市安静了"},
                                 {"time_sec":3,"text":"风把故事唱给你听"},{"time_sec":8,"text":"下一站是梦里"}]})

    async def test_device_ota_authenticated_poll(self):
        self.assertEqual((await self.client.get("/api/xiaozhi/standby")).status,401)
        r=await self.client.post("/xiaozhi/ota/",json={"application":{"version":"test"}},headers={"Device-Id":"simulator"})
        self.assertEqual(r.status,200); ota=await r.json()
        self.assertEqual(ota["firmware"]["url"],"")
        self.assertEqual(ota["websocket"]["standby_url"],str(self.server.make_url("/api/xiaozhi/standby")))
        r=await self.client.get("/api/xiaozhi/standby",headers={"Authorization":"Bearer "+ota["websocket"]["token"]})
        self.assertEqual(r.status,200); self.assertLess(len(await r.read()),1536)
        ctx=await r.json(); self.assertEqual(ctx["timezone_offset"],ota["server_time"]["timezone_offset"])
        self.assertEqual((ctx["night_start"],ctx["night_end"],ctx["night_brightness"]),(23,7,10))
        self.assertEqual((ctx["weather"]["city"],ctx["weather"]["temp_c"],ctx["weather"]["status"]), (self.city,8,"fresh"))
        self.assertEqual((ctx["weather"]["feels_like_c"],ctx["weather"]["humidity_pct"]),(5,76))

    async def test_offline_and_change_city(self):
        headers={"Authorization":"Bearer ui-test"}
        for age,state in [(1300,"stale"),(21601,"unavailable")]:
            jev._weather_raw_cache[self.key]=(time.monotonic()-age,self.raw[self.key][1])
            data=await (await self.client.get("/api/xiaozhi/standby",headers=headers)).json()
            self.assertEqual(data["weather"]["status"],state)
            expected=(5,76) if state=="stale" else (None,None)
            self.assertEqual((data["weather"]["feels_like_c"],data["weather"]["humidity_pct"]),expected)
        self.rt.settings["default_city"]="新城市"
        w=(await (await self.client.get("/api/xiaozhi/standby",headers=headers)).json())["weather"]
        self.assertEqual((w["city"],w["status"],w["temp_c"]),("新城市","unavailable",None))

    async def test_weather_details_can_be_absent_or_zero(self):
        headers={"Authorization":"Bearer ui-test"}
        for source,expected in [({},(None,None)), ({"apparent_temperature":None,"relative_humidity_2m":0},(None,0)),
                                ({"apparent_temperature":-2.4,"relative_humidity_2m":101},(-2,None)),
                                ({"apparent_temperature":True,"relative_humidity_2m":"NaN"},(None,None))]:
            jev._weather_raw_cache[self.key]=(time.monotonic(),{"current":{"weather_code":3,"temperature_2m":8,**source}})
            result=await (await self.client.get("/api/xiaozhi/standby",headers=headers)).json()
            data=result["weather"]
            self.assertEqual((data["feels_like_c"],data["humidity_pct"]),expected)
            self.assertEqual(data["temp_c"],8)

    async def test_console_city_feeds_standby_and_is_persisted(self):
        headers = {"Authorization": "Bearer ui-test"}
        self.assertIn("默认城市", await (await self.client.get("/console",headers=headers)).text())
        with tempfile.TemporaryDirectory(prefix="xz-settings-test-") as tmp:
            path = Path(tmp,"settings.json")
            with patch.object(service, "SETTINGS_PATH", path):
                result = await self.client.post("/api/console/settings", headers=headers,
                                                json={"patch":{"default_city":"杭州"}})
                self.assertEqual(result.status,200)
                self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["default_city"],"杭州")
                self.assertEqual(self.rt.settings["favorite_cities"],[self.city])
                self.assertTrue(self.rt.weather_settings_changed.is_set())
                self.rt.weather_settings_changed.clear()
                result = await self.client.post("/api/console/settings", headers=headers,
                                                json={"patch":{"default_city":"杭州"}})
                self.assertEqual(result.status,200)
                self.assertFalse(self.rt.weather_settings_changed.is_set())
            args=("30.27,120.16", time.monotonic())
            jev._favorite_coords_cache["杭州"]=(30.2741,120.1551)
            jev._weather_raw_cache[args[0]]=(args[1], {"current":{"temperature_2m":8.2,"weather_code":3}})
            config=await (await self.client.get("/api/xiaozhi/config",headers=headers)).json()
            standby=await (await self.client.get("/api/xiaozhi/standby",headers=headers)).json()
            self.assertEqual({k:v for k,v in config["standby"]["weather"].items() if k!="age_s"},
                             {k:v for k,v in standby["weather"].items() if k!="age_s"})
            self.assertEqual((standby["weather"]["city"],standby["weather"]["temp_c"]),("杭州",8))

    async def test_real_browser_scenes(self):
        chrome=os.environ.get("XIAOZHI_TEST_BROWSER") or next((p for p in [
            shutil.which("google-chrome"),shutil.which("chromium"),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"] if p and Path(p).is_file()),None)
        if not chrome:self.skipTest("Chromium not installed")
        base=1767365970000  # 2026-01-02 22:59:30 UTC+08:00
        real_context=bridge._standby_context
        def fixture(settings):
            result=dict(real_context(settings),timestamp=base)
            result["weather"]["city"]="杭州"
            return result
        st=patch.object(bridge,"_standby_context",side_effect=fixture)
        st.start(); self.addCleanup(st.stop)
        with tempfile.TemporaryDirectory(prefix="xz-companion-test-") as tmp:
            p=await asyncio.create_subprocess_exec(chrome,"--headless=new","--disable-gpu",
                "--disable-background-networking","--disable-component-update","--disable-sync","--no-first-run",
                "--autoplay-policy=no-user-gesture-required",
                "--no-default-browser-check","--remote-debugging-port=0","--window-size=1200,900",
                "--user-data-dir="+tmp,"about:blank",stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                marker=Path(tmp,"DevToolsActivePort")
                for _ in range(160):
                    if marker.exists() and marker.read_text().splitlines():break
                    await asyncio.sleep(.1)
                port=int(marker.read_text().splitlines()[0])
                async with ClientSession() as session:
                    async with session.get(f"http://127.0.0.1:{port}/json/list") as response:tabs=await response.json()
                    page=next(t for t in tabs if t["type"]=="page")
                    async with session.ws_connect(page["webSocketDebuggerUrl"],max_msg_size=3*1024*1024) as wire:
                        seq=0
                        async def rpc(method,params=None):
                            nonlocal seq
                            seq+=1; idx=seq
                            await wire.send_json({"id":idx,"method":method,"params":params or {}})
                            while True:
                                msg=await asyncio.wait_for(wire.receive_json(),12)
                                if msg.get("id")==idx:
                                    if msg.get("error"): raise AssertionError(msg["error"])
                                    return msg.get("result",{})
                        async def js(expr):
                            data=await rpc("Runtime.evaluate",{"expression":expr,"returnByValue":True})
                            self.assertNotIn("exceptionDetails",data)
                            return data["result"].get("value")
                        async def shot(name):
                            dest=os.environ.get("XIAOZHI_PREVIEW_DIR")
                            if not dest:return
                            clip=await js("(()=>{let r=document.querySelector('.device').getBoundingClientRect();return {x:r.x+scrollX,y:r.y+scrollY,width:r.width,height:r.height,scale:1}})()")
                            data=await rpc("Page.captureScreenshot",{"format":"png","clip":clip})
                            path=Path(dest);path.mkdir(parents=True,exist_ok=True)
                            (path/(name+".png")).write_bytes(base64.b64decode(data["data"]))
                        await rpc("Page.enable")
                        await rpc("Page.addScriptToEvaluateOnNewDocument",{"source":"""
                          window.testNow=BASE;Date.now=()=>testNow;
                          window.WebSocket=class {constructor(){window.testWS=this;this.readyState=1;setTimeout(()=>this.onopen?.(),2)}
                          send(s){if(typeof s==='string'&&JSON.parse(s).type==='hello')this.push({type:'hello',session_id:'test',audio_params:{}})}
                          push(j){this.onmessage?.({data:JSON.stringify(j)})}close(){this.readyState=3}};
                          const RealAudio=window.Audio;
                          window.Audio=function(...args){const a=new RealAudio(...args);window.testAudio=a;return a;};
                          const realTimeout=window.setTimeout, realFetch=window.fetch;
                          window.setTimeout=(fn,ms,...a)=>realTimeout(fn,ms===60000?420:ms,...a);
                          window.fetch=async (url,...a)=>{
                            const r=await realFetch(url,...a);
                            if(window.freezeWeather && new URL(url,location.origin).pathname==='/api/xiaozhi/standby')
                              return new Response('',{status:503});
                            return r;
                          };

                          window.scene=()=>[document.querySelector('.device').dataset.scene,document.querySelector('.device').style.filter,document.querySelector('#clock-time').textContent,window.__xzFace?.running];
                          window.at=(delta)=>{testNow=BASE+delta;document.dispatchEvent(new Event('visibilitychange'));return scene()};
                        """.replace("BASE",str(base))})
                        await rpc("Page.navigate",{"url":str(self.server.make_url("/xiaozhi/sim?token=ui-test"))})
                        for _ in range(120):
                            if await js("Boolean(window.__xzFace && window.testWS && document.querySelector('#m-session')?.textContent==='test')"):break
                            await asyncio.sleep(.1)
                        self.assertEqual(await js("at(0)"),["clock","brightness(1)","22:59",False])
                        async def expect(expr, limit=80):
                            for _ in range(limit):
                                if await js(expr): return
                                await asyncio.sleep(.045)
                            self.fail("browser condition not reached: "+expr)
                        async def touch(el):
                            b=await js(f"(()=>{{let r=document.querySelector('{el}').getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}})()")
                            await rpc("Emulation.setTouchEmulationEnabled",{"enabled":True,"maxTouchPoints":1})
                            await rpc("Input.dispatchTouchEvent",{"type":"touchStart","touchPoints":[{"x":b[0],"y":b[1]}]})
                            await rpc("Input.dispatchTouchEvent",{"type":"touchEnd","touchPoints":[]})
                        for kind,code in [("clear",0),("cloudy",3),("rain",61),("snow",71),
                                          ("fog",45),("thunder",95),("partly",2)]:
                            jev._weather_raw_cache[self.key]=(time.monotonic(),self.weather_sample(code))
                            await expect(f"document.querySelector('.device').dataset.weather==='{kind}'")
                            if kind in ("clear","rain"):await shot("clock-"+kind)
                            self.assertGreater(await js("document.querySelector('#clock-icon').childElementCount"),0)
                            if kind=="cloudy":
                                # Actual compositor frames at ~17:33 local time, while the provider
                                # and JavaScript scheduler are independent of the weather FX clock.
                                await js("window.freezeWeather=true;at(-19578000)")
                                self.assertEqual((await js("scene()"))[1:3],["brightness(1)","17:33"])
                                self.assertEqual(await js("[document.querySelector('#clock-feels').textContent,document.querySelector('#clock-humidity').textContent]"),["5°","76%"])
                                expr="""[...document.querySelectorAll('.wx-cloud-front,.wx-cloud-back')].map(g=>getComputedStyle(g).transform)
                                       .concat(document.querySelector('#clock-second-hand').getAttribute('transform'))"""
                                initial=await js(expr)
                                await js("""const anchor=Date.now(), start=performance.now(); Date.now=()=>anchor+performance.now()-start; undefined""")
                                for i in range(9 if os.environ.get("XIAOZHI_PREVIEW_DIR") else 4):
                                    await shot(f"cloud-motion-{i:02d}")
                                    await asyncio.sleep(.42)
                                later=await js(expr)
                                self.assertNotEqual(initial[0],later[0])
                                self.assertNotEqual(initial[1],later[1])
                                self.assertNotEqual(initial[2],later[2])   # the seconds timer itself fired

                                # Check geometry after device scaling, not only CSS viewport width.
                                geometry="""(() => {
                                    const p=document.querySelector('.device').getBoundingClientRect(),
                                          c=document.querySelector('#clock-weather').getBoundingClientRect();
                                    const inset=p.width*0.04;
                                    const topCorner=document.elementFromPoint(p.left+inset,p.top+inset);
                                    return (c.left>=0 && c.right<=innerWidth && p.width===p.height &&
                                        c.left>p.left+inset && c.right<p.right-inset && c.bottom<p.bottom-inset &&
                                        c.width>p.width*.8 && Boolean(topCorner?.closest('.device'))) &&
                                        ['clock-feels','clock-humidity'].every(id=>{
                                            const r=document.getElementById(id).getBoundingClientRect();
                                            return r.left>=c.left && r.right<=c.right && r.top>=c.top && r.bottom<=c.bottom;
                                        });
                                })()"""
                                for width in (1200,960,390,320):
                                    await rpc("Emulation.setDeviceMetricsOverride",{"width":width,"height":900,
                                              "deviceScaleFactor":1,"mobile":False})
                                    await asyncio.sleep(.11)
                                    self.assertTrue(await js(geometry),width)
                                await rpc("Emulation.clearDeviceMetricsOverride")
                                await rpc("Emulation.setEmulatedMedia",{"features":[{"name":"prefers-reduced-motion","value":"reduce"}]})
                                await expect("document.querySelector('.device').dataset.clockMotion==='false'")
                                self.assertEqual(await js("getComputedStyle(document.querySelector('.wx-cloud-front')).animationName"),"none")
                                self.assertEqual(await js("getComputedStyle(document.querySelector('#clock-second-hand')).display"),"none")
                                await rpc("Emulation.setEmulatedMedia",{"features":[]})
                                await js("Date.now=()=>testNow;at(0);window.freezeWeather=false")
                        await js("window.freezeWeather=true")
                        self.assertEqual(await js("at(30000)"),["clock","brightness(0.1)","23:00",False])
                        self.assertEqual(await js("getComputedStyle(document.querySelector('.wx-cloud-front')).animationName"),"none")
                        self.assertEqual(await js("getComputedStyle(document.querySelector('#clock-second-hand')).display"),"none")
                        await js("testWS.push({type:'mcp',payload:{id:3,method:'tools/call',params:{name:'self.screen.set_brightness',arguments:{brightness:65}}}})")
                        await js("testWS.push({type:'tts',state:'start'});testWS.push({type:'llm',emotion:'happy'})")
                        self.assertEqual((await js("scene()"))[:2],["face","brightness(0.65)"])
                        self.assertTrue(await js("window.__xzFace.running"))
                        await js("testWS.push({type:'mcp',payload:{id:4,method:'tools/call',params:{name:'self.screen.set_brightness',arguments:{brightness:100}}}})")
                        await asyncio.sleep(.6); await shot("02-face")

                        # Reproduce the reported lower subtitle, then force longest visible lines at
                        # full, two-column, and phone widths. Compare every glyph, not just DOM width.
                        await js("""testWS.push({type:'stt',text:'你好'});
                                   testWS.push({type:'tts',state:'sentence_start',text:'有什么想聊的或者要我帮忙的？'});""")
                        def geometry():
                            return """(() => {
                                const panel=document.querySelector('.device').getBoundingClientRect();
                                const edge=panel.width*.045, lines=new Set();
                                let fit=true,visible=0,all=0;
                                for(const el of document.querySelectorAll('.chat > div')){
                                    const box=el.getBoundingClientRect(), node=el.firstChild;
                                    if(!node)continue;
                                    for(let n=0;n<node.length;n++){
                                        all++;
                                        const range=document.createRange();
                                        range.setStart(node,n);range.setEnd(node,n+1);
                                        const r=range.getBoundingClientRect();
                                        const middle=(r.top+r.bottom)/2;
                                        if(!r.width || middle>box.bottom || middle<box.top)continue;
                                        visible++; lines.add(Math.round(r.top));
                                        for(const x of [r.left,r.right]) for(const y of [r.top,r.bottom]){
                                            if(x<panel.left+edge||x>panel.right-edge||
                                               y<panel.top+edge||y>panel.bottom-edge)fit=false;
                                        }
                                    }
                                }
                                return [fit,visible,all,lines.size,Math.round(panel.width),
                                        panel.left>=0&&panel.right<=innerWidth+1];
                            })()"""
                        for viewport in (1200, 960, 390, 320):
                            await rpc("Emulation.setDeviceMetricsOverride",{"width":viewport,"height":900,
                                    "deviceScaleFactor":1,"mobile":False})
                            await asyncio.sleep(.12)
                            hit,shown,total,line_count,width,in_viewport=await js(geometry())
                            if viewport==1200: await shot("04-subtitle")
                            self.assertTrue(hit and in_viewport,(viewport,width))
                            self.assertEqual(shown,total,(viewport,shown,total))
                            self.assertGreaterEqual(line_count,2)
                        await js("""testWS.push({type:'stt',text:'这是用于确认多行字幕不会压到屏幕边缘的较长一段中文文本'.repeat(7)});
                                   testWS.push({type:'tts',state:'sentence_start',text:'混合中文、标点和长英文tokenABCDEFGHIJKLMNOP0123456789没有空格'.repeat(8)});""")
                        hit,shown,total,line_count,width,in_viewport=await js(geometry())
                        self.assertTrue(hit and in_viewport)
                        self.assertTrue(0 < shown < total)
                        self.assertLessEqual(line_count,5)
                        await rpc("Emulation.clearDeviceMetricsOverride")
                        await js("testWS.push({type:'mcp',payload:{id:5,method:'tools/call',params:{name:'self.screen.set_brightness',arguments:{brightness:65}}}})")
                        await js("""testWS.push({type:'music.play',tracks:[
                          {title:'月光慢拍',artist:'测试唱片',stream_url:'/media-fixture/audio.wav',duration_sec:12,
                           art_url:'/media-fixture/cover.jpg',lyrics_url:'/media-fixture/lyrics'},
                          {title:'无封面曲目',artist:'测试唱片',stream_url:'/media-fixture/audio.wav',duration_sec:12,
                           art_url:'/media-fixture/absent.jpg'}]});testWS.push({type:'tts',state:'stop'})""")
                        self.assertEqual((await js("scene()"))[:2],["music","brightness(0.65)"])
                        self.assertFalse(await js("window.__xzFace.running"))
                        await expect("testAudio && !testAudio.paused && document.querySelector('#m-cover').classList.contains('has-img')")
                        for viewport in (1200,390,320):
                            await rpc("Emulation.setDeviceMetricsOverride",{"width":viewport,"height":900,
                                     "deviceScaleFactor":1,"mobile":False})
                            await asyncio.sleep(.1)
                            self.assertTrue(await js("""(() => {
                                const p=document.querySelector('.device').getBoundingClientRect();
                                const c=document.querySelector('#m-cover').getBoundingClientRect();
                                const title=document.querySelector('#m-title').getBoundingClientRect();
                                return c.right < title.left && c.top < title.bottom &&
                                  ['m-cover','m-toggle','m-close','m-lyric'].every(id=>{
                                   const r=document.getElementById(id).getBoundingClientRect();
                                   return r.width>0 && r.left>p.left && r.right<p.right &&
                                     r.top>p.top && r.bottom<p.bottom;
                                  });
                              })()"""),viewport)
                        await rpc("Emulation.clearDeviceMetricsOverride")
                        await js("testAudio.currentTime=3.4")
                        await expect("document.querySelector('#m-lyric').textContent==='风把故事唱给你听'")
                        self.assertEqual(await js("document.querySelector('#m-lyric').dataset.active"),"1")
                        self.assertEqual(await js("document.querySelector('#m-lyric-next').textContent"),"下一站是梦里")
                        self.assertEqual(await js("document.querySelector('#m-cur').textContent"),"0:03")
                        await touch("#m-toggle")
                        await expect("testAudio.paused && document.querySelector('#m-toggle').textContent.includes('继续')")
                        frozen=await js("testAudio.currentTime")
                        await asyncio.sleep(.24)
                        self.assertEqual(await js("testAudio.currentTime"),frozen)
                        self.assertEqual((await js("scene()"))[:2],["music","brightness(0.65)"])
                        await js("testWS.push({type:'mcp',payload:{id:6,method:'tools/call',params:{name:'self.screen.set_brightness',arguments:{brightness:100}}}})")
                        await asyncio.sleep(.36);await shot("music-paused")
                        await touch("#m-toggle")
                        await expect("!testAudio.paused && testAudio.currentTime>"+str(frozen+0.1))
                        self.assertGreaterEqual(await js("testAudio.currentTime"),frozen)
                        await js("testWS.push({type:'music.control',action:'next'})")
                        await expect("document.querySelector('#m-title').textContent==='无封面曲目' && !testAudio.paused")
                        self.assertFalse(await js("document.querySelector('#m-cover').classList.contains('has-img')"))
                        self.assertEqual(await js("document.querySelector('#m-lyric').textContent"),"暂无同步歌词")
                        await js("testWS.push({type:'mcp',payload:{id:7,method:'tools/call',params:{name:'self.screen.set_brightness',arguments:{brightness:65}}}})")
                        await touch("#m-close")
                        self.assertEqual(await js("at(3630000)"),["clock","brightness(0.1)","00:00",False])
                        self.assertIn("3",await js("document.querySelector('#clock-date').textContent"))
                        self.assertIn("上次更新",await js("document.querySelector('#clock-weather').textContent"))
                        self.assertEqual((await js("at(28830000)"))[1:3],["brightness(0.65)","07:00"])
                        self.assertIn("暂不可用",await js("document.querySelector('#clock-weather').textContent"))
                        self.assertEqual(await js("[document.querySelector('#clock-feels').textContent,document.querySelector('#clock-humidity').textContent]"),["—","—"])
                    # Browser.close via the browser connection, not any pre-existing user Chrome.
                    async with session.get(f"http://127.0.0.1:{port}/json/version") as resp:info=await resp.json()
                    async with session.ws_connect(info["webSocketDebuggerUrl"]) as browser:
                        await browser.send_json({"id":1,"method":"Browser.close"})
            finally:
                if p.returncode is None:
                    try: await asyncio.wait_for(p.wait(),3)
                    except asyncio.TimeoutError:
                        p.terminate();await p.wait()

if __name__=="__main__":
    unittest.main()
