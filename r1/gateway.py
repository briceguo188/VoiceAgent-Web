"""Optional speaker-only WSS endpoint. Default: test KWS without transmitting PCM."""
import argparse
import asyncio
import json
import logging
import os
import re
import secrets
import ssl
import time

import numpy as np
from aiohttp import ClientSession, ClientTimeout, WSMsgType, web
from yarl import URL

from .setup import PRIVATE, validate_address
from .ring import light_ready, light_result

LOG = logging.getLogger("r1")
MODES = ("waiting", "4mic-aec", "sw-aec", "wake-unavailable")


class ArrayLevel:
    """Lift quiet HAL speech before VAD/ASR; never change the normal Android path."""

    def __init__(self):
        self.gain = 4.0

    def process(self, pcm):
        block = np.frombuffer(pcm, dtype="<i2")
        peak = max(abs(int(block.min())), abs(int(block.max())), 1)
        self.gain = min(29000 / peak, self.gain + .04 * (5.0 - self.gain))
        return (block.astype(np.float32) * self.gain).astype("<i2").tobytes()


class Speech:
    """Reuse Web's local recognition and TTS; no access to the desktop's tools or history."""

    def __init__(self, backend, dsh=False):
        from asr_vad import LocalAsrEngine

        self.backend = backend
        self.dsh = None
        if dsh:
            if backend != "local":
                raise ValueError("DSH voice requires local TTS")
            from .voice import VoiceBridge
            self.dsh = VoiceBridge()
        self.url = "" if dsh else os.environ.get("R1_CHAT_URL", "")
        self.model = os.environ.get("R1_CHAT_MODEL", "")
        self.key = os.environ.get("R1_CHAT_KEY", "")
        if self.url:
            self.url = self.endpoint(self.url)
            if not self.model:
                raise ValueError("Configure R1_CHAT_MODEL with R1_CHAT_URL")
        self.asr = LocalAsrEngine()

    @staticmethod
    def endpoint(value):
        url = URL(value)
        if (not url.host or url.user is not None or url.password is not None or url.query_string
                or url.fragment or (url.scheme != "https" and not (
                    url.scheme == "http" and url.host in ("127.0.0.1", "::1")))):
            raise ValueError("Use HTTPS or literal loopback HTTP; keep credentials out of the URL")
        return url

    def detector(self):
        from asr_vad import StreamingVadSession

        return StreamingVadSession(self.asr)

    async def answer(self, segment):
        result = await asyncio.to_thread(self.asr.transcribe, segment, 16000)
        prompt = result.text.strip()[:500]
        if prompt and self.dsh:
            return await self.dsh.answer(segment, prompt)
        if not prompt or not self.url:
            return prompt
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 240, "stream": False}
        headers = {"Authorization": "Bearer " + self.key} if self.key else {}
        async with ClientSession(timeout=ClientTimeout(total=25), trust_env=False) as http:
            async with http.post(self.url, json=body, headers=headers, allow_redirects=False) as reply:
                if reply.status != 200:
                    raise ValueError("chat failed")
                payload = bytearray()
                async for data in reply.content.iter_chunked(8192):
                    payload.extend(data)
                    if len(payload) > 262144:
                        raise ValueError("response too large")
                return json.loads(payload)["choices"][0]["message"]["content"].strip()[:400]

    async def chunks(self, answer):
        from tts_engine import stream_aniflive_pcm, stream_clause_pcm

        # Do not use the automatic online fallback for the local backend.
        stream = (stream_aniflive_pcm(answer) if self.backend == "local"
                  else stream_clause_pcm(answer, backend="edge"))
        async for part in stream:
            for i in range(0, len(part), 1920):
                yield part[i:i + 1920]


class Session:
    def __init__(self, ws, speech):
        self.ws = ws
        self.speech = speech
        self.mode = "waiting"
        self.turn = 0
        self.until = self.remaining = 0
        self.detector = self.response = None
        self.level = ArrayLevel()
        self.can_announce = False
        self.announcements = asyncio.Queue(maxsize=16)

    def announce(self, label):
        if not self.can_announce or self.announcements.full() or self.speech is None or self.ws.closed:
            return False
        self.announcements.put_nowait((time.monotonic(), label))
        return True

    async def announce_loop(self):
        while True:
            queued, label = await self.announcements.get()
            while (self.detector is not None and time.monotonic() < self.until
                   or self.response is not None and not self.response.done()):
                await asyncio.sleep(.15)
            if time.monotonic() - queued < 75:
                # No prompt, no mic and no new conversation. A real wake always wins.
                self.response = asyncio.create_task(self.answer(None, notice=label))
                await asyncio.gather(self.response, return_exceptions=True)
                await asyncio.sleep(1)

    async def emit(self, event):
        await self.ws.send_json({"type": event, "turn": self.turn})

    async def stop(self):
        self.detector = None
        self.until = self.remaining = 0
        if self.response:
            self.response.cancel()
            await asyncio.gather(self.response, return_exceptions=True)
            self.response = None

    async def answer(self, segment, *, notice=None):
        try:
            async with asyncio.timeout(75):
                prefix = "alarm" if notice is not None else "speech"
                reply = notice if notice is not None else await self.speech.answer(segment)
                if not reply:
                    await self.emit("voice.exit")
                    return
                sent = 0
                async for data in self.speech.chunks(reply):
                    if not data or len(data) > 8192 or len(data) % 2 or sent + len(data) > 48000 * 60:
                        raise ValueError("bad audio frame")
                    if not sent:
                        await self.emit(prefix + ".start")
                        start = time.monotonic()
                    # Bound the receiver queue even for a non-streaming synthesizer.
                    await asyncio.sleep(max(0, start + sent / 48000 - .4 - time.monotonic()))
                    await self.ws.send_bytes(data)
                    sent += len(data)
                await self.emit(prefix + ".stream_done" if sent else "voice.exit")
        except Exception:
            if not self.ws.closed:
                await self.emit("error")

    async def command(self, cmd):
        if not isinstance(cmd, dict):
            return
        kind, turn = cmd.get("type"), cmd.get("turn")
        if kind == "alarm.ready":
            self.can_announce = type(cmd.get("version")) is int and cmd["version"] == 1
        elif kind == "light.ready":
            light_ready(self, cmd)
        elif kind == "light.result":
            light_result(self, cmd)
        elif kind == "mic.status":
            mode = cmd.get("mode")
            if mode in MODES and self.mode != mode:
                self.mode = mode
                self.level = ArrayLevel()
                LOG.info("Mic: %s", mode)
        elif type(turn) is int and 0 < turn <= 2147483647:
            if kind == "wake" and turn != self.turn:
                await self.stop()
                self.turn = turn
                if self.speech is not None:
                    self.detector = self.speech.detector()
                    self.until = time.monotonic() + 16
                    self.remaining = 16000 * 2 * 16
                await self.emit("awake")
                LOG.info("Wake (%s)", self.mode)
            elif kind == "sleep" and turn == self.turn and self.detector is not None:
                await self.stop()

    async def frame(self, pcm):
        if self.detector is None:
            return
        if time.monotonic() >= self.until or len(pcm) > self.remaining:
            await self.stop()
            return
        if not pcm or len(pcm) > 1280 or len(pcm) % 2:
            return
        self.remaining -= len(pcm)
        if self.mode == "4mic-aec":
            pcm = self.level.process(pcm)
        segments = self.detector.feed_pcm16(pcm)["final_segments"]
        if segments:
            # One utterance per local wake. Close the gate before starting ASR.
            self.detector = None
            await self.emit("turn.accepted")
            self.response = asyncio.create_task(self.answer(segments[0]))

    async def run(self):
        await self.ws.send_json({"type": "session.ready", "uplink": self.speech is not None})
        pump = asyncio.create_task(self.announce_loop())
        try:
            async for msg in self.ws:
                if msg.type == WSMsgType.BINARY:
                    await self.frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                    except (ValueError, RecursionError):
                        continue
                    await self.command(cmd)
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            await self.stop()


def application(token, speech=None):
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError("Invalid pairing key")
    expected = ("Bearer " + token).encode("ascii")
    active = current = None

    async def device(request):
        nonlocal active, current
        auth = request.headers.getall("Authorization", [])
        if (not request.secure or request.query_string or "Origin" in request.headers
                or len(auth) != 1 or not secrets.compare_digest(auth[0].encode("utf-8"), expected)):
            raise web.HTTPUnauthorized()
        if active is not None:
            raise web.HTTPConflict()
        ws = active = web.WebSocketResponse(heartbeat=20, max_msg_size=2048, compress=False)
        try:
            await ws.prepare(request)
            current = Session(ws, speech)
            await current.run()
        finally:
            active = current = None
        return ws

    async def close_device(_):
        if active is not None:
            await active.close(code=1001)

    async def cleanup(_):
        if speech is not None:
            if getattr(speech, "dsh", None):
                await speech.dsh.close()
            from tts_engine import close_tts_clients
            await close_tts_clients()

    app = web.Application()
    app.router.add_get("/r1", device, allow_head=False)
    if getattr(speech, "dsh", None) is not None:
        from .notify import serve
        app.cleanup_ctx.append(serve(lambda: current))
    app.on_shutdown.append(close_device)
    app.on_cleanup.append(cleanup)
    return app


def configure(directory=PRIVATE, speech=None):
    host, port = (directory / "host.txt").read_text("ascii").strip().split(":")
    validate_address(host)
    if port != "8445":
        raise ValueError("Unexpected port")
    token = (directory / "pair").read_text("ascii").strip()
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(directory / "gateway.pem", directory / "gateway.key")
    return application(token, speech), host, int(port), tls


def main():
    parser = argparse.ArgumentParser(description="R1 wake test; no audio accepted unless --talk is set")
    parser.add_argument("--talk", choices=("local", "edge"),
                        help="Local ASR; speak with local AnifLive or explicitly enable Edge TTS")
    parser.add_argument("--dsh", action="store_true",
                        help="Use a verified voice profile and the loopback DSH agent with local TTS")
    args = parser.parse_args()
    if args.dsh and args.talk != "local":
        parser.error("--dsh requires --talk local")
    logging.basicConfig(level=logging.WARNING)
    LOG.setLevel(logging.INFO)
    app, host, port, tls = configure(speech=Speech(args.talk, dsh=args.dsh) if args.talk else None)
    web.run_app(app, host=host, port=port, ssl_context=tls, access_log=None)


if __name__ == "__main__":
    main()
