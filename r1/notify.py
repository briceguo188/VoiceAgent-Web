"""Authenticated local notifications. No public listener, chat or arbitrary device commands."""
import asyncio
import hashlib
import hmac
import os
import re
import time

from aiohttp import web


def key_for(raw):
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9a-f]{64}", raw):
        raise ValueError("invalid device-control key")
    return hmac.new(bytes.fromhex(raw), b"device-control-v1", hashlib.sha256).hexdigest()


def notice(args, stamp):
    if (not isinstance(args, dict) or set(args) != {"id", "label", "due"}
            or not isinstance(args["id"], str) or not re.fullmatch("[a-f0-9]{12}", args["id"])
            or not isinstance(args["label"], str) or not 1 <= len(args["label"]) <= 75
            or not args["label"].strip() or re.search(r"[\x00-\x1f<>]", args["label"])
            or type(args["due"]) is not int or not -2000 <= stamp - args["due"] < 90000):
        return None
    return "时间到了。" if args["label"] == "时间到了" else "提醒你，" + args["label"] + "。"


def controller(active, key):
    expected = ("Bearer " + key_for(key)).encode("ascii")
    seen = {}

    async def control(request):
        values = request.headers.getall("Authorization", [])
        if (request.remote != "127.0.0.1" or request.headers.get("Host") != "127.0.0.1:18746"
                or request.query_string or "Origin" in request.headers or len(values) != 1
                or not hmac.compare_digest(values[0].encode(), expected)):
            raise web.HTTPUnauthorized()
        try:
            body = await asyncio.wait_for(request.json(), 1)
            if not isinstance(body, dict) or not isinstance(body.get("args"), dict):
                raise ValueError
        except (ValueError, RecursionError, asyncio.TimeoutError):
            raise web.HTTPBadRequest()
        s, args = active(), body["args"]
        if s is None or s.ws.closed:
            raise web.HTTPConflict()
        if body.get("kind") == "light" and set(body) == {"kind", "sessionId", "profile", "args"}:
            from .ring import handle_light
            if (not isinstance(body["sessionId"], str) or not isinstance(body["profile"], str)
                    or not s.speech.dsh.is_active(body["sessionId"], body["profile"])):
                raise web.HTTPForbidden()
            return web.json_response({"report": await handle_light(s, args)})
        if body.get("kind") == "announce" and set(body) == {"kind", "args"}:
            stamp = int(time.time()*1000)
            label = notice(args, stamp)
            if not label:
                raise web.HTTPBadRequest()
            for seq in list(seen):
                if seen[seq] < stamp - 95000:
                    del seen[seq]
            seq = (args["id"], args["due"])
            if seq in seen or len(seen) >= 128:
                raise web.HTTPConflict()
            if not s.announce(label):
                raise web.HTTPConflict()
            seen[seq] = stamp
            return web.json_response({"ok": True, "report": "已加入当前音箱播放队列。"})
        raise web.HTTPBadRequest()

    app = web.Application(client_max_size=2048)
    app.router.add_post("/control", control)
    return app


def serve(active):
    async def lifespan(app):
        runner = web.AppRunner(controller(active, os.environ["VOICE_R1_BRIDGE_KEY"]),
                               access_log=None, shutdown_timeout=3)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 18746).start()
            yield
        finally:
            await runner.cleanup()
    return lifespan
