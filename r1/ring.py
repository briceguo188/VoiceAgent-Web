"""One bounded light-control exchange on the already authenticated R1 WebSocket."""
import asyncio
import re
import secrets

TIME = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
UNKNOWN = "未收到有效彩灯回执，不要自动重试。"
UNSUPPORTED = "当前客户端或系统不支持本机彩灯管理，未确认灯光状态。"


def validate(args):
    if not isinstance(args, dict):
        raise ValueError
    if set(args) == {"action"} and args["action"] in ("get", "off", "on", "auto"):
        return dict(args)
    if set(args) == {"action", "quiet_start", "quiet_end"} and args["action"] == "configure":
        a, b = args["quiet_start"], args["quiet_end"]
        if a != b and all(isinstance(t, str) and TIME.fullmatch(t) for t in (a, b)):
            return dict(args)
    raise ValueError


def light_ready(session, data):
    session._light_ready = (type(data.get("version")) is int and data["version"] == 1
                            and data.get("supported") is True)


def light_result(session, data):
    rid = data.get("request_id")
    if isinstance(rid, str):
        fut = getattr(session, "_light_pending", {}).get(rid)
        if fut is not None and not fut.done():
            fut.set_result(data)


def describe(cmd, ack):
    if ack.get("status") == "unsupported":
        return UNSUPPORTED
    get = cmd["action"] == "get"
    if ack.get("status") != ("policy" if get else "submitted"):
        return UNKNOWN
    start, end = ack.get("quiet_start"), ack.get("quiet_end")
    mode, quiet, target = ack.get("mode"), ack.get("quiet"), ack.get("target_on")
    if (mode not in ("off", "auto") or type(quiet) is not bool or type(target) is not bool
            or target != (not quiet and mode == "auto")
            or start == end or not all(isinstance(t, str) and TIME.fullmatch(t) for t in (start, end))):
        return UNKNOWN
    if ((cmd["action"] == "off" and mode != "off")
            or (cmd["action"] in ("on", "auto") and mode != "auto")
            or (cmd["action"] == "auto" and (start, end) != ("22:00", "08:00"))
            or (cmd["action"] == "configure" and (start, end) != (cmd["quiet_start"], cmd["quiet_end"]))):
        return UNKNOWN
    status = "持续关闭" if mode == "off" else ("夜间关闭" if quiet else "允许亮灯")
    heading = "当前彩灯策略" if get else "彩灯指令已提交"
    return f"{heading}：{status}。按音箱当地时间 {start} 至 {end} 熄灯；无硬件亮度回读。"


async def handle_light(session, args):
    try:
        fields = validate(args)
    except ValueError:
        return "彩灯参数有误，请用两个不同的 24 小时时刻，例如 22:00 和 08:00。"
    if not getattr(session, "_light_ready", False) or session.ws.closed:
        return UNSUPPORTED
    pending = vars(session).setdefault("_light_pending", {})
    if pending:
        return "上一个灯光操作未结束，请勿重复调用。"
    request_id = secrets.token_hex(16)
    future = pending[request_id] = asyncio.get_running_loop().create_future()
    try:
        packet = {"type": "light.request", "request_id": request_id, **fields}
        # Public and private front ends both carry control frames on the same pinned WSS.
        send = getattr(session, "send_json", None) or session.ws.send_json
        async with asyncio.timeout(2):
            await send(packet)
            return describe(fields, await future)
    except (TimeoutError, OSError, RuntimeError):
        return UNKNOWN
    finally:
        pending.pop(request_id, None)
        future.cancel()
