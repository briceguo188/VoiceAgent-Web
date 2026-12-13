"""Music bridge & stream resolver backed by dsh-music-panel on the local DSH Host.

Responsibilities:
  - Resolves voice/UI music requests through `dsh-music-panel`'s real `/music/*` endpoints
    (NetEase, QQ Music, Bodian, KuGou, Local library) using the user's logged-in cookies in `~/.dsh/music/`.
  - Probes `/music/online/stream-info` in parallel to prefer full playable tracks over VIP-blocked
    or unplayable candidates, falling back smoothly across providers when needed.
  - Drains `/music/control/pending` when VoiceAgent-Web's built-in player handles playback so an open
    DSH WebUI tab does not double-play the same command.
  - Provides Range-capable HTTP proxy handlers so both localhost (8440) and LAN HTTPS (8443) clients
    stream real audio and cover art cleanly and safely.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import urllib.parse
from typing import Any

import httpx
from aiohttp import web

log = logging.getLogger("voice-agent.music")

DSH_MUSIC_BASE = os.environ.get("DSH_MUSIC_URL", "http://127.0.0.1:3080/music").rstrip("/")

PROVIDER_LABELS: dict[str, str] = {
    "netease": "网易云",
    "qq": "QQ音乐",
    "bodian": "波点",
    "kugouLite": "酷狗",
    "qishui": "汽水",
    "navidrome": "Navidrome",
    "local": "本地",
}

ONLINE_FALLBACK_ORDER = ("qq", "netease", "bodian", "kugouLite")


def online_quality(value=None) -> str:
    """Request high; never report the requested quality as an achieved bitrate."""
    return value if value in ("standard", "high", "lossless", "hires") else "high"


_PLAYLIST_SOURCES = {
    "网易云音乐": "netease", "网易云": "netease", "qq音乐": "qq", "qq": "qq",
    "酷狗音乐": "kugouLite", "酷狗": "kugouLite", "波点": "bodian",
    "汽水音乐": "qishui", "汽水": "qishui", "navidrome": "navidrome",
}
_LIKED_PLAYLIST_NAMES = {"我喜欢的音乐", "我喜欢的歌曲", "我喜欢的歌"}
_PLAYLIST_REQUEST = re.compile(
    r"^(?:小智[，, ]*|请|帮我|给我|把|现在)*\s*(?:随机|循环)?\s*(?:播放|播|放)(?:一下)?\s*"
    r"(?:我(?:的|在)\s*)?(?P<source>" + "|".join(_PLAYLIST_SOURCES) + r")?\s*"
    r"(?:上的|里的|的)?\s*(?P<kind>歌单|播放列表)?\s*[：:]?\s*(?P<name>.+)$",
    re.IGNORECASE,
)

COVER_ALLOWED_SUFFIXES = (
    "music.126.net",
    "126.net",
    "music.163.com",
    "gtimg.cn",
    "y.qq.com",
    "qlogo.cn",
    "kgimg.com",
    "kugou.net",
    "kugou.com",
    "kuwo.cn",
    "douyinpic.com",
    "byteimg.com",
    "mzstatic.com",
)
COVER_ALLOWED_CONTENT_TYPES = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/gif",
        "image/avif",
    }
)
COVER_MAX_BYTES = 5 * 1024 * 1024

_LRC_LINE_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]")

_music_http: httpx.AsyncClient | None = None
_stream_http: httpx.AsyncClient | None = None
_cover_http: httpx.AsyncClient | None = None


def _get_http() -> httpx.AsyncClient:
    global _music_http
    if _music_http is None or _music_http.is_closed:
        _music_http = httpx.AsyncClient(
            timeout=httpx.Timeout(18.0, connect=4.0),
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16),
            follow_redirects=False,
        )
    return _music_http


def _get_stream_http() -> httpx.AsyncClient:
    global _stream_http
    if _stream_http is None or _stream_http.is_closed:
        # Media streams can stay paused for minutes; keep read timeout unbounded
        _stream_http = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=8.0, read=None, write=30.0, pool=10.0),
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12),
            follow_redirects=False,
        )
    return _stream_http


def _get_cover_http() -> httpx.AsyncClient:
    global _cover_http
    if _cover_http is None or _cover_http.is_closed:
        _cover_http = httpx.AsyncClient(
            timeout=httpx.Timeout(8.0, connect=4.0),
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12),
            follow_redirects=False,
        )
    return _cover_http


async def close_music_clients() -> None:
    global _music_http, _stream_http, _cover_http
    for client in (_music_http, _stream_http, _cover_http):
        if client is not None and not client.is_closed:
            try:
                await client.aclose()
            except Exception:
                pass
    _music_http = None
    _stream_http = None
    _cover_http = None


async def get_music_providers() -> dict[str, Any]:
    try:
        r = await _get_http().get(f"{DSH_MUSIC_BASE}/online/providers", timeout=3.0)
        if r.status_code == 200:
            data = r.json()
            if isinstance(data, dict) and data.get("ok"):
                return {"available": True, "providers": data.get("providers") or {}}
    except Exception as exc:
        return {"available": False, "error": str(exc), "providers": {}}
    return {"available": False, "providers": {}}


async def drain_dsh_music_control_queue() -> list[dict[str, Any]]:
    """Consume pending actions from dsh-music-panel so another open DSH tab won't double-play."""
    try:
        r = await _get_http().get(f"{DSH_MUSIC_BASE}/control/pending", timeout=2.0)
        if r.status_code == 200:
            data = r.json()
            return list(data.get("actions") or [])
    except Exception as exc:
        log.debug("drain_dsh_music_control_queue skipped: %s", exc)
    return []


def _normalize_online_track(raw: dict[str, Any], provider: str, stream_info: dict[str, Any] | None, quality: str = "high") -> dict[str, Any]:
    tid = str(raw.get("id") or raw.get("onlineId") or "")
    title = str(raw.get("title") or raw.get("name") or "未知歌曲").strip()
    artist = str(raw.get("artist") or "未知歌手").strip()
    album = str(raw.get("album") or "").strip()
    dur = int(raw.get("durationSec") or (int(raw.get("durationMs") or 0) // 1000) or 0)
    cover_raw = str(raw.get("coverUrl") or (raw.get("albumDetail") or {}).get("coverUrl") or "").strip()
    q_prov = urllib.parse.quote(provider, safe="")
    q_id = urllib.parse.quote(tid, safe="")
    q_title = urllib.parse.quote(title, safe="")
    q_artist = urllib.parse.quote(artist, safe="")
    cover_proxy = (
        f"/api/music/cover-proxy?url={urllib.parse.quote(cover_raw, safe='')}"
        if cover_raw.startswith(("http://", "https://"))
        else ""
    )
    info = stream_info or {}
    probed = stream_info is not None
    return {
        "id": tid,
        "provider": provider,
        "provider_label": PROVIDER_LABELS.get(provider, provider),
        "title": title,
        "artist": artist,
        "album": album,
        "duration_sec": dur,
        "cover_url": cover_proxy,
        "stream_url": f"/api/music/online/stream?provider={q_prov}&id={q_id}&quality={online_quality(quality)}",
        "requested_quality": online_quality(quality),
        "lyrics_url": f"/api/music/online/lyrics?provider={q_prov}&id={q_id}&title={q_title}&artist={q_artist}",
        "preview": bool(info.get("preview", False)) if probed else False,
        "quality": str(info.get("quality") or raw.get("qualityHint") or ""),
        "probed": probed,
        "playable": bool(info.get("ok", False)) if probed else False,
    }


async def _probe_stream_info(provider: str, track_id: str, quality: str = "high") -> dict[str, Any]:
    try:
        r = await _get_http().get(
            f"{DSH_MUSIC_BASE}/online/stream-info",
            params={"provider": provider, "id": track_id, "quality": online_quality(quality)},
            timeout=6.0,
        )
        if r.status_code == 200:
            return r.json()
    except Exception as exc:
        return {"ok": False, "message": str(exc)}
    return {"ok": False, "message": "probe failed"}


async def _search_local_tracks(query: str, limit: int = 8) -> list[dict[str, Any]]:
    try:
        r = await _get_http().get(f"{DSH_MUSIC_BASE}/library", timeout=5.0)
        if r.status_code != 200:
            return []
        data = r.json()
        tracks = data.get("tracks") or []
    except Exception:
        return []
    q = query.strip().lower()
    matched = []
    for t in tracks:
        hay = f"{t.get('title', '')} {t.get('artist', '')} {t.get('album', '')} {t.get('name', '')}".lower()
        if not q or q in hay:
            path = str(t.get("path") or "")
            if not path:
                continue
            qp = urllib.parse.quote(path, safe="")
            matched.append(
                {
                    "id": path,
                    "provider": "local",
                    "provider_label": "本地",
                    "title": str(t.get("title") or t.get("name") or "本地曲目"),
                    "artist": str(t.get("artist") or "本地音乐"),
                    "album": str(t.get("album") or ""),
                    "duration_sec": int(t.get("duration") or 0),
                    "cover_url": f"/api/music/local/cover?path={qp}",
                    "stream_url": f"/api/music/local/stream?path={qp}",
                    "lyrics_url": "",
                    "preview": False,
                    "quality": "local",
                    "probed": True,
                    "playable": True,
                }
            )
            if len(matched) >= limit:
                break
    return matched


async def _search_provider_playable(provider: str, query: str, limit: int = 8, quality: str = "high") -> list[dict[str, Any]]:
    if provider == "local":
        return await _search_local_tracks(query, limit=limit)
    try:
        r = await _get_http().get(
            f"{DSH_MUSIC_BASE}/online/search",
            params={"provider": provider, "q": query, "kind": "song", "page": 1},
            timeout=10.0,
        )
        if r.status_code != 200:
            return []
        data = r.json()
        if not data.get("ok"):
            return []
        raw_results = list(data.get("results") or [])[: max(limit, 8)]
    except Exception as exc:
        log.warning("Online search (%s, %r) failed: %s", provider, query, exc)
        return []

    if not raw_results:
        return []

    # Probe top 5 candidates in parallel to find genuinely playable full tracks first
    probe_slice = raw_results[:5]
    probes = await asyncio.gather(
        *(_probe_stream_info(provider, str(item.get("id") or item.get("onlineId") or ""), quality) for item in probe_slice)
    )

    full_playable: list[dict[str, Any]] = []
    preview_playable: list[dict[str, Any]] = []
    for item, info in zip(probe_slice, probes):
        if not info.get("ok"):
            continue
        norm = _normalize_online_track(item, provider, info, quality)
        if norm["preview"]:
            preview_playable.append(norm)
        else:
            full_playable.append(norm)

    # If none of the probed candidates are playable on this provider, return empty
    # so resolve_playable_tracks cleanly falls back to the next provider.
    if not full_playable and not preview_playable:
        return []

    # Append remaining unprobed results only after verified playable hits
    rest: list[dict[str, Any]] = [
        _normalize_online_track(item, provider, None, quality) for item in raw_results[5:limit]
    ]
    return (full_playable + preview_playable + rest)[:limit]


async def resolve_playable_tracks(
    query: str,
    *,
    preferred_source: str = "",
    limit: int = 8,
    quality: str = "high",
) -> dict[str, Any]:
    """Search for a song and return verified playable tracks (preferring full tracks over previews)."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "缺少歌曲名称", "tracks": []}

    src = (preferred_source or "").strip()

    order: list[str] = []
    if src:
        order.append(src)
    for p in ONLINE_FALLBACK_ORDER:
        if p not in order:
            order.append(p)
    if "local" not in order:
        order.append("local")

    best_preview: list[dict[str, Any]] = []
    best_provider = ""

    for prov in order:
        tracks = await _search_provider_playable(prov, q, limit=limit, quality=online_quality(quality))
        if not tracks:
            continue
        first = tracks[0]
        if first.get("playable") and not first.get("preview"):
            return {"ok": True, "provider": prov, "query": q, "tracks": tracks}
        if not best_preview and first.get("playable"):
            best_preview = tracks
            best_provider = prov
        if src and prov == src and best_preview:
            break

    if best_preview:
        return {"ok": True, "provider": best_provider, "query": q, "tracks": best_preview}

    return {"ok": False, "error": f"未能找到可播放的「{q}」音源（可检查音乐面板登录状态）", "tracks": []}


def parse_music_playlist_request(text: str) -> tuple[str, str] | None:
    """Recognize explicit playlist commands while leaving song searches to music_control."""
    match = _PLAYLIST_REQUEST.fullmatch(text.strip().rstrip("。！？!?").strip())
    if not match:
        return None
    name = match["name"].strip().strip('《》「」『』“”\"').strip()
    if not name or (not match["kind"] and name not in _LIKED_PLAYLIST_NAMES):
        return None
    source = _PLAYLIST_SOURCES.get((match["source"] or "").lower(), "")
    return name, source


async def resolve_music_playlist(name: str, *, preferred_source: str = "") -> dict[str, Any]:
    """Read a named playlist and all its pages using the music panel's signed-in providers."""
    name = name.strip()
    if not name:
        return {"ok": False, "error": "请告诉我歌单名称。"}
    if preferred_source and (preferred_source not in PROVIDER_LABELS or preferred_source == "local"):
        return {"ok": False, "error": "请选择 DSH 音乐面板中已经登录的在线音乐平台。"}

    async def catalog(provider: str) -> list[tuple[str, dict[str, Any]]]:
        try:
            response = await _get_http().get(f"{DSH_MUSIC_BASE}/online/my-playlists", params={"provider": provider})
            response.raise_for_status()
            return [(provider, row) for row in response.json().get("playlists", [])
                    if isinstance(row, dict) and row.get("id")]
        except (httpx.HTTPError, ValueError, AttributeError, TypeError) as exc:
            log.debug("DSH playlist catalog unavailable for %s: %s", provider, exc)
            return []

    sources = (preferred_source,) if preferred_source else ("qq", "netease")
    rows = [row for batch in await asyncio.gather(*(catalog(source) for source in sources)) for row in batch]
    wanted = name.casefold()
    matches = [entry for entry in rows if str(entry[1].get("name") or "").strip().casefold() == wanted]
    if not matches and name in _LIKED_PLAYLIST_NAMES:
        matches = [entry for entry in rows if entry[1].get("isLike") is True]
    if not matches:
        matches = [entry for entry in rows if wanted in str(entry[1].get("name") or "").casefold()]
    if not matches:
        return {"ok": False, "error": f"没找到歌单「{name}」，请核对歌单名和音乐平台。"}
    if len(matches) > 1:
        return {"ok": False, "error": f"有多个歌单和「{name}」匹配，请说平台和完整歌单名。"}

    provider, selected = matches[0]
    title = str(selected.get("name") or name)
    tracks: dict[str, dict[str, Any]] = {}
    offset = 0
    try:
        async with asyncio.timeout(30):
            while True:
                response = await _get_http().get(
                    f"{DSH_MUSIC_BASE}/online/playlist-songs",
                    params={"provider": provider, "id": str(selected["id"]), "offset": offset, "limit": 100},
                )
                response.raise_for_status()
                page = response.json()
                for row in page["songs"]:
                    if isinstance(row, dict) and row.get("id") and row.get("noCopyright") is not True:
                        track = _normalize_online_track(row, provider, None)
                        tracks.setdefault(track["id"], track)
                if page.get("hasMore") is not True:
                    break
                next_offset = page.get("nextOffset")
                if not isinstance(next_offset, int) or next_offset <= offset:
                    raise ValueError("DSH playlist pagination did not advance")
                offset = next_offset
    except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError, AttributeError) as exc:
        log.warning("DSH could not read playlist %s/%s: %s", provider, selected["id"], exc)
        return {"ok": False, "error": f"暂时读不到歌单「{title}」。"}
    if not tracks:
        return {"ok": False, "error": f"歌单「{title}」里没有可播放的曲目。"}
    return {"ok": True, "name": title, "provider": provider, "tracks": list(tracks.values())}


def _parse_lrc_lines(lrc_text: str) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for raw_line in (lrc_text or "").splitlines():
        matches = list(_LRC_LINE_RE.finditer(raw_line))
        if not matches:
            continue
        text = _LRC_LINE_RE.sub("", raw_line).strip()
        if not text:
            continue
        for m in matches:
            mins = int(m.group(1))
            secs = int(m.group(2))
            frac = m.group(3) or "0"
            if len(frac) == 1:
                ms = int(frac) * 100
            elif len(frac) == 2:
                ms = int(frac) * 10
            else:
                ms = int(frac[:3])
            lines.append({"time_sec": round(mins * 60 + secs + ms / 1000.0, 3), "text": text})
    lines.sort(key=lambda item: item["time_sec"])
    return lines


def _normalize_lyric_lines(payload: dict[str, Any]) -> list[dict[str, Any]]:
    lrc = str(payload.get("lrc") or "")
    if lrc:
        parsed = _parse_lrc_lines(lrc)
        if parsed:
            return parsed
    raw_lines = payload.get("lines")
    if isinstance(raw_lines, list) and raw_lines:
        out: list[dict[str, Any]] = []
        # dsh-music-panel lyric lines use `t` in seconds (or ms if large/explicit `timeMs`)
        for item in raw_lines:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or item.get("line") or "").strip()
            if not text:
                continue
            if item.get("time_sec") is not None:
                t_sec = float(item["time_sec"])
            elif item.get("timeMs") is not None:
                t_sec = float(item["timeMs"]) / 1000.0
            elif item.get("t") is not None:
                t_sec = float(item["t"])
            elif item.get("time") is not None:
                t_sec = float(item["time"])
            else:
                t_sec = 0.0
            out.append({"time_sec": round(max(0.0, t_sec), 3), "text": text})
        if out:
            return out
    return []


# ── aiohttp HTTP Proxy Handlers for Browser <audio> & Cover Art ───────────────

async def _proxy_stream_response(request: web.Request, upstream_url: str) -> web.StreamResponse:
    req_headers: dict[str, str] = {}
    if "Range" in request.headers:
        req_headers["Range"] = request.headers["Range"]
    method = request.method.upper()
    client = _get_stream_http()

    try:
        stream_ctx = client.stream(method, upstream_url, headers=req_headers)
        up = await stream_ctx.__aenter__()
    except httpx.TimeoutException as exc:
        log.warning("Upstream music stream timeout: %s", exc)
        return web.json_response({"ok": False, "error": "音乐上游响应超时"}, status=504)
    except httpx.RequestError as exc:
        log.warning("Upstream music stream error: %s", exc)
        return web.json_response({"ok": False, "error": "音乐上游连接失败"}, status=502)

    try:
        resp_headers: dict[str, str] = {}
        for h in ("content-type", "content-length", "content-range", "accept-ranges", "cache-control", "etag"):
            val = up.headers.get(h)
            if val is not None:
                resp_headers[h] = val
        if "accept-ranges" not in resp_headers:
            resp_headers["accept-ranges"] = "bytes"
        resp_headers["x-content-type-options"] = "nosniff"

        out = web.StreamResponse(status=up.status_code, headers=resp_headers)
        await out.prepare(request)
        if method != "HEAD":
            try:
                async for chunk in up.aiter_bytes(chunk_size=32768):
                    if not chunk:
                        continue
                    await out.write(chunk)
            except (ConnectionError, asyncio.CancelledError, httpx.HTTPError):
                pass
        try:
            await out.write_eof()
        except Exception:
            pass
        return out
    finally:
        await stream_ctx.__aexit__(None, None, None)


async def handle_music_providers(request: web.Request) -> web.Response:
    return web.json_response(await get_music_providers())


async def handle_music_search(request: web.Request) -> web.Response:
    q = (request.query.get("q") or "").strip()
    source = (request.query.get("source") or request.query.get("provider") or "").strip()
    try:
        raw_limit = int(request.query.get("limit") or 8)
    except ValueError:
        raw_limit = 8
    limit = max(1, min(15, raw_limit))
    res = await resolve_playable_tracks(q, preferred_source=source, limit=limit,
                                        quality=online_quality(request.query.get("quality")))
    return web.json_response(res)


async def handle_music_online_stream(request: web.Request) -> web.StreamResponse:
    provider = (request.query.get("provider") or "").strip()
    track_id = (request.query.get("id") or "").strip()
    if not provider or not track_id:
        return web.json_response({"ok": False, "error": "missing provider or id"}, status=400)
    qs = urllib.parse.urlencode({"provider": provider, "id": track_id,
                                 "quality": online_quality(request.query.get("quality"))})
    return await _proxy_stream_response(request, f"{DSH_MUSIC_BASE}/online/stream?{qs}")


async def handle_music_local_stream(request: web.Request) -> web.StreamResponse:
    path = (request.query.get("path") or "").strip()
    if not path:
        return web.json_response({"ok": False, "error": "missing path"}, status=400)
    qs = urllib.parse.urlencode({"path": path})
    return await _proxy_stream_response(request, f"{DSH_MUSIC_BASE}/stream?{qs}")


async def handle_music_local_cover(request: web.Request) -> web.StreamResponse:
    path = (request.query.get("path") or "").strip()
    if not path:
        return web.Response(status=404)
    qs = urllib.parse.urlencode({"path": path})
    return await _proxy_stream_response(request, f"{DSH_MUSIC_BASE}/cover?{qs}")


async def handle_music_online_lyrics(request: web.Request) -> web.Response:
    provider = (request.query.get("provider") or "").strip()
    track_id = (request.query.get("id") or "").strip()
    if not provider or not track_id:
        return web.json_response({"ok": False, "lines": []}, status=400)
    try:
        r = await _get_http().get(
            f"{DSH_MUSIC_BASE}/online/lyric",
            params={"provider": provider, "id": track_id},
            timeout=6.0,
        )
        if r.status_code == 200:
            data = r.json()
            lines = _normalize_lyric_lines(data if isinstance(data, dict) else {})
            if lines:
                return web.json_response({"ok": True, "source": data.get("source", provider), "lines": lines})
    except Exception:
        pass
    # Fallback to /online/best-lyric when title is supplied
    title = (request.query.get("title") or "").strip()
    artist = (request.query.get("artist") or "").strip()
    if title:
        try:
            r2 = await _get_http().get(
                f"{DSH_MUSIC_BASE}/online/best-lyric",
                params={"provider": provider, "id": track_id, "title": title, "artist": artist},
                timeout=6.0,
            )
            if r2.status_code == 200:
                d2 = r2.json()
                match = d2.get("match") if isinstance(d2, dict) else None
                if isinstance(match, dict):
                    lines = _normalize_lyric_lines(match)
                    if lines:
                        return web.json_response({"ok": True, "source": match.get("source", provider), "lines": lines})
        except Exception:
            pass
    return web.json_response({"ok": False, "lines": []})


def _is_safe_cover_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if not h:
        return False
    # Reject raw IP literals (prevents loopback / LAN / link-local SSRF)
    try:
        ipaddress.ip_address(h)
        return False
    except ValueError:
        pass
    return any(h == s or h.endswith("." + s) for s in COVER_ALLOWED_SUFFIXES)


async def handle_music_cover_proxy(request: web.Request) -> web.Response:
    raw_url = (request.query.get("url") or "").strip()
    if not raw_url.startswith(("http://", "https://")):
        return web.Response(status=400)
    current_url = raw_url
    headers = {"User-Agent": "VoiceAgent-CoverProxy/1.0"}
    try:
        # Manually follow up to 2 redirects, re-validating every hop against COVER_ALLOWED_SUFFIXES
        for _ in range(3):
            parsed = urllib.parse.urlparse(current_url)
            if parsed.scheme not in ("http", "https") or not _is_safe_cover_host(parsed.hostname or ""):
                return web.Response(status=403)
            async with _get_cover_http().stream("GET", current_url, headers=headers) as r:
                if r.status_code in (301, 302, 303, 307, 308):
                    loc = (r.headers.get("location") or "").strip()
                    if not loc:
                        return web.Response(status=404)
                    current_url = urllib.parse.urljoin(current_url, loc)
                    continue
                if r.status_code != 200:
                    return web.Response(status=404)
                ct = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
                if ct not in COVER_ALLOWED_CONTENT_TYPES:
                    return web.Response(status=415)
                chunks: list[bytes] = []
                total = 0
                async for chunk in r.aiter_bytes(chunk_size=16384):
                    total += len(chunk)
                    if total > COVER_MAX_BYTES:
                        return web.Response(status=413)
                    chunks.append(chunk)
                return web.Response(
                    body=b"".join(chunks),
                    content_type=ct,
                    headers={
                        "Cache-Control": "public, max-age=86400",
                        "X-Content-Type-Options": "nosniff",
                    },
                )
    except Exception:
        pass
    return web.Response(status=404)
