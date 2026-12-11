"""Scoped artwork for the 2.16" companion. Only resolved catalog entries can issue tickets."""
from __future__ import annotations

import asyncio
import io
import logging
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

from music_bridge import (
    COVER_ALLOWED_CONTENT_TYPES, DSH_MUSIC_BASE, _get_cover_http, _is_safe_cover_host,
)

log = logging.getLogger("voice-agent.xiaozhi.art")
ART_SIDE = 128
ART_MAX = 24576
SOURCE_MAX = 3 * 1024 * 1024
ART_TICKET = re.compile(r"[a-f0-9]{24}\Z")
REDIRECTS = {301, 302, 303, 307, 308}


def _provider_url(url: str) -> str | None:
    # Some catalogs still print http:// links for the same HTTPS CDNs.
    if not url or len(url) > 2048 or any(c.isspace() or c == "\\" for c in url):
        return None
    try:
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or parts.port not in (None, 443) or
                parts.username is not None or parts.password is not None or
                parts.fragment or not _is_safe_cover_host(parts.hostname or "")):
            return None
    except ValueError:
        return None
    return urlunsplit(("https", parts.hostname or "", parts.path or "/", parts.query, ""))


def _source(track: dict) -> tuple[str, bool] | None:
    raw = str(track.get("cover_url") or "")
    if not raw or len(raw) > 8192:
        return None
    try:
        parts = urlsplit(raw)
        query = parse_qs(parts.query, max_num_fields=2, strict_parsing=True)
    except ValueError:
        return None
    if parts.scheme or parts.netloc or parts.fragment:
        return None
    if parts.path == "/api/music/cover-proxy" and set(query) == {"url"} and len(query["url"]) == 1:
        url = _provider_url(query["url"][0])
        return (url, False) if url else None
    if parts.path == "/api/music/local/cover" and track.get("provider") == "local":
        ids = query.get("path")
        if set(query) == {"path"} and ids == [track.get("id")] and ids[0] and len(ids[0]) < 1024:
            return (f"{DSH_MUSIC_BASE}/cover?" + urlencode({"path": ids[0]}), True)
    return None


def _thumbnail(data: bytes) -> bytes | None:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP", "GIF", "AVIF"]) as im:
        if im.width * im.height > 4_194_304 or max(im.size) > 3072:
            return None
        im = ImageOps.exif_transpose(im)
        rgb = ImageOps.fit(im.convert("RGB"), (ART_SIDE, ART_SIDE), method=Image.Resampling.LANCZOS)
        out = io.BytesIO()
        rgb.save(out, "JPEG", quality=78, optimize=True, progressive=False, subsampling=2)
        data = out.getvalue()
        return data if len(data) <= ART_MAX else None


async def _read_cover(source: str, local: bool) -> bytes | None:
    client = _get_cover_http()
    url = source
    for _ in range(3):
        async with client.stream("GET", url, headers={"Accept": "image/*", "Accept-Encoding": "identity",
                                                     "User-Agent": "VoiceAgent-Companion/1.0"}) as response:
            if response.status_code in REDIRECTS:
                # A local path never redirects to an external destination; each CDN hop is revalidated.
                proposed = response.headers.get("Location", "")
                url = _provider_url(urljoin(url, proposed)) if (proposed and not local) else None
                if not url:
                    return None
                continue
            ct = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if response.status_code != 200 or ct not in COVER_ALLOWED_CONTENT_TYPES:
                return None
            clen = response.headers.get("Content-Length", "")
            if clen.isdigit() and int(clen) > SOURCE_MAX:
                return None
            payload = bytearray()
            async for chunk in response.aiter_bytes(16384):
                if len(payload) + len(chunk) > SOURCE_MAX:
                    return None
                payload.extend(chunk)
            return bytes(payload) if payload else None
    return None


@dataclass
class _Art:
    source: tuple[str, bool]
    data: bytes | None = None
    retry_after: float = 0
    job: asyncio.Task | None = None


class MusicArt:
    def __init__(self, capacity: int = 32, concurrent: int = 3):
        self.capacity = capacity
        self.concurrent = concurrent
        self.entries: OrderedDict[str, _Art] = OrderedDict()
        self.index: dict[tuple[str, bool], str] = {}
        self.active = 0

    def register(self, track: dict) -> str:
        source = _source(track)
        if not source:
            return ""
        old = self.index.get(source)
        if old is not None:
            self.entries.move_to_end(old)
            return old
        if len(self.entries) >= self.capacity:
            for key, art in self.entries.items():
                if not art.job:
                    self.entries.pop(key)
                    self.index.pop(art.source, None)
                    break
            else:
                return ""
        ticket = secrets.token_hex(12)
        self.entries[ticket] = _Art(source)
        self.index[source] = ticket
        return ticket

    async def get(self, ticket: str) -> bytes | None:
        entry = self.entries.get(ticket) if ART_TICKET.fullmatch(ticket) else None
        if entry is None:
            return None
        self.entries.move_to_end(ticket)
        if entry.data is not None or time.monotonic() < entry.retry_after:
            return entry.data
        if entry.job is None:
            if self.active >= self.concurrent:
                return None
            self.active += 1
            entry.job = asyncio.create_task(self._load(entry))
        return await asyncio.shield(entry.job)

    async def _load(self, entry: _Art) -> bytes | None:
        try:
            async with asyncio.timeout(6):
                content = await _read_cover(*entry.source)
            if content:
                entry.data = await asyncio.to_thread(_thumbnail, content)
            return entry.data
        except Exception as exc:
            # Provider failures or missing Pillow only affect artwork, not audio.
            log.debug("Artwork not available (%s)", type(exc).__name__)
            return None
        finally:
            entry.retry_after = time.monotonic() + 30
            entry.job = None
            self.active -= 1
