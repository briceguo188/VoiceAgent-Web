"""Synthetic providers verify what the bridge requests, not just metadata labels."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
import music_bridge as music


class MusicDefaults(unittest.IsolatedAsyncioTestCase):
    async def test_quality_requests_and_selection(self):
        for source, quality, provider, expected in [
            ("", "", "qq", "high"), ("netease", "standard", "netease", "standard"),
            ("qq", "lossless", "qq", "lossless"), ("", "bad", "qq", "high"),
        ]:
            calls = []

            def stub(req):
                calls.append((req.url.path, req.url.params))
                return httpx.Response(200, json={"ok": True, "results": [{"id": "42"}],
                                                 "preview": False, "quality": "standard"})

            async with httpx.AsyncClient(transport=httpx.MockTransport(stub)) as http:
                with patch.object(music, "_get_http", return_value=http):
                    choice = await music.resolve_playable_tracks("sample", preferred_source=source,
                                                                 quality=quality)
            self.assertEqual(choice["provider"], provider)
            self.assertEqual(calls[0][1]["provider"], provider)
            self.assertEqual(calls[1][1]["quality"], expected)
            track = choice["tracks"][0]
            self.assertEqual(track["quality"], "standard")
            self.assertEqual(parse_qs(urlsplit(track["stream_url"]).query)["quality"], [expected])

    async def test_manual_stream_respects_quality(self):
        for requested, expected in [("", "high"), ("hires", "hires"), ("x&bad=1", "high")]:
            req = SimpleNamespace(query={"id": "42", "provider": "qq", "quality": requested})
            with patch.object(music, "_proxy_stream_response") as proxy:
                await music.handle_music_online_stream(req)
            self.assertEqual(parse_qs(urlsplit(proxy.await_args.args[1]).query),
                             {"id": ["42"], "provider": ["qq"], "quality": [expected]})

    async def test_unavailable_qq_does_not_override_full_track(self):
        async def search(source, query, limit, quality):
            return [{"playable": True, "preview": source == "qq"}]
        with patch.object(music, "_search_provider_playable", side_effect=search):
            self.assertEqual((await music.resolve_playable_tracks("sample"))["provider"], "netease")
