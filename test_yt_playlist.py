import json
import sys
from types import ModuleType
from unittest import TestCase
from unittest.mock import MagicMock, patch

import ig_chrome


ORIGIN = "https://www.youtube.com"
PLAYLIST = ORIGIN + "/playlist?list=WL"
FIRST = "01abcDEF_-Z"
SECOND = "Zyx98765432"


def grid(*rows):
    return {"origin": ORIGIN, "path": "/playlist", "onPlaylist": True, "rows": rows}


def video(video_id, caption=None):
    return {"id": f"yt:{video_id}", "url": f"{ORIGIN}/watch?v={video_id}", "kind": "youtube", "caption": caption}


class PlaylistURLTest(TestCase):
    def test_share_urls_normalize(self):
        for playlist_id in ("WL", "LL", "PLabc_123-DEF"):
            with self.subTest(playlist_id=playlist_id):
                url = f"https://youtube.com/playlist?si=share-token&list={playlist_id}&feature=shared#share"
                self.assertEqual(ig_chrome.playlist_url(url), f"{ORIGIN}/playlist?list={playlist_id}")

    def test_only_exact_https_playlist_urls_with_one_safe_list(self):
        for url in (
            None, PLAYLIST.replace("https://", "http://"), PLAYLIST.replace("/playlist", "/watch"),
            PLAYLIST.replace("youtube.com", "youtube.com.evil.example"),
            PLAYLIST.replace("youtube.com", "youtube.com@evil.example"),
            PLAYLIST.replace("youtube.com", "evil.example@youtube.com"),
            PLAYLIST.replace("youtube.com", "youtube.com:443"),
            PLAYLIST.replace("/playlist", "/p\tlaylist"),
            PLAYLIST.replace("/playlist", "/playlist/"), PLAYLIST + "&l%69st=LL",
            PLAYLIST + "&list=", PLAYLIST.replace("WL", ""), PLAYLIST.replace("WL", "%2F%3F"),
        ):
            with self.subTest(url=url):
                self.assertIsNone(ig_chrome.playlist_url(url))


class PlaylistDiscoveryTest(TestCase):
    def test_public_scan_opens_and_closes_only_its_temporary_tab(self):
        port = 9222
        socket = f"ws://127.0.0.1:{port}/devtools/browser/deadbeef"
        version = {"Browser": "Chrome/150.0", "webSocketDebuggerUrl": socket}
        targets = [{"type": "page", "id": "borrowed", "url": PLAYLIST + "&si=noise"}]
        results = iter([
            {"targetId": "temporary"}, {"sessionId": "dedicated"}, {"result": {"value": "Chrome/150.0"}},
            {}, {"result": {"value": grid({"id": FIRST, "caption": " One "})}}, {"success": True},
        ])
        connect = MagicMock()
        ws_mod = ModuleType("websockets")
        ws_exc = ModuleType("websockets.exceptions")
        ws_exc.WebSocketException = Exception
        ws_sync = ModuleType("websockets.sync")
        ws_client = ModuleType("websockets.sync.client")
        ws_client.connect = connect
        fake_ws = {
            "websockets": ws_mod,
            "websockets.exceptions": ws_exc,
            "websockets.sync": ws_sync,
            "websockets.sync.client": ws_client,
        }
        with patch.object(ig_chrome, "_loopback_json", side_effect=[version, targets]), patch.dict(
            sys.modules, fake_ws
        ):
            ws = connect.return_value.__enter__.return_value
            commands = []
            ws.send.side_effect = lambda value: commands.append(json.loads(value))
            ws.recv.side_effect = lambda **_: json.dumps({"id": commands[-1]["id"], "result": next(results)})
            self.assertEqual(ig_chrome.collect_playlist(None, 1, cdp_port=port),
                             (PLAYLIST, [video(FIRST, "One")], "limit"))
        self.assertEqual([(c["method"], c["params"]) for c in commands if c["method"] != "Runtime.evaluate"], [
            ("Target.createTarget", {"url": "about:blank", "background": True}),
            ("Target.attachToTarget", {"targetId": "temporary", "flatten": True}),
            ("Page.navigate", {"url": PLAYLIST}),
            ("Target.closeTarget", {"targetId": "temporary"}),
        ])


class PlaylistPacingTest(TestCase):
    def scan(self, states, *, seconds=30, limit=None):
        now = 0.0
        reads, scrolls = [], []

        def sleep(interval):
            nonlocal now
            now += interval

        def evaluate(method, params, session, *, until):
            if "window.scrollTo" in params["expression"]:
                scrolls.append(now)
                return {}
            state = states[min(len(reads), len(states) - 1)]
            reads.append(now)
            if state is None:
                sleep(until - now)
                raise TimeoutError
            return {"result": {"value": state}}

        with patch.object(ig_chrome, "monotonic", lambda: now), patch.object(ig_chrome, "sleep", sleep):
            rows, end = ig_chrome._collect_playlist(evaluate, "session", PLAYLIST, limit, scan_seconds=seconds)
        return rows, end, now, reads, scrolls

    def test_keeps_playlist_order_deduplicates_and_paces_until_idle(self):
        rows, end, elapsed, reads, scrolls = self.scan([
            grid({"id": FIRST, "caption": " First "}, {"id": "invalid"}),
            grid({"id": FIRST, "caption": "duplicate"}, {"id": SECOND, "caption": " "}),
        ])
        self.assertEqual((rows, end, elapsed), ([video(FIRST, "First"), video(SECOND)], "idle", 15.5))
        self.assertGreaterEqual(min(b - a for a, b in zip(reads, reads[1:])), .5)
        self.assertGreaterEqual(min(b - a for a, b in zip(scrolls, scrolls[1:])), 1.5)

    def test_partial_timeout_keeps_visible_video(self):
        rows, end, elapsed, _, _ = self.scan([grid({"id": FIRST}), None], seconds=2)
        self.assertEqual((rows, end, elapsed), ([video(FIRST)], "timeout", 2))

    def test_empty_access_and_redirect_are_not_successful_scans(self):
        for state, error in (
            (grid(), "No playable entries"),
            ({"origin": "https://accounts.google.com", "path": "/signin", "login": True}, "needs login"),
            ({"origin": ORIGIN, "path": "/playlist"}, "redirected away"),
        ):
            with self.subTest(state=state), self.assertRaisesRegex(RuntimeError, error):
                self.scan([state])
