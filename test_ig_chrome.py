from unittest import TestCase
from unittest.mock import patch

import ig_chrome


SAVED = "https://www.instagram.com/a.b_c/saved/favorites/12345/"
PORT = 9222
SOCKET = f"ws://127.0.0.1:{PORT}/devtools/browser/deadbeef"


class SavedDiscoveryTest(TestCase):
    def test_collection_normalizes_only_saved_routes(self):
        for path in ("saved", "saved/all-posts", "saved/favorites/12345", "saved/legacy-slug"):
            with self.subTest(path=path):
                self.assertEqual(ig_chrome._saved_url(f"https://instagram.com/a.b_c/{path}?igsh=abc_123"),
                                 f"https://www.instagram.com/a.b_c/{path}/")
        for value in (
            "https://www.instagram.com.evil.example/a/saved/",
            "https://www.instagram.com/../saved/",
            "https://www.instagram.com/other/saved/slug/NaN/",
            "https://www.instagram.com/other/saved/slug/1/more/",
            "https://www.instagram.com/other/saved/?next=https://evil.example/",
            "https://www.instagram.com/other/saved/?igsh=abc&next=elsewhere",
            "http://www.instagram.com/other/saved/",
        ):
            with self.subTest(value=value):
                self.assertIsNone(ig_chrome._saved_url(value))

    def test_untrusted_version_never_reaches_tab_discovery_or_websocket(self):
        for product, socket in (
            ("Firefox/140", SOCKET),
            ("Chrome/150.0", SOCKET.replace("127.0.0.1", "example.com")),
            ("Chrome/150.0", SOCKET.replace("127.0.0.1", "localhost")),
            ("Chrome/150.0", SOCKET.replace(":9222", ":9223")),
            ("Chrome/150.0", SOCKET.replace("/browser/", "/page/")),
            ("Chrome/150.0", SOCKET.replace(":9222", ":9222@evil.example")),
            ("Chrome/150.0", SOCKET + "?redirect=other"),
            ("Chrome/150.0", SOCKET + "/.."),
            ("Chrome/150.0", SOCKET.replace("ws://", "wss://")),
        ):
            with self.subTest(product=product, socket=socket), patch.object(
                ig_chrome, "_loopback_json", return_value={"Browser": product, "webSocketDebuggerUrl": socket}
            ) as get_json:
                with self.assertRaisesRegex(RuntimeError, "No trusted Chrome CDP endpoint"):
                    ig_chrome.collect_saved(None, 1, cdp_port=PORT)
                get_json.assert_called_once_with(PORT, "/json/version")

    def test_invalid_port_never_reaches_discovery(self):
        with patch.object(ig_chrome, "_loopback_json") as get_json:
            for port in (True, 0, 65536, "9222", 9222.0):
                with self.subTest(port=port), self.assertRaisesRegex(RuntimeError, "--cdp-port"):
                    ig_chrome.collect_saved(None, 1, cdp_port=port)
            get_json.assert_not_called()

    def test_only_page_saved_urls_choose_route_not_tab_or_socket(self):
        version = {"Browser": "Chromium/150.0", "webSocketDebuggerUrl": SOCKET}
        page = {"type": "page", "id": "borrowed", "url": SAVED, "webSocketDebuggerUrl": "ws://evil.example/"}
        worker = {"type": "worker", "id": "worker", "url": SAVED}
        with patch.object(ig_chrome, "_loopback_json", side_effect=[version, [page, worker]]) as get_json:
            self.assertEqual(ig_chrome._cdp_and_collection(PORT, None), (SOCKET, SAVED, None))
            self.assertEqual([call.args for call in get_json.call_args_list],
                             [(PORT, "/json/version"), (PORT, "/json/list")])
        with patch.object(ig_chrome, "_loopback_json", side_effect=[version, [page, dict(page, id="second")]]):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                ig_chrome._cdp_and_collection(PORT, None)
        with patch.object(ig_chrome, "_loopback_json", side_effect=[version, []]):
            self.assertEqual(ig_chrome._cdp_and_collection(PORT, SAVED), (SOCKET, SAVED, None))


class SavedPacingTest(TestCase):
    def scan(self, seconds, *, blank=False, pending_read=False):
        now = 0.0
        reads, scrolls = [], []

        def sleep(interval):
            nonlocal now
            now += interval

        def evaluate(method, params, session, *, until):
            if "window.scrollTo" in params["expression"]:
                scrolls.append(now)
                return {}
            reads.append(now)
            if pending_read and len(reads) == 2:
                sleep(until - now)
                raise TimeoutError
            grid = {"origin": "https://www.instagram.com", "path": "/a.b_c/saved/favorites/12345",
                    "rows": [{"path": "/reel/one/", "kind": "video", "caption": None}]}
            if blank:
                grid = {"origin": "null", "path": "blank"}
            return {"result": {"value": grid}}

        with patch.object(ig_chrome, "monotonic", lambda: now), patch.object(ig_chrome, "sleep", sleep):
            if blank:
                with self.assertRaisesRegex(RuntimeError, "No Saved posts"):
                    ig_chrome._collect(evaluate, "session", SAVED, None, videos_only=False, scan_seconds=seconds)
                result = None
            else:
                result = ig_chrome._collect(evaluate, "session", SAVED, None, videos_only=False, scan_seconds=seconds)
        return result, now, reads, scrolls

    def test_idle_uses_last_new_post_and_paces_repeated_reads_and_scrolls(self):
        (rows, end), elapsed, reads, scrolls = self.scan(30)
        self.assertEqual(([row["id"] for row in rows], end), (["one"], "idle"))
        self.assertEqual(elapsed, 15)
        self.assertGreaterEqual(len(scrolls), 2)
        self.assertGreaterEqual(min(b - a for a, b in zip(reads, reads[1:])), 0.5)
        self.assertGreaterEqual(min(b - a for a, b in zip(scrolls, scrolls[1:])), 1.5)

    def test_scan_deadline_keeps_posts_if_next_read_times_out(self):
        (rows, end), elapsed, _, _ = self.scan(2, pending_read=True)
        self.assertEqual(([row["id"] for row in rows], end, elapsed), (["one"], "timeout", 2))

    def test_initial_blank_page_cannot_consume_the_full_scan_budget(self):
        _, elapsed, _, scrolls = self.scan(90, blank=True)
        self.assertEqual(elapsed, 15)
        self.assertEqual(scrolls, [])

    def test_fast_idle_stops_early_when_at_bottom_without_spinner(self):
        now = 0.0
        scrolls = []

        def sleep(interval):
            nonlocal now
            now += interval

        def evaluate(method, params, session, *, until):
            if "window.scrollTo" in params["expression"]:
                scrolls.append(now)
                return {}
            grid = {
                "origin": "https://www.instagram.com",
                "path": "/a.b_c/saved/favorites/12345",
                "rows": [{"path": "/reel/one/", "kind": "video", "caption": None}],
                "atBottom": True,
                "scrollHeight": 1200,
                "loading": False,
            }
            return {"result": {"value": grid}}

        with patch.object(ig_chrome, "monotonic", lambda: now), patch.object(ig_chrome, "sleep", sleep):
            rows, end = ig_chrome._collect(evaluate, "session", SAVED, None, videos_only=False, scan_seconds=30)
        self.assertEqual(([row["id"] for row in rows], end), (["one"], "idle"))
        self.assertLessEqual(now, 5.0)
        self.assertGreaterEqual(len(scrolls), 2)

    def test_stop_ids_ends_scan_once_known_streak_is_reached(self):
        now = 0.0
        known = {f"old{i}" for i in range(6)}

        def evaluate(method, params, session, *, until):
            if "window.scrollTo" in params["expression"]:
                return {}
            grid = {
                "origin": "https://www.instagram.com",
                "path": "/a.b_c/saved/favorites/12345",
                "rows": [
                    {"path": "/reel/fresh1/", "kind": "video", "caption": None},
                    *[{"path": f"/reel/old{i}/", "kind": "video", "caption": None} for i in range(6)],
                    {"path": "/reel/ignored/", "kind": "video", "caption": None},
                ],
                "atBottom": False,
                "scrollHeight": 4000,
                "loading": False,
            }
            return {"result": {"value": grid}}

        with patch.object(ig_chrome, "monotonic", lambda: now), patch.object(ig_chrome, "sleep", lambda _: None):
            rows, end = ig_chrome._collect(evaluate, "session", SAVED, None, videos_only=False, scan_seconds=30,
                                           stop_ids=known)
        self.assertEqual(end, "known")
        self.assertEqual([row["id"] for row in rows], ["fresh1", *(f"old{i}" for i in range(6))])
        self.assertNotIn("ignored", [row["id"] for row in rows])
