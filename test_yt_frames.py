from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from yt_frames import capture_frame


class FrameTests(unittest.TestCase):
    @patch("yt_frames.ig_chrome._cdp_endpoint", return_value=("ws://loopback", []))
    @patch("yt_frames.ig_chrome._temporary_scan")
    def test_out_of_tolerance_frame_does_not_replace_destination(self, temporary_scan, _discover):
        url = "https://www.youtube.com/watch?v=abcdefghijk"
        image = b"\xff\xd8fake transport payload\xff\xd9"
        playhead = 22.99

        def scan(endpoint, limit, budget, _standalone, read, _view):
            def call(_method, _params, _session, *, until):
                return {"result": {"value": {"time": playhead, "jpeg": b64encode(image).decode()}}}

            result, reason = read(call, "temporary-session", endpoint[1], limit, scan_seconds=budget)
            return endpoint[1], result, reason

        temporary_scan.side_effect = scan
        with TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            self.assertEqual(capture_frame(url, 20, path, cdp_port=9222), 23)
            self.assertEqual(path.read_bytes(), image)

            # Both observations round to 23, but only the first is within three seconds.
            playhead = 23.01
            path.write_bytes(b"caller contents")
            with self.assertRaises(RuntimeError):
                capture_frame(url, 20, path, cdp_port=9222)
            self.assertEqual(path.read_bytes(), b"caller contents")
