import unittest
from types import SimpleNamespace
from unittest.mock import patch

from yt_capture import CaptionUnavailable, capture_captions


VIDEO_ID = "abcdefghijk"
POST = {"id": f"yt:{VIDEO_ID}", "url": f"https://www.youtube.com/watch?v={VIDEO_ID}"}


class FetchedTranscript(list):
    video_id = VIDEO_ID
    language_code = "en-GB"
    is_generated = True


def fetched(*rows):
    return FetchedTranscript(SimpleNamespace(start=start, text=text) for start, text in rows)


class CaptureTests(unittest.TestCase):
    @patch("yt_capture._fetch_native")
    def test_orders_segments_and_normalizes_output(self, producer):
        producer.return_value = fetched((4.8, " later\n text "), (0.6, "first"), (0.3, "earliest"), (2, "\n"))
        self.assertEqual(capture_captions({**POST, "caption": " Test  title "}, "learning"), {
            **POST,
            "kind": "youtube",
            "collection": "learning",
            "speech_language": "en",
            "transcript": "earliest first later text",
            "caption": "Test title",
            "frames": [],
            "media": {"caption_source": "youtube", "language_code": "en-gb", "generated": True},
            "segments": [
                {"seconds": 0, "text": "earliest"},
                {"seconds": 0, "text": "first"},
                {"seconds": 4, "text": "later text"},
            ],
        })

    @patch("yt_capture._fetch_native")
    def test_invalid_identity_is_rejected_before_fetch(self, producer):
        for post in ({**POST, "id": VIDEO_ID}, {**POST, "url": POST["url"] + "&t=1"},
                     {**POST, "id": "yt:aaaaaaaaaaa"}):
            with self.subTest(post=post), self.assertRaises(CaptionUnavailable) as error:
                capture_captions(post, None)
            self.assertEqual(error.exception.reason, "caption_error")
        producer.assert_not_called()

    @patch("yt_capture._fetch_native")
    def test_rejects_non_english_and_blank_transcripts(self, producer):
        foreign = fetched((0, "hola"))
        foreign.language_code = "es"
        for result in (foreign, fetched((0, " \n"))):
            producer.return_value = result
            with self.assertRaises(CaptionUnavailable) as error:
                capture_captions(POST, None)
            self.assertEqual(error.exception.reason, "captions_missing")
            self.assertFalse(error.exception.retryable)

    @patch("yt_capture._fetch_native")
    def test_rejects_unusable_segments_and_mismatched_metadata(self, producer):
        mismatch = fetched((0, "wrong video"))
        mismatch.video_id = "aaaaaaaaaaa"
        for result in (fetched((float("nan"), "word")), fetched((-0.5, "word")),
                       fetched((True, "word")), fetched((0, ["word"])), mismatch):
            producer.return_value = result
            with self.assertRaises(CaptionUnavailable) as error:
                capture_captions(POST, None)
            self.assertEqual(error.exception.reason, "caption_error")

    @patch("yt_capture._fetch_native")
    def test_transient_retries_at_most_once(self, producer):
        transient = CaptionUnavailable("caption_transport", "timeout", retryable=True)
        producer.side_effect = [transient, fetched((0, "retried"))]
        self.assertIsNone(capture_captions(POST, None)["caption"])
        self.assertEqual(producer.call_count, 2)
        producer.reset_mock(side_effect=True)
        producer.side_effect = [transient, transient, fetched((0, "unexpected attempt"))]
        with self.assertRaises(CaptionUnavailable) as error:
            capture_captions(POST, None)
        self.assertEqual(error.exception.reason, "caption_transport")
        self.assertTrue(error.exception.retryable)
        self.assertEqual(producer.call_count, 2)

    @patch("yt_capture._fetch_native")
    def test_access_block_is_deferred_not_retried(self, producer):
        producer.side_effect = CaptionUnavailable("access_blocked", "rate limited", retryable=True)
        with self.assertRaises(CaptionUnavailable) as error:
            capture_captions(POST, None)
        self.assertEqual(error.exception.reason, "access_blocked")
        self.assertTrue(error.exception.retryable)
        producer.assert_called_once_with(VIDEO_ID)
