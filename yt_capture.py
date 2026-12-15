"""Capture native YouTube captions for the collection pipeline."""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit
from xml.etree.ElementTree import ParseError


class CaptionUnavailable(RuntimeError):
    """A compact capture failure; retryable allows a later stage attempt."""

    def __init__(self, reason: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable


_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_ENGLISH = re.compile(r"en(?:-[a-z0-9]{1,8})*")
_WATCH_URL = "https://www.youtube.com/watch?v="
_REQUEST_TIMEOUT = (5, 10)


def _english_code(value: object) -> str:
    code = value.strip().lower() if isinstance(value, str) else ""
    return code if _ENGLISH.fullmatch(code) else ""


def _http_failure(status: int | None) -> CaptionUnavailable:
    if status == 429:
        return CaptionUnavailable("access_blocked", "YouTube rate-limited caption access", retryable=True)
    if status in {401, 403}:
        return CaptionUnavailable("access_blocked", "YouTube denied caption access")
    if status in {404, 410}:
        return CaptionUnavailable("video_unavailable", "YouTube video or captions are unavailable")
    if status == 408 or (status is not None and 500 <= status < 600):
        return CaptionUnavailable("caption_transport", "YouTube caption request failed temporarily", retryable=True)
    return CaptionUnavailable("caption_error", "YouTube caption request failed")


def _fetch_native(video_id: str):
    try:
        import requests
        import youtube_transcript_api as transcripts
        from yt_cortex import YouTubeTranscriptApi
    except ImportError:
        raise CaptionUnavailable("caption_error", "YouTube caption dependencies are unavailable") from None

    # The library accepts a caller-owned Session via http_client (v1.2.4 _api.py).
    class CaptionSession(requests.Session):
        def send(self, request, **kwargs):
            target = urlsplit(request.url)
            if target.scheme != "https" or target.netloc not in {"www.youtube.com", "youtube.com"}:
                raise CaptionUnavailable("caption_error", "YouTube returned an unexpected caption endpoint")
            kwargs["timeout"] = _REQUEST_TIMEOUT
            request.headers.pop("Cookie", None)
            return super().send(request, **kwargs)

    try:
        with CaptionSession() as session:
            session.trust_env = False  # No ambient proxies or netrc authentication.
            tracks = YouTubeTranscriptApi(http_client=session).list(video_id)
            candidates = (
                (track, code)
                for track in tracks
                if (code := _english_code(track.language_code))
            )
            # Prefer manually authored English, then generic English within that class.
            selected = min(candidates, key=lambda item: (item[0].is_generated, item[1] != "en"), default=None)
            if selected is None:
                raise CaptionUnavailable("captions_missing", "No native English captions are available")
            return selected[0].fetch()
    except (transcripts.NoTranscriptFound, transcripts.TranscriptsDisabled):
        raise CaptionUnavailable("captions_missing", "No native English captions are available") from None
    except (transcripts.VideoUnavailable, transcripts.VideoUnplayable):
        raise CaptionUnavailable("video_unavailable", "YouTube video is unavailable") from None
    except transcripts.RequestBlocked:
        raise CaptionUnavailable("access_blocked", "YouTube blocked caption access", retryable=True) from None
    except (transcripts.AgeRestricted, transcripts.PoTokenRequired, transcripts.FailedToCreateConsentCookie):
        raise CaptionUnavailable("access_blocked", "YouTube requires restricted caption access") from None
    except (transcripts.YouTubeRequestFailed, requests.exceptions.HTTPError) as exc:
        # v1.2.4 wraps HTTPError without retaining response except in exception context.
        original = exc if isinstance(exc, requests.exceptions.HTTPError) else exc.__context__
        response = original.response if isinstance(original, requests.exceptions.HTTPError) else None
        raise _http_failure(response.status_code if response is not None else None) from None
    except requests.exceptions.SSLError:
        raise CaptionUnavailable("caption_error", "YouTube caption TLS validation failed") from None
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError):
        raise CaptionUnavailable("caption_transport", "YouTube caption connection failed temporarily", retryable=True) from None
    except (transcripts.YouTubeTranscriptApiException, requests.exceptions.RequestException,
            ParseError, AttributeError, KeyError, TypeError, ValueError):
        raise CaptionUnavailable("caption_error", "YouTube returned unusable caption data") from None


def capture_captions(post: dict, collection: str | None) -> dict:
    """Capture native English text, retrying only transient transport failures once."""
    post_id = post.get("id")
    url = post.get("url")
    if (not isinstance(post_id, str) or not post_id.startswith("yt:")
            or not _VIDEO_ID.fullmatch(post_id[3:]) or url != _WATCH_URL + post_id[3:]):
        raise CaptionUnavailable("caption_error", "Expected a matching YouTube ID and canonical watch URL")

    video_id = post_id[3:]
    try:
        fetched = _fetch_native(video_id)
    except CaptionUnavailable as exc:
        if exc.reason != "caption_transport" or not exc.retryable:
            raise
        fetched = _fetch_native(video_id)

    code = _english_code(fetched.language_code)
    if not code:
        raise CaptionUnavailable("captions_missing", "No native English captions are available")
    if fetched.video_id != video_id or not isinstance(fetched.is_generated, bool):
        raise CaptionUnavailable("caption_error", "YouTube returned invalid caption metadata")

    rows = []
    for snippet in fetched:
        start, text = snippet.start, snippet.text
        if (type(start) not in (int, float) or start < 0
                or (isinstance(start, float) and not math.isfinite(start)) or not isinstance(text, str)):
            raise CaptionUnavailable("caption_error", "YouTube returned an invalid caption segment")
        text = " ".join(text.split())
        if text:
            rows.append((start, text))
    if not rows:
        raise CaptionUnavailable("captions_missing", "YouTube returned no usable English caption text")
    rows.sort(key=lambda row: row[0])
    segments = [{"seconds": int(start), "text": text} for start, text in rows]
    title = post.get("caption")
    title = " ".join(title.split()) if isinstance(title, str) else ""
    return {
        "id": post_id,
        "url": url,
        "kind": "youtube",
        "collection": collection,
        "speech_language": "en",
        "transcript": " ".join(segment["text"] for segment in segments),
        "caption": title or None,
        "frames": [],
        "media": {"caption_source": "youtube", "language_code": code, "generated": fetched.is_generated},
        "segments": segments,
    }
