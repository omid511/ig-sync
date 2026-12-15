"""Fetch YouTube captions and render them as timestamped Markdown."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit


_VIDEO_ID_LENGTH = 11
_VIDEO_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtube-nocookie.com",
        "www.youtube-nocookie.com",
        "youtu.be",
        "www.youtu.be",
    }
)
_YOUTUBE_PATHS = frozenset({"shorts", "embed", "live", "v"})
_MARKDOWN_SPECIAL_CHARS = frozenset("\\`*_{}[]()#+-.!|<>~=+")


class CliError(Exception):
    """An expected, user-facing command-line error."""


class CaptionFetchError(CliError):
    """Captions could not be fetched or were unusable."""


def _is_video_id(value: str) -> bool:
    return len(value) == _VIDEO_ID_LENGTH and all(char in _VIDEO_ID_CHARS for char in value)


def _url_candidate(value: str) -> str:
    """Add a scheme for a bare, recognized YouTube host."""
    if "://" in value:
        return value
    if value.startswith("//"):
        return value
    host = value.split("/", 1)[0].lower()
    if host in _YOUTUBE_HOSTS:
        return f"https://{value}"
    return value


def parse_video_source(source: str) -> tuple[str, str]:
    """Return ``(video_id, source_url)`` for an ID or supported YouTube URL."""
    value = source.strip()
    if not value:
        raise CliError("a YouTube URL or 11-character video ID is required")
    if any(char.isspace() for char in value):
        raise CliError("the YouTube URL or video ID must not contain whitespace")
    if _is_video_id(value):
        return value, f"https://www.youtube.com/watch?v={value}"

    candidate = _url_candidate(value)
    try:
        parsed = urlsplit(candidate)
        host = parsed.hostname.lower() if parsed.hostname else ""
        port = parsed.port
    except ValueError as exc:
        raise CliError("malformed YouTube URL") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise CliError("use a YouTube URL or an 11-character video ID")
    if host not in _YOUTUBE_HOSTS:
        raise CliError("URL must point to youtube.com or youtu.be")
    if parsed.username is not None or parsed.password is not None or port is not None:
        raise CliError("malformed YouTube URL")

    segments = [segment for segment in parsed.path.split("/") if segment]
    video_id: str | None = None
    if host in {"youtu.be", "www.youtu.be"}:
        if len(segments) == 1:
            video_id = segments[0]
    elif segments == ["watch"]:
        values = parse_qs(parsed.query, keep_blank_values=True).get("v", [])
        if len(values) == 1:
            video_id = values[0]
    elif len(segments) == 2 and segments[0].lower() in _YOUTUBE_PATHS:
        video_id = segments[1]

    if video_id is None or not _is_video_id(video_id):
        raise CliError("could not find an 11-character video ID in that YouTube URL")
    if host.endswith("youtube-nocookie.com") and not (
        segments and segments[0].lower() == "embed"
    ):
        raise CliError("youtube-nocookie.com URLs must use the /embed/VIDEO_ID form")
    return video_id, f"https://www.youtube.com/watch?v={video_id}"


def extract_video_id(source: str) -> str:
    """Extract a video ID from a supported source."""
    return parse_video_source(source)[0]


def _normalise_languages(values: Sequence[str] | None) -> list[str]:
    raw_values = values or ["en"]
    languages: list[str] = []
    for raw_value in raw_values:
        for language in raw_value.split(","):
            language = language.strip()
            if not language:
                continue
            if not all(char.isalnum() or char in {"-", "_"} for char in language):
                raise CliError(
                    "language preferences must contain only letters, numbers, '-' or '_'"
                )
            if language not in languages:
                languages.append(language)
    if not languages:
        raise CliError("at least one non-empty language preference is required")
    return languages


def _compact_exception(exc: Exception) -> str:
    return " ".join(str(exc).split())


def _fetch_error_message(exc: Exception, languages: Sequence[str]) -> str:
    name = type(exc).__name__.lower()
    detail = _compact_exception(exc).lower()
    requested = ", ".join(languages)

    if any(
        marker in name or marker in detail
        for marker in (
            "ipblocked",
            "ip blocked",
            "requestblocked",
            "request blocked",
            "too many requests",
            "http 429",
            "status code: 429",
        )
    ):
        return "YouTube blocked requests from this IP; try again later or use another network"
    if any(
        marker in name or marker in detail
        for marker in (
            "transcriptsdisabled",
            "transcript disabled",
            "captions disabled",
            "notranscript",
            "no transcript",
            "no captions",
        )
    ):
        return f"no captions are available for this video in the requested language(s): {requested}"
    if any(
        marker in name or marker in detail
        for marker in ("videounavailable", "video unavailable", "private video", "members-only")
    ):
        return "the YouTube video is unavailable, private, or restricted"
    if any(
        marker in name or marker in detail
        for marker in (
            "timeout",
            "timed out",
            "connection",
            "network",
            "requestfailed",
            "request failed",
            "temporarily unavailable",
            "http error",
        )
    ):
        return "could not reach YouTube while fetching captions; check your network and try again"

    description = _compact_exception(exc) or type(exc).__name__
    if len(description) > 240:
        description = f"{description[:237]}..."
    return f"could not fetch captions ({description}); check the URL and try again"


def fetch_transcript(video_id: str, languages: Sequence[str]):
    """Fetch a transcript using the current youtube-transcript-api interface."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        return YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    except Exception as exc:
        raise CaptionFetchError(_fetch_error_message(exc, languages)) from exc


def escape_markdown(text: str) -> str:
    """Escape Markdown punctuation while retaining the caption's visible text."""
    return "".join(
        f"\\{character}" if character in _MARKDOWN_SPECIAL_CHARS else character
        for character in text.replace("\r\n", "\n").replace("\r", "\n")
    )


def _snippet_value(snippet: object, name: str, default: object = None) -> object:
    if isinstance(snippet, Mapping):
        return snippet.get(name, default)
    return getattr(snippet, name, default)


def _snippet_start(snippet: object) -> float:
    raw_start = _snippet_value(snippet, "start", 0.0)
    try:
        start = float(raw_start)
    except (TypeError, ValueError) as exc:
        raise CaptionFetchError("caption data contained an invalid timestamp") from exc
    if not math.isfinite(start) or start < 0:
        raise CaptionFetchError("caption data contained an invalid timestamp")
    return start


def _timestamp_url(source_url: str, seconds: int) -> str:
    parsed = urlsplit(source_url)
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True) if key != "t"]
    query.append(("t", f"{seconds}s"))
    return urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urlencode(query, doseq=True),
            parsed.fragment,
        )
    )


def _markdown_link(label: str, url: str) -> str:
    destination = f"<{url}>" if any(char in url for char in " ()<>") else url
    return f"[{escape_markdown(label)}]({destination})"


def _format_timestamp(seconds: float) -> str:
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def render_markdown(
    source_url: str,
    transcript: object,
    languages: Sequence[str] | None = None,
) -> str:
    """Render a fetched transcript as readable Markdown."""
    snippets_source = getattr(transcript, "snippets", transcript)
    try:
        snippets = list(snippets_source)
    except TypeError as exc:
        raise CaptionFetchError("YouTube returned captions in an unreadable format") from exc
    if not snippets:
        raise CaptionFetchError("no captions were returned for this video")

    requested = list(languages or [])
    language = str(getattr(transcript, "language", "") or "")
    language_code = str(getattr(transcript, "language_code", "") or "")
    if not language:
        language = requested[0] if requested else "unknown"
    if not language_code:
        language_code = requested[0] if requested else "unknown"

    generated = getattr(transcript, "is_generated", None)
    if generated is True:
        provenance = "auto-generated by YouTube"
    elif generated is False:
        provenance = "uploaded by the video creator"
    else:
        provenance = "unknown"

    lines = [
        "# YouTube captions",
        "",
        f"- Source: {_markdown_link('YouTube video', source_url)}",
        f"- Language: {escape_markdown(language)} ({escape_markdown(language_code)})",
        f"- Provenance: {provenance}",
        "",
        "---",
        "",
    ]
    for snippet in snippets:
        start = _snippet_start(snippet)
        timestamp = int(start)
        text = _snippet_value(snippet, "text", "")
        caption = "" if text is None else str(text)
        escaped_lines = escape_markdown(caption).split("\n")
        first_line = f"{_markdown_link(_format_timestamp(start), _timestamp_url(source_url, timestamp))}"
        if escaped_lines[0]:
            first_line += f" {escaped_lines[0]}"
        lines.append(first_line)
        lines.extend(f"  \n{line}" for line in escaped_lines[1:])

    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yt-cortex",
        description="Fetch YouTube captions and write timestamped Markdown.",
    )
    parser.add_argument("source", metavar="URL_OR_VIDEO_ID", help="YouTube URL or 11-character video ID")
    parser.add_argument(
        "-l",
        "--language",
        dest="languages",
        action="append",
        metavar="CODE",
        help="preferred caption language (repeat or comma-separate; default: en)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        metavar="PATH",
        help="write Markdown to PATH instead of stdout",
    )
    return parser


def _write_markdown(markdown: str, output: Path | None) -> None:
    if output is None:
        sys.stdout.write(markdown)
        return
    try:
        output.write_text(markdown, encoding="utf-8")
    except OSError as exc:
        raise CliError(f"could not write {output}: {exc.strerror or exc}") from exc
    print(f"wrote captions to {output}", file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        languages = _normalise_languages(args.languages)
        video_id, source_url = parse_video_source(args.source)
        transcript = fetch_transcript(video_id, languages)
        markdown = render_markdown(source_url, transcript, languages)
        _write_markdown(markdown, args.output)
    except CliError as exc:
        print(f"yt-cortex: error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
