"""Batch-download Instagram Reels into a resumable collection."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

_INSTAGRAM_HOSTS = frozenset(
    {
        "instagram.com",
        "www.instagram.com",
        "m.instagram.com",
        "instagr.am",
        "www.instagr.am",
    }
)
_REEL_PATHS = frozenset({"reel", "reels", "p", "tv"})
_ARCHIVE_NAME = ".archive.txt"
_MANIFEST_NAME = ".manifest.jsonl"


class CliError(Exception):
    """An expected, user-facing command-line error."""


def parse_reel_url(value: str) -> str:
    """Validate an Instagram Reel/post URL and normalize its scheme."""
    url = value.strip()
    if not url:
        raise CliError("Reel URL must not be empty")
    if any(char.isspace() for char in url):
        raise CliError(f"Reel URL contains whitespace: {value}")
    if "://" not in url and not url.startswith("//"):
        url = f"https://{url}"
    if url.startswith("//"):
        url = f"https:{url}"

    try:
        parsed = urlsplit(url)
        host = parsed.hostname.lower() if parsed.hostname else ""
        port = parsed.port
    except ValueError as exc:
        raise CliError(f"malformed Reel URL: {value}") from exc

    if parsed.scheme.lower() not in {"http", "https"} or not host:
        raise CliError(f"use an Instagram Reel URL: {value}")
    if host not in _INSTAGRAM_HOSTS:
        raise CliError(f"URL must point to instagram.com: {value}")
    if parsed.username is not None or parsed.password is not None or port is not None:
        raise CliError(f"malformed Reel URL: {value}")

    segments = [segment for segment in parsed.path.split("/") if segment]
    if len(segments) < 2 or segments[0].lower() not in _REEL_PATHS or not segments[1]:
        raise CliError(
            f"URL must be an Instagram Reel or post (/reel/, /reels/, /p/, /tv/): {value}"
        )
    if parsed.scheme.lower() != "https":
        url = urlunsplit(("https", parsed.netloc, parsed.path, parsed.query, parsed.fragment))
    return url


def collect_urls(
    positional: Sequence[str],
    input_files: Sequence[str] | None,
    stdin,
) -> list[str]:
    """Collect Reel URLs from arguments, files, or stdin; dedupe in order."""
    candidates: list[tuple[str, str]] = [
        (f"argument {index}", value) for index, value in enumerate(positional, start=1)
    ]
    for file_value in input_files or ():
        if file_value == "-":
            candidates.extend((f"stdin line {n}", line) for n, line in enumerate(stdin, start=1))
            continue
        path = Path(file_value)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CliError(f"could not read {path}: {exc.strerror or exc}") from exc
        candidates.extend(
            (f"{path}:{n}", line) for n, line in enumerate(text.splitlines(), start=1)
        )

    urls: list[str] = []
    seen: set[str] = set()
    for origin, line in candidates:
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        try:
            url = parse_reel_url(value)
        except CliError as exc:
            raise CliError(f"{origin}: {exc}") from exc
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _auth_args(args: argparse.Namespace) -> list[str]:
    if args.cookies_from_browser:
        return ["--cookies-from-browser", args.cookies_from_browser]
    if args.cookies_file:
        cookies = Path(args.cookies_file)
        if not cookies.is_file():
            raise CliError(f"cookies file does not exist: {cookies}")
        return ["--cookies", str(cookies)]
    return []


def _error_tail(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else "yt-dlp failed without an error message"


def run_one(
    url: str,
    output: Path,
    yt_dlp: str,
    archive: Path,
    auth: Sequence[str],
    retries: int,
    timeout: float,
) -> dict:
    """Download one Reel; return a manifest record."""
    command = [
        yt_dlp,
        "--no-playlist",
        "--no-progress",
        "--download-archive",
        str(archive),
        "-o",
        str(output / "%(id)s.%(ext)s"),
        "--print",
        "after_move:filepath",
        *auth,
        url,
    ]
    last_error = ""
    for attempt in range(retries + 1):
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            last_error = f"timed out after {timeout:g}s"
        except OSError as exc:
            last_error = f"could not run {yt_dlp}: {exc}"
        else:
            if completed.returncode == 0:
                skipped = "has already been recorded in the archive" in completed.stderr
                paths = [line for line in completed.stdout.splitlines() if line.strip()]
                return {
                    "url": url,
                    "status": "skipped" if skipped else "ok",
                    "file": paths[-1] if paths and not skipped else None,
                    "error": None,
                }
            last_error = _error_tail(completed.stderr)
        if attempt < retries:
            time.sleep(attempt + 1)
    return {"url": url, "status": "failed", "file": None, "error": last_error}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ig-reels",
        description="Batch-download Instagram Reels into a resumable collection.",
    )
    parser.add_argument("urls", nargs="*", metavar="URL", help="Instagram Reel or post URL")
    parser.add_argument(
        "-i",
        "--input",
        dest="input_files",
        action="append",
        metavar="FILE",
        help="read URLs from FILE, one per line (use - for stdin; repeatable)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("reels"),
        metavar="DIR",
        help="collection directory (default: ./reels)",
    )
    parser.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER",
        help="load Instagram cookies from BROWSER (chrome, firefox, ...)",
    )
    parser.add_argument(
        "--cookies-file",
        metavar="FILE",
        help="use a Netscape cookies FILE for Instagram login",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        metavar="FILE",
        help=f"JSONL manifest path (default: DIR/{_MANIFEST_NAME})",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        metavar="N",
        help="retries per Reel after the first attempt (default: 2)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        metavar="SECONDS",
        help="per-attempt timeout (default: 600)",
    )
    parser.add_argument(
        "--yt-dlp",
        default=None,
        metavar="PATH",
        help="yt-dlp executable (default: found on PATH)",
    )
    return parser


def main(argv: Sequence[str] | None = None, stdin=None) -> int:
    stdin = stdin if stdin is not None else sys.stdin
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.retries < 0:
            raise CliError("--retries must be zero or greater")
        if args.timeout <= 0:
            raise CliError("--timeout must be greater than zero")
        if not args.urls and not args.input_files:
            if stdin.isatty():
                raise CliError("provide Reel URLs or --input FILE")
            args.input_files = ["-"]

        yt_dlp = args.yt_dlp or shutil.which("yt-dlp")
        if not yt_dlp:
            raise CliError("yt-dlp was not found; install it or pass --yt-dlp PATH")
        auth = _auth_args(args)
        urls = collect_urls(args.urls, args.input_files, stdin)
        if not urls:
            raise CliError("no Reel URLs found in the provided inputs")
    except CliError as exc:
        print(f"ig-reels: error: {exc}", file=sys.stderr)
        return 2

    output: Path = args.output
    archive = output / _ARCHIVE_NAME
    manifest = args.manifest or output / _MANIFEST_NAME
    output.mkdir(parents=True, exist_ok=True)

    counts = {"ok": 0, "skipped": 0, "failed": 0}
    failures: list[dict] = []
    for index, url in enumerate(urls, start=1):
        print(f"[{index}/{len(urls)}] {url}", file=sys.stderr)
        record = run_one(
            url=url,
            output=output,
            yt_dlp=yt_dlp,
            archive=archive,
            auth=auth,
            retries=args.retries,
            timeout=args.timeout,
        )
        record["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        counts[record["status"]] += 1
        if record["status"] == "failed":
            failures.append(record)
            print(f"  FAILED: {record['error']}", file=sys.stderr)
        elif record["status"] == "ok":
            print(f"  saved: {record['file']}", file=sys.stderr)
        else:
            print("  already in collection", file=sys.stderr)
        with manifest.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    print(
        f"done: {counts['ok']} saved, {counts['skipped']} already present, "
        f"{counts['failed']} failed"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
