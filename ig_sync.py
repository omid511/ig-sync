# /// script
# requires-python = ">=3.11"
# dependencies = ["faster-whisper==1.2.1", "websockets==16.0", "youtube-transcript-api>=1.2.4,<2"]
# ///
"""Turn Instagram and YouTube saves into evidence, findings, and skill drafts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import math
import re
import sys
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import time
from urllib.parse import urlsplit

from ig_analyze import MediaDownloadError, PublicMediaUnavailable, _video_url, capture_video, download_media
from ig_chrome import collect_playlist, collect_saved, playlist_url
from ig_draft import _DRAFTS, draft_skill
from ig_enrich import (EnrichmentOutputError, _github_link, _project_name, _safe_url, _text,
                       extract, extract_batch, inspect_video, resolve_links)
from ig_graph import KnowledgeGraph, _LINK_AGE, _exclusion_terms, _project, _terms, curate, rank_project_admissions, review_findings, select_finding, skill_catalog
from ig_model import ModelRun, ModelStop
from ig_project import _official, decide_projects, inspect_projects
from ig_skin import skin_approve, skin_remove, skin_show, skin_status
from ig_state import canonical_collection, read_json, remember_scan, saved_scan, write_report
from yt_capture import CaptionUnavailable, capture_captions
from yt_extract import extract_youtube

_EXTRACTION_REVISION = 7
_YOUTUBE_EXTRACTION_REVISION = 8
_PROJECT_GATE_REVISION = 2


@contextmanager
def locked_state(path: Path, *, read_only: bool):
    state = path.resolve()
    if read_only:
        yield state
        return
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    fd = os.open(state / ".lock", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another pipeline command is using {state}") from exc
        yield state


def post_id(value: str) -> str:
    if not re.fullmatch(r"(?:[A-Za-z0-9_-]{1,64}|yt:[A-Za-z0-9_-]{11})", value):
        raise ValueError("invalid post ID; YouTube IDs use yt:VIDEO_ID")
    return value


def source_id(value: str) -> str:
    if value.startswith(("https://", "http://")):
        from yt_cortex import CliError, parse_video_source

        try:
            return "yt:" + parse_video_source(value)[0]
        except CliError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return post_id(value)


def _inspection_source(value: str) -> dict:
    from yt_cortex import CliError, parse_video_source

    try:
        ident, url = parse_video_source(value.removeprefix("yt:"))
        return {"id": "yt:" + ident, "url": url, "kind": "youtube"}
    except CliError:
        pass
    try:
        parsed = _video_url(value)
        path = parsed.path.rstrip("/")
        ident = post_id(path.rsplit("/", 1)[-1])
        return {"id": ident, "url": f"https://www.instagram.com{path}/", "kind": "video"}
    except (RuntimeError, ValueError):
        raise argparse.ArgumentTypeError("expected an Instagram video URL or a YouTube video URL/ID") from None


def post_path(state: Path, value: str) -> Path:
    posts = state / "posts"
    directory = posts / post_id(value)
    if posts.is_symlink() or directory.is_symlink():
        raise RuntimeError("post state must not be symlinked")
    return directory


def prepare_post(directory: Path, post: dict, collection: str | None,
                 args: argparse.Namespace, needs_download: bool, run: ModelRun | None = None, *,
                 fetch=download_media, captions=capture_captions) -> dict | None:
    value = post["id"]
    if needs_download:
        print(f"Downloading {value}", file=sys.stderr, flush=True)
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        fetch(directory, post, collection)
    if args.command == "download":
        return None
    if args.refresh_project or getattr(args, "retry_unresolved", False):
        return read_json(directory / "report.json")
    evidence_path = directory / "evidence.json"
    youtube = value.startswith("yt:")
    if youtube and not evidence_path.is_file():
        print(f"Fetching captions for {value}", file=sys.stderr, flush=True)
        directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        write_report(evidence_path, captions(post, collection))
    if args.command == "capture":
        return None
    if not evidence_path.is_file():
        print(f"Capturing {value}", file=sys.stderr, flush=True)
        with TemporaryDirectory(dir=directory) as temporary:
            scratch = Path(temporary)
            evidence = capture_video(directory, scratch, scratch)
            for frame in evidence["frames"]:
                name = frame["file"]
                os.replace(scratch / name, directory / name)
            write_report(evidence_path, evidence)
    evidence = read_json(evidence_path)
    if args.command == "inspect":
        return inspect_video(evidence, directory, args.model, args.effort or ("off" if youtube else "low"),
                             focus=args.focus, run=run)
    analysis_path = directory / "analysis.json"
    checkpoint = read_json(analysis_path) if analysis_path.is_file() else {}
    revision = _YOUTUBE_EXTRACTION_REVISION if youtube else _EXTRACTION_REVISION
    if not getattr(args, "links_only", False) and checkpoint.get("extraction_revision") != revision:
        print(f"Extracting {value}", file=sys.stderr, flush=True)
        effort = args.effort or ("off" if youtube else "low")
        analysis = (extract_youtube(evidence, directory, args.model, effort, run=run, revision=revision,
                                    visual=args.visual, cdp_port=args.cdp_port) if youtube else
                    extract(evidence, directory, args.model, effort, run=run))
        checkpoint = {"model": args.model, "effort": effort,
                      "extraction_revision": revision, "analysis": analysis}
        write_report(analysis_path, checkpoint)
    if "analysis" not in checkpoint:
        raise ValueError(f"{value} has no usable extraction checkpoint")
    return {
        **{key: evidence[key] for key in ("id", "url", "kind", "collection",
                                          "speech_language", "transcript", "media")},
        **({"title": evidence.get("caption")} if youtube else {}),
        **checkpoint, "evidence": "evidence.json",
    }


def _link_slots(directory: Path, report: dict, refresh: str | None, retry_unresolved: bool) -> list:
    items = report["analysis"]["items"]
    path = directory / "links.json"
    if refresh:
        links = [None if item["name"].casefold() == refresh.casefold() else link
                 for item, link in zip(items, report["links"], strict=True)]
        if None not in links:
            raise ValueError("no extracted project matches --refresh-project")
    elif retry_unresolved:
        links = [link if link["status"] in {"verified", "unavailable"} else None for link in report["links"]]
    else:
        cached = read_json(path) if items and path.is_file() else None
        links = cached["links"] if isinstance(cached, dict) and cached.get("extraction_revision") == report.get("extraction_revision") else []
    if (not isinstance(links, list) or len(links) > len(items)
            or any(link is not None and not isinstance(link, dict) for link in links)):
        raise RuntimeError("invalid project-link checkpoint")
    return links + [None] * (len(items) - len(links))


def _report_link_cache(state: Path, exclude_ids: set[str]) -> dict[str, list[tuple[dict, str]]]:
    """Index fresh verified links across completed reports by normalized project name."""
    cutoff = int(time()) - _LINK_AGE
    index: dict[str, list[tuple[dict, str]]] = {}
    posts_root = state / "posts"
    if not posts_root.is_dir() or posts_root.is_symlink():
        return index
    for path in posts_root.glob("*/report.json"):
        if path.is_symlink() or path.parent.is_symlink() or path.parent.name in exclude_ids:
            continue
        try:
            other = read_json(path)
        except (OSError, ValueError):
            continue
        items = other.get("analysis", {}).get("items")
        links = other.get("links")
        if not isinstance(items, list) or not isinstance(links, list) or len(items) != len(links):
            continue
        for item, link in zip(items, links):
            if (not isinstance(link, dict) or link.get("status") != "verified"
                    or not _safe_url(link.get("url")) or not _safe_url(link.get("source_url"))):
                continue
            checked_at = link.get("checked_at")
            if type(checked_at) is not int or checked_at < cutoff:
                continue
            use = item.get("useful_for", "") if isinstance(item, dict) else ""
            names = {_project_name(n) for n in (link.get("name"), item.get("name") if isinstance(item, dict) else None)
                     if isinstance(n, str) and n.strip()}
            for key in names:
                if key:
                    index.setdefault(key, []).append((link, use))
    return index


_CACHE_BOILERPLATE = frozenset({
    "open", "source", "free", "tool", "tools", "website", "websites", "site", "sites",
    "app", "apps", "github", "repo", "repository", "reel", "recommended", "described",
    "individual", "shown", "official", "project", "projects", "platform", "library",
    "confirm", "confirms", "offering", "offers", "provides", "providing", "built", "build",
    "building", "making", "make", "used", "use", "using", "lets", "let", "helps", "help",
})


def _cache_purpose_matches(query_use: str, cached_text: str) -> bool:
    a = _exclusion_terms(_terms(query_use)) - _CACHE_BOILERPLATE
    b = _exclusion_terms(_terms(cached_text)) - _CACHE_BOILERPLATE
    shared = a & b
    return len(shared) >= 2 and (len(shared) >= 3 or 4 * len(shared) >= min(len(a), len(b)))


def _cached_report_link(cache: dict[str, list[tuple[dict, str]]], item: dict) -> tuple[dict | None, bool]:
    key = _project_name(item["name"])
    entries = cache.get(key)
    if not entries:
        return None, False
    unique_urls = {_project(link["url"]) for link, _ in entries}
    if len(unique_urls) == 1:
        for link, use in entries:
            reference = f"{use} {link.get('reason', '')} {link.get('source_quote', '')}"
            if _cache_purpose_matches(item["useful_for"], reference):
                reused = {
                    "status": "verified", "name": link["name"], "url": link["url"],
                    "source_url": link["source_url"], "reason": link["reason"],
                    "via": "cache", "checked_at": link["checked_at"],
                }
                if isinstance(link.get("source_quote"), str) and link["source_quote"].strip():
                    reused["source_quote"] = link["source_quote"]
                return reused, True
        return entries[0][0], False
    return None, False


def _enrich_posts(state: Path, graph: KnowledgeGraph, ready: list, refresh: str | None, run: ModelRun | None,
                  output: dict, *, retry_unresolved: bool = False) -> None:
    if not ready:
        return
    queries, pending = {}, {}
    report_cache = None
    exclude_ids = {report["id"] for _, report in ready}
    for directory, report in ready:
        ident = report["id"]
        try:
            links = _link_slots(directory, report, refresh, retry_unresolved)
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            output["failed"].append({"id": ident, "url": report["url"], "stage": "project_lookup", "error": str(exc)})
            continue
        pending[ident] = (directory, report, links)
        for index, item in enumerate(report["analysis"]["items"]):
            if links[index] is not None and links[index]["status"] != "retryable":
                continue
            match, reusable = graph.project_match(item) if not refresh else (None, False)
            if reusable:
                links[index] = match
                continue
            if not refresh:
                if report_cache is None:
                    report_cache = _report_link_cache(state, exclude_ids)
                cached_match, cached_reusable = _cached_report_link(report_cache, item)
                if cached_reusable:
                    links[index] = cached_match
                    continue
                if match is None and cached_match is not None:
                    match = cached_match
            if direct := _github_link(item):
                links[index] = {**direct, "checked_at": int(time())}
                continue
            key = item["name"].casefold(), item["useful_for"].casefold(), match["url"] if match else None
            _, positions = queries.setdefault(key, ({**item, "known_url": match["url"]} if match else item, []))
            positions.append((ident, index))
    work = list(queries.values())
    stop = None
    for start in range(0, len(work), 4):
        if stop:
            break
        chunk = work[start:start + 4]
        sources = tuple(dict.fromkeys(ident for _, positions in chunk for ident, _ in positions))
        try:
            resolved = resolve_links([item for item, _ in chunk], ready[0][0], run=run, sources=sources)
            checked_at = int(time())
            for (clue, positions), link in zip(chunk, resolved, strict=True):
                result = {**link, "via": link.get("via", "search"), "checked_at": checked_at}
                if clue.get("known_url"):
                    result["guided_by_graph"] = True
                for ident, index in positions:
                    pending[ident][2][index] = result
        except (OSError, RuntimeError, ValueError) as exc:
            if isinstance(exc, ModelStop):
                stop = str(exc)
            for _, positions in chunk:
                for ident, index in positions:
                    pending[ident][2][index] = {"status": "retryable", "reason": str(exc)}
        if not (refresh or retry_unresolved):
            for ident in sources:
                directory, report, links = pending[ident]
                write_report(directory / "links.json", {"extraction_revision": report.get("extraction_revision"), "links": links})
    for ident, (directory, report, links) in pending.items():
        remaining = [link for link in links if link is None or link["status"] == "retryable"]
        if retry_unresolved and remaining:
            # Keep completed repairs even if a different project still needs another pass.
            repaired = [new if new and new["status"] != "retryable" else old
                        for new, old in zip(links, report["links"], strict=True)]
            if repaired != report["links"]:
                _finish_post(graph, directory, report, repaired)
        if remaining:
            error = stop or next((link["reason"] for link in remaining if link), "project lookup pending")
            output["failed"].append({"id": ident, "url": report["url"], "stage": "project_lookup",
                                     "retryable": stop is None, "error": error})
            continue
        if links:
            write_report(directory / "links.json", {"extraction_revision": report.get("extraction_revision"), "links": links})
        output["processed"].append(_finish_post(graph, directory, report, links))


def _finish_post(graph: KnowledgeGraph, directory: Path, report: dict, links: list) -> dict:
    items = report["analysis"]["items"]
    report["links"] = links
    if (roundup := report["analysis"].get("roundup")) and len(items) == len(links):
        names = {_project_name(item["name"]): _project(link["url"])
                 for item, link in zip(items, links, strict=True) if link["status"] == "verified"}
        identified = len({names.get(key, key) for item in items if (key := _project_name(item["name"]))})
        roundup.update(identified=identified, status="partial" if identified < roundup["expected"] else "complete")
        gaps = report["analysis"]["gaps"]
        gaps[:] = [gap for gap in gaps if not gap.startswith("Roundup coverage: ")]
        if identified < roundup["expected"]:
            gaps.append(f"Roundup coverage: {identified} of {roundup['expected']} projects identified.")
    path = directory / "report.json"
    write_report(path, report)
    if report.get("admissions"):
        graph.record(report)
    return {
        "id": report["id"], "url": report["url"], "report": str(path),
        "pending_review": sum(finding["status"] == "pending" for finding in review_findings(report)),
        "projects": len(items), "insights": len(report["analysis"]["insights"]),
        "knowledge": len(report["analysis"].get("knowledge", [])),
        "gaps": len(report["analysis"]["gaps"]),
        "roundup": report["analysis"].get("roundup"),
        "links": {status: sum(link["status"] == status for link in links)
                  for status in ("verified", "unresolved", "unavailable")},
        "reused_links": sum(link.get("via") == "graph" for link in links),
        "guided_links": sum(bool(link.get("guided_by_graph")) for link in links),
    }


def scan_posts(state: Path, args: argparse.Namespace) -> tuple[str, list[dict], dict]:
    kwargs = {"cdp_port": args.cdp_port} if getattr(args, "cdp_port", None) is not None else {}
    source = getattr(args, "source", None)
    target_collection = args.collection
    existing: list[dict] = []
    if target_collection is None:
        try:
            saved_url, saved_posts = saved_scan(state, None)
        except RuntimeError:
            saved_url, saved_posts = None, []
        if saved_url:
            is_yt = bool(playlist_url(saved_url))
            if (source == "youtube" and is_yt) or (source != "youtube" and not is_yt):
                target_collection = saved_url
                existing = saved_posts
    if getattr(args, "new_only", False):
        if not existing:
            try:
                _, existing = saved_scan(state, target_collection)
            except RuntimeError:
                existing = []
        if existing:
            kwargs["stop_ids"] = {post["id"] for post in existing}
    if source == "youtube" or (target_collection and playlist_url(target_collection)):
        collection, fresh, end = collect_playlist(target_collection, args.scan, scan_seconds=args.scan_seconds, **kwargs)
    else:
        collection, fresh, end = collect_saved(target_collection, args.scan, videos_only=True,
                                                scan_seconds=args.scan_seconds, **kwargs)
    posts = remember_scan(state, collection, fresh, save=not args.plan)
    report = {"collection": collection, "scanned": len(fresh), "scan_end": end,
              "last_scanned": fresh[-1]["id"] if fresh else None}
    report["inventory_count"] = len(posts)
    if args.command == "scan":
        report["posts"] = [{"id": post["id"], "url": post["url"]} for post in fresh]
        report["unprocessed"] = [post["id"] for post in fresh
                                 if not (post_path(state, post["id"]) / "report.json").is_file()]
    return collection, posts, report


def run_pipeline(state: Path, args: argparse.Namespace) -> dict:
    if args.command in {"scan", "sync"}:
        collection, posts, report = scan_posts(state, args)
        if args.command == "scan":
            return report
    elif args.command == "inspect":
        collection, posts, report = None, [args.video], {}
    elif args.ids and args.command in {"process", "capture"}:
        collection = None
        posts = [({"id": value, "url": f"https://www.youtube.com/watch?v={value[3:]}", "kind": "youtube"}
                  if value.startswith("yt:") else {"id": value}) for value in dict.fromkeys(args.ids)]
        report = {}
    else:
        collection, posts = saved_scan(state, args.collection)
        inventory_count = len(posts)
        if args.ids:
            indexed = {post["id"]: post for post in posts}
            missing = set(args.ids) - indexed.keys()
            if missing:
                raise ValueError(f"POST_ID not in the scanned collection: {', '.join(sorted(missing))}")
            posts = [indexed[value] for value in dict.fromkeys(args.ids)]
        report = {"collection": collection, "inventory_count": inventory_count}
    if collection is not None and args.command in {"download", "capture"}:
        if bool(playlist_url(collection)) != (args.command == "capture"):
            raise ValueError("use `capture` for YouTube captions or `download` for Instagram media")
    with KnowledgeGraph(state) if args.command not in {"download", "capture", "inspect"} and not args.plan else nullcontext() as graph:
        run = _usage_run(state, args) if args.command in {"process", "sync", "inspect"} and not args.plan else None
        result = run_batch(state, graph, args, collection, posts, report, run=run)
        if run:
            result["usage"] = run.summary()
        return result


def run_batch(state: Path, graph: KnowledgeGraph | None, args: argparse.Namespace,
              collection: str | None, posts: list[dict], report: dict, *, run: ModelRun | None = None) -> dict:
    report.update(selected=[], downloaded=[], captured=[], processed=[], skipped=[],
                  waiting_download=[], waiting_extraction=[], deferred=[], failed=[])
    limit = args.limit if args.limit is not None else (len(posts) if args.ids else 10)
    retry_unresolved = getattr(args, "retry_unresolved", False)
    if args.after:
        try:
            start = next(i for i, post in enumerate(posts) if post["id"] == args.after) + 1
        except StopIteration:
            raise RuntimeError("--after post is not in this inventory; check the tab or increase scan bounds") from None
        posts = posts[start:]
    work = []
    deferrals = state / "media-deferred"
    if deferrals.is_symlink():
        raise RuntimeError("media deferral state must not be symlinked")
    backoff_path = state / "media-backoff.json"
    backoff = read_json(backoff_path)["retry_after"] if backoff_path.exists() else 0
    captions_backoff_path = state / "caption-backoff.json"
    captions_backoff = read_json(captions_backoff_path)["retry_after"] if captions_backoff_path.exists() else 0
    guarded_download = Lock()

    def fetch(directory, post, collection):
        nonlocal backoff
        with guarded_download:
            if backoff > time():
                raise MediaDownloadError("rate_limited", "Instagram download cooldown is active")
            try:
                download_media(directory, post, collection)
            except MediaDownloadError as exc:
                if exc.reason == "rate_limited":
                    backoff = int(time()) + 3600
                    write_report(backoff_path, {"retry_after": backoff})
                raise
            (deferrals / f"{post['id']}.json").unlink(missing_ok=True)

    def captions(post, collection):
        nonlocal captions_backoff
        with guarded_download:
            if captions_backoff > time():
                raise CaptionUnavailable("access_blocked", "YouTube caption cooldown is active", retryable=True)
            try:
                evidence = capture_captions(post, collection)
            except CaptionUnavailable as exc:
                if exc.reason == "access_blocked" and exc.retryable:
                    captions_backoff = int(time()) + 3600
                    write_report(captions_backoff_path, {"retry_after": captions_backoff})
                raise
            (deferrals / f"{post['id']}.json").unlink(missing_ok=True)
            return evidence

    for post in posts:
        value, url = post["id"], post.get("url")
        youtube = value.startswith("yt:")
        try:
            directory = post_path(state, value)
            evidence = directory / "evidence.json"
            download = directory / "download"
            final = directory / "report.json"
            if evidence.is_symlink() or final.is_symlink() or download.is_symlink():
                raise RuntimeError("post artifacts must not be symlinked")
            if retry_unresolved:
                if not final.is_file():
                    raise RuntimeError("--retry-unresolved requires a completed report")
                if not any(link["status"] in {"unresolved", "retryable"} for link in read_json(final)["links"]):
                    report["skipped"].append(value)
                    continue
            elif final.is_file() and not args.refresh_project and args.command != "inspect":
                report["skipped"].append(value)
                continue
            if args.refresh_project and not final.is_file():
                raise RuntimeError("--refresh-project requires a completed report")
            have_evidence = evidence.is_file()
            if getattr(args, "links_only", False) and (not have_evidence or not (directory / "analysis.json").is_file()):
                report["waiting_extraction"].append(value)
                continue
            if (youtube and args.command == "download") or (not youtube and args.command == "capture"):
                raise ValueError("use `capture` for YouTube captions or `download` for Instagram media")
            if args.command == "capture" and have_evidence:
                report["skipped"].append(value)
                continue
            needs_captions = youtube and not (have_evidence or args.refresh_project or retry_unresolved)
            if needs_captions and captions_backoff > time():
                report["deferred"].append({"id": value, "url": url, "stage": "captions",
                                           "reason": "access_blocked", "retry_after": captions_backoff})
                continue
            have_download = download.is_dir()
            if download.exists() and not have_download:
                raise RuntimeError("invalid local download directory")
            if have_download and not have_evidence and not args.refresh_project and any(
                file.is_symlink() or not file.is_file()
                for file in (download / "video", download / "metadata.json")
            ):
                raise RuntimeError("incomplete local download; expected a video and source metadata")
            if args.command == "download" and (have_evidence or have_download):
                report["skipped"].append(value)
                continue
            needs_download = not (youtube or have_evidence or have_download or args.refresh_project or retry_unresolved)
            if needs_download and args.command == "process":
                if args.ids:
                    raise RuntimeError("no local download or evidence; run saved-sync download first")
                report["waiting_download"].append(value)
                continue
            if needs_download and backoff > time():
                report["deferred"].append({"id": value, "url": url, "stage": "download",
                                           "reason": "rate_limited", "retry_after": backoff})
                continue
            if ((needs_download or needs_captions) and not getattr(args, "retry_deferred", False)
                    and (marker := deferrals / f"{value}.json").is_file()
                    and (deferred := read_json(marker))["retry_after"] > time()):
                report["deferred"].append(deferred)
                continue
            work.append((post, directory, needs_download, not have_evidence))
            report["selected"].append(value)
            if len(work) >= limit:
                break
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
            report["failed"].append({"id": value, "url": url, "error": str(exc)})
    if args.plan or not work:
        if graph is not None:
            report["graph"] = graph.stats()
        return report
    # Pre-capture & batch-extract short Instagram Reels in groups of up to 3 to amortize prompt tokens.
    pre_downloaded: set[str] = set()
    batch_eligible = (
        args.command in {"process", "sync"}
        and not getattr(args, "links_only", False)
        and not args.refresh_project
        and not retry_unresolved
        and len(work) >= 2
    )
    if batch_eligible:
        def _acquire_only(post, directory, needs_download):
            value = post["id"]
            if needs_download:
                print(f"Downloading {value}", file=sys.stderr, flush=True)
                directory.mkdir(parents=True, mode=0o700, exist_ok=True)
                fetch(directory, post, collection)
                pre_downloaded.add(value)
            ev_path = directory / "evidence.json"
            if not value.startswith("yt:") and not ev_path.is_file() and (directory / "download" / "video").is_file():
                print(f"Capturing {value}", file=sys.stderr, flush=True)
                with TemporaryDirectory(dir=directory) as temporary:
                    scratch = Path(temporary)
                    ev = capture_video(directory, scratch, scratch)
                    for frame in ev["frames"]:
                        os.replace(scratch / frame["file"], directory / frame["file"])
                    write_report(ev_path, ev)

        short_ig = [item for item in work if not item[0]["id"].startswith("yt:")]
        if len(short_ig) >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(_acquire_only, post, directory, needs_dl) for post, directory, needs_dl, _ in short_ig]
                for (post, directory, needs_dl, uncaptured), fut in zip(short_ig, futs):
                    try:
                        fut.result()
                    except Exception:
                        pass  # Let the main per-post loop handle and report download/capture errors uniformly.
            to_batch = []
            for post, directory, _, _ in short_ig:
                value = post["id"]
                ev_path = directory / "evidence.json"
                an_path = directory / "analysis.json"
                if not ev_path.is_file():
                    continue
                cp = read_json(an_path) if an_path.is_file() else {}
                if cp.get("extraction_revision") == _EXTRACTION_REVISION:
                    continue
                ev = read_json(ev_path)
                text_len = len(ev.get("caption") or "") + len(ev.get("transcript") or "")
                if text_len <= 3500 and len(ev.get("frames") or ()) <= 3:
                    to_batch.append((value, ev, directory))
            effort = args.effort or "low"
            for start in range(0, len(to_batch), 3):
                chunk = to_batch[start:start + 3]
                if len(chunk) < 2:
                    break
                print(f"Batch extracting {', '.join(pid for pid, _, _ in chunk)}", file=sys.stderr, flush=True)
                try:
                    extracted = extract_batch(chunk, args.model, effort, run=run)
                except ModelStop:
                    break
                for pid, _, directory in chunk:
                    if pid in extracted:
                        write_report(directory / "analysis.json", {
                            "model": args.model, "effort": effort,
                            "extraction_revision": _EXTRACTION_REVISION, "analysis": extracted[pid],
                        })
    prepared_reports = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        prepared = [pool.submit(prepare_post, directory, post, collection, args,
                                needs_download and post["id"] not in pre_downloaded, run,
                                fetch=fetch, captions=captions)
                    for post, directory, needs_download, _ in work]
        for (post, directory, needs_download, uncaptured), future in zip(work, prepared):
            value, url = post["id"], post.get("url")
            try:
                ready = future.result()
                if args.command == "inspect" and ready is not None:
                    report["inspection"] = ready
                elif ready is not None:
                    prepared_reports.append((directory, ready))
            except CaptionUnavailable as exc:
                failure = {"id": value, "url": url, "stage": "captions", "reason": exc.reason,
                           "retryable": exc.retryable, "error": str(exc)}
                if exc.reason in {"captions_missing", "video_unavailable", "access_blocked"}:
                    shared_stop = exc.reason == "access_blocked" and exc.retryable
                    failure["retry_after"] = captions_backoff if shared_stop else int(time()) + 86400
                    if not shared_stop:
                        deferrals.mkdir(mode=0o700, exist_ok=True)
                        write_report(deferrals / f"{value}.json", failure)
                    report["deferred"].append(failure)
                report["failed"].append(failure)
            except PublicMediaUnavailable as exc:
                deferrals.mkdir(mode=0o700, exist_ok=True)
                deferred = {"id": value, "url": url, "stage": "download", "reason": "public_media_inaccessible",
                            "error": str(exc), "retry_after": int(time()) + 86400}
                write_report(deferrals / f"{value}.json", deferred)
                report["deferred"].append(deferred)
                report["failed"].append(deferred)
            except MediaDownloadError as exc:
                failure = {"id": value, "url": url, "error": str(exc), "stage": "download",
                           "reason": exc.reason, "retryable": exc.retryable}
                if exc.reason == "rate_limited":
                    failure["retry_after"] = backoff
                    report["deferred"].append(failure)
                report["failed"].append(failure)
            except ModelStop as exc:
                report["failed"].append({"id": value, "url": url, "error": str(exc),
                                         "stage": "extraction", "retryable": False})
            except EnrichmentOutputError as exc:
                report["failed"].append({"id": value, "url": url, "error": str(exc),
                                         "stage": "extraction", "reason": "invalid_output", "retryable": True})
            except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
                report["failed"].append({"id": value, "url": url, "error": str(exc)})
            if needs_download and (media := directory / "download" / "video").is_file():
                report["downloaded"].append({"id": value, "url": url, "file": str(media)})
            evidence = directory / "evidence.json"
            if uncaptured and evidence.is_file():
                report["captured"].append({"id": value, "url": url, "evidence": str(evidence)})
    if prepared_reports:
        _enrich_posts(state, graph, prepared_reports, args.refresh_project, run, report, retry_unresolved=retry_unresolved)
    if graph is not None:
        report["graph"] = graph.stats()
    return report


def clean(state: Path, *, raw: bool, apply: bool) -> dict:
    posts = state / "posts"
    if posts.is_symlink():
        raise RuntimeError("post state must not be symlinked")
    result = {"applied": apply, "reels": [], "bytes": 0}
    actions = []
    for path in sorted(posts.glob("*/report.json")):
        directory = post_path(state, path.parent.name)
        report = read_json(path)
        if report.get("id") != directory.name or not isinstance(report.get("analysis"), dict):
            raise RuntimeError(f"invalid completed report: {directory.name}")
        download = directory / "download"
        if download.is_symlink():
            raise RuntimeError("download directory must not be symlinked")
        files = [download / "video", download / "metadata.json"]
        if raw:
            files += [directory / "evidence.json", directory / "analysis-sections.json"]
            files += [frame for frame in sorted(directory.glob("frame-*.jpg"))
                      if re.fullmatch(r"frame-[0-9]+\.jpg", frame.name)]
        present = []
        for file in files:
            if file.is_symlink():
                raise RuntimeError(f"raw artifact must not be symlinked: {directory.name}/{file.name}")
            if file.is_file():
                present.append(file)
        fields = [field for field in ("transcript", "evidence") if raw and field in report]
        if not present and not fields:
            continue
        result["reels"].append({"id": directory.name,
                                "files": [str(file.relative_to(directory)) for file in present],
                                "report_fields": fields})
        result["bytes"] += sum(file.stat().st_size for file in present)
        actions.append((path, report, fields, present, download))
    if apply:
        for path, report, fields, files, download in actions:
            if fields:
                for field in fields:
                    del report[field]
                write_report(path, report)
            for file in files:
                file.unlink()
            if download.is_dir() and not any(download.iterdir()):
                download.rmdir()
    return result


def _state() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "ig-sync"


def collection_url(value: str) -> str:
    if (url := canonical_collection(value)) is None:
        raise argparse.ArgumentTypeError("expected an HTTPS Instagram Saved or YouTube playlist URL")
    return url


def scan_limit(value: str) -> int | None:
    if value == "all":
        return None
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("--scan needs a positive integer or 'all'")
    return int(value)


def _reports(state: Path, ids: list[str]) -> list[dict]:
    reports = []
    for value in dict.fromkeys(ids):
        path = post_path(state, value) / "report.json"
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"{value} has no regular completed report; process it first")
        reports.append(read_json(path))
    return reports


def _review_text(value: str | None, option: str) -> str:
    if not value or not value.strip() or len(value) > 600 or not value.isprintable():
        raise ValueError(f"{option} requires one printable, nonempty line of at most 600 characters")
    return value.strip()


def _review_source(source: dict) -> dict:
    curation = source.get("curation", {})
    requests = source.get("human_review", {})
    findings = review_findings(source)
    for row in findings:
        key = row["id"]
        if assessment := source.get("project_gate", {}).get(key):
            if row.get("link") and assessment["url"] == row["link"].get("url"):
                row["project_gate"] = assessment
        if key in curation:
            row["curation"] = curation[key]
        elif row["status"] == "admitted":
            row["curation"] = {"disposition": "draft_skill" if row["for_skill"] else "reference",
                               "reason": row["reason"]}
        if key in requests:
            row["human_review"] = requests[key]
    gaps = [{"id": f"g{index}", "detail": detail} for index, detail in
            enumerate(source["analysis"]["gaps"], 1)]
    for gap in gaps:
        if gap["id"] in requests:
            gap["human_review"] = requests[gap["id"]]
    result = {"id": source["id"], "url": source["url"], "findings": findings, "gaps": gaps}
    if "caption_coverage" in source["analysis"]:
        result["caption_coverage"] = source["analysis"]["caption_coverage"]
    return result


def _review_queue(state: Path, queue: str) -> dict:
    entries = []
    if (state / "posts").is_symlink():
        raise RuntimeError("post state must not be symlinked")
    for path in sorted((state / "posts").glob("*/report.json")):
        source = _reports(state, [path.parent.name])[0]
        if not source.get("human_review" if queue == "human" else "curation"):
            continue
        review = _review_source(source)
        for row in (*review["findings"], *review["gaps"]):
            decision = row.get("curation", {})
            request = row.get("human_review", {})
            if queue == "human":
                if request.get("status") != "needs_human":
                    continue
            elif (decision.get("disposition") != "evaluate_adoption" or decision.get("outcome")
                  or request.get("status") == "needs_human"):
                continue
            entries.append({"post_id": review["id"], "url": review["url"], **row})
    return {"queue": queue, "entries": entries}


def _usage_run(state: Path, args: argparse.Namespace) -> ModelRun:
    return ModelRun(state, args.usage_run, args.max_launches, args.max_tokens, args.max_cost,
                    backend=getattr(args, "model_backend", "omp"))


def _shortlist(state: Path, ids: list[str]) -> dict:
    posts = []
    for source in _reports(state, ids):
        review = _review_source(source)
        review["findings"] = [
            {key: row[key] for key in ("id", "kind", "label", "detail")}
            | ({"verified_url": row["link"]["url"]} if row["kind"] == "project" else {})
            for row in review["findings"]
            if row["status"] == "pending" and not row.get("curation") and not row.get("human_review")
            and row.get("project_gate", {}).get("status") not in {"keep", "leave"}
        ]
        posts.append(review)
    return {"posts": posts}

def _curate_projects(state: Path, args: argparse.Namespace) -> dict:
    run = _usage_run(state, args)
    work = {}
    with KnowledgeGraph(state) as graph:
        reports = _reports(state, args.ids)
        rows = [(report, row) for report in reports for row in review_findings(report)
                if row["kind"] == "project" and (row["status"] in {"pending", "admitted", "duplicate", "capacity_limited"}
                                                 or (args.reassess and row.get("link", {}).get("status") == "verified"))]
        # A verified homepage disambiguates a same-name feature page on that site.
        def site(row):
            return (urlsplit(row["link"]["url"]).hostname.removeprefix("www."), " ".join(row["label"].casefold().split()))

        roots = {site(row): row["link"]["url"] for _, row in rows
                 if urlsplit(row["link"]["url"]).path in {"", "/"}}
        for report, row in rows:
            url = row["link"]["url"]
            primary = _project(roots.get(site(row), url))
            cached = report.get("project_gate", {}).get(row["id"], {})
            if cached.get("url") != url:
                cached = {}
            candidate = work.setdefault(primary, {"name": row["label"], "url": roots.get(site(row), url),
                                                   "refs": [], "evidence": [], "cached": None})
            terminal = cached.get("status") == "leave" or (cached.get("status") == "keep"
                                                            and type(cached.get("priority")) is int)
            if terminal and (not args.reassess or cached.get("revision") == _PROJECT_GATE_REVISION):
                if cached.get("evidence"):
                    candidate.update(url=cached.get("canonical_url") or url, evidence=cached["evidence"],
                                     cached={key: cached.get(key) for key in ("status", "reason", "capability", "priority", "revision")})
                continue
            candidate["refs"].append((report, row))
            if not candidate["cached"] and cached.get("evidence"):
                candidate.update(url=cached.get("canonical_url") or url, evidence=cached["evidence"])
            if cached.get("status") == "pending":
                candidate["pending"] = True
        need_cache = {key for key, candidate in work.items() if candidate["refs"] and not candidate["evidence"]}
        if need_cache:
            for path in (state / "posts").glob("*/report.json"):
                if path.is_symlink() or path.parent.is_symlink():
                    continue
                try:
                    other = read_json(path)
                except (OSError, ValueError):
                    continue
                for gate in other.get("project_gate", {}).values():
                    canonical = gate.get("canonical_url") or gate.get("url")
                    if not canonical or not gate.get("evidence"):
                        continue
                    for key in {_project(canonical), _project(gate["url"])} & need_cache:
                        candidate = work[key]
                        candidate.update(url=canonical, evidence=gate["evidence"])
                        if not args.reassess and (gate["status"] == "leave" or
                                                   (gate["status"] == "keep" and type(gate.get("priority")) is int)):
                            candidate["cached"] = {field: gate.get(field) for field in
                                                   ("status", "reason", "capability", "priority")}
                        need_cache.remove(key)
                if not need_cache:
                    break
        for candidate in work.values():
            if candidate["refs"] and not candidate["evidence"]:
                for _, row in candidate["refs"]:
                    link = row.get("link") or {}
                    quote = link.get("source_quote")
                    source = _safe_url(link.get("source_url"))
                    if not (source and _official(candidate["url"], source)):
                        source = _safe_url(link.get("url"))
                    if (link.get("status") in {"verified", "verified_mention"} and source and _official(candidate["url"], source)
                            and _text(quote, 400) and len(quote.strip()) >= 24):
                        candidate["evidence"] = [{"url": source, "quote": quote.strip()}]
                        break
        reuse = [candidate for candidate in work.values() if candidate["refs"] and candidate["cached"]]
        fresh = sorted((candidate for candidate in work.values() if candidate["refs"] and not candidate["cached"]),
                       key=lambda candidate: bool(candidate.get("pending")))
        picked = fresh[:4]

        def finish(candidate, decision):
            for report, row in candidate["refs"]:
                key = row["id"]
                report.setdefault("project_gate", {})[key] = {
                    "url": row["link"]["url"], "canonical_url": candidate["url"],
                    "evidence": candidate["evidence"], "revision": _PROJECT_GATE_REVISION, **decision,
                }
                if decision["status"] == "leave" and not row["for_skill"]:
                    report.get("admissions", {}).pop(key, None)
                write_report(post_path(state, report["id"]) / "report.json", report)

        def inputs(batch, *, include_evidence=False):
            return [{k: candidate[k] for k in (("name", "url", "evidence") if include_evidence else ("name", "url"))}
                    for candidate in batch]

        def sources(batch):
            return tuple(dict.fromkeys(report["id"] for candidate in batch for report, _ in candidate["refs"]))

        output = {"decisions": [], "failed": [], "remaining": len(fresh) - len(picked)}
        try:
            for candidate in reuse:
                finish(candidate, candidate["cached"])
                output["decisions"].append({"url": candidate["url"], "reused": True, **candidate["cached"]})
            missing = [candidate for candidate in picked if not candidate["evidence"]]
            if missing:
                results = inspect_projects(inputs(missing), state, run, sources(missing))
                for candidate, evidence in zip(missing, results, strict=True):
                    candidate["evidence"] = evidence
                    finish(candidate, {"status": "inspected" if evidence else "pending",
                                       "reason": "No corroborated first-party capability evidence." if not evidence
                                       else "First-party inspection saved; gate pending."})
                    if not evidence:
                        output["decisions"].append({"url": candidate["url"], "status": "pending",
                                                    "reason": "No corroborated first-party capability evidence."})
            inspectable = [candidate for candidate in picked if candidate["evidence"]]
            if inspectable:
                decisions = decide_projects(inputs(inspectable, include_evidence=True), state, run, sources(inspectable))
                for candidate, decision in zip(inspectable, decisions, strict=True):
                    decision["revision"] = _PROJECT_GATE_REVISION
                    finish(candidate, decision)
                    output["decisions"].append({"url": candidate["url"], **decision})
        except (OSError, RuntimeError, ValueError) as exc:
            output["failed"].append({"stage": "project_curation", "error": str(exc), "retryable": not isinstance(exc, ModelStop)})
        output["pending"] = [candidate["url"] for candidate in picked if any(
            report.get("project_gate", {}).get(row["id"], {}).get("status") not in {"keep", "leave"}
            for report, row in candidate["refs"])]
        for report in reports:
            if any(type(gate.get("priority")) is int for gate in report.get("project_gate", {}).values()):
                rank_project_admissions(report)
            graph.record(report)
            write_report(post_path(state, report["id"]) / "report.json", report)
        output["admissions"] = [
            {"id": report["id"], "finding": row["id"], "name": row["label"],
             "status": row["status"]}
            for report in reports for row in review_findings(report)
            if row["status"] in {"admitted", "capacity_limited", "duplicate"}
            and (decision := report.get("project_gate", {}).get(row["id"], {})).get("status") == "keep"
            and row.get("link") and decision["url"] == row["link"].get("url")
        ]
        output["usage"] = run.summary()
        return output



def _review_command(state: Path, args: argparse.Namespace) -> dict:
    if args.queue:
        return _review_queue(state, args.queue)
    source = _reports(state, [args.id])[0]
    key = args.keep or args.evaluate or args.leave or args.needs_human or args.resolve_human
    if key is None:
        return _review_source(source)
    reason = _review_text(args.why, "--why")
    review = _review_source(source)
    finding = next((row for row in review["findings"] if row["id"] == key), None)
    if finding is None and not ((args.needs_human or args.resolve_human)
                                and any(gap["id"] == key for gap in review["gaps"])):
        raise ValueError(f"Unknown review item: {key}")
    path = post_path(state, args.id) / "report.json"
    curation = source.setdefault("curation", {})
    if args.keep:
        source = select_finding(source, key, reason, for_skill=args.for_skill)
        if curation.get(key, {}).get("disposition") == "leave":
            curation.pop(key)
        with KnowledgeGraph(state) as graph:
            write_report(path, source)
            gate = graph.record(source)
        return {"id": args.id, "admitted": key, "for_skill": args.for_skill, "graph": gate}
    if args.leave:
        if finding["kind"] == "project" and finding["status"] != "admitted":
            raise ValueError("use curate-projects to decide whether to leave a project out")
        curation[key] = {"disposition": "leave", "reason": reason}
        if key in source.get("admissions", {}):
            del source["admissions"][key]
            with KnowledgeGraph(state) as graph:
                write_report(path, source)
                graph.record(source)
            return _review_source(source)
    elif args.evaluate:
        if args.outcome:
            decision = curation.get(key, {})
            if decision.get("disposition") != "evaluate_adoption":
                raise ValueError("Record an evaluation before recording its outcome")
            if args.outcome == "adopt" and finding.get("human_review", {}).get("status") == "needs_human":
                raise ValueError("Resolve the open human request before recording adoption")
            decision.update(outcome=args.outcome, outcome_reason=reason)
            decision.pop("revisit_when", None)
            if args.outcome == "defer":
                decision["revisit_when"] = _review_text(args.until, "--until")
        else:
            if finding["status"] not in {"pending", "admitted"}:
                raise ValueError(f"{key} cannot be evaluated: {finding['reason']}")
            curation[key] = {"disposition": "evaluate_adoption", "reason": reason,
                             "baseline": _review_text(args.baseline, "--baseline"),
                             "check": _review_text(args.check, "--check")}
    else:
        requests = source.setdefault("human_review", {})
        if args.needs_human:
            requests[key] = {"status": "needs_human", "reason": reason,
                             "request": _review_text(args.ask, "--ask")}
        else:
            if requests.get(key, {}).get("status") != "needs_human":
                raise ValueError(f"{key} has no open human request")
            requests[key].update(status="resolved", resolution=reason)
    write_report(path, source)
    return _review_source(source)


def _status_command(state: Path) -> dict:
    """Summarize active collections, pipeline backlog, graph size, and reclaimable disk."""
    now = int(time())
    inv_path = state / "inventory.json"
    active = None
    collections_summary = {}
    deferrals = state / "media-deferred"
    if inv_path.is_file() and not inv_path.is_symlink():
        inv = read_json(inv_path)
        active = inv.get("active")
        for url, posts in inv.get("collections", {}).items():
            reported = captured = downloaded = deferred = unprocessed = 0
            for post in posts:
                pid = post["id"]
                d = post_path(state, pid)
                if (d / "report.json").is_file():
                    reported += 1
                else:
                    unprocessed += 1
                    if (d / "evidence.json").is_file():
                        captured += 1
                    elif (d / "download" / "video").is_file():
                        downloaded += 1
                    marker = deferrals / f"{pid}.json"
                    if marker.is_file() and not marker.is_symlink():
                        try:
                            if read_json(marker).get("retry_after", 0) > now:
                                deferred += 1
                        except (OSError, ValueError):
                            pass
            collections_summary[url] = {
                "total": len(posts), "reported": reported, "unprocessed": unprocessed,
                "captured_only": captured, "downloaded_only": downloaded, "deferred": deferred,
            }
    reclaimable_bytes = 0
    reclaimable_reels = 0
    posts_root = state / "posts"
    if posts_root.is_dir() and not posts_root.is_symlink():
        for d in posts_root.iterdir():
            if d.is_symlink() or not d.is_dir() or not (d / "report.json").is_file():
                continue
            dl = d / "download"
            if dl.is_dir() and not dl.is_symlink():
                reclaimable_reels += 1
                for f in dl.iterdir():
                    if f.is_file() and not f.is_symlink():
                        reclaimable_bytes += f.stat().st_size
    cooldowns = {}
    for label, filename in (("instagram_download", "media-backoff.json"), ("youtube_captions", "caption-backoff.json")):
        p = state / filename
        if p.is_file() and not p.is_symlink():
            try:
                until = read_json(p).get("retry_after", 0)
                if until > now:
                    cooldowns[label] = {"retry_after": until, "seconds_remaining": until - now}
            except (OSError, ValueError):
                pass
    with KnowledgeGraph(state, read_only=True) as graph:
        graph_stats = graph.stats()
    return {
        "state": str(state),
        "active_collection": active,
        "collections": collections_summary,
        "graph": graph_stats,
        "reclaimable_downloads": {"reels": reclaimable_reels, "bytes": reclaimable_bytes},
        "cooldowns": cooldowns,
    }


def _doctor_command(cdp_port: int | None = None) -> dict:
    """Check local binaries, Python extras, Chrome connectivity, and model backends."""
    import importlib.util
    import shutil
    from ig_agy import resolve_binary, resolve_profiles
    from ig_api import configured_api_backends, provider_status
    from ig_chrome import _cdp_endpoint, _relay_endpoints

    tools = {name: shutil.which(name) for name in ("yt-dlp", "ffmpeg", "ffprobe", "omp")}
    agy_bin = resolve_binary()
    tools["agy"] = shutil.which(agy_bin) or (agy_bin if Path(agy_bin).is_file() else None)
    packages = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("faster_whisper", "websockets", "youtube_transcript_api")
    }
    relays = list(_relay_endpoints())
    chrome_info: dict[str, object] = {"omp_relays": len(relays)}
    if cdp_port is not None:
        try:
            _, targets = _cdp_endpoint(cdp_port)
            chrome_info["cdp_port"] = {"port": cdp_port, "ok": True, "tabs": len(targets)}
        except RuntimeError as exc:
            chrome_info["cdp_port"] = {"port": cdp_port, "ok": False, "error": str(exc)}
    profiles = resolve_profiles()
    t3_profiles = [str(p) for p in profiles if p is not None and ".t3" in p.parts]
    custom_profiles = [str(p) for p in profiles if p is not None and ".t3" not in p.parts]
    api_providers = provider_status()
    backends = {
        "agy": {
            "available": bool(tools["agy"]),
            "t3_profiles": len(t3_profiles),
            "custom_profiles": len(custom_profiles),
            "default_home_fallback": None in profiles,
        },
        "omp": {"available": bool(tools["omp"])},
        "direct_api": api_providers,
        "brave_search_api_key_set": bool(os.getenv("BRAVE_SEARCH_API_KEY")),
        "auto_failover_chain": (
            (["omp"] if tools["omp"] else [])
            + (["agy"] if tools["agy"] else [])
            + configured_api_backends()
        ),
    }
    issues = []
    notes = []
    if not packages["faster_whisper"]:
        issues.append("Install Instagram transcription extra: uv tool install --reinstall '.[instagram]'")
    for binary in ("yt-dlp", "ffmpeg", "ffprobe"):
        if not tools[binary]:
            issues.append(f"Install `{binary}` via your OS package manager for Instagram video capture.")
    if cdp_port is not None and not chrome_info["cdp_port"]["ok"]:
        issues.append(f"Chrome CDP port {cdp_port} is not reachable.")
    if not relays and cdp_port is None:
        notes.append(
            "No live Chrome browser session detected (only needed during `scan`/`sync`; "
            "launch Chrome with the OMP Browser Relay extension, or pass `--cdp-port 9222` with a dedicated `--user-data-dir`)."
        )
    if configured_api_backends() and not backends["brave_search_api_key_set"]:
        notes.append("Direct API backend configured without BRAVE_SEARCH_API_KEY: extraction and GitHub URL verification work, but non-GitHub web-search link lookup requires BRAVE_SEARCH_API_KEY (unless omp/agy handles search).")
    if not backends["auto_failover_chain"]:
        issues.append("Configure at least one model backend: OPENAI_API_KEY, GEMINI_API_KEY/GOOGLE_API_KEY, OPENROUTER_API_KEY, OPENAI_BASE_URL, `agy`, or `omp`.")
    return {"ok": not issues, "tools": tools, "packages": packages, "chrome": chrome_info,
            "model_backends": backends, "issues": issues, "notes": notes}


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(
        prog="saved-sync",
        description="Inspect Instagram and YouTube videos, or ingest collections into a local graph and reviewed skills.",
        epilog="One video: saved-sync inspect --help. Collections: open a Saved view or playlist in Chrome, "
               "or pass its URL to sync --collection. Use scan, download (Instagram) or capture (YouTube), "
               "and process for separate stages. Search existing knowledge with saved-sync graph find QUERY.",
    )
    parser.add_argument("--state", type=Path, default=_state(), metavar="DIR",
                        help="private shared state (default: $XDG_STATE_HOME/ig-sync or ~/.local/state/ig-sync)")
    commands = parser.add_subparsers(dest="command", required=True)
    scan = commands.add_parser("scan", help="save and print video URLs from a Saved view or playlist")
    scan.set_defaults(plan=False)
    download = commands.add_parser("download", help="save raw Instagram videos from the saved inventory")
    caption = commands.add_parser("capture", help="save native English captions for YouTube videos")
    process = commands.add_parser("process", help="extract findings from local media or YouTube captions")
    inspection = commands.add_parser(
        "inspect",
        help="summarize or ask about one video without updating the knowledge graph",
        description="Return cited notes for one YouTube video or public Instagram video. Reuse local evidence "
                    "or fetch it directly without scanning a collection. YouTube uses native English captions; "
                    "Instagram uses local English transcription and sampled frames.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  saved-sync inspect 'https://youtu.be/VIDEO_ID'
  saved-sync inspect 'https://www.instagram.com/reel/REEL_ID/' --focus 'What settings are shown?'

Read inspection.notes in the JSON output; inspection.status=not_found means the
evidence did not support an answer. Cite the returned evidence. Inspection retains
raw evidence and usage, but does not run project lookup or write to the graph or skills.""",
    )
    inspection.set_defaults(limit=1, after=None, plan=False, refresh_project=None)
    inspection.add_argument("video", type=_inspection_source, metavar="VIDEO_URL")
    inspection.add_argument("--focus", metavar="QUESTION", help="return only evidence that answers this question")
    batch = commands.add_parser("sync", help="scan and process the next batch; acquire source evidence as needed")
    for command in (scan, download, caption, process, batch):
        command.add_argument("--collection", type=collection_url, metavar="URL",
                             help="Instagram Saved or YouTube playlist URL (offline stages default to the last scan)")
    for command in (scan, batch):
        command.add_argument("--source", choices=("instagram", "youtube"),
                             help="choose the platform when discovering a tab; default: Instagram or URL platform")
        command.add_argument("--scan", type=scan_limit, metavar="N|all", help="maximum candidate videos (default: all)")
        command.add_argument("--scan-seconds", type=int, default=120, help="inventory time budget (default: 120)")
        command.add_argument("--new-only", action="store_true",
                             help="stop scrolling once already-scanned items from this collection are reached")
    for command in (download, caption, process, batch):
        command.set_defaults(ids=(), after=None, plan=False, refresh_project=None)
        command.add_argument("--limit", type=int, help="attempt at most N videos, 1–20 (default: 10 or all explicit IDs)")
    batch.add_argument("--after", type=source_id, metavar="POST_ID", help="start below this video in the inventory")
    batch.add_argument("--plan", action="store_true", help="preview the next batch without writing artifacts")
    download.add_argument("ids", nargs="*", type=post_id, metavar="POST_ID")
    download.add_argument("--retry-deferred", action="store_true", help="retry explicitly selected public-media deferrals once")
    caption.add_argument("ids", nargs="*", type=source_id, metavar="YOUTUBE_URL_OR_YT_ID")
    caption.add_argument("--retry-deferred", action="store_true", help="retry explicitly selected caption deferrals once")
    process.add_argument("ids", nargs="*", type=source_id, metavar="POST_ID_OR_YOUTUBE_URL")
    process.add_argument("--refresh-project", metavar="NAME", help="recheck one named project in a completed report")
    process.add_argument("--links-only", action="store_true", help="reuse saved extraction even after an extractor update")
    process.add_argument("--retry-unresolved", action="store_true", help="retry unresolved links in completed reports without re-extraction")
    for command in (scan, batch, process):
        command.add_argument("--cdp-port", type=int, help="dedicated Chrome's local DevTools port instead of the OMP relay")
    for command in (batch, process):
        command.add_argument("--visual", action="store_true", help="use Chrome for specific unresolved YouTube screen details")
    for command in (batch, process, inspection):
        command.add_argument("--model", default="openai-codex/gpt-6-luna", help="OMP extraction model")
        command.add_argument("--effort", choices=("off", "low", "medium", "high", "xhigh", "max"),
                             help="first-pass effort (default: off for YouTube, low for Instagram)")
    cleanup = commands.add_parser("clean", help="preview or remove local artifacts of completed videos")
    cleanup.add_argument("--raw", action="store_true", help="also remove sampled frames and full raw evidence")
    cleanup.add_argument("--apply", action="store_true", help="delete the listed files; default is preview")
    show = commands.add_parser("show", help="show a single completed video report")
    shortlist = commands.add_parser("shortlist", help="list compact pending candidates; review for full evidence")
    shortlist.add_argument("ids", nargs="+", type=source_id, metavar="POST_ID")
    project_gate = commands.add_parser("curate-projects", help="inspect official sources, then run a separate project gate")
    project_gate.add_argument("ids", nargs="+", type=source_id, metavar="POST_ID")
    project_gate.add_argument("--reassess", action="store_true", help="rerun usefulness decisions using cached first-party evidence")
    show.add_argument("id", type=source_id, metavar="POST_ID")
    review = commands.add_parser("review", help="inspect, curate, or queue findings for a next decision")
    review.add_argument("id", nargs="?", type=source_id, metavar="POST_ID")
    action = review.add_mutually_exclusive_group()
    action.add_argument("--keep", metavar="FINDING_ID", help="admit one finding to the graph")
    action.add_argument("--leave", metavar="FINDING_ID", help="leave a finding only in its report")
    action.add_argument("--evaluate", metavar="FINDING_ID", help="record an adoption evaluation or its outcome")
    action.add_argument("--needs-human", metavar="FINDING_OR_GAP_ID", help="queue a specific human-only request")
    action.add_argument("--resolve-human", metavar="FINDING_OR_GAP_ID", help="resolve an open human request")
    action.add_argument("--queue", choices=("human", "evaluation"), help="list open work across reports")
    review.add_argument("--why", metavar="REASON", help="why the decision, evaluation, or request matters")
    review.add_argument("--for-skill", action="store_true", help="also allow a kept project or technique in drafts")
    review.add_argument("--baseline", help="what we use today, for a new evaluation")
    review.add_argument("--check", help="smallest test that would justify adoption")
    review.add_argument("--outcome", choices=("adopt", "decline", "defer"), help="record a conclusion, not an action")
    review.add_argument("--until", help="concrete condition for reconsidering a deferred evaluation")
    review.add_argument("--ask", help="exactly what only the human can supply or decide")
    draft = commands.add_parser("draft", help="draft a skill for one agent from selected reports")
    draft.add_argument("name", metavar="SKILL_NAME")
    draft.add_argument("--agent", required=True, help="agent skin to check for overlapping skills")
    draft.add_argument("--use-when", required=True, help="concrete task that should trigger this skill")
    draft.add_argument("--existing-skill-dir", action="append", type=Path, default=[], metavar="DIR",
                       help="also consider shallow SKILL.md metadata in this native skill directory")
    draft.add_argument("ids", nargs="+", type=source_id, metavar="POST_ID")
    for command in (process, batch, inspection, draft, project_gate):
        command.add_argument("--model-backend",
                             choices=("auto", "omp", "agy", "openai", "google", "openrouter", "api"), default="auto",
                             help="auto (omp -> agy -> configured API keys), omp, agy, openai, google, openrouter, or api (OpenAI-compatible)")
        command.add_argument("--usage-run", help="reuse one budget and usage ledger across CLI invocations")
        command.add_argument("--max-launches", type=int, default=16, help="model launches per run (default: 16)")
        command.add_argument("--max-tokens", type=int, default=150_000, help="metered tokens per run (default: 150000)")
        command.add_argument("--max-cost", type=float, default=1.0, help="estimated USD per run (default: 1)")
    skin = commands.add_parser("skin", help="list, read, approve, or remove one agent's skills")
    skins = skin.add_subparsers(dest="skin_command", required=True)
    for action in ("list", "show", "approve", "remove"):
        sub = skins.add_parser(action)
        sub.add_argument("agent", metavar="AGENT")
        if action != "list":
            sub.add_argument("name", metavar="SKILL_NAME")
        if action == "approve":
            sub.add_argument("--sha256", required=True, help="digest of the exact reviewed draft and its references")
    graph_cmd = commands.add_parser("graph", help="inspect or prune the derived knowledge graph")
    graphs = graph_cmd.add_subparsers(dest="graph_command", required=True)
    graphs.add_parser("stats")
    find = graphs.add_parser("find", help="find projects, techniques, or knowledge with video provenance")
    find.add_argument("query")
    find.add_argument("--brief", action="store_true", help="bounded agent-readable JSON, without graph neighbors")
    prune = graphs.add_parser("prune", help="preview index pruning unless --apply is given")
    prune.add_argument("--keep", type=int, required=True, help="maximum active nodes to keep")
    prune.add_argument("--apply", action="store_true")
    commands.add_parser("status", help="show active collection, backlog counts, graph stats, and reclaimable disk")
    doctor = commands.add_parser("doctor", help="check installed tools, Python extras, Chrome, and model backends")
    doctor.add_argument("--cdp-port", type=int, help="also verify a dedicated local Chrome CDP port")

    args = parser.parse_args()
    if args.command == "inspect" and args.focus is not None:
        if not _text(args.focus, 1_000):
            parser.error("--focus requires a nonempty question of at most 1000 characters without private links")
        args.focus = args.focus.strip()
    if args.command in {"scan", "sync"} and not 10 <= args.scan_seconds <= 600:
        parser.error("require 10 <= --scan-seconds <= 600")
    if args.command in {"scan", "sync", "process", "doctor"} and args.cdp_port is not None and not 1 <= args.cdp_port <= 65535:
        parser.error("--cdp-port must be in 1..65535")
    if args.command in {"scan", "sync"} and args.source and args.collection:
        if (args.source == "youtube") != bool(playlist_url(args.collection)):
            parser.error("--source does not match --collection")
    if args.command in {"download", "capture"} and len(set(args.ids)) > 20:
        parser.error(f"{args.command} takes at most 20 distinct IDs")
    if args.command in {"download", "capture"} and args.retry_deferred and not args.ids:
        parser.error("--retry-deferred requires explicit POST_IDs")
    if args.command == "capture" and (any(not value.startswith("yt:") for value in args.ids)
                                      or (args.ids and args.collection)):
        parser.error("select YouTube URLs/yt:IDs or a YouTube playlist, not both")
    if args.command in {"download", "capture", "process", "sync"} and args.limit is not None and not 1 <= args.limit <= 20:
        parser.error("require 1 <= --limit <= 20")
    if args.command == "curate-projects" and len(set(args.ids)) > 20:
        parser.error("curate-projects takes at most 20 distinct IDs")
    if args.command in {"process", "sync", "inspect", "draft", "curate-projects"} and (
        args.max_launches < 1 or args.max_tokens < 1 or not math.isfinite(args.max_cost) or args.max_cost < 0.000001
    ):
        parser.error("model limits must be positive and --max-cost must be at least 0.000001")
    if args.command == "shortlist" and len(set(args.ids)) > 20:
        parser.error("shortlist takes at most 20 distinct IDs")
    if args.command == "process":
        count = len(set(args.ids))
        if count > 20:
            parser.error("process takes at most 20 distinct IDs")
        if args.refresh_project and count != 1:
            parser.error("--refresh-project requires exactly one POST_ID")
        if args.refresh_project and args.links_only:
            parser.error("--refresh-project and --links-only cannot be combined")
        if args.retry_unresolved and (not count or args.refresh_project or args.links_only):
            parser.error("--retry-unresolved requires explicit POST_IDs and cannot be combined with --refresh-project or --links-only")
        if count and args.collection is not None:
            parser.error("select explicit POST_IDs or --collection, not both")
    if args.command == "draft" and len(set(args.ids)) > 10:
        parser.error("draft takes at most 10 distinct IDs")
    review_write = False
    if args.command == "review":
        if bool(args.id) == bool(args.queue):
            parser.error("review requires either POST_ID or --queue, not both")
        targets = (args.keep, args.leave, args.evaluate, args.needs_human, args.resolve_human)
        if "" in targets:
            parser.error("a review item ID cannot be empty")
        review_write = any(value is not None for value in targets)
        if review_write != (args.why is not None):
            parser.error("supply --why for each review decision or change")
        if args.for_skill and args.keep is None:
            parser.error("--for-skill requires --keep")
        if (args.baseline is not None or args.check is not None) and (not args.evaluate or args.outcome):
            parser.error("--baseline and --check describe only a new evaluation")
        if args.outcome and not args.evaluate:
            parser.error("--outcome requires --evaluate")
        if (args.until is not None) != (args.outcome == "defer"):
            parser.error("--until is required for a deferred evaluation only")
        if (args.ask is not None) != (args.needs_human is not None):
            parser.error("--ask is required for a new human request only")
    if args.command == "doctor":
        print(json.dumps(_doctor_command(args.cdp_port), ensure_ascii=False, indent=2))
        return 0
    read_only = (args.command in {"show", "shortlist", "status"}
                 or (args.command == "review" and not review_write)
                 or (args.command == "sync" and args.plan)
                 or (args.command == "clean" and not args.apply)
                 or (args.command == "skin" and args.skin_command in {"list", "show"})
                 or (args.command == "graph" and not getattr(args, "apply", False)))
    try:
        with locked_state(args.state, read_only=read_only) as state:
            if args.command == "status":
                report = _status_command(state)
            elif args.command == "show":
                report = _reports(state, [args.id])[0]
            elif args.command == "shortlist":
                report = _shortlist(state, args.ids)
            elif args.command == "curate-projects":
                report = _curate_projects(state, args)
            elif args.command == "review":
                report = _review_command(state, args)
            elif args.command == "skin":
                if args.skin_command == "list":
                    report = skin_status(state, args.agent)
                elif args.skin_command == "approve":
                    report = skin_approve(state, args.agent, args.name, args.sha256)
                else:
                    action = {"show": skin_show, "remove": skin_remove}[args.skin_command]
                    report = action(state, args.agent, args.name)
            elif args.command == "draft":
                active = skin_status(state, args.agent)["skills"]
                drafts = state / _DRAFTS
                if drafts.is_symlink():
                    raise RuntimeError("skill draft directory must not be symlinked")
                catalogs = [*args.existing_skill_dir, drafts] if drafts.is_dir() else args.existing_skill_dir
                existing = skill_catalog(active, catalogs, args.name, args.use_when)
                reports = curate(_reports(state, args.ids))
                run = _usage_run(state, args)
                try:
                    report = draft_skill(state, args.name, args.use_when, reports, existing=existing, run=run)
                except ModelStop as exc:
                    report = {"failed": [{"error": str(exc), "stage": "draft", "retryable": False}]}
                report["usage"] = run.summary()
            elif args.command == "clean":
                report = clean(state, raw=args.raw, apply=args.apply)
            elif args.command != "graph":
                report = run_pipeline(state, args)
            else:
                with KnowledgeGraph(state, read_only=read_only) as graph:
                    if args.graph_command == "stats":
                        report = graph.stats()
                    elif args.graph_command == "find":
                        report = graph.find(args.query, compact=args.brief)
                        if args.brief:
                            matches = []
                            for match in report["matches"]:
                                link = match["link"] or {}
                                matches.append({
                                    "label": match["label"], "kind": match["kind"], "detail": match["detail"],
                                    "url": link.get("url") if link.get("status") == "verified" else None,
                                    "sources": [source["id"] for source in match["sources"]],
                                })
                            print(json.dumps({"matches": matches}, ensure_ascii=False, indent=2))
                            return 0
                    else:
                        report = graph.prune(args.keep, args.apply)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False))
    return int(bool(report.get("failed") or report.get("usage", {}).get("stopped")
                    or (args.command == "inspect" and report.get("deferred"))))


if __name__ == "__main__":
    raise SystemExit(main())
