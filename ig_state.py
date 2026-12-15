"""Private JSON state for the saved-video pipeline."""

from __future__ import annotations

import json
import os
import re
import stat
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

from ig_chrome import _INSTAGRAM, _POST_PATH, _saved_url, playlist_url


def write_report(path: Path, report: dict | list) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            json.dump(report, tmp, ensure_ascii=False, indent=2)
            tmp.write("\n")
            tmp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def read_json(path: Path):
    if path.is_symlink():
        raise RuntimeError(f"{path.name} must not be symlinked")
    return json.loads(path.read_text(encoding="utf-8"))


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return obj


def canonical_collection(value: str) -> str | None:
    return _saved_url(value) or playlist_url(value)


def _read_inventory(path: Path) -> dict:
    def open_inventory(filename: str, flags: int) -> int:
        return os.open(filename, flags | os.O_NOFOLLOW | os.O_NONBLOCK)

    error = f"invalid {path.name}; restore it from a known-good copy before continuing"
    try:
        with open(path, encoding="utf-8", opener=open_inventory) as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise RuntimeError(error)
            inventory = json.load(stream, object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise RuntimeError(error) from exc

    if not isinstance(inventory, dict):
        raise RuntimeError(error)
    active = inventory.get("active")
    collections = inventory.get("collections")
    if not isinstance(active, str) or not isinstance(collections, dict) or active not in collections:
        raise RuntimeError(error)
    for collection, posts in collections.items():
        if canonical_collection(collection) != collection or not isinstance(posts, list):
            raise RuntimeError(error)
        seen = set()
        youtube = playlist_url(collection) == collection
        for post in posts:
            if not isinstance(post, dict):
                raise RuntimeError(error)
            value, url, kind = post.get("id"), post.get("url"), post.get("kind")
            if not isinstance(value, str) or value in seen:
                raise RuntimeError(error)
            if youtube:
                valid = (re.fullmatch(r"yt:[A-Za-z0-9_-]{11}", value) and kind == "youtube"
                         and url == f"https://www.youtube.com/watch?v={value[3:]}")
            else:
                match = (_POST_PATH.fullmatch(url[len(_INSTAGRAM):])
                         if isinstance(url, str) and url.startswith(_INSTAGRAM) else None)
                valid = (re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) and match and match[2] == value
                         and kind in ("video", "image", "carousel"))
            if not valid:
                raise RuntimeError(error)
            seen.add(value)
    return inventory


def remember_scan(state: Path, collection: str, posts: list[dict], *, save: bool = True) -> list[dict]:
    """Merge a scan with past results, optionally persisting under the state write lock."""
    path = state / "inventory.json"
    try:
        inventory = _read_inventory(path)
    except FileNotFoundError:
        inventory = {"collections": {}}
    collections = inventory["collections"]
    merged = {}
    for post in chain(posts, collections.get(collection, ())):
        merged.setdefault(post["id"], post)
    result = list(merged.values())
    collections[collection] = result
    inventory["active"] = collection
    if save:
        write_report(path, inventory)
    return result


def saved_scan(state: Path, collection: str | None) -> tuple[str, list[dict]]:
    """Read the requested canonical collection, or the most recently scanned one."""
    try:
        inventory = _read_inventory(state / "inventory.json")
    except FileNotFoundError as exc:
        raise RuntimeError("no saved inventory; run `saved-sync scan` first") from exc
    if collection is None:
        collection = inventory["active"]
    if collection not in inventory["collections"]:
        raise RuntimeError("collection is not in the inventory; run `saved-sync scan --collection URL` first")
    return collection, inventory["collections"][collection]
