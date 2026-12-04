"""Private, opt-in skill profiles. The caller holds the pipeline state lock."""

from __future__ import annotations

import json
import os
import re
import stat
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path

from ig_draft import _DIRECTORY, _DRAFTS, _MAX_REFERENCE, _SLUG, _digest, _publish, _single_line

_ROOT = "skill-registry"
_INDEX = "registry.json"
_CAP = 8
_MAX_INDEX = 1_048_576
_DIGEST = re.compile(r"[0-9a-f]{64}")


def _slug(value: object) -> bool:
    return isinstance(value, str) and len(value) <= 64 and _SLUG.fullmatch(value) is not None


def _validate(*names: str) -> None:
    if not all(_slug(name) for name in names):
        raise ValueError("agent and skill names must be lowercase slugs of at most 64 characters")


def _description(value: object) -> bool:
    return (_single_line(value, 309) and value.startswith("Use when ")
            and _single_line(value[9:], 300) and value == value.strip() and value[9:] == value[9:].strip())


def _private(info: os.stat_result, name: str, *, directory: bool = False) -> None:
    valid_type = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    allowed_mode = 0o700 if directory else 0o600
    if not valid_type or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) & ~allowed_mode:
        raise ValueError(f"expected a private {'directory' if directory else 'regular file'}: {name}")


def _directory(close: ExitStack, parent: int | None, name: str | Path) -> int:
    fd = os.open(name, _DIRECTORY, dir_fd=parent)
    close.callback(os.close, fd)
    if parent is not None:
        _private(os.fstat(fd), str(name), directory=True)
    return fd


def _read(parent: int, name: str, limit: int) -> bytes:
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    with os.fdopen(fd, "rb") as stream:
        _private(os.fstat(stream.fileno()), name)
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"skill registry file is too large: {name}")
    return data


def _canonical(index: dict) -> bytes:
    return (json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _load(root: int | None) -> dict:
    empty = {"skills": {}, "profiles": {}}
    if root is None:
        return empty
    try:
        data = _read(root, _INDEX, _MAX_INDEX)
    except FileNotFoundError:
        return empty
    try:
        index = json.loads(data.decode("utf-8"))
        if not isinstance(index, dict) or index.keys() != empty.keys():
            raise ValueError
        skills, profiles = index["skills"], index["profiles"]
        if not isinstance(skills, dict) or not isinstance(profiles, dict):
            raise ValueError
        descriptions = set()
        for name, item in skills.items():
            if (not _slug(name) or not isinstance(item, dict) or item.keys() != {"description", "sha256"}
                    or not _description(item["description"]) or item["description"] in descriptions
                    or not isinstance(item["sha256"], str) or not _DIGEST.fullmatch(item["sha256"])):
                raise ValueError
            descriptions.add(item["description"])
        for agent, names in profiles.items():
            if (not _slug(agent) or not isinstance(names, list) or not 1 <= len(names) <= _CAP
                    or not all(_slug(name) and name in skills for name in names)
                    or names != sorted(set(names))):
                raise ValueError
        if data != _canonical(index):
            raise ValueError
    except (ValueError, RecursionError):
        raise ValueError("invalid canonical skill registry metadata") from None
    return index


def _save(root: int, index: dict) -> None:
    data = _canonical(index)
    if len(data) > _MAX_INDEX:
        raise ValueError("the private skill registry index has reached its size limit")
    stage = ".index-" + uuid.uuid4().hex
    fd = os.open(stage, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=root)
    with os.fdopen(fd, "wb") as stream:
        identity = os.fstat(stream.fileno())
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            if not os.path.samestat(identity, os.stat(stage, dir_fd=root, follow_symlinks=False)):
                raise RuntimeError("skill index staging file changed")
            os.replace(stage, _INDEX, src_dir_fd=root, dst_dir_fd=root)
            os.fsync(root)
        finally:
            try:
                current = os.stat(stage, dir_fd=root, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                if os.path.samestat(identity, current):
                    os.unlink(stage, dir_fd=root)


@contextmanager
def _registry(state: Path):
    with ExitStack() as close:
        try:
            state_fd = _directory(close, None, state)
        except FileNotFoundError:
            yield close, None, None, _load(None)
            return
        try:
            root = _directory(close, state_fd, _ROOT)
        except FileNotFoundError:
            root = None
        yield close, state_fd, root, _load(root)


def _metadata(name: str, text: str) -> str:
    lines = text.split("\n", 4)
    try:
        if (len(lines) != 5 or lines[:2] != ["---", f"name: {name}"] or lines[3] != "---"
                or not lines[2].startswith("description: ") or not lines[4].strip()
                or not all(ch in "\n\t" or ch.isprintable() for ch in lines[4])):
            raise ValueError
        encoded = lines[2][len("description: "):]
        description = json.loads(encoded)
        if not _description(description) or encoded != json.dumps(description, ensure_ascii=False):
            raise ValueError
    except (ValueError, RecursionError):
        raise ValueError(f"invalid generated SKILL.md metadata for {name}") from None
    return description


@contextmanager
def _skill_dirs(parent: int, name: str):
    with ExitStack() as close:
        skill = _directory(close, parent, name)
        refs = _directory(close, skill, "references")
        yield skill, refs


def _content(parent: int, name: str) -> tuple[bytes, bytes, dict]:
    with _skill_dirs(parent, name) as (skill, refs):
        body = _read(skill, "SKILL.md", 16_384)
        reference = _read(refs, "sources.md", _MAX_REFERENCE)
    description = _metadata(name, body.decode("utf-8"))
    if not reference.decode("utf-8").strip():
        raise ValueError(f"empty source reference for {name}")
    return body, reference, {"description": description, "sha256": _digest(body, reference)}


def _entry(state: Path, index: dict, name: str) -> dict:
    return {"name": name, "description": index["skills"][name]["description"],
            "path": str(state / _ROOT / name / "SKILL.md")}


def _status(state: Path, root: int | None, index: dict, agent: str) -> dict:
    skills = []
    for name in index["profiles"].get(agent, []):
        with _skill_dirs(root, name) as (skill, refs):
            for parent, filename in ((skill, "SKILL.md"), (refs, "sources.md")):
                _private(os.stat(filename, dir_fd=parent, follow_symlinks=False), filename)
        skills.append(_entry(state, index, name))
    return {"agent": agent, "skills": skills}


def skin_status(state: Path, agent: str) -> dict:
    """List a profile's approved discovery metadata, without reading skill bodies."""
    _validate(agent)
    with _registry(state) as (_, _, root, index):
        return _status(state, root, index, agent)


def skin_show(state: Path, agent: str, name: str) -> dict:
    """Read one member after verifying both files against the approved digest."""
    _validate(agent, name)
    with _registry(state) as (_, _, root, index):
        if name not in index["profiles"].get(agent, []):
            raise ValueError(f"{name} is not approved for {agent}; run ig-sync skin list {agent}")
        body, _, observed = _content(root, name)
        if observed != index["skills"][name]:
            raise ValueError(f"approved skill content changed: {name}; restore the approved files")
        entry = _entry(state, index, name)
        return {"agent": agent, **entry, "text": body.decode("utf-8"),
                "reference": str(Path(entry["path"]).parent / "references" / "sources.md")}


def skin_approve(state: Path, agent: str, name: str, sha256: str) -> dict:
    """Publish the reviewed draft unchanged and add it to only the named profile."""
    _validate(agent, name)
    if not isinstance(sha256, str) or not _DIGEST.fullmatch(sha256):
        raise ValueError("--sha256 must be the reviewed draft's 64-character lowercase hexadecimal digest")
    with _registry(state) as (close, state_fd, root, index):
        if state_fd is None:
            raise ValueError(f"reviewed draft {name} is missing; generate and review both draft files first")
        try:
            drafts = _directory(close, state_fd, _DRAFTS)
            body, reference, candidate = _content(drafts, name)
        except FileNotFoundError:
            raise ValueError(f"reviewed draft {name} is missing; generate and review both draft files first") from None
        if candidate["sha256"] != sha256:
            raise ValueError(f"reviewed draft {name} does not match --sha256; review both draft files again")
        current = _status(state, root, index, agent)
        members = index["profiles"].get(agent, [])
        registered = index["skills"].get(name)
        if registered is not None and registered != candidate:
            raise ValueError(f"{name} has different approved content; the approved copy will not be overwritten")
        if name not in members and len(members) == _CAP:
            raise ValueError(f"{agent} already has {_CAP} skills; run ig-sync skin remove {agent} SKILL first")
        for other, item in index["skills"].items():
            if other != name and item["description"] == candidate["description"]:
                raise ValueError(f"trigger already approved as {other}; use that skill instead")
        if root is None:
            os.mkdir(_ROOT, 0o700, dir_fd=state_fd)
            root = _directory(close, state_fd, _ROOT)
            os.fsync(state_fd)
        if registered is None:
            # A crash after publishing but before saving the index can leave this exact copy staged.
            try:
                _publish(root, name, body, reference)
            except FileExistsError:
                if _content(root, name)[2] != candidate:
                    raise ValueError(f"different content already exists at the registry path for {name}") from None
        elif _content(root, name)[2] != registered:
            raise ValueError(f"approved skill content changed: {name}; restore the approved files")
        if name in members:
            return current
        index["skills"][name] = candidate
        index["profiles"][agent] = sorted([*members, name])
        _save(root, index)
        return _status(state, root, index, agent)


def skin_remove(state: Path, agent: str, name: str) -> dict:
    """Remove only one membership, leaving the shared approved copy intact."""
    _validate(agent, name)
    with _registry(state) as (_, _, root, index):
        profiles = index["profiles"]
        changed = name in profiles.get(agent, [])
        if changed:
            profiles[agent].remove(name)
            if not profiles[agent]:
                del profiles[agent]
        result = _status(state, root, index, agent)
        if changed:
            _save(root, index)
        return result
