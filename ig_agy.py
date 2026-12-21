"""Antigravity (`agy`) CLI backend for saved-sync (default: gemini-4-neon on low effort)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MODEL = "gemini-4-neon"
FALLBACK_MODEL = "claude-sonnet-5-5-low"
DEFAULT_EFFORT = "low"
PROVIDER = "antigravity"
_EFFORTS = {"off": "low", "none": "none", "minimal": "low", "low": "low",
            "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}
_AUTH_RE = re.compile(r"authentication required|please sign in|oauth-callback", re.I)
_QUOTA_RE = re.compile(
    r"resource_exhausted|quota reached|usage_limit_reached|insufficient_quota|rate_limit_exceeded|"
    r"(?:usage|rate|quota) limit (?:reached|exceeded)|(?:HTTP|status|code)\s*429",
    re.I,
)
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n\s*```\s*$", re.S | re.I)
_URL_RE = re.compile(r"https://[^\s<>\"'\[\]()`]+")
_CONV_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")
_STRIP_ENV_PREFIXES = ("ANTIGRAVITY_",)
_STRIP_ENV_KEYS = frozenset({
    "GEMINI_HOME",
    "AGY_ACP_FORCE_FILE_STORAGE",
    "AGY_CLI_FORCE_FILE_TOKEN_STORAGE",
})
_SYNTHETIC_SSH = "127.0.0.1 0 127.0.0.1 0"
_UNHEALTHY_PROFILES: set[str] = set()
_AUTH_FAILED_PROFILES: set[str] = set()


def reset_profile_state() -> None:
    """Clear in-process exhausted/unsigned-in profile tracking (mainly for tests)."""
    _UNHEALTHY_PROFILES.clear()
    _AUTH_FAILED_PROFILES.clear()


def allowed_models() -> tuple[str, ...]:
    """Return configured Antigravity models in quota-failover order."""
    fallback = os.getenv("AGY_FALLBACK_MODEL", FALLBACK_MODEL).strip()
    if fallback and fallback != MODEL:
        return (MODEL, fallback)
    return (MODEL,)


def _has_file_token(home: Path) -> bool:
    cli_dir = home / ".gemini" / "antigravity-cli"
    return any(
        (cli_dir / name).is_file()
        for name in ("antigravity-oauth-token", "antigravity-oauth-token-unified")
    )


def resolve_profiles() -> list[Path | None]:
    """Return candidate HOME directories for `agy` in failover order.

    1. Explicit `AGY_HOMES` (colon-separated paths), if set.
    2. Signed-in T3 Code Antigravity `usage-home` profiles under
       `~/.t3/userdata/providers/antigravity/*/usage-home` that contain a local
       file token (unless `AGY_USE_T3_PROFILES=0`). Empty `usage-home` dirs are
       skipped so `agy --print` does not hang waiting for interactive OAuth.
    3. Default user HOME (`None`), so standalone `agy login` always works as fallback.
    """
    explicit = os.getenv("AGY_HOMES", "").strip()
    if explicit:
        homes: list[Path | None] = []
        for entry in explicit.split(os.pathsep):
            entry = entry.strip()
            if entry:
                homes.append(Path(entry).expanduser())
        if homes:
            return homes

    profiles: list[Path | None] = []
    if os.getenv("AGY_USE_T3_PROFILES", "1").strip().lower() not in {"0", "false", "no"}:
        t3_root = Path.home() / ".t3" / "userdata" / "providers" / "antigravity"
        if t3_root.is_dir():
            for child in sorted(t3_root.iterdir()):
                usage_home = child / "usage-home"
                if usage_home.is_dir() and not usage_home.is_symlink() and _has_file_token(usage_home):
                    profiles.append(usage_home)
    profiles.append(None)
    return profiles


def _profile_env(home: Path | None) -> dict[str, str]:
    env = {
        k: v for k, v in os.environ.items()
        if k not in _STRIP_ENV_KEYS and not any(k.startswith(p) for p in _STRIP_ENV_PREFIXES)
    }
    if home is None:
        if env.get("SSH_CONNECTION") == _SYNTHETIC_SSH:
            env.pop("SSH_CONNECTION", None)
        return env
    env["HOME"] = str(home)
    env["AGY_ACP_FORCE_FILE_STORAGE"] = "1"
    return env


def resolve_binary() -> str:
    env_bin = os.getenv("AGY_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("agy")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "agy"
    return str(candidate) if candidate.is_file() else "agy"


def _strip_json_fence(text: str) -> str:
    cleaned = text.strip()
    match = _FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


def _extract_agy_payload(stdout: str) -> tuple[str, dict | None, list[dict]]:
    """Parse `agy --output-format=json` (or stream-json) into (text, usage, tool_events)."""
    raw = (stdout or "").strip()
    if not raw:
        return "", None, []

    tool_events: list[dict] = []
    texts: list[str] = []
    usage: dict | None = None

    # 1. Single JSON document
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        doc = None

    if isinstance(doc, dict):
        for key in ("result", "response", "text", "output", "content", "message"):
            val = doc.get(key)
            if isinstance(val, str) and val.strip():
                texts.append(val)
                break
            if isinstance(val, dict) and isinstance(val.get("text"), str):
                texts.append(val["text"])
                break
        usage = _normalize_usage(doc.get("usage") or doc.get("stats"))
        tool_events = _extract_tool_events(doc)
        return _strip_json_fence("\n".join(texts)), usage, tool_events

    # 2. NDJSON lines (stream-json or mixed log + JSON)
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("usage") or ev.get("stats"):
            u = _normalize_usage(ev.get("usage") or ev.get("stats"))
            if u:
                usage = u
        ev_type = str(ev.get("type", ""))
        if ev_type in ("result", "final", "assistant", "message_end"):
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else ev
            if isinstance(msg.get("text"), str):
                texts.append(msg["text"])
            elif isinstance(msg.get("result"), str):
                texts.append(msg["result"])
            elif isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        texts.append(part["text"])
        tool_events.extend(_extract_tool_events(ev))

    if texts:
        return _strip_json_fence(texts[-1]), usage, tool_events
    # Fallback: plain text response
    return _strip_json_fence(raw), usage, tool_events


def _normalize_usage(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    inp = raw.get("input", raw.get("input_tokens", raw.get("prompt_tokens", 0)))
    out = raw.get("output", raw.get("output_tokens", raw.get("completion_tokens", 0)))
    cr = raw.get(
        "cacheRead",
        raw.get("cache_read_tokens", raw.get("cached_tokens", raw.get("cache_read_input_tokens", 0))),
    )
    cw = raw.get("cacheWrite", raw.get("cache_creation_input_tokens", 0))
    if not all(isinstance(v, int) and v >= 0 for v in (inp, out, cr, cw)):
        return None
    cost_raw = raw.get("cost")
    total_cost = 0.0
    if isinstance(cost_raw, dict) and isinstance(cost_raw.get("total"), (int, float)):
        total_cost = float(cost_raw["total"])
    elif isinstance(cost_raw, (int, float)):
        total_cost = float(cost_raw)
    return {
        "input": inp,
        "output": out,
        "cacheRead": cr,
        "cacheWrite": cw,
        "cost": {"total": max(0.0, total_cost)},
    }


def _extract_tool_events(obj: dict) -> list[dict]:
    out: list[dict] = []
    calls = obj.get("tool_calls") or obj.get("tools") or []
    if not isinstance(calls, list):
        return out
    for idx, call in enumerate(calls):
        if not isinstance(call, dict):
            continue
        name = str(call.get("name") or call.get("toolName") or "")
        if "search" not in name.lower():
            continue
        result_text = str(call.get("output") or call.get("result") or "")
        call_id = str(call.get("id") or f"agy-search-{idx}")
        out.append({"type": "tool_execution_start", "toolName": "web_search", "toolCallId": call_id})
        out.append({
            "type": "tool_execution_end",
            "toolName": "web_search",
            "toolCallId": call_id,
            "isError": bool(call.get("isError", False)),
            "result": {"content": [{"type": "text", "text": result_text}] if result_text else []},
        })
    return out


def _extract_conversation_id(stdout: str) -> str | None:
    raw = (stdout or "").strip()
    if not raw:
        return None
    try:
        doc = json.loads(raw)
    except (ValueError, RecursionError):
        doc = None
    if isinstance(doc, dict):
        cid = doc.get("conversation_id")
        if isinstance(cid, str) and _CONV_ID_RE.fullmatch(cid):
            return cid
    for line in raw.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if isinstance(ev, dict):
            cid = ev.get("conversation_id")
            if isinstance(cid, str) and _CONV_ID_RE.fullmatch(cid):
                return cid
    return None


def _format_search_snippets(text: str) -> str:
    urls: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(text):
        cleaned = match.rstrip(".,;)]}")
        if not cleaned or "vertexaisearch.cloud.google.com/grounding-api-redirect/" in cleaned:
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            urls.append(cleaned)
    if not urls:
        return f"[1] {text}"
    return "\n\n".join(f"[{idx}] {url}\n{text}" for idx, url in enumerate(urls, 1))


def _transcript_search_events(conv_id: str | None, home: Path | None) -> list[dict]:
    if not conv_id or not _CONV_ID_RE.fullmatch(conv_id):
        return []
    base = (home if home is not None else Path.home()) / ".gemini" / "antigravity-cli" / "brain" / conv_id / ".system_generated" / "logs"
    path = base / "transcript_full.jsonl"
    if not path.is_file():
        path = base / "transcript.jsonl"
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []

    events: list[dict] = []
    pending_searches = 0
    call_idx = 0
    for line in lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            step = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(step, dict):
            continue
        step_type = step.get("type")
        if step_type == "PLANNER_RESPONSE":
            calls = step.get("tool_calls") or []
            if isinstance(calls, list):
                pending_searches += sum(
                    1 for c in calls
                    if isinstance(c, dict) and "search" in str(c.get("name") or "").lower()
                )
        elif step_type == "GENERIC" and pending_searches > 0:
            pending_searches -= 1
            content = step.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if call_idx >= 8:
                continue
            call_id = f"agy-search-{call_idx}"
            call_idx += 1
            formatted = _format_search_snippets(content.strip())
            events.append({"type": "tool_execution_start", "toolName": "web_search", "toolCallId": call_id})
            events.append({
                "type": "tool_execution_end",
                "toolName": "web_search",
                "toolCallId": call_id,
                "isError": False,
                "result": {"content": [{"type": "text", "text": formatted}]},
            })
    return events


def launch(
    directory: Path,
    prompt: str,
    frames: tuple[Path, ...] = (),
    *,
    model: str = MODEL,
    effort: str = DEFAULT_EFFORT,
    search: bool = False,
    cost: float | None = None,
    review_only: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run `agy` in non-interactive print mode and emit OMP-compatible NDJSON events."""
    del cost  # agy uses account quota rather than per-call USD caps
    primary_model = model if (model and not model.startswith("openai-codex/")) else MODEL
    models_to_try = list(allowed_models()) if primary_model == MODEL else [primary_model]
    agy_effort = _EFFORTS.get(effort or DEFAULT_EFFORT, DEFAULT_EFFORT)

    full_prompt = prompt
    if frames:
        refs = "\n".join(f"- Frame F{i + 1}: {Path(f).resolve()}" for i, f in enumerate(frames))
        full_prompt = (
            f"Inspect these local image frames using your file reader before answering:\n{refs}\n\n"
            + prompt
        )
    if search:
        full_prompt = (
            "Use only your search_web tool (at most eight calls; do not use any other tool). "
            "Return ONLY the requested raw JSON object with no markdown fences.\n\n"
            + full_prompt
        )
    else:
        full_prompt = "Return ONLY the requested raw JSON object with no markdown fences.\n\n" + full_prompt

    def _build_cmd(candidate_model: str) -> list[str]:
        built = [
            resolve_binary(),
            f"--model={candidate_model}",
            f"--effort={agy_effort}",
            "--output-format=json",
            "--disable-slash-commands",
            "--print-timeout=150s",
        ]
        if review_only:
            if frames or search:
                raise ValueError("review mode is text-only")
            built.extend(["--sandbox", "--mode=plan"])
        if search:
            built.append("--mode=auto")
        frame_dirs = sorted({str(Path(f).resolve().parent) for f in frames})
        for d in frame_dirs:
            built.append(f"--add-dir={d}")
        built.append(f"--print={full_prompt}")
        return built

    profiles = resolve_profiles()
    candidates = [
        (candidate_model, profile)
        for candidate_model in models_to_try
        for profile in profiles
        if (str(profile) if profile is not None else "<default>") not in _AUTH_FAILED_PROFILES
        and f"{str(profile) if profile is not None else '<default>'}|{candidate_model}" not in _UNHEALTHY_PROFILES
    ]
    if not candidates:
        candidates = [(candidate_model, profile) for candidate_model in models_to_try for profile in profiles]

    saw_quota = False
    saw_auth = False
    last_error: subprocess.CompletedProcess[str] | None = None
    last_cmd = _build_cmd(models_to_try[0])

    for candidate_model, profile in candidates:
        profile_key = str(profile) if profile is not None else "<default>"
        if profile_key in _AUTH_FAILED_PROFILES:
            continue
        slot_key = f"{profile_key}|{candidate_model}"
        cmd = _build_cmd(candidate_model)
        last_cmd = cmd
        run_kwargs: dict[str, object] = {
            "cwd": directory,
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "encoding": "utf-8",
            "timeout": 160,
            "env": _profile_env(profile),
        }
        try:
            proc = subprocess.run(cmd, **run_kwargs)
        except FileNotFoundError:
            return subprocess.CompletedProcess(cmd, 127, "", "agy CLI not found on PATH")
        except subprocess.TimeoutExpired:
            last_error = subprocess.CompletedProcess(cmd, 124, "", "agy CLI timed out after 160s")
            continue
        except (OSError, UnicodeError) as exc:
            return subprocess.CompletedProcess(cmd, 1, "", f"agy launcher failed ({type(exc).__name__})")

        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if _AUTH_RE.search(combined):
            saw_auth = True
            _AUTH_FAILED_PROFILES.add(profile_key)
            continue
        if _QUOTA_RE.search(combined):
            saw_quota = True
            _UNHEALTHY_PROFILES.add(slot_key)
            continue
        if proc.returncode != 0:
            err_msg = (proc.stderr or proc.stdout or f"agy exited with status {proc.returncode}").strip()
            return subprocess.CompletedProcess(cmd, proc.returncode, "", err_msg[:500])

        if review_only:
            try:
                result = json.loads(proc.stdout)
            except (ValueError, RecursionError):
                result = None
            text_field = result.get("result") if isinstance(result, dict) else None
            if not isinstance(text_field, str) and isinstance(result, dict):
                text_field = result.get("response")
            if (not isinstance(result, dict) or result.get("error") or result.get("is_error")
                    or result.get("tools") or result.get("tool_calls") or result.get("toolCalls")
                    or result.get("stopReason", "stop") not in {"stop", "end_turn"}
                    or not isinstance(text_field, str)):
                return subprocess.CompletedProcess(cmd, 1, "", "agy review did not return a clean final result")
        text, usage, tool_events = _extract_agy_payload(proc.stdout)
        if search and not tool_events:
            tool_events = _transcript_search_events(_extract_conversation_id(proc.stdout), profile)
        if not text:
            return subprocess.CompletedProcess(cmd, 1, "", "agy returned empty output")

        if usage is None:
            # Provide conservative character-based token estimate so ModelRun metering stays intact.
            usage = {
                "input": max(1, len(full_prompt) // 4),
                "output": max(1, len(text) // 4),
                "cacheRead": 0,
                "cacheWrite": 0,
                "cost": {"total": 0.0},
            }

        events: list[str] = []
        for ev in tool_events:
            events.append(json.dumps(ev))
        events.append(
            json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "provider": PROVIDER,
                        "model": candidate_model,
                        "stopReason": "stop",
                        "content": [{"type": "text", "text": text}],
                        "usage": usage,
                    },
                }
            )
        )
        events.append(json.dumps({"type": "agent_end", "isTerminal": True}))
        return subprocess.CompletedProcess(cmd, 0, "\n".join(events) + "\n", "")

    if saw_quota:
        return subprocess.CompletedProcess(last_cmd, 1, "", "agy quota or rate limit reached across all configured profiles")
    if saw_auth:
        return subprocess.CompletedProcess(
            last_cmd,
            1,
            "",
            "agy CLI is not signed in; launch `agy` once in a terminal to complete sign-in",
        )
    return last_error or subprocess.CompletedProcess(last_cmd, 1, "", "agy CLI failed")
