"""Antigravity (`agy`) CLI backend for saved-sync (default: gemini-4-neon on low effort)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

MODEL = "gemini-4-neon"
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
_STRIP_ENV_PREFIXES = ("ANTIGRAVITY_",)
_STRIP_ENV_KEYS = frozenset({"GEMINI_HOME"})
_UNHEALTHY_PROFILES: set[str] = set()


def reset_profile_state() -> None:
    """Clear in-process exhausted/unsigned-in profile tracking (mainly for tests)."""
    _UNHEALTHY_PROFILES.clear()


def resolve_profiles() -> list[Path | None]:
    """Return candidate HOME directories for `agy` in failover order.

    1. Explicit `AGY_HOMES` (colon-separated paths), if set.
    2. T3 Code Antigravity subscription `usage-home` profiles under
       `~/.t3/userdata/providers/antigravity/*/usage-home` (unless `AGY_USE_T3_PROFILES=0`).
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
                if usage_home.is_dir() and not usage_home.is_symlink():
                    profiles.append(usage_home)
    profiles.append(None)
    return profiles


def _profile_env(home: Path | None) -> dict[str, str] | None:
    if home is None:
        return None
    env = {
        k: v for k, v in os.environ.items()
        if k not in _STRIP_ENV_KEYS and not any(k.startswith(p) for p in _STRIP_ENV_PREFIXES)
    }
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
    agy_model = model if (model and not model.startswith("openai-codex/")) else MODEL
    agy_effort = _EFFORTS.get(effort or DEFAULT_EFFORT, DEFAULT_EFFORT)

    full_prompt = prompt
    if frames:
        refs = "\n".join(f"- Frame F{i + 1}: {Path(f).resolve()}" for i, f in enumerate(frames))
        full_prompt = (
            f"Inspect these local image frames using your file reader before answering:\n{refs}\n\n"
            + prompt
        )
    if not search:
        full_prompt = "Return ONLY the requested raw JSON object with no markdown fences.\n\n" + full_prompt

    cmd = [
        resolve_binary(),
        f"--model={agy_model}",
        f"--effort={agy_effort}",
        "--output-format=json",
        "--disable-slash-commands",
        "--print-timeout=150s",
    ]
    if review_only:
        if frames or search:
            raise ValueError("review mode is text-only")
        cmd.extend(["--sandbox", "--mode=plan"])
    if search:
        cmd.append("--mode=auto")
    frame_dirs = sorted({str(Path(f).resolve().parent) for f in frames})
    for d in frame_dirs:
        cmd.append(f"--add-dir={d}")
    cmd.append(f"--print={full_prompt}")

    profiles = resolve_profiles()
    candidates = [p for p in profiles if (str(p) if p is not None else "<default>") not in _UNHEALTHY_PROFILES]
    if not candidates:
        candidates = profiles

    saw_quota = False
    saw_auth = False
    last_error: subprocess.CompletedProcess[str] | None = None

    for profile in candidates:
        profile_key = str(profile) if profile is not None else "<default>"
        run_kwargs: dict[str, object] = {
            "cwd": directory,
            "stdin": subprocess.DEVNULL,
            "capture_output": True,
            "encoding": "utf-8",
            "timeout": 160,
        }
        env = _profile_env(profile)
        if env is not None:
            run_kwargs["env"] = env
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
            _UNHEALTHY_PROFILES.add(profile_key)
            continue
        if _QUOTA_RE.search(combined):
            saw_quota = True
            _UNHEALTHY_PROFILES.add(profile_key)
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
                        "model": agy_model,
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
        return subprocess.CompletedProcess(cmd, 1, "", "agy quota or rate limit reached across all configured profiles")
    if saw_auth:
        return subprocess.CompletedProcess(
            cmd,
            1,
            "",
            "agy CLI is not signed in; launch `agy` once in a terminal to complete sign-in",
        )
    return last_error or subprocess.CompletedProcess(cmd, 1, "", "agy CLI failed")
