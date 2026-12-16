"""Persist numerical model usage without retaining prompts or responses."""

import json
import math
import re
from pathlib import Path
from threading import Lock
from uuid import uuid4

from ig_state import read_json, write_report


class ModelStop(RuntimeError):
    """Stop launching model work for this run."""


_QUOTA = re.compile(
    r"usage_limit_reached|insufficient_quota|rate_limit_exceeded|resource_exhausted|"
    r"billing_hard_limit|quota_exceeded|quota reached|credit balance|out of credits|"
    r"free-models-per-day|(?:usage|rate|quota) limit (?:reached|exceeded)|(?:HTTP|status|code)\s*(?:429|402)",
    re.I,
)
_TOKENS = ("input", "output", "cacheRead", "cacheWrite")


def model_events(text):
    for line in text.splitlines():
        if line.startswith("{"):
            try:
                event = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(event, dict):
                yield event


def assistant_turns(events):
    for event in events:
        msg = event.get("message")
        if event.get("type") == "message_end" and isinstance(msg, dict) and msg.get("role") == "assistant":
            yield msg


class ModelRun:
    """One state-locked run ledger, shared by worker threads and later CLI invocations."""

    def __init__(self, state: Path, run: str | None, calls: int, tokens: int, dollars: float, *, backend="omp"):
        run = run or uuid4().hex
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", run):
            raise ValueError("invalid usage run ID")
        root = state / "usage"
        if root.is_symlink():
            raise RuntimeError("usage directory must not be symlinked")
        root.mkdir(exist_ok=True, mode=0o700)
        self.path = root / f"{run}.json"
        limits = {"launches": calls, "tokens": tokens, "estimated_usd": dollars}
        self.data = (read_json(self.path) if self.path.exists() else
                     {"run": run, "limits": limits, "stopped": None, "records": [], "backend": backend})
        if self.data["limits"] != limits:
            raise ValueError("reuse the same limits for an existing usage run")
        if self.data.get("backend", "omp") != backend:
            raise ValueError("reuse the same model backend for an existing usage run")
        self.backend = backend
        self.lock = Lock()

    def summary(self):
        records = self.data["records"]
        return {
            "run": self.data["run"], "stopped": self.data["stopped"], "launches": len(records),
            "backend": self.backend,
            "limits": self.data["limits"],
            "requests_reported": sum(row.get("requests", 0) for row in records),
            "tokens": sum(row.get("tokens", 0) for row in records),
            "estimated_usd": round(sum(row.get("estimated_usd", 0) for row in records), 8),
            "unmetered_launches": sum(not row.get("metered") for row in records),
        }

    def _stop(self, reason):
        self.data["stopped"] = reason
        write_report(self.path, self.data)
        raise ModelStop(reason)

    def invoke(self, stage, sources, model, launch):
        # Serial model calls make quota and usage checks effective before the next request.
        with self.lock:
            spent = self.summary()
            if spent["stopped"]:
                raise ModelStop(spent["stopped"])
            if any(row["status"] == "started" for row in self.data["records"]):
                self._stop("previous model launch interrupted; usage unknown")
            limits = self.data["limits"]
            if any(spent[key] >= limits[key] for key in limits):
                self._stop("model run budget exhausted")
            left = limits["estimated_usd"] - spent["estimated_usd"]
            row = {"stage": stage, "sources": list(sources), "model": model, "status": "started"}
            self.data["records"].append(row)
            write_report(self.path, self.data)
            try:
                result = launch(left)
            except (OSError, RuntimeError) as exc:
                row["status"] = "launcher_failed"
                self._stop(str(exc))
            turns = list(assistant_turns(model_events(result.stdout)))
            counts = dict.fromkeys(_TOKENS, 0)
            dollars = 0.0
            metered = 0
            for turn in turns:
                usage = turn.get("usage")
                if not isinstance(usage, dict):
                    continue
                fields = [usage.get(key) for key in _TOKENS]
                estimate = usage.get("cost")
                estimate = estimate.get("total") if isinstance(estimate, dict) else None
                for key, amount in zip(_TOKENS, fields):
                    if type(amount) is int and amount >= 0:
                        counts[key] += amount
                if type(estimate) in (float, int) and math.isfinite(estimate) and estimate >= 0:
                    dollars += estimate
                    if all(type(amount) is int and amount >= 0 for amount in fields):
                        metered += 1
            row.update(status="failed" if result.returncode else "finished", requests=len(turns),
                       token_breakdown=counts, tokens=sum(counts.values()), estimated_usd=dollars,
                       metered=bool(turns) and metered == len(turns))
            write_report(self.path, self.data)
            if _QUOTA.search(result.stderr) or any(_QUOTA.search(str(turn.get("errorMessage", ""))) for turn in turns):
                self._stop("provider quota or rate limit reached")
            if result.returncode == 3:
                self._stop("model per-launch cost cap reached")
            if result.returncode and self.backend in {"openai", "google", "openrouter", "api", "agy", "auto"}:
                self._stop(result.stderr or f"{self.backend} model launch failed")
            if result.returncode or not row["metered"]:
                self._stop("model launch failed or usage not reported; inspect before starting a new run")
            return result.stdout
