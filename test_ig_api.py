"""Tests for OpenAI-compatible API backends (OpenAI, Google Gemini, OpenRouter, custom) and quota failover."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ig_agy
import ig_api
import ig_enrich
from ig_model import ModelRun


def _chat_ok(text: str, *, prompt_tokens: int = 100, completion_tokens: int = 25, cost: float = 0.001) -> dict:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost": cost,
        },
    }


def _omp_quota_turn() -> subprocess.CompletedProcess[str]:
    ndjson = (
        json.dumps({
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "error",
                "errorMessage": "usage_limit_reached: daily quota exceeded",
                "content": [],
                "usage": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "cost": {"total": 0}},
            },
        })
        + "\n"
        + json.dumps({"type": "agent_end", "isTerminal": True})
        + "\n"
    )
    return subprocess.CompletedProcess(["omp"], 0, ndjson, "")


class ApiBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        ig_enrich.reset_backend_state()
        ig_agy.reset_profile_state()

    def tearDown(self) -> None:
        ig_enrich.reset_backend_state()
        ig_agy.reset_profile_state()

    def test_google_and_openrouter_chat_completions_and_headers(self) -> None:
        env = {"GEMINI_API_KEY": "test-gem-key", "OPENROUTER_API_KEY": "test-or-key"}
        with patch.dict(os.environ, env, clear=True), patch("ig_api._http_chat") as http_chat:
            http_chat.return_value = (200, _chat_ok('{"ok": true}'), None)
            with tempfile.TemporaryDirectory() as tmp:
                run = ModelRun(Path(tmp), None, 4, 50_000, 1.0, backend="google")
                out = ig_enrich._omp(Path(tmp), "ignored", "low", "extract", run=run, sources=("r1",))
                self.assertEqual(out, '{"ok": true}')
                scheme, host, port, path, headers, _, _ = http_chat.call_args.args
                self.assertEqual((scheme, host, path), ("https", "generativelanguage.googleapis.com", "/v1beta/openai/chat/completions"))
                self.assertEqual(headers["Authorization"], "Bearer test-gem-key")

            with tempfile.TemporaryDirectory() as tmp:
                run = ModelRun(Path(tmp), None, 4, 50_000, 1.0, backend="openrouter")
                out = ig_enrich._omp(Path(tmp), "ignored", "low", "extract", run=run, sources=("r1",))
                self.assertEqual(out, '{"ok": true}')
                scheme, host, port, path, headers, _, _ = http_chat.call_args.args
                self.assertEqual((scheme, host, path), ("https", "openrouter.ai", "/api/v1/chat/completions"))
                self.assertEqual(headers["Authorization"], "Bearer test-or-key")
                self.assertIn("X-Title", headers)

    def test_local_openai_compatible_allows_http_loopback_and_rejects_remote_http(self) -> None:
        with patch.dict(os.environ, {"CORTEX_API_BASE_URL": "http://127.0.0.1:11434/v1", "CORTEX_API_MODEL": "qwen2.5"}, clear=True):
            with patch("ig_api._http_chat", return_value=(200, _chat_ok("local ok"), None)) as http_chat:
                res = ig_api.launch("api", "hello")
                self.assertEqual(res.returncode, 0)
                scheme, host, port, path, headers, _, _ = http_chat.call_args.args
                self.assertEqual((scheme, host, port, path), ("http", "127.0.0.1", 11434, "/v1/chat/completions"))
                self.assertNotIn("Authorization", headers)

        with patch.dict(os.environ, {"CORTEX_API_BASE_URL": "http://example.com/v1", "CORTEX_API_KEY": "k"}, clear=True):
            res = ig_api.launch("api", "hello")
            self.assertEqual(res.returncode, 1)
            self.assertIn("localhost", res.stderr)

    def test_transient_429_retries_then_succeeds_while_hard_quota_fails_immediately(self) -> None:
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}, clear=True):
            with patch("ig_api.time.sleep") as sleeper, patch(
                "ig_api._http_chat",
                side_effect=[
                    (429, {"error": {"message": "rate limit burst"}}, "1"),
                    (200, _chat_ok("recovered"), None),
                ],
            ) as http_chat:
                res = ig_api.launch("openrouter", "hello")
                self.assertEqual(res.returncode, 0)
                self.assertEqual(http_chat.call_count, 2)
                sleeper.assert_called_once_with(1.0)

            with patch("ig_api.time.sleep") as sleeper, patch(
                "ig_api._http_chat",
                return_value=(429, {"error": {"code": "insufficient_quota", "message": "exceeded your current quota"}}, "1"),
            ) as http_chat:
                res = ig_api.launch("openrouter", "hello")
                self.assertEqual(res.returncode, 1)
                self.assertEqual(http_chat.call_count, 1)
                sleeper.assert_not_called()
                self.assertIn("quota", res.stderr.lower())

    def test_auto_backend_fails_over_from_quota_omp_and_agy_to_configured_api_and_remembers_exhaustion(self) -> None:
        env = {"GEMINI_API_KEY": "gem-key"}
        agy_quota = subprocess.CompletedProcess(
            ["agy"], 1,
            json.dumps({"type": "agent_end", "isTerminal": True}) + "\n",
            "agy quota reached (HTTP 429)",
        )
        with patch.dict(os.environ, env, clear=True), \
                patch("ig_enrich.subprocess.run", return_value=_omp_quota_turn()) as omp_mock, \
                patch("ig_agy.launch", return_value=agy_quota) as agy_mock, \
                patch("ig_api._http_chat", return_value=(200, _chat_ok('{"items":[]}'), None)) as api_mock:
            with tempfile.TemporaryDirectory() as tmp:
                run = ModelRun(Path(tmp), None, 4, 50_000, 1.0, backend="auto")
                first = ig_enrich._omp(Path(tmp), "openai-codex/gpt-6-luna", "low", "extract 1", run=run, sources=("r1",))
                self.assertEqual(first, '{"items":[]}')
                self.assertEqual(omp_mock.call_count, 1)
                self.assertEqual(agy_mock.call_count, 1)
                self.assertEqual(api_mock.call_count, 1)

                # Second call skips already-exhausted omp & agy and goes straight to google API!
                second = ig_enrich._omp(Path(tmp), "openai-codex/gpt-6-luna", "low", "extract 2", run=run, sources=("r2",))
                self.assertEqual(second, '{"items":[]}')
                self.assertEqual(omp_mock.call_count, 1)
                self.assertEqual(agy_mock.call_count, 1)
                self.assertEqual(api_mock.call_count, 2)


if __name__ == "__main__":
    unittest.main()
