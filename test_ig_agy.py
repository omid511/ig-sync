import json
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import ig_agy
from ig_enrich import _omp
from ig_model import ModelRun, ModelStop


class AgyBackendTest(TestCase):
    def setUp(self):
        ig_agy.reset_profile_state()

    def test_agy_backend_uses_gemini_4_neon_low_and_returns_clean_json(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child:
            state = Path(tmp)
            child.return_value = CompletedProcess(
                ["agy"],
                0,
                json.dumps({
                    "result": '```json\n{"ok": true}\n```',
                    "usage": {"input_tokens": 120, "output_tokens": 25},
                }),
                "",
            )
            run = ModelRun(state, "agy-test", 4, 10000, 1.0, backend="agy")
            text = _omp(state, "openai-codex/gpt-6-luna", "off", "extract", run=run, sources=("yt:abc",))
            self.assertEqual(text, '{"ok": true}')
            cmd = child.call_args.args[0]
            self.assertIn("--model=gemini-4-neon", cmd)
            self.assertIn("--effort=low", cmd)
            self.assertIn("--output-format=json", cmd)
            self.assertEqual(run.summary()["tokens"], 145)
            self.assertEqual(run.summary()["unmetered_launches"], 0)

    def test_auto_backend_falls_back_to_agy_when_omp_fails(self):
        with TemporaryDirectory() as tmp, patch("subprocess.run") as runner:
            state = Path(tmp)
            runner.side_effect = [
                CompletedProcess(["omp"], 1, "", "usage_limit_reached"),
                CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps({"result": '{"items": []}', "usage": {"input": 50, "output": 10}}),
                    "",
                ),
            ]
            run = ModelRun(state, "auto-fb", 4, 10000, 1.0, backend="auto")
            text = _omp(state, "openai-codex/gpt-6-luna", "low", "extract", run=run, sources=("yt:abc",))
            self.assertEqual(text, '{"items": []}')
            self.assertEqual(runner.call_count, 2)
            self.assertEqual(runner.call_args_list[0].args[0][0], "omp")
            agy_cmd = runner.call_args_list[1].args[0]
            self.assertIn("--model=gemini-4-neon", agy_cmd)
            self.assertIn("--effort=low", agy_cmd)

    def test_sandboxed_review_rejects_tool_results_and_partial_output(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child:
            for record in ({"tool_calls": [{"name": "read"}]}, {"stopReason": "length"}, {"is_error": True}):
                child.return_value = CompletedProcess(["agy"], 0, json.dumps({"result": "{}", **record}), "")
                result = ig_agy.launch(Path(tmp), "review", review_only=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("message_end", result.stdout)
            self.assertIn("--sandbox", child.call_args.args[0])
            self.assertIn("--mode=plan", child.call_args.args[0])

    def test_agy_surfaces_actionable_signin_error(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child:
            state = Path(tmp)
            child.return_value = CompletedProcess(
                ["agy"],
                1,
                "Authentication required. Please visit the URL to log in:",
                "",
            )
            run = ModelRun(state, "agy-auth", 4, 10000, 1.0, backend="agy")
            with self.assertRaisesRegex(ModelStop, "not signed in"):
                _omp(state, ig_agy.MODEL, "low", "extract", run=run)

    def test_agy_fails_over_across_profiles_on_quota_and_remembers_exhausted_profile(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child, patch.dict(
            "os.environ",
            {
                "AGY_HOMES": f"{tmp}/sub1:{tmp}/sub2",
                "GEMINI_HOME": "/stale/parent",
                "ANTIGRAVITY_LS_ADDRESS": "127.0.0.1:9999",
            },
        ):
            child.side_effect = [
                CompletedProcess(["agy"], 1, "", "RESOURCE_EXHAUSTED (code 429): quota reached"),
                CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps({
                        "response": '{"ok": true}',
                        "usage": {"input_tokens": 80, "output_tokens": 12, "cache_read_tokens": 20},
                    }),
                    "",
                ),
                CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps({"response": '{"second": true}', "usage": {"input_tokens": 40, "output_tokens": 8}}),
                    "",
                ),
            ]
            first = ig_agy.launch(Path(tmp), "first")
            self.assertEqual(first.returncode, 0)
            self.assertEqual(child.call_count, 2)
            env_used = child.call_args_list[1].kwargs["env"]
            self.assertEqual(env_used["HOME"], f"{tmp}/sub2")
            self.assertEqual(env_used["AGY_ACP_FORCE_FILE_STORAGE"], "1")
            self.assertNotIn("GEMINI_HOME", env_used)
            self.assertNotIn("ANTIGRAVITY_LS_ADDRESS", env_used)
            # Second launch skips already-exhausted sub1 directly.
            second = ig_agy.launch(Path(tmp), "second")
            self.assertEqual(second.returncode, 0)
            self.assertEqual(child.call_count, 3)
            self.assertEqual(child.call_args_list[2].kwargs["env"]["HOME"], f"{tmp}/sub2")

    def test_default_home_profile_strips_t3_env_and_synthetic_ssh_marker(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child, patch(
            "ig_agy.resolve_profiles", return_value=[None]
        ), patch.dict(
            "os.environ",
            {
                "GEMINI_HOME": "/home/user/.t3/userdata/providers/antigravity/abc",
                "ANTIGRAVITY_LS_ADDRESS": "localhost:41495",
                "AGY_ACP_FORCE_FILE_STORAGE": "1",
                "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
                "SSH_CONNECTION": "127.0.0.1 0 127.0.0.1 0",
            },
        ):
            child.return_value = CompletedProcess(
                ["agy"], 0, json.dumps({"response": '{"ok": true}', "usage": {"input_tokens": 10, "output_tokens": 5}}), ""
            )
            res = ig_agy.launch(Path(tmp), "ping")
            self.assertEqual(res.returncode, 0)
            env_used = child.call_args.kwargs["env"]
            self.assertNotIn("GEMINI_HOME", env_used)
            self.assertNotIn("ANTIGRAVITY_LS_ADDRESS", env_used)
            self.assertNotIn("AGY_ACP_FORCE_FILE_STORAGE", env_used)
            self.assertNotIn("AGY_CLI_FORCE_FILE_TOKEN_STORAGE", env_used)
            self.assertNotIn("SSH_CONNECTION", env_used)

    def test_agy_fails_over_to_fallback_model_bucket_when_primary_quota_exhausted(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child, patch(
            "ig_agy.resolve_profiles", return_value=[None]
        ):
            child.side_effect = [
                CompletedProcess(["agy"], 3, "", "RESOURCE_EXHAUSTED (code 429): Individual quota reached."),
                CompletedProcess(
                    ["agy"],
                    0,
                    json.dumps({"response": '{"ok": true}', "usage": {"input_tokens": 20, "output_tokens": 8}}),
                    "",
                ),
            ]
            res = ig_agy.launch(Path(tmp), "extract")
            self.assertEqual(res.returncode, 0)
            self.assertEqual(child.call_count, 2)
            self.assertIn(f"--model={ig_agy.MODEL}", child.call_args_list[0].args[0])
            self.assertIn(f"--model={ig_agy.FALLBACK_MODEL}", child.call_args_list[1].args[0])
            self.assertIn(f'"model": "{ig_agy.FALLBACK_MODEL}"', res.stdout)

    def test_agy_search_extracts_web_search_proof_from_conversation_transcript(self):
        with TemporaryDirectory() as tmp, patch("ig_agy.subprocess.run") as child:
            home = Path(tmp) / "home"
            conv_id = "conv-1234-abcd"
            logs = home / ".gemini" / "antigravity-cli" / "brain" / conv_id / ".system_generated" / "logs"
            logs.mkdir(parents=True)
            (logs / "transcript_full.jsonl").write_text(
                "\n".join([
                    json.dumps({"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "search_web", "args": {"query": "mobbin"}}]}),
                    json.dumps({
                        "type": "GENERIC",
                        "content": (
                            "Official site: https://mobbin.com/ — Browse mobile and web UI design references.\n"
                            "Redirect: https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc123"
                        ),
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            child.return_value = CompletedProcess(
                ["agy"],
                0,
                json.dumps({
                    "conversation_id": conv_id,
                    "response": '{"items": []}',
                    "usage": {"input_tokens": 30, "output_tokens": 10},
                }),
                "",
            )
            with patch("ig_agy.resolve_profiles", return_value=[home]):
                res = ig_agy.launch(Path(tmp), "find links", search=True)
            self.assertEqual(res.returncode, 0)
            self.assertIn('"toolName": "web_search"', res.stdout)
            self.assertIn("[1] https://mobbin.com/", res.stdout)
            self.assertNotIn("[2]", res.stdout)
            from ig_enrich import _search_output, _search_proof
            text, snippets, partial = _search_output(res.stdout)
            self.assertEqual(text, '{"items": []}')
            self.assertFalse(partial)
            self.assertIn("https://mobbin.com/", _search_proof(snippets))
            self.assertEqual(list(_search_proof(snippets).keys()), ["https://mobbin.com/"])

    def test_resolve_profiles_skips_t3_usage_homes_without_file_token(self):
        with TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            empty_t3 = fake_home / ".t3" / "userdata" / "providers" / "antigravity" / "aaa" / "usage-home"
            (empty_t3 / ".gemini" / "antigravity-cli").mkdir(parents=True)
            signed_t3 = fake_home / ".t3" / "userdata" / "providers" / "antigravity" / "bbb" / "usage-home"
            (signed_t3 / ".gemini" / "antigravity-cli").mkdir(parents=True)
            (signed_t3 / ".gemini" / "antigravity-cli" / "antigravity-oauth-token").write_text("stub", encoding="utf-8")
            with patch("ig_agy.Path.home", return_value=fake_home), patch.dict("os.environ", {"AGY_HOMES": ""}):
                profiles = ig_agy.resolve_profiles()
            self.assertEqual(profiles, [signed_t3, None])
