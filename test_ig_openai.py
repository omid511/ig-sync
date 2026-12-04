import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import ig_openai


def response(*output, status="completed", input_tokens=100, cached=40, output_tokens=20):
    return {"status": status, "output": list(output),
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                      "input_tokens_details": {"cached_tokens": cached}}}


def message(text):
    return {"type": "message", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text}]}


def call(index=1, arguments='{"query":"author & example"}'):
    return {"type": "function_call", "name": "web_search", "call_id": f"call_{index}", "arguments": arguments}


def turns(events):
    return [event["message"] for event in events if event["type"] == "message_end"]


class OpenAITransportTests(TestCase):
    def setUp(self):
        keys = {"OPENAI_API_KEY": "fake-openai", "BRAVE_SEARCH_API_KEY": "fake-brave"}
        self.enterContext(patch("ig_openai.os.getenv", side_effect=keys.get))
        self.http = self.enterContext(patch("ig_openai._http"))

    def launch(self, *, search=False, frames=(), effort="max", cost=1.0):
        result = ig_openai.launch("input text", frames, search=search, effort=effort, cost=cost)
        return result, [json.loads(line) for line in result.stdout.splitlines()]

    def test_text_and_image_input_keeps_tool_free_stage(self):
        data = b"\xff\xd8\xffframe"
        self.http.return_value = (200, response(message("answer")))
        with TemporaryDirectory() as directory:
            frame = Path(directory) / "frame.jpg"
            frame.write_bytes(data)
            result, events = self.launch(frames=(frame,))
        self.assertEqual(result.returncode, 0)
        host, path, headers, raw, _ = self.http.call_args.args
        self.assertEqual((host, path), ("api.openai.com", "/v1/responses"))
        self.assertEqual(headers["Authorization"], "Bearer fake-openai")
        body = json.loads(raw)
        self.assertEqual(body["model"], "gpt-5.4-mini")
        self.assertEqual(body["reasoning"], {"effort": "xhigh"})
        self.assertFalse(body["store"])
        self.assertNotIn("temperature", body)
        self.assertNotIn("tools", body)
        self.assertEqual(body["input"][0]["content"], [
            {"type": "input_text", "text": "input text"},
            {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(data).decode(),
             "detail": "auto"},
        ])
        self.assertEqual(turns(events)[0]["content"], [{"type": "text", "text": "answer"}])
        self.assertEqual(events[-1], {"type": "agent_end", "isTerminal": True})

    def test_search_replays_reasoning_and_emits_proof_and_metering(self):
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ciphertext"}
        evidence = "[1] Actual title\nhttps://example.com/profile\nActual description"
        self.http.side_effect = [(200, response(reasoning, call())),
                                 (200, {"type": "search", "web": {"results": [
                                     {"title": "Actual title", "url": "https://example.com/profile",
                                      "description": "Actual description"}]}}),
                                 (200, response(message("final"), input_tokens=200, cached=0, output_tokens=30))]
        result, events = self.launch(search=True)
        self.assertEqual(result.returncode, 0)
        first, brave, last = (entry.args for entry in self.http.call_args_list)
        self.assertEqual(json.loads(first[3])["include"], ["reasoning.encrypted_content"])
        self.assertEqual(json.loads(first[3])["tools"][0]["name"], "web_search")
        self.assertEqual(brave[0], "api.search.brave.com")
        self.assertEqual(urlsplit(brave[1]).path, "/res/v1/web/search")
        self.assertEqual(parse_qs(urlsplit(brave[1]).query)["q"], ["author & example"])
        self.assertEqual(brave[2]["X-Subscription-Token"], "fake-brave")
        body = json.loads(last[3])
        self.assertFalse(body["store"])
        self.assertNotIn("previous_response_id", body)
        self.assertEqual(body["input"][1:], [reasoning, call(),
                         {"type": "function_call_output", "call_id": "call_1", "output": evidence}])
        self.assertEqual([event["type"] for event in events],
                         ["message_end", "tool_execution_start", "tool_execution_end", "message_end", "agent_end"])
        self.assertEqual(events[1]["toolCallId"], events[2]["toolCallId"])
        self.assertIs(events[2]["isError"], False)
        self.assertEqual(events[2]["result"]["content"], [{"type": "text", "text": evidence}])
        first_turn, last_turn = turns(events)
        self.assertEqual((last_turn["provider"], last_turn["model"], last_turn["stopReason"]),
                         ("openai", "gpt-5.4-mini", "stop"))
        usage = first_turn["usage"]
        self.assertEqual([usage[k] for k in ("input", "output", "cacheRead", "cacheWrite")], [60, 20, 40, 0])
        self.assertAlmostEqual(usage["cost"]["total"], 0.000138)
        self.assertAlmostEqual(last_turn["usage"]["cost"]["total"], 0.000285)

    def test_brave_quota_preserves_metered_model_turn_and_never_echoes_body(self):
        self.http.side_effect = [(200, response(call())), (429, {"error": "private provider response"})]
        result, events = self.launch(search=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HTTP 429", result.stderr)
        self.assertNotIn("private provider response", result.stdout + result.stderr)
        self.assertIsNotNone(turns(events)[0]["usage"])
        self.assertIs(events[-2]["isError"], True)

    def test_openai_auth_and_transient_errors_fail_closed_with_unknown_usage(self):
        for status, category in ((401, "authentication"), (429, "quota"), (503, "transient")):
            with self.subTest(status=status):
                self.http.return_value = (status, {"error": {"message": "fake-openai"}})
                result, events = self.launch()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(category, result.stderr)
                self.assertNotIn("fake-openai", result.stdout + result.stderr)
                self.assertIsNone(turns(events)[0]["usage"])
        self.assertEqual(self.http.call_count, 3)  # No retries on uncertain requests.

    def test_later_unknown_usage_keeps_earlier_usage_and_fails(self):
        self.http.side_effect = [(200, response(call())), (200, {"type": "search"}),
                                 (200, {"status": "completed", "output": [message("unmetered")]})]
        result, events = self.launch(search=True)
        first, last = turns(events)
        self.assertNotEqual(result.returncode, 0)
        self.assertIsNotNone(first["usage"])
        self.assertIsNone(last["usage"])
        self.assertNotIn("unmetered", result.stdout)

    def test_unexpected_or_invalid_tool_calls_never_contact_brave(self):
        for search, arguments in ((False, '{"query":"example"}'), (True, '{"query":"x","query":"y"}'),
                                  (True, '{"query":"x","url":"https://example.com"}'), (True, '{}')):
            with self.subTest(search=search, arguments=arguments):
                self.http.reset_mock()
                self.http.return_value = (200, response(call(arguments=arguments)))
                result, events = self.launch(search=search)
                self.assertNotEqual(result.returncode, 0)
                self.assertIsNotNone(turns(events)[0]["usage"])
                self.http.assert_called_once()

    def test_eight_query_limit_aborts_ninth_tool_request(self):
        self.http.side_effect = [item for index in range(1, 9)
                                 for item in ((200, response(call(index))), (200, {"type": "search"}))]
        self.http.side_effect = [*self.http.side_effect, (200, response(call(9)))]
        result, events = self.launch(search=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(sum(event["type"] == "tool_execution_start" for event in events), 8)
        self.assertEqual(json.loads(self.http.call_args.args[3])["tool_choice"], "none")
        self.assertEqual(self.http.call_count, 17)

    def test_budget_reserves_input_and_limits_output_before_request(self):
        result, _ = self.launch(cost=0.1)
        self.assertEqual(result.returncode, 3)
        self.http.assert_not_called()
        self.http.return_value = (200, response(message("answer")))
        result, _ = self.launch(cost=0.205)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(self.http.call_args.args[3])["max_output_tokens"], 222)
