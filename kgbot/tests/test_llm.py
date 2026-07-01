"""Unit tests for the SGLang/Nemotron client contract in kgbot.llm.

These cover the migration-critical behaviour that doesn't need a live endpoint:
  * <think>…</think> reasoning extraction from OpenAI-compatible response shapes.
  * Authorization header sent whenever a key is configured — including
    'not-needed'/'EMPTY'. Only an empty key = no auth.
"""
import json
import unittest
from contextlib import contextmanager
from unittest import mock

from kgbot.llm import LLM, _split_think


@contextmanager
def _fake_response(payload: dict):
    """Mimic urllib's urlopen context manager returning a JSON body."""
    class _R:
        def read(self):
            return json.dumps(payload).encode()
    yield _R()


def _openai_message(message: dict) -> dict:
    return {"choices": [{"message": message}]}


class TestSplitThink(unittest.TestCase):
    def test_leading_think_block_moves_to_reasoning(self):
        content = "<think>plan: count the rows</think>The answer is 42."
        clean, reasoning = _split_think(content, "")
        self.assertEqual(clean, "The answer is 42.")
        self.assertEqual(reasoning, "plan: count the rows")

    def test_separated_reasoning_field_is_preferred(self):
        # Parser-enabled endpoint: content already clean, reasoning given.
        clean, reasoning = _split_think("The answer is 42.", "private plan")
        self.assertEqual(clean, "The answer is 42.")
        self.assertEqual(reasoning, "private plan")

    def test_stray_think_block_is_stripped(self):
        clean, reasoning = _split_think("a<think>noise</think>b", "")
        self.assertEqual(clean, "ab")

    def test_no_think_is_noop(self):
        clean, reasoning = _split_think("```sql\nSELECT 1\n```", "")
        self.assertEqual(clean, "```sql\nSELECT 1\n```")
        self.assertEqual(reasoning, "")

    def test_handles_none(self):
        self.assertEqual(_split_think(None, None), ("", ""))


class TestAuthHeaders(unittest.TestCase):
    def test_empty_key_sends_no_auth(self):
        # Only a truly empty/whitespace key means "no auth".
        for key in ("", "   "):
            h = LLM("http://x/v1", "m", api_key=key)._headers()
            self.assertNotIn("Authorization", h, f"empty key {key!r} must not auth")
            self.assertEqual(h["Content-Type"], "application/json")

    def test_any_set_key_sends_bearer_including_placeholders(self):
        # The shared dev endpoint may require a literal placeholder token, so we
        # send whatever is configured.
        for key in ("not-needed", "EMPTY", "sk-real-123"):
            h = LLM("http://x/v1", "m", api_key=key)._headers()
            self.assertEqual(h.get("Authorization"), f"Bearer {key}",
                             f"key {key!r} must be sent as Bearer")


class TestSGLangResponseShapes(unittest.TestCase):
    """Feed OpenAI-compatible JSON through the client (HTTP mocked)."""

    def _llm(self):
        return LLM("http://127.0.0.1:8001/v1",
                   "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4")

    def test_chat_tools_parses_tool_calls_and_reasoning_content(self):
        # Structured tool_calls and a separate reasoning_content field.
        msg = _openai_message({
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should count the centers.",
            "tool_calls": [{
                "id": "call_1",
                "function": {"name": "query_sql",
                             "arguments": '{"sql": "SELECT count(*) FROM entity_center"}'},
            }],
        })
        with mock.patch("kgbot.llm.urllib.request.urlopen",
                        return_value=_fake_response(msg)):
            res = self._llm().chat_tools("sys", [{"role": "user", "content": "how many?"}],
                                         tools=[{"type": "function"}])
        self.assertEqual(len(res.tool_calls), 1)
        self.assertEqual(res.tool_calls[0].name, "query_sql")
        self.assertEqual(res.tool_calls[0].arguments["sql"],
                         "SELECT count(*) FROM entity_center")
        self.assertEqual(res.reasoning, "I should count the centers.")

    def test_chat_full_extracts_think_when_no_reasoning_parser(self):
        # Endpoint without separate reasoning: <think> lands inside content.
        msg = _openai_message({
            "role": "assistant",
            "content": "<think>plan the query</think>```sql\nSELECT 1\n```",
        })
        with mock.patch("kgbot.llm.urllib.request.urlopen",
                        return_value=_fake_response(msg)):
            res = self._llm().chat_full("sys", "q", think=True)
        self.assertEqual(res.content, "```sql\nSELECT 1\n```")
        self.assertEqual(res.reasoning, "plan the query")

    def test_chat_full_sends_sglang_template_kwargs(self):
        msg = _openai_message({"role": "assistant", "content": "ok"})
        captured = {}

        def _capture(req, timeout=None):
            captured["payload"] = json.loads(req.data.decode())
            return _fake_response(msg)

        with mock.patch("kgbot.llm.urllib.request.urlopen", side_effect=_capture):
            self._llm().chat_full("sys", "q", think=True)
        self.assertEqual(captured["payload"]["chat_template_kwargs"], {
            "enable_thinking": True,
            "force_nonempty_content": True,
        })


if __name__ == "__main__":
    unittest.main()
