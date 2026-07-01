"""Tests for turn.py — the single-entry chat-turn function.

Uses a scripted mock LLM that responds with pre-programmed tool-call
sequences. Verifies:
  - smalltalk short-circuits without the LLM
  - empty question is refused
  - tool-calling loop terminates on `answer` invocation
  - max_steps is enforced
  - PII regex polish runs
  - freshness watermark appended
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass, field
from typing import Any

from kgbot.orchestrator.turn import Answer, turn


# ─── mocks ────────────────────────────────────────────────────────────────


@dataclass
class _MockToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class _MockChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    raw_message: dict | None = None


class _ScriptedLLM:
    """LLM that returns a pre-programmed sequence of responses. Each call to
    chat_tools() pops the next scripted response. Use for path coverage."""
    def __init__(self, responses: list):
        self.responses = list(responses)
        self.calls = 0

    def chat_tools(self, system, messages, *, tools, think=False, temperature=0.2):
        self.calls += 1
        if not self.responses:
            return _MockChatResult(content="(out of scripted responses)")
        return self.responses.pop(0)


def _call(name, args, id_="c1"):
    return _MockToolCall(id=id_, name=name, arguments=args)


def _resp(*calls, content=""):
    """Build a mock chat response with tool calls."""
    return _MockChatResult(
        content=content,
        tool_calls=list(calls),
        raw_message={"tool_calls": [{"id": c.id, "function": {"name": c.name,
                                                                "arguments": "{}"}}
                                     for c in calls]} if calls else None,
    )


# ─── gateway fakes (reused shape from test_tools.py) ─────────────────────


@dataclass
class _FakeResult:
    columns: list = field(default_factory=lambda: ["count"])
    rows: list = field(default_factory=lambda: [(42,)])
    refused: bool = False
    reason: str = ""


@dataclass
class _FakeWatermark:
    text: str = "data covers 2024-01 to 2026-05 · KG built: 2026-05-31"
    def render(self): return self.text


@dataclass
class _FakeManifest:
    tunnels: list = field(default_factory=lambda: ["sql", "semantic", "graph",
                                                     "metadata", "freshness"])
    def banned_for(self, tier): return []


@dataclass
class _FakeProfile:
    entity_meta: list = field(default_factory=list)
    edge_meta: list = field(default_factory=list)


@dataclass
class _FakeEndpoints:
    catalog: dict = field(default_factory=lambda: {
        "entity_person": ["uid", "label", "source_pk"],
        "entity_trainer": ["uid", "label", "source_pk"],
        "entity_batch": ["uid", "label", "source_pk", "starts_at"],
        "edge_person_enrolled_in_batch": ["from_uid", "to_uid"],
    })

    def column_catalog(self, db): return self.catalog
    def get_schema_profile(self, db): return _FakeProfile()


@dataclass
class _FakeGateway:
    m: _FakeManifest = field(default_factory=_FakeManifest)
    ep: _FakeEndpoints = field(default_factory=_FakeEndpoints)
    result: _FakeResult = field(default_factory=_FakeResult)

    def query_sql(self, db, sql, *, tier=1): return self.result
    def search_semantic(self, db, text, k=8, *, tier=1): return []
    def traverse_graph(self, db, start_uid, pattern, max_hops=2, *, tier=1):
        from dataclasses import dataclass
        @dataclass
        class _SG: nodes: list = field(default_factory=list); edges: list = field(default_factory=list)
        return _SG()
    def get_metadata(self, db):
        @dataclass
        class _C: db: str = "x"; entities: list = field(default_factory=list); edges: list = field(default_factory=list)
        return _C()
    def get_freshness(self, db): return _FakeWatermark()


# ─── tests ───────────────────────────────────────────────────────────────


class TestSmalltalkShortCircuit(unittest.TestCase):
    """Smalltalk turns must return WITHOUT touching the LLM."""

    def test_hi_returns_canned_response(self):
        llm = _ScriptedLLM([])
        gw = _FakeGateway()
        a = turn("hi", db="x", tier=1, gateway=gw, llm=llm)
        self.assertEqual(a.shape, "smalltalk")
        self.assertFalse(a.refused)
        self.assertEqual(llm.calls, 0, "smalltalk must not invoke the LLM")

    def test_thanks_canned(self):
        a = turn("thanks!", db="x", tier=1, gateway=_FakeGateway(), llm=_ScriptedLLM([]))
        self.assertIn("welcome", a.text.lower())

    def test_help_returns_capabilities(self):
        a = turn("what can you do?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=_ScriptedLLM([]))
        self.assertTrue(any(w in a.text.lower() for w in ("count", "compare", "knowledge")))


class TestEmptyQuestion(unittest.TestCase):

    def test_empty_string_refused(self):
        a = turn("", db="x", tier=1, gateway=_FakeGateway(), llm=_ScriptedLLM([]))
        self.assertTrue(a.refused)
        self.assertEqual(a.reason, "empty")

    def test_whitespace_refused(self):
        a = turn("    \n  ", db="x", tier=1, gateway=_FakeGateway(),
                  llm=_ScriptedLLM([]))
        self.assertTrue(a.refused)


class TestSimpleSqlAnswer(unittest.TestCase):
    """The agent loop terminates when the LLM calls `answer`."""

    def test_one_query_then_answer(self):
        llm = _ScriptedLLM([
            _resp(_call("query_sql", {"sql": "SELECT count(*) FROM entity_trainer"})),
            _resp(_call("answer", {"text": "There are 42 trainers."}, id_="c2")),
        ])
        a = turn("how many trainers?", db="x", tier=1,
                  gateway=_FakeGateway(), llm=llm)
        self.assertFalse(a.refused)
        self.assertIn("42", a.text)
        self.assertEqual(a.shape, "quick_count")
        # Watermark appended
        self.assertIn("KG built", a.text)
        # 2 LLM calls: query + answer
        self.assertEqual(llm.calls, 2)

    def test_direct_answer_no_tool(self):
        """If the model returns text without calling any tools, we still
        produce an Answer (the loop bails out and uses the content)."""
        llm = _ScriptedLLM([
            _MockChatResult(content="Trainers exist.", tool_calls=[]),
        ])
        a = turn("how many trainers?", db="x", tier=1,
                  gateway=_FakeGateway(), llm=llm)
        self.assertFalse(a.refused)
        self.assertIn("Trainers exist", a.text)


class TestMaxSteps(unittest.TestCase):
    """If the model never calls answer, we cap at max_steps."""

    def test_max_steps_enforced(self):
        # 5 query calls in a row, no answer → exceed max_steps
        responses = [_resp(_call("query_sql", {"sql": "SELECT 1"})) for _ in range(10)]
        llm = _ScriptedLLM(responses)
        a = turn("how many trainers?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=llm, max_steps=3)
        self.assertTrue(a.refused)
        self.assertEqual(a.reason, "max_steps")
        # exactly max_steps LLM calls were made
        self.assertEqual(llm.calls, 3)


class TestPolish(unittest.TestCase):
    """Output polish: PII redaction + freshness watermark."""

    def test_pii_redacted(self):
        # Model accidentally returns an email — polish strips it
        llm = _ScriptedLLM([
            _resp(_call("answer",
                         {"text": "Contact joe@example.com for details."})),
        ])
        a = turn("how many trainers?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=llm)
        self.assertNotIn("joe@example.com", a.text)
        self.assertIn("<redacted:email>", a.text)

    def test_freshness_appended(self):
        llm = _ScriptedLLM([
            _resp(_call("answer", {"text": "There are 42 trainers."})),
        ])
        a = turn("how many trainers?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=llm)
        self.assertIn("KG built", a.text)

    def test_freshness_not_duplicated(self):
        # If model already includes watermark, polish doesn't append it again
        wm = "data covers 2024-01 to 2026-05 · KG built: 2026-05-31"
        llm = _ScriptedLLM([
            _resp(_call("answer", {"text": f"There are 42 trainers. _({wm})_"})),
        ])
        a = turn("how many trainers?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=llm)
        # Should appear exactly once
        self.assertEqual(a.text.count("KG built"), 1)


class TestShapeRouting(unittest.TestCase):
    """The classifier output is recorded on the Answer."""

    def test_metadata_routing(self):
        llm = _ScriptedLLM([
            _resp(_call("list_metadata", {}, id_="c1")),
            _resp(_call("answer", {"text": "Entities: Person, Trainer, Batch."}, id_="c2")),
        ])
        a = turn("what data do you have?", db="x", tier=1,
                  gateway=_FakeGateway(), llm=llm)
        self.assertEqual(a.shape, "metadata")

    def test_comparison_routing(self):
        llm = _ScriptedLLM([
            _resp(_call("answer", {"text": "Q3 was 12% higher than Q2."}, id_="c1")),
        ])
        a = turn("compare Q3 vs Q2 enrollments", db="x", tier=1,
                  gateway=_FakeGateway(), llm=llm)
        self.assertEqual(a.shape, "comparison")


class TestTraceCollection(unittest.TestCase):
    """The trace captures every step the agent took — useful for audit."""

    def test_trace_records_classify_and_tool_call(self):
        llm = _ScriptedLLM([
            _resp(_call("query_sql", {"sql": "SELECT count(*)"})),
            _resp(_call("answer", {"text": "42"}, id_="c2")),
        ])
        a = turn("how many trainers?", db="x", tier=1, gateway=_FakeGateway(),
                  llm=llm)
        kinds = [t.kind for t in a.trace]
        self.assertIn("classify", kinds)
        self.assertIn("tool_call", kinds)
        self.assertIn("final", kinds)
        tool_step = next(t for t in a.trace if t.kind == "tool_call")
        self.assertEqual(tool_step.detail, "SELECT count(*)")
        self.assertEqual(tool_step.args["sql"], "SELECT count(*)")


class TestLLMUnavailable(unittest.TestCase):
    """If the LLM raises (connection refused, etc.), we return a refusal."""

    def test_llm_exception_refuses(self):
        class _DyingLLM:
            def chat_tools(self, *a, **kw):
                raise RuntimeError("connection refused")
        a = turn("how many trainers?", db="x", tier=1,
                  gateway=_FakeGateway(), llm=_DyingLLM())
        self.assertTrue(a.refused)
        self.assertEqual(a.reason, "llm_error")


if __name__ == "__main__":
    unittest.main()
