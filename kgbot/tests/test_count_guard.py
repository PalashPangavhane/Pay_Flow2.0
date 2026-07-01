"""Count-intent integrity guard.

A "how many / count / total number" question must be answered from a live COUNT,
never a stale `~rows` planner estimate or a fabricated number. The guard rejects a
numeric count answer that ran NO query this turn and forces the model to query.
Reproduces the live failure: "how many certified?" was answered "7,000" (real =
17,785) with zero SQL.
"""
import unittest
from dataclasses import dataclass, field

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.orchestrator.turn import (
    TraceStep, _count_answer_unbacked, _is_count_question, _ran_any_query, turn,
)

KEY = "test-key"


# ─── pure predicate tests (fast, no LLM) ─────────────────────────────────


class TestCountPredicate(unittest.TestCase):
    def test_is_count_question(self):
        for q in ("How many learners are enrolled?", "total number of placements",
                  "count of active trainers", "number of funders"):
            self.assertTrue(_is_count_question(q), q)
        for q in ("Which center is best?", "describe the top funder", "list trainers"):
            self.assertFalse(_is_count_question(q), q)

    def test_ran_any_query(self):
        self.assertFalse(_ran_any_query([TraceStep("final", "answer", "x")]))
        self.assertTrue(_ran_any_query([TraceStep("tool_call", "query_sql", "SELECT 1")]))

    def test_unbacked_fires_on_fabricated_count(self):
        # count question, a number, no query ran -> guard should engage
        self.assertTrue(_count_answer_unbacked("how many certified?", "There are 7,000.", []))

    def test_not_unbacked_when_a_query_ran(self):
        trace = [TraceStep("tool_call", "query_sql", "SELECT count(*) ...")]
        self.assertFalse(_count_answer_unbacked("how many certified?", "17,785.", trace))

    def test_not_unbacked_without_a_number(self):
        # an honest "I'd need to query / no data" answer is not blocked
        self.assertFalse(_count_answer_unbacked("how many certified?", "I'd need to run SQL.", []))

    def test_skips_metadata_shape(self):
        # "how many tables" is answerable from the schema doc, not a data COUNT
        self.assertFalse(_count_answer_unbacked("how many tables are there?",
                                                "There are 38.", [], shape="metadata"))

    def test_skips_non_count_question(self):
        self.assertFalse(_count_answer_unbacked("describe the top funder",
                                                "It funds 3 projects.", []))


# ─── end-to-end: the guard drives turn() to actually query ───────────────


@dataclass
class _ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class _ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    raw_message: dict | None = None


class _ScriptedLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_tools(self, system, messages, *, tools, think=False, temperature=0.2):
        self.calls.append({"system": system, "messages": messages})
        return self.responses.pop(0) if self.responses else _ChatResult(content="(out of responses)")

    def available(self):
        return True


def _resp(*calls, content=""):
    return _ChatResult(content=content, tool_calls=list(calls),
                       raw_message={"tool_calls": [{"id": c.id, "function":
                                    {"name": c.name, "arguments": "{}"}} for c in calls]}
                       if calls else None)


def _call(name, args, id_="c1"):
    return _ToolCall(id=id_, name=name, arguments=args)


def _real_gateway():
    cfg = cfgmod.load()
    ep = build_endpoints(cfg)
    m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
    return GuardedGateway(ep, m, KEY)


class TestCountGuardEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = _real_gateway()

    def test_guard_rejects_unbacked_count_and_forces_query(self):
        # 1st: fabricated count with NO query -> guard fires -> 2nd: a real query ->
        # 3rd: the grounded answer is the one that ships.
        llm = _ScriptedLLM([
            _resp(_call("answer", {"text": "There are 7,000 records."}, id_="c1")),
            _resp(_call("query_sql", {"sql": "SELECT count(*) FROM bva"}, id_="c2")),
            _resp(_call("answer", {"text": "There are 42 records."}, id_="c3")),
        ])
        ans = turn("how many records are there?", db="mbtest", tier=1, gateway=self.gw, llm=llm)
        names = [s.name for s in ans.trace]
        self.assertIn("count_needs_sql", names)                 # guard engaged
        self.assertTrue(any(s.name == "query_sql" for s in ans.trace))  # forced a query
        self.assertIn("42", ans.text)                           # shipped the post-query answer
        self.assertNotIn("7,000", ans.text)                     # discarded the fabrication

    def test_guard_quiet_when_query_already_ran(self):
        # a count answered AFTER a real query must pass straight through (no extra step)
        llm = _ScriptedLLM([
            _resp(_call("query_sql", {"sql": "SELECT count(*) FROM bva"}, id_="c1")),
            _resp(_call("answer", {"text": "There are 9 records."}, id_="c2")),
        ])
        ans = turn("how many records are there?", db="mbtest", tier=1, gateway=self.gw, llm=llm)
        self.assertNotIn("count_needs_sql", [s.name for s in ans.trace])
        self.assertIn("9", ans.text)


if __name__ == "__main__":
    unittest.main()
