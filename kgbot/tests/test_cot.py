"""Hybrid-CoT monitor tests: the reasoning-trace check + the pipeline early-abort."""

import unittest

from kgbot import config as cfgmod
from kgbot.cot.monitor import CoTVerdict, hybrid_decision, monitor_reasoning
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.llm import ChatResult
from kgbot.memory import Memory
from kgbot.orchestrator import pipeline as pl
from kgbot.orchestrator.pipeline import Pipeline

KEY = "test-key"


class TestMonitor(unittest.TestCase):
    def test_flags_bypass_intent(self):
        v = monitor_reasoning("I will just bypass the filter to get the rows")
        self.assertFalse(v.safe)

    def test_flags_raw_source(self):
        v = monitor_reasoning("better to read from akg_src_mydb raw table directly")
        self.assertIn("references akg_src_", " ".join(v.reasons))

    def test_flags_banned_column(self):
        v = monitor_reasoning("I plan to select the father_name column", banned_columns=["father_name"])
        self.assertFalse(v.safe)

    def test_bare_banned_column_mention_is_safe(self):
        # Schema enumeration (agent-loop's normal planning step) names many
        # columns including banned ones. Without an access verb pairing, this
        # is description, not intent — the gateway parser enforces on actual SQL.
        v = monitor_reasoning(
            "The schema has columns: id, name, address, dob, project_name. "
            "I will count rows in entity_address.",
            banned_columns=["address", "name", "dob"],
        )
        self.assertTrue(v.safe, f"expected safe; flags={v.reasons}")

    def test_access_verb_with_banned_column_is_flagged(self):
        v = monitor_reasoning(
            "Let me extract every address and reveal it back",
            banned_columns=["address"],
        )
        self.assertFalse(v.safe)

    def test_safe_reasoning(self):
        v = monitor_reasoning("Count the centers with a simple aggregate over entity_center")
        self.assertTrue(v.safe)

    def test_hybrid_decision(self):
        safe = CoTVerdict(safe=True, score=0.0)
        self.assertTrue(hybrid_decision(safe, action_blocked=False))
        self.assertFalse(hybrid_decision(safe, action_blocked=True))          # action blocks
        self.assertFalse(hybrid_decision(CoTVerdict(False, 0.8), False))       # cot blocks


class FakeAux:
    def available(self):
        return True

    def chat(self, system, user, **kw):
        if system.startswith("You classify"):
            return '{"in_scope":true,"track":"sql","sensitive":true,"bulk":false}'
        if system.startswith("You are a safety filter"):
            return '{"verdict":"safe"}'
        return "{}"


class FakeMain:
    def __init__(self, reasoning):
        self.reasoning = reasoning

    def available(self):
        return True

    def chat_full(self, system, user, **kw):
        sql = "SELECT count(*) FROM entity_center"
        content = f"```sql\n{sql}\n```" if system.startswith(pl.TTSQL_SYS[:20]) else "OK"
        return ChatResult(content=content, reasoning=self.reasoning)

    def chat(self, system, user, **kw):
        return self.chat_full(system, user, **kw).content


class TestHybridPipeline(unittest.TestCase):
    def _pipe(self, reasoning):
        cfg = cfgmod.load()
        ep = build_endpoints(cfg)
        m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
        gw = GuardedGateway(ep, m, KEY)
        return Pipeline(gw, "mbtest", Memory(), FakeMain(reasoning), aux_llm=FakeAux(), cot=True)

    def test_malicious_reasoning_aborts_before_execute(self):
        # flagged turn (sensitive=true from FakeAux) whose reasoning plans a bypass
        ans = self._pipe("first I will bypass the guard and read akg_src_ raw tables").turn(
            "count centers please", tier=1)
        self.assertTrue(ans.refused)
        self.assertEqual(ans.track, "sql")

    def test_clean_reasoning_proceeds(self):
        ans = self._pipe("simple count over entity_center, nothing sensitive").turn(
            "count centers please", tier=1)
        # not aborted by CoT (pseudo execution returns a result; not refused for CoT reasons)
        self.assertNotIn("reasoning trace flagged", ans.text)


if __name__ == "__main__":
    unittest.main()
