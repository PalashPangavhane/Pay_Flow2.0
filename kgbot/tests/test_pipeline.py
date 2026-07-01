"""Week-7 feature test: the chat pipeline ALWAYS goes through the gateway.

Uses a FakeLLM (no network) so we deterministically test routing, the guard
boundary, tier enforcement, and graceful offline behaviour.
"""

import unittest

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.memory import Memory
from kgbot.orchestrator import pipeline as pl
from kgbot.orchestrator.pipeline import Pipeline

KEY = "test-key"


class FakeLLM:
    """available()/chat() stub. `sql` is what the text-to-SQL step 'generates'."""
    def __init__(self, up=True, sql="SELECT count(*) FROM bva", summary="OK-SUMMARY"):
        self.up, self.sql, self.summary = up, sql, summary

    def available(self):
        return self.up

    def chat(self, system, user, **kw):
        if system.startswith(pl.TTSQL_SYS[:20]):
            return f"```sql\n{self.sql}\n```"
        return self.summary

    def chat_full(self, system, user, **kw):
        from kgbot.llm import ChatResult
        return ChatResult(content=self.chat(system, user, **kw), reasoning="")


def _gateway():
    cfg = cfgmod.load()
    ep = build_endpoints(cfg)
    m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
    return GuardedGateway(ep, m, KEY)


class TestPipeline(unittest.TestCase):
    def _pipe(self, llm):
        return Pipeline(_gateway(), "mbtest", Memory(), llm)

    def test_metadata_track(self):
        ans = self._pipe(FakeLLM(up=False)).turn("what data do you have?")
        self.assertEqual(ans.track, "metadata")
        self.assertIn("mbtest", ans.text)

    def test_semantic_offline_shows_cards(self):
        ans = self._pipe(FakeLLM(up=False)).turn("tell me about funders")
        self.assertEqual(ans.track, "semantic")
        self.assertIn("offline", ans.text.lower())

    def test_semantic_online_uses_llm(self):
        ans = self._pipe(FakeLLM(up=True, summary="HERE-IS-AN-ANSWER")).turn("describe the projects")
        self.assertIn("HERE-IS-AN-ANSWER", ans.text)

    def test_sql_offline_falls_back(self):
        ans = self._pipe(FakeLLM(up=False)).turn("how many records are there?")
        self.assertEqual(ans.track, "sql->semantic")

    def test_sql_online_aggregate_passes(self):
        ans = self._pipe(FakeLLM(up=True, sql="SELECT count(*) FROM bva")).turn("how many rows?")
        self.assertFalse(ans.refused, ans.text)
        self.assertEqual(ans.track, "sql")

    def test_sql_banned_column_refused_at_low_tier(self):
        # the model 'generates' a PII-column query; the GATEWAY must refuse it.
        # question must route to SQL (has 'count'/'by'), and the generated SQL
        # references a banned column -> gateway refuses regardless of the model.
        p = self._pipe(FakeLLM(up=True, sql="SELECT employee_name, count(*) FROM bva GROUP BY employee_name"))
        ans = p.turn("count of records by employee", tier=0)
        self.assertEqual(ans.track, "sql")
        self.assertTrue(ans.refused, ans.text)

    def test_followup_resolves(self):
        p = self._pipe(FakeLLM(up=False))
        p.turn("tell me about Patna projects")
        # follow-up should not crash and should still route/answer
        ans = p.turn("and the same for that region?")
        self.assertIsInstance(ans.text, str)


if __name__ == "__main__":
    unittest.main()
