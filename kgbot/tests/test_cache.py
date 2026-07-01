"""Feature test: the tier + watermark-keyed turn cache.

Unit-tests the TurnCache invariants (key separation, LRU, TTL) and proves the
pipeline serves a repeated self-contained turn WITHOUT re-invoking the model,
never caches a refusal, and never caches a follow-up.
"""

import time
import unittest

from kgbot import config as cfgmod
from kgbot.cache import TurnCache, normalize
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.llm import ChatResult
from kgbot.memory import Memory
from kgbot.orchestrator import pipeline as pl
from kgbot.orchestrator.pipeline import Pipeline

KEY = "test-key"


class CountingLLM:
    """FakeLLM that counts chat() calls so we can prove a cache hit skips it."""
    def __init__(self, up=True, sql="SELECT count(*) FROM bva", summary="OK-SUMMARY"):
        self.up, self.sql, self.summary = up, sql, summary
        self.calls = 0

    def available(self):
        return self.up

    def chat(self, system, user, **kw):
        self.calls += 1
        if system.startswith(pl.TTSQL_SYS[:20]):
            return f"```sql\n{self.sql}\n```"
        return self.summary

    def chat_full(self, system, user, **kw):
        return ChatResult(content=self.chat(system, user, **kw), reasoning="")


def _gateway():
    cfg = cfgmod.load()
    ep = build_endpoints(cfg)
    m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
    return GuardedGateway(ep, m, KEY)


class TestTurnCache(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize("  How  MANY records? "), "how many records")
        self.assertEqual(normalize("kitne centers hain।"), "kitne centers hain")

    def test_tier_separates_keys(self):
        c = TurnCache()
        self.assertNotEqual(c.key("db", 0, "w", "q"), c.key("db", 2, "w", "q"))

    def test_watermark_separates_keys(self):
        c = TurnCache()
        self.assertNotEqual(c.key("db", 1, "build-A", "q"), c.key("db", 1, "build-B", "q"))

    def test_get_put_hit_miss(self):
        c = TurnCache()
        k = c.key("db", 1, "w", "how many")
        self.assertIsNone(c.get(k))
        c.put(k, "ANSWER")
        self.assertEqual(c.get(k), "ANSWER")
        self.assertEqual(c.stats()["hits"], 1)
        self.assertEqual(c.stats()["misses"], 1)

    def test_lru_eviction(self):
        c = TurnCache(max_entries=2)
        c.put("a", 1)
        c.put("b", 2)
        c.get("a")            # touch a -> b is now least-recently-used
        c.put("c", 3)         # evicts b
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.get("a"), 1)
        self.assertEqual(c.get("c"), 3)

    def test_ttl_expiry(self):
        c = TurnCache(ttl=0.05)
        c.put("k", "v")
        self.assertEqual(c.get("k"), "v")
        time.sleep(0.06)
        self.assertIsNone(c.get("k"))

    def test_disabled_is_noop(self):
        c = TurnCache(enabled=False)
        c.put("k", "v")
        self.assertIsNone(c.get("k"))


class TestPipelineCaching(unittest.TestCase):
    def _pipe(self, llm, cache):
        return Pipeline(_gateway(), "mbtest", Memory(), llm, cache=cache)

    def test_repeated_turn_served_from_cache(self):
        llm = CountingLLM(up=True, sql="SELECT count(*) FROM bva")
        cache = TurnCache()
        p = self._pipe(llm, cache)
        a1 = p.turn("how many rows are there?", tier=1)
        first_calls = llm.calls
        a2 = p.turn("how many rows are there?", tier=1)
        self.assertFalse(a1.refused, a1.text)
        self.assertEqual(a1.text, a2.text)          # identical answer
        self.assertEqual(llm.calls, first_calls)     # model NOT called again
        self.assertEqual(cache.stats()["hits"], 1)

    def test_different_tier_not_shared(self):
        llm = CountingLLM(up=True, sql="SELECT count(*) FROM bva")
        cache = TurnCache()
        p = self._pipe(llm, cache)
        p.turn("how many rows are there?", tier=1)
        calls_after_t1 = llm.calls
        p.turn("how many rows are there?", tier=2)    # different tier -> miss
        self.assertGreater(llm.calls, calls_after_t1)

    def test_refusal_not_cached(self):
        # tier-0 banned-column query is refused by the gateway; must not be cached
        llm = CountingLLM(up=True, sql="SELECT employee_name, count(*) FROM bva GROUP BY employee_name")
        cache = TurnCache()
        p = self._pipe(llm, cache)
        ans = p.turn("count of records by employee", tier=0)
        self.assertTrue(ans.refused, ans.text)
        self.assertEqual(cache.stats()["size"], 0)

    def test_followup_not_cached(self):
        llm = CountingLLM(up=False)            # offline is fine; we only check cache size
        cache = TurnCache()
        p = self._pipe(llm, cache)
        p.turn("tell me about funders")        # self-contained -> cached
        size_after = cache.stats()["size"]
        self.assertEqual(size_after, 1)
        p.turn("and the same for that region?")  # follow-up -> NOT cached
        self.assertEqual(cache.stats()["size"], 1)


if __name__ == "__main__":
    unittest.main()
