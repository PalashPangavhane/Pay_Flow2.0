"""Week-3/4 feature test: pseudopoints + the guarded gateway end-to-end."""

import unittest

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.manifest import Manifest
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive

KEY = "test-key"


class TestPseudoGateway(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = cfgmod.load()
        cls.ep = build_endpoints(cfg)
        prof = cls.ep.get_schema_profile("mbtest")
        cls.m = derive(prof).sign(KEY)
        cls.gw = GuardedGateway(cls.ep, cls.m, KEY)

    def test_profile_loads(self):
        self.assertGreater(self.ep.get_schema_profile("mbtest").n_tables, 0)

    def test_capabilities(self):
        caps = self.ep.capabilities("mbtest")
        self.assertEqual(caps["backend"], "pseudo")

    def test_gateway_refuses_unsigned(self):
        bad = Manifest(db="mbtest")          # unsigned
        with self.assertRaises(Exception):
            GuardedGateway(self.ep, bad, KEY)

    def test_gateway_blocks_ddl(self):
        res = self.gw.query_sql("mbtest", "DROP TABLE x", tier=2)
        self.assertTrue(res.refused)

    def test_gateway_runs_aggregate(self):
        # aggregate query bypasses k-anon -> returns the synthetic result
        res = self.gw.query_sql("mbtest", "SELECT count(*) FROM bva", tier=2)
        self.assertFalse(res.refused, res.reason)

    def test_gateway_kanon_blocks_small_nonaggregate(self):
        # non-aggregate query with < k rows must be refused (k-anon working)
        res = self.gw.query_sql("mbtest", "SELECT region FROM bva", tier=2)
        self.assertTrue(res.refused)
        self.assertIn("k-anon", res.reason)

    def test_semantic_masks_returns_cards(self):
        cards = self.gw.search_semantic("mbtest", "funding", k=3)
        self.assertTrue(cards)

    def test_inbound_filtering_drops_banned_columns(self):
        # tier-0 aggregate (k-anon exempt); pseudo returns banned cols ->
        # the gateway must strip them from the result columns
        res = self.gw.query_sql("mbtest", "SELECT count(*) FROM bva", tier=0)
        self.assertFalse(res.refused, res.reason)
        banned0 = {c.lower() for c in self.m.banned_for(0)}
        self.assertFalse(any(c.lower() in banned0 for c in res.columns),
                         f"banned column leaked in {res.columns}")


if __name__ == "__main__":
    unittest.main()
