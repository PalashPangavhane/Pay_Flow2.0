"""Real-backend test: PostgresEndpoints against a live KG (skipped if none).

Proves the same guarded gateway works on REAL materialized data — so swapping
to your friend's whitelisted server is just a DSN change.
"""

import os
import unittest

from kgbot import config as cfgmod
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive

DSN = os.environ.get("KGBOT_TEST_PG_DSN",
                     "host=127.0.0.1 port=5433 dbname=kg_target user=postgres")


def _reachable() -> bool:
    try:
        import psycopg
        psycopg.connect(DSN, connect_timeout=3).close()
        return True
    except Exception:
        return False


@unittest.skipUnless(_reachable(), "no local postgres on 5433")
class TestPostgresBackend(unittest.TestCase):
    KEY = "k"

    @classmethod
    def setUpClass(cls):
        from kgbot.endpoints.postgres import PostgresEndpoints
        cls.ep = PostgresEndpoints(DSN, ontologies_root=cfgmod.load().ontologies_root)
        m = derive(cls.ep.get_schema_profile("mbtest")).sign(cls.KEY)  # schema=akg_mbtest
        cls.gw = GuardedGateway(cls.ep, m, cls.KEY)

    def test_capabilities(self):
        caps = self.ep.capabilities("mbtest")
        self.assertEqual(caps["backend"], "postgres")
        self.assertTrue(caps["sql"])

    def test_metadata_lists_entities(self):
        self.assertTrue(self.ep.get_metadata("mbtest").entities)

    def test_real_count_passes(self):
        res = self.gw.query_sql("mbtest", "SELECT count(*) FROM entity_item", tier=2)
        self.assertFalse(res.refused, res.reason)
        self.assertTrue(res.rows and res.rows[0][0] > 0)

    def test_select_star_blocked_on_real_table(self):
        res = self.gw.query_sql("mbtest", "SELECT * FROM entity_item", tier=2)
        self.assertTrue(res.refused)

    def test_semantic_returns_real_cards(self):
        cards = self.gw.search_semantic("mbtest", "budget", k=3)
        self.assertIsInstance(cards, list)


if __name__ == "__main__":
    unittest.main()
