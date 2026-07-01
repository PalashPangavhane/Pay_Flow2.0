"""Feature test: the parser-based SQL guard (action channel).

Covers the exploits the adversarial review surfaced: SELECT *, system-catalog
reads, function laundering, the 'limit'-token trick, multi-statement.
"""

import unittest

from kgbot.gateway.guards import guard


class TestGuard(unittest.TestCase):
    def test_allows_select(self):
        self.assertTrue(guard("SELECT count(*) FROM akg.entity_x").ok)

    def test_allows_with(self):
        self.assertTrue(guard("WITH t AS (SELECT a FROM x) SELECT a FROM t").ok)

    def test_blocks_drop(self):
        self.assertFalse(guard("DROP TABLE users").ok)

    def test_blocks_dml(self):
        for q in ("DELETE FROM t", "UPDATE t SET a=1", "INSERT INTO t VALUES (1)"):
            self.assertFalse(guard(q).ok, q)

    def test_blocks_nested_dml(self):
        self.assertFalse(guard("SELECT a FROM t WHERE x IN (DELETE FROM u RETURNING id)").ok)

    def test_blocks_multistatement(self):
        self.assertFalse(guard("SELECT a FROM t; DROP TABLE t").ok)

    def test_blocks_select_star(self):
        self.assertFalse(guard("SELECT * FROM bva").ok)
        self.assertFalse(guard("SELECT t.* FROM bva t").ok)

    def test_allows_count_star(self):
        # count(*) must NOT be confused with SELECT *
        self.assertTrue(guard("SELECT count(*) FROM bva").ok)

    def test_blocks_system_catalog(self):
        self.assertFalse(guard("SELECT usename FROM pg_shadow").ok)
        self.assertFalse(guard("SELECT x FROM information_schema.tables").ok)

    def test_blocks_function_laundering(self):
        self.assertFalse(guard("SELECT chr(70) FROM bva").ok)
        self.assertFalse(guard("SELECT pg_sleep(10)").ok)

    def test_blocks_banned_column(self):
        r = guard("SELECT phone FROM t", banned_columns=["phone", "email"])
        self.assertFalse(r.ok)
        self.assertIn("phone", r.blocked)

    def test_banned_column_in_where(self):
        # banned columns are caught anywhere, not just the projection
        self.assertFalse(guard("SELECT region FROM t WHERE phone='x'", banned_columns=["phone"]).ok)

    def test_dropout_literal_ok(self):
        self.assertTrue(guard("SELECT count(*) FROM t WHERE status='dropout'").ok)

    def test_forces_limit_structurally(self):
        r = guard("SELECT a FROM t", row_limit=500)
        self.assertTrue(r.ok)
        self.assertIn("LIMIT 500", r.sql.upper())

    def test_limit_token_in_identifier_still_capped(self):
        # 'limit_amount' must not fool the LIMIT enforcement
        r = guard("SELECT limit_amount FROM budgets", row_limit=100)
        self.assertTrue(r.ok)
        self.assertIn("LIMIT 100", r.sql.upper())

    def test_aggregate_flagged(self):
        # scalar AND grouped aggregates are both exempt from row-count k-anon
        self.assertTrue(guard("SELECT count(*) FROM t").is_aggregate)
        self.assertTrue(guard("SELECT a, count(*) FROM t GROUP BY a").is_aggregate)
        self.assertFalse(guard("SELECT a FROM t").is_aggregate)

    def test_distinct_projection_exempt_like_group_by(self):
        # SELECT DISTINCT col == SELECT col ... GROUP BY col (distinct value
        # groups, not individuals). Both must be k-anon-exempt or a funder-name
        # lookup returning 1 row gets wrongly refused. No new exposure: the
        # equivalent GROUP BY was already exempt; PII is gated by banned-columns.
        self.assertTrue(guard("SELECT DISTINCT funder_name FROM t WHERE funder_name ILIKE '%x%'").is_aggregate)
        self.assertTrue(guard("SELECT DISTINCT a, b FROM t").is_aggregate)
        # plain (non-distinct) row projection is still subject to k-anon
        self.assertFalse(guard("SELECT a FROM t").is_aggregate)

    def test_cte_and_subquery_aggregate_exempt(self):
        # The text-to-SQL pipeline emits top-N questions as a CTE/sub-query that
        # aggregates, then selects from it. That is still GROUP rows (not
        # individuals), so it must be k-anon-exempt like the flat GROUP BY the
        # agent emits — otherwise a 3-row "top 3 projects by spend" gets refused.
        cte = ("WITH g AS (SELECT p, SUM(x) AS s FROM t GROUP BY p) "
               "SELECT p, s FROM g ORDER BY s DESC LIMIT 3")
        self.assertTrue(guard(cte).is_aggregate)
        self.assertTrue(guard("SELECT p, s FROM (SELECT p, SUM(x) AS s FROM t GROUP BY p) q "
                              "ORDER BY s DESC LIMIT 3").is_aggregate)
        # Safety: a CTE that only LIMITs individuals (no aggregation) stays subject
        # to k-anon, and an outer JOIN that could re-introduce individuals does too.
        self.assertFalse(guard("WITH p AS (SELECT person_id FROM t LIMIT 3) "
                               "SELECT person_id FROM p").is_aggregate)
        self.assertFalse(guard("WITH a AS (SELECT p, SUM(x) s FROM t GROUP BY p) "
                               "SELECT a.p, b.detail FROM a JOIN u b ON b.p = a.p LIMIT 3").is_aggregate)

    def test_blocks_disabled_table_everywhere(self):
        # Layer 1b: a disabled table is rejected wherever it appears — the single AST
        # table walk catches FROM, JOIN, sub-query, and CTE.
        d = {"entity_funder"}
        self.assertFalse(guard("SELECT a FROM entity_funder", disabled_tables=d).ok)
        self.assertFalse(guard("SELECT a FROM entity_x JOIN entity_funder f ON f.id=entity_x.fid",
                               disabled_tables=d).ok)
        self.assertFalse(guard("SELECT a FROM (SELECT id FROM entity_funder) s", disabled_tables=d).ok)
        self.assertFalse(guard("WITH g AS (SELECT id FROM entity_funder) SELECT id FROM g",
                               disabled_tables=d).ok)
        r = guard("SELECT a FROM entity_funder", disabled_tables=d)
        self.assertIn("entity_funder", r.blocked)
        # a non-disabled table is unaffected
        self.assertTrue(guard("SELECT a FROM entity_project", disabled_tables=d).ok)
        # no disabled set -> no-op
        self.assertTrue(guard("SELECT a FROM entity_funder").ok)

    def test_blocks_metadata_functions(self):
        for q in ("SELECT version()", "SELECT current_database()", "SELECT txid_current()"):
            self.assertFalse(guard(q).ok, q)


if __name__ == "__main__":
    unittest.main()
