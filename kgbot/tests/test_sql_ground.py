"""Schema-grounded SQL corrector: auto-rewrite an UNAMBIGUOUS column near-miss
against the live catalog; for AMBIGUOUS/unknown columns, don't guess — return the
real column menu for a grounded repair hint. Never touch valid SQL / unqualified
refs / output aliases. All from column_catalog → no hardcoding."""
import unittest

from kgbot.orchestrator.sql_ground import ground_sql, grounded_hint

CAT = {
    "entity_budget_vs_actual": ["uid", "label", "budget_total", "annual_budget",
                                "budget_april", "actual_total", "funder_name", "region"],
    "entity_funder": ["uid", "label", "id", "name"],
}


class TestGroundSQL(unittest.TestCase):
    def test_ambiguous_not_autofixed_but_menu_returned(self):
        sql = "SELECT bva.budget FROM entity_budget_vs_actual bva"
        out, inv = ground_sql(sql, CAT)
        self.assertEqual(out, sql)                          # NOT auto-fixed (3 budget cols)
        self.assertTrue(inv and inv[0][1] == "budget")
        h = grounded_hint(inv)
        self.assertIn("budget_total", h)
        self.assertIn("annual_budget", h)
        self.assertIn("not a column", h.lower())

    def test_unambiguous_near_miss_autocorrected(self):
        sql = "SELECT bva.funder_nam FROM entity_budget_vs_actual bva"
        out, inv = ground_sql(sql, CAT)
        self.assertIn("funder_name", out)                   # rewritten to the real column
        self.assertNotIn("funder_nam ", out + " ")

    def test_valid_sql_untouched(self):
        sql = "SELECT bva.budget_total, bva.funder_name FROM entity_budget_vs_actual bva"
        out, inv = ground_sql(sql, CAT)
        self.assertEqual(out, sql)
        self.assertEqual(inv, [])

    def test_unqualified_column_not_checked(self):
        # no table prefix → we can't safely resolve which table → skip (no false fix)
        out, inv = ground_sql("SELECT budget FROM entity_budget_vs_actual", CAT)
        self.assertEqual(inv, [])

    def test_unknown_column_no_near_miss_gives_menu(self):
        out, inv = ground_sql("SELECT x.foo FROM entity_funder x", CAT)
        self.assertTrue(inv and inv[0][0] == "entity_funder")
        self.assertIn("name", grounded_hint(inv))

    def test_join_alias_resolution(self):
        sql = ("SELECT f.nam FROM entity_funder f JOIN entity_budget_vs_actual b "
               "ON b.funder_name = f.name")
        out, inv = ground_sql(sql, CAT)            # f.nam → f.name (unambiguous)
        self.assertIn("name", out)

    def test_malformed_sql_returns_unchanged(self):
        self.assertEqual(ground_sql("this is not sql", CAT), ("this is not sql", []))

    def test_empty_inputs(self):
        self.assertEqual(ground_sql("", CAT), ("", []))
        self.assertEqual(ground_sql("SELECT 1", {}), ("SELECT 1", []))


if __name__ == "__main__":
    unittest.main()
