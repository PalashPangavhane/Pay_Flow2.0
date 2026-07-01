"""_polish must deterministically remove Nemotron's 【...】 citation brackets —
prompt rules alone never stopped it. 【{json}】 tool tokens drop; 【name】 → (name)."""
import unittest
from kgbot.orchestrator.turn import _polish


class TestPolishCitations(unittest.TestCase):

    def test_table_bracket_becomes_paren(self):
        out = _polish("Overspend ₹66.4M【entity_budget_vs_actual】.")
        self.assertNotIn("【", out)
        self.assertNotIn("】", out)
        self.assertIn("(entity_budget_vs_actual)", out)
        self.assertIn("₹66.4M (entity_budget_vs_actual).", out)

    def test_json_token_dropped(self):
        out = _polish('Admitted 190,490【{"id":"summary_lead_totals","n":190490}】.')
        self.assertNotIn("【", out)
        self.assertNotIn("summary_lead_totals", out)   # raw token gone
        self.assertIn("190,490", out)

    def test_multiple_brackets(self):
        out = _polish("A【t1】 and B【t2】 done.")
        self.assertNotIn("【", out)
        self.assertEqual(out.count("("), 2)

    def test_no_brackets_unchanged(self):
        s = "247 trainers (entity_trainer, KG as of 2026-05-31)."
        self.assertEqual(_polish(s), s)
