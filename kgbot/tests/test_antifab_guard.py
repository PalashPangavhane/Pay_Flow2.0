"""Unit tests for the anti-fabrication evidence gate: _strip_fabricated_sql drops
fenced SQL the answer SHOWS but the turn never ran (g18), while keeping SQL that
references the same tables the executed queries used (a reworded real query)."""
import unittest

from kgbot.orchestrator.turn import _strip_fabricated_sql, _tables_in, _ANTIFAB_GROUNDING


class TestAntiFab(unittest.TestCase):

    def test_strips_unrun_sql_block(self):
        ran = ["SELECT COUNT(*) FROM entity_batch WHERE remaining > 14"]
        ans = ("Here is the breakdown.\n```sql\n"
               "SELECT * FROM cm_batches WHERE DATEDIFF(CURDATE(), start) > 10\n```\nDone.")
        out, n = _strip_fabricated_sql(ans, ran)          # cm_batches never queried
        self.assertEqual(n, 1)
        self.assertNotIn("cm_batches", out)
        self.assertIn("not run", out)

    def test_keeps_reworded_real_query(self):
        ran = ["SELECT count(*) FROM entity_batch b JOIN entity_enrollment e ON e.batch_id=b.id"]
        ans = "I ran:\n```sql\nSELECT COUNT(*)\nFROM entity_batch\nJOIN entity_enrollment ...\n```"
        out, n = _strip_fabricated_sql(ans, ran)          # same entity_ tables → kept
        self.assertEqual(n, 0)
        self.assertIn("entity_batch", out)

    def test_no_sql_block_untouched(self):
        out, n = _strip_fabricated_sql("Plain prose answer, 42 learners.", [])
        self.assertEqual(n, 0)
        self.assertIn("42 learners", out)

    def test_non_sql_codeblock_left_alone(self):
        ans = "```\njust some text, no select here\n```"
        out, n = _strip_fabricated_sql(ans, [])
        self.assertEqual(n, 0)
        self.assertEqual(out, ans)

    def test_zero_queries_strips_any_shown_sql(self):
        ans = "```sql\nSELECT * FROM entity_thing\n```"
        out, n = _strip_fabricated_sql(ans, [])           # nothing ran → fabricated
        self.assertEqual(n, 1)

    def test_tables_in_parser(self):
        self.assertEqual(_tables_in("SELECT * FROM akg.entity_a a JOIN entity_b ON x"),
                         {"entity_a", "entity_b"})

    def test_directive_nonempty(self):
        self.assertIn("Never invent", _ANTIFAB_GROUNDING)


if __name__ == "__main__":
    unittest.main()
