"""Feature test: relevant-table selection (context trimming for text-to-SQL)."""

import unittest

from kgbot.context import score_table, select_schema, _tokens

# a synthetic 'large' catalog (entity + edge tables)
CAT = {
    "entity_centre": ["uid", "label", "city", "capacity"],
    "entity_trainer": ["uid", "label", "speciality"],
    "entity_trainee": ["uid", "label", "age_band"],
    "entity_funder": ["uid", "label", "sector"],
    "entity_course": ["uid", "label", "duration"],
    "entity_assessment": ["uid", "label", "score"],
    "edge_trainer_teaches_course": ["from_uid", "to_uid", "label"],
    "edge_trainee_enrolled_centre": ["from_uid", "to_uid", "label"],
    "edge_funder_funds_centre": ["from_uid", "to_uid", "label"],
}


class TestSelect(unittest.TestCase):
    def test_bypass_when_small(self):
        # k >= entity count -> full catalog returned unchanged
        self.assertEqual(select_schema(CAT, "how many centres", k=20), CAT)

    def test_selects_relevant_entities(self):
        out = select_schema(CAT, "how many trainees per centre?", k=3)
        self.assertIn("entity_trainee", out)
        self.assertIn("entity_centre", out)
        self.assertNotIn("entity_assessment", out)     # irrelevant, dropped

    def test_keeps_connecting_edge(self):
        out = select_schema(CAT, "how many trainees per centre?", k=3)
        # the edge linking two kept entities is retained so the join still works
        self.assertIn("edge_trainee_enrolled_centre", out)

    def test_drops_edge_with_unkept_endpoint(self):
        out = select_schema(CAT, "how many trainees per centre?", k=2)
        # course not kept -> the teaches_course edge is dropped
        self.assertNotIn("edge_trainer_teaches_course", out)

    def test_no_signal_returns_full_schema(self):
        # vocab divergence / gibberish -> no table matches -> DON'T trim (safety)
        self.assertEqual(select_schema(CAT, "xyzzy quux zorp", k=2), CAT)

    def test_score_singular_plural(self):
        q = _tokens("how many centres are there") - set()
        self.assertGreater(score_table(q, "entity_centre", ["uid", "city"]), 0)


if __name__ == "__main__":
    unittest.main()
