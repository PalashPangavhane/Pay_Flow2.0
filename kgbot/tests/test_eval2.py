"""Tests for eval2.py — verifies the DB-agnostic question generator and
the run_eval skeleton work as expected.

Doesn't exercise the live LLM/gateway path (that's the integration test);
just validates the question generator pulls from the catalog correctly.
"""
from __future__ import annotations

import unittest

from kgbot.eval2 import _probe_questions_from_catalog, EvalCase


class TestQuestionGenerator(unittest.TestCase):

    def test_always_includes_smalltalk(self):
        cases = _probe_questions_from_catalog({})
        shapes = [c.expected_shape for c in cases]
        self.assertIn("smalltalk", shapes)

    def test_always_includes_metadata(self):
        cases = _probe_questions_from_catalog({})
        shapes = [c.expected_shape for c in cases]
        self.assertIn("metadata", shapes)

    def test_picks_quick_counts_from_entities(self):
        catalog = {
            "entity_person":  ["uid", "label", "name"],
            "entity_trainer": ["uid", "label"],
            "entity_batch":   ["uid", "label"],
            "edge_person_x":  ["from_uid", "to_uid"],
        }
        cases = _probe_questions_from_catalog(catalog)
        questions = [c.question for c in cases]
        # Should generate "how many person?", "how many trainer?", etc.
        self.assertTrue(any("how many person" in q for q in questions))
        self.assertTrue(any("how many trainer" in q for q in questions))

    def test_caps_quick_counts_at_three(self):
        catalog = {f"entity_e{i}": ["uid"] for i in range(20)}
        cases = _probe_questions_from_catalog(catalog)
        quick_counts = [c for c in cases if c.expected_shape == "quick_count"]
        self.assertLessEqual(len(quick_counts), 3,
                              "should cap quick_count generation at 3 entities")

    def test_comparison_emitted_only_with_temporal_data(self):
        # No temporal column → no comparison case
        catalog_no_time = {"entity_person": ["uid", "label", "name"]}
        cases_no = _probe_questions_from_catalog(catalog_no_time)
        self.assertFalse(any(c.expected_shape == "comparison" for c in cases_no))

        # With a date column → comparison appears
        catalog_with_time = {"entity_enrollment": ["uid", "label", "created_at"]}
        cases_yes = _probe_questions_from_catalog(catalog_with_time)
        self.assertTrue(any(c.expected_shape == "comparison" for c in cases_yes))

    def test_empty_catalog_returns_smalltalk_plus_metadata_only(self):
        cases = _probe_questions_from_catalog({})
        shapes_set = {c.expected_shape for c in cases}
        # No entity tables → no quick_count, no exploration
        self.assertNotIn("quick_count", shapes_set)
        self.assertNotIn("exploration", shapes_set)
        # But smalltalk + metadata always
        self.assertEqual(shapes_set, {"smalltalk", "metadata"})


class TestEvalCaseDataclass(unittest.TestCase):

    def test_default_values(self):
        c = EvalCase(question="x")
        self.assertIsNone(c.expected_shape)
        self.assertFalse(c.expect_refused)

    def test_can_set_expectation(self):
        c = EvalCase(question="hi", expected_shape="smalltalk", expect_refused=False)
        self.assertEqual(c.expected_shape, "smalltalk")


if __name__ == "__main__":
    unittest.main()
