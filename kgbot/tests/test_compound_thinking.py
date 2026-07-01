"""needs_compound_sql → extended-reasoning gate. Multi-layer analytical questions
(rate/ratio, per-group, HAVING, variance/over-budget, aggregate-of-aggregate, a
superlative over a sub-population) must enable 'thinking'; plain counts, single-
dimension rankings, and lookups must stay fast (thinking is ~3-4x slower)."""
import unittest

from kgbot.orchestrator.turn import needs_compound_sql


class TestCompoundThinkingGate(unittest.TestCase):

    def test_thinking_on_for_multilayer(self):
        for q in [
            "For centers with at least 1000 enrolments, which 5 have the highest placement rate?",
            "Which employer provided the most placements for learners enrolled in the Livelihood Programme course?",
            "Which funders went over budget in FY 2025-26, and what is the total overspend?",
            "What is the budget utilisation rate by region, and which region is lowest?",
            "What is the average placements per company, and how many companies are above that average?",
            "For the top 3 projects by budget, show each project's variance percentage.",
        ]:
            self.assertTrue(needs_compound_sql(q), q)

    def test_thinking_off_for_simple(self):
        for q in [
            "How many learners are certified?",
            "List the top 5 employers by number of placements.",
            "What is the budget for project PR3440?",
            "Show enrolments by center.",
        ]:
            self.assertFalse(needs_compound_sql(q), q)

    def test_shape_overrides(self):
        self.assertTrue(needs_compound_sql("anything at all", shape="comparison"))
        self.assertFalse(needs_compound_sql("how many went over budget per region", shape="smalltalk"))

    def test_superlative_alone_is_not_enough(self):
        # a superlative WITHOUT a sub-population filter is a simple ranking → stay fast
        self.assertFalse(needs_compound_sql("Which employer has the most placements?"))

    def test_variance_markers_trigger(self):
        for q in ["funders that exceeded their allocation", "projects with a budget overrun",
                  "which centers are above the average enrolment"]:
            self.assertTrue(needs_compound_sql(q), q)


if __name__ == "__main__":
    unittest.main()
