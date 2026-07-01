"""Unit tests for needs_compound_sql — the heuristic that escalates the agent to
'thinking' mode only for compound-SQL questions (rates, per-group, HAVING,
comparisons, top-N-per-group), keeping simple counts/rankings on the fast path."""
import unittest

from kgbot.orchestrator.turn import needs_compound_sql as nc


class TestCompoundDetect(unittest.TestCase):

    def test_compound_questions_flagged(self):
        for q in [
            "Which 5 trainers have the highest attendance rate? At least 500 records.",
            "What is the placement rate per center?",
            "Average assessment mark per course, top 5.",
            "Which region has the highest budget utilization?",
            "How has spend changed year over year?",
            "Compared to last year, did enrollment grow?",
            "Show the enrollment trend over 6 months.",
            "For the top 3 funders, what is their single largest category?",
            "Which learners have more than 3 absences?",
        ]:
            self.assertTrue(nc(q), f"should be compound: {q}")

    def test_simple_questions_not_flagged(self):
        for q in [
            "How many trainers are there?",
            "How many certificates have been issued?",
            "Top 5 funders by sanctioned budget.",
            "Top 5 employers by number of placements.",
            "What is the total sanctioned budget?",
            "How many enrollments are both certified and placed?",
            "Which centers are located in Maharashtra?",
            "List the courses.",
        ]:
            self.assertFalse(nc(q), f"should be simple: {q}")

    def test_shape_overrides(self):
        self.assertTrue(nc("anything", shape="comparison"))     # comparisons → think
        self.assertFalse(nc("placement rate", shape="metadata"))  # metadata → never
        self.assertFalse(nc("hi", shape="smalltalk"))

    def test_per_not_tripped_by_as_per(self):
        # "as per" is not a per-group marker.
        self.assertFalse(nc("show the data as per the latest snapshot"))


if __name__ == "__main__":
    unittest.main()
