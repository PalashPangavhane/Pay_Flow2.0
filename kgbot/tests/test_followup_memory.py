"""Follow-up resolution: relevant_history keeps the immediate prior turn for a
follow-up even with zero vocab overlap (topic pivot), while a genuine topic change
stays empty. Plus the memory.resolve() rewrite injects the referent."""
import unittest
from dataclasses import dataclass

from kgbot.orchestrator.context_builder import relevant_history
from kgbot.memory import Memory


@dataclass
class _T:
    question: str
    shape: str = "exploration"


class TestFollowupHistory(unittest.TestCase):
    HIST = [_T("What is the budget utilization for Infosys?")]

    def test_pivot_followup_keeps_prior_turn(self):
        # "what about Cisco?" shares no domain word with the Infosys turn, but a
        # follow-up MUST carry it (else the referent is lost).
        r = relevant_history("what about Cisco?", self.HIST)
        self.assertTrue(r and "Infosys" in r[0].question)

    def test_and_followup_keeps_prior_turn(self):
        self.assertTrue(relevant_history("and last year?", self.HIST))

    def test_real_topic_change_stays_empty(self):
        # Not a follow-up + no overlap → correctly no history (no noise).
        self.assertEqual(relevant_history("what is the weather today", self.HIST), [])

    def test_overlap_still_works_for_nonfollowups(self):
        self.assertTrue(relevant_history("how much did Infosys utilization change", self.HIST))


class TestResolveRewrite(unittest.TestCase):
    def test_resolve_injects_prior_question_for_followup(self):
        m = Memory()
        m.write("What is the budget utilization for Infosys?", track="exploration", tier=2)
        out = m.resolve("what about Cisco?", tier=2)
        self.assertNotEqual(out, "what about Cisco?")          # rewritten
        self.assertIn("Infosys", out)                          # referent injected

    def test_resolve_noop_for_nonfollowup(self):
        m = Memory()
        m.write("anything", track="x", tier=2)
        self.assertEqual(m.resolve("how many funders are there", tier=2),
                         "how many funders are there")

    def test_resolve_tier_gated(self):
        # An anchor seen at tier 2 must not surface into a tier-0 follow-up.
        m = Memory()
        m.note([("funder", "42", "Infosys Foundation")], tier=2, track="x")
        m.write("prior", track="x", tier=2)
        out = m.resolve("what about it?", tier=0)
        self.assertNotIn("Infosys Foundation", out)            # higher-tier anchor hidden


if __name__ == "__main__":
    unittest.main()
