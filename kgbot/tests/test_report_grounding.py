"""Unit tests for is_report_request — narrative/insight requests get full-aggregate
grounding (they otherwise risk under-scoped, confident-but-wrong prose)."""
import unittest
from kgbot.orchestrator.turn import is_report_request as ir


class TestReportDetect(unittest.TestCase):
    def test_report_requests_flagged(self):
        for q in ["Write a board insight on budget utilization across funders.",
                  "Give me an executive briefing on placement performance.",
                  "Summarize where our money is going.",
                  "What's working and what's not in placements?",
                  "Key takeaways on learner attendance?",
                  "A brief report on certification, any red flags?",
                  "Where should leadership focus?"]:
            self.assertTrue(ir(q), q)

    def test_plain_queries_not_flagged(self):
        for q in ["How many trainers are there?",
                  "Top 5 funders by spend.",
                  "Which centers are located in Maharashtra?",
                  "What is the total sanctioned budget?"]:
            self.assertFalse(ir(q), q)


if __name__ == "__main__":
    unittest.main()
