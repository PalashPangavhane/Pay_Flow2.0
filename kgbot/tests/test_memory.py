"""Feature test: KG-anchored, tier-tagged, reid-fed working memory."""

import unittest

from kgbot.memory import Memory, is_followup, proper_nouns


class TestMemoryHelpers(unittest.TestCase):
    def test_is_followup(self):
        self.assertTrue(is_followup("and the same for that centre?"))
        self.assertTrue(is_followup("drill into it"))
        self.assertFalse(is_followup("how many centres are there?"))

    def test_proper_nouns(self):
        self.assertIn("Patna", proper_nouns("tell me about Patna projects"))


class TestMemory(unittest.TestCase):
    def test_non_followup_unchanged(self):
        m = Memory()
        m.note([("centre", "centre:42", "Bhiwandi")], tier=1, track="semantic")
        self.assertEqual(m.resolve("how many trainers?", tier=1), "how many trainers?")

    def test_reid_injects_anchor_and_id(self):
        m = Memory()
        m.write("tell me about Bhiwandi centre", "semantic", tier=1, topic="centre")
        m.note([("centre", "centre:42", "Bhiwandi")], tier=1, track="semantic")
        out = m.resolve("how many trainees there?", tier=1)
        self.assertIn("Bhiwandi", out)
        self.assertIn("centre:42", out)           # the real id is fed back (reid)

    def test_type_hint_prefers_matching_anchor(self):
        m = Memory()
        m.note([("funder", "funder:1", "TCS")], tier=1, track="semantic")
        m.note([("centre", "centre:9", "Patna")], tier=1, track="semantic")
        out = m.resolve("and that funder?", tier=1)
        self.assertIn("TCS", out)                  # picks the funder, not the latest (centre)

    def test_tier_gate_hides_higher_tier_anchor(self):
        m = Memory()
        # an entity seen at tier 2 must NOT surface for a tier-0 follow-up
        m.note([("person", "p:7", "Asha Devi")], tier=2, track="semantic")
        out0 = m.resolve("what about them?", tier=0)
        self.assertNotIn("Asha Devi", out0)
        out2 = m.resolve("what about them?", tier=2)
        self.assertIn("Asha Devi", out2)           # visible at the tier it was seen

    def test_known_entities_dedup_and_tier(self):
        m = Memory()
        m.note([("centre", "c:1", "Patna"), ("centre", "c:1", "Patna")], tier=1, track="semantic")
        m.note([("person", "p:1", "Secret")], tier=2, track="semantic")
        ents0 = m.known_entities(tier=0)
        self.assertEqual([e.label for e in m.known_entities(tier=1)], ["Patna"])  # dedup
        self.assertNotIn("Secret", [e.label for e in ents0])                       # tier-gated

    def test_clear(self):
        m = Memory()
        m.note([("centre", "c:1", "Patna")], tier=1, track="semantic")
        m.write("q", "sql", 1)
        m.clear()
        self.assertEqual(m.resolve("and that one?", tier=1), "and that one?")


if __name__ == "__main__":
    unittest.main()
