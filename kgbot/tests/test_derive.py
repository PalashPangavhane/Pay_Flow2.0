"""Week-5 feature test: guardrails auto-derived FROM the real profile shapes.

Uses the actual mbtest profile.json via PseudoEndpoints, so this exercises the
real over-eager-PII case (funder_name, *_date-as-phone) we must surface to the
human reviewer.
"""

import unittest

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.guardrail_gen.derive import derive


class TestDerive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = cfgmod.load()
        ep = build_endpoints(cfg)
        cls.prof = ep.get_schema_profile("mbtest")
        cls.m = derive(cls.prof)

    def test_banned_has_tiers(self):
        self.assertEqual(set(self.m.banned), {"0", "1", "2"})

    def test_name_columns_banned(self):
        # business-name columns are detected as PII by the over-eager classifier
        self.assertTrue(any("name" in c.lower() for c in self.m.banned["0"]),
                        self.m.banned["0"])

    def test_flags_false_positives(self):
        # at least one suspected false positive should be surfaced for review
        suspects = [k for k, e in self.m.evidence.items()
                    if e.get("suspected_false_positive")]
        self.assertTrue(suspects, "expected suspected false positives to review")

    def test_date_as_phone_is_suspect(self):
        # date columns mis-flagged as phone/dob must be marked suspect
        date_suspects = [k for k, e in self.m.evidence.items()
                         if e.get("suspected_false_positive")
                         and "date" in (e.get("type") or "").lower()]
        self.assertTrue(date_suspects, "date-typed PII flags should be suspect")

    def test_unsigned_draft(self):
        self.assertIsNone(self.m.signature)

    def test_tunnels_present(self):
        self.assertIn("sql", self.m.tunnels)


if __name__ == "__main__":
    unittest.main()
