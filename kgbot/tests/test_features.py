"""Feature test: the per-DB onboarding feature-readiness report."""

import unittest

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.features import feature_readiness
from kgbot.guardrail_gen.derive import derive


class TestFeatureReadiness(unittest.TestCase):
    def test_report_covers_all_features(self):
        cfg = cfgmod.load()
        ep = build_endpoints(cfg)
        m = derive(ep.get_schema_profile("mbtest"))
        out = feature_readiness(cfg, "mbtest", m, ep, n_tables=5)
        for key in ("cache", "tools", "memory", "context"):
            self.assertIn(key, out)
        self.assertIn("query_sql", out)              # tools = signed tunnels
        self.assertIn("tier0=", out)                  # memory tier-gating shown

    def test_context_recommendation_when_large(self):
        cfg = cfgmod.load()
        ep = build_endpoints(cfg)
        m = derive(ep.get_schema_profile("mbtest"))
        big = feature_readiness(cfg, "mbtest", m, ep, n_tables=999)
        self.assertIn("RECOMMEND", big)               # large schema -> suggest context
        small = feature_readiness(cfg, "mbtest", m, ep, n_tables=3)
        self.assertIn("whole schema inlined", small)


if __name__ == "__main__":
    unittest.main()
