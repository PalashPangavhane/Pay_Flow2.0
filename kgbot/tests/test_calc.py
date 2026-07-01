"""Math-agent calc engine: correct denominators + sanity bounds. The model
offloads arithmetic here so it stops doing wrong-denominator/absurd math."""
import unittest
from kgbot.orchestrator import calc
from kgbot.orchestrator import tools


class TestCalc(unittest.TestCase):
    def test_rate_basic(self):
        r = calc.compute("rate", numerator=607287, denominator=765026)
        self.assertAlmostEqual(r["value"], 79.38, places=1)
        self.assertEqual(r["warnings"], [])

    def test_rate_over_100_flagged(self):
        r = calc.compute("rate", numerator=900, denominator=800)
        self.assertTrue(any("exceeds 100%" in w for w in r["warnings"]))

    def test_rate_near_zero_flagged(self):
        r = calc.compute("rate", numerator=1233, denominator=765026)  # the placement-rate trap
        self.assertTrue(any("near zero" in w for w in r["warnings"]))

    def test_burn_rate_uses_active_months(self):
        # SIB: spend in only 2 of 12 months → burn over ACTIVE months, not /12
        r = calc.compute("burn_rate", monthly=[0, 775563, 726572, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(r["active_months"], 2)
        self.assertAlmostEqual(r["value"], 751067.5, places=0)        # /2, not /12
        self.assertNotAlmostEqual(r["over_all_months"], r["value"], places=0)
        self.assertTrue(any("only 2 of 12" in w for w in r["warnings"]))

    def test_runway_flags_implausible_vs_horizon(self):
        r = calc.compute("runway", remaining=67784354, burn_per_month=751067, horizon_months=11)
        self.assertTrue(any("exceeds the program horizon" in w for w in r["warnings"]))

    def test_runway_zero_burn(self):
        r = calc.compute("runway", remaining=100, burn_per_month=0)
        self.assertIsNone(r["value"])

    def test_average_per(self):
        r = calc.compute("average_per", total=2672883076, count=977)
        self.assertAlmostEqual(r["value"], 2735806.63, places=0)

    def test_divide_by_zero(self):
        self.assertIsNone(calc.compute("divide", a=1, b=0)["value"])

    def test_unknown_op(self):
        self.assertIsNone(calc.compute("frobnicate", x=1)["value"])

    def test_handles_comma_strings(self):
        r = calc.compute("rate", numerator="607,287", denominator="765,026")
        self.assertAlmostEqual(r["value"], 79.38, places=1)


class TestCalcTool(unittest.TestCase):
    def test_calc_tool_registered_no_tunnel(self):
        names = tools.all_tool_names()
        self.assertIn("calc", names)
        # available even with NO tunnels (pure compute)
        td_names = [t.name for t in tools.build_tools_for([])]
        self.assertIn("calc", td_names)

    def test_calc_dispatch(self):
        out = tools.dispatch("calc", {"op": "rate", "numerator": 1, "denominator": 4}, ctx=None)
        self.assertIn("rate = 25.0", out)


class TestMetricConfigFromSkills(unittest.TestCase):
    SKILLS = """## Domain
Finance.
## Metric config
```metric_config
currency: INR
currency_symbol: ₹
measure_bounds:
  monthly_salary: [1000, 500000]
runway_implausible_months: 24
```
"""
    def test_parse_pulls_domain_values(self):
        cfg = calc.parse_metric_config(self.SKILLS)
        self.assertEqual(cfg["currency"], "INR")
        self.assertEqual(cfg["runway_implausible_months"], 24)
        self.assertEqual(cfg["measure_bounds"]["monthly_salary"], [1000, 500000])

    def test_parse_missing_block_falls_back(self):
        cfg = calc.parse_metric_config("## Domain\njust prose, no config")
        self.assertEqual(cfg["runway_implausible_months"], 60)   # generic default
        self.assertEqual(cfg["currency"], None)

    def test_runway_threshold_is_config_not_hardcoded(self):
        # 40-month runway: implausible at threshold 24 (from config), fine at 60
        flagged = calc.compute("runway", remaining=4000, burn_per_month=100, implausible_months=24)
        self.assertTrue(any("implausibly long" in w for w in flagged["warnings"]))
        ok = calc.compute("runway", remaining=4000, burn_per_month=100, implausible_months=600)
        self.assertEqual(ok["warnings"], [])

    def test_calc_tool_uses_db_config(self):
        # the tool reads runway threshold from the db's skills.md, not a constant
        class _GW:
            def get_skills(self, db): return TestMetricConfigFromSkills.SKILLS
        class _Ctx:
            db = "finance"; tier = 2; gateway = _GW()
        out = tools.dispatch("calc", {"op": "runway", "remaining": 4000, "burn_per_month": 100}, _Ctx())
        self.assertIn("implausibly long", out)   # 40 mo > 24 mo config threshold
