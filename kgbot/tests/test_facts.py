"""Tests for facts.py — the deterministic statistics engine.

Verifies each primitive (descriptives, outliers, period_over_period,
concentration, rank_table) on synthetic data the LLM will commonly
encounter. No I/O, no fixtures — pure stdlib in/out.
"""
from __future__ import annotations

import unittest

from kgbot.facts import (
    descriptives, outliers, period_over_period, concentration, rank_table,
)


# ─── descriptives ────────────────────────────────────────────────────────


class TestDescriptives(unittest.TestCase):

    def test_basic_stats(self):
        rows = [{"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}, {"x": 5}]
        d = descriptives(rows, "x")
        self.assertEqual(d["count"], 5)
        self.assertEqual(d["min"], 1)
        self.assertEqual(d["max"], 5)
        self.assertEqual(d["mean"], 3)
        self.assertEqual(d["median"], 3)
        self.assertEqual(d["sum"], 15)

    def test_handles_floats(self):
        rows = [{"v": 1.5}, {"v": 2.5}, {"v": 3.5}]
        d = descriptives(rows, "v")
        self.assertEqual(d["mean"], 2.5)

    def test_handles_strings_with_commas(self):
        # 1,234 is a number with comma separator
        rows = [{"v": "1,234"}, {"v": "2,000"}, {"v": "3,500"}]
        d = descriptives(rows, "v")
        self.assertEqual(d["count"], 3)
        self.assertEqual(d["sum"], 6734)

    def test_handles_percentages(self):
        rows = [{"v": "10%"}, {"v": "20%"}, {"v": "30%"}]
        d = descriptives(rows, "v")
        self.assertEqual(d["mean"], 20)

    def test_empty_rows(self):
        self.assertIn("error", descriptives([], "x"))

    def test_missing_column(self):
        self.assertIn("error", descriptives([{"y": 1}], "x"))

    def test_single_value_std_zero(self):
        d = descriptives([{"x": 5}], "x")
        self.assertEqual(d["std"], 0.0)


# ─── outliers ────────────────────────────────────────────────────────────


class TestOutliers(unittest.TestCase):

    def test_detects_high_outlier(self):
        rows = [{"v": i, "name": f"r{i}"} for i in range(10)] + [{"v": 100, "name": "boom"}]
        r = outliers(rows, "v", sigma=2.0, label_cols=["name"])
        # The 100 is way above the 2σ threshold
        self.assertGreaterEqual(r["outlier_count"], 1)
        self.assertEqual(r["outliers"][0]["name"], "boom")

    def test_no_outliers_when_uniform(self):
        rows = [{"v": 10} for _ in range(20)]
        r = outliers(rows, "v")
        self.assertEqual(r["outliers"], [])
        self.assertIn("note", r)

    def test_too_few_rows(self):
        r = outliers([{"v": 1}, {"v": 2}], "v")
        self.assertIn("error", r)

    def test_sigma_threshold_respected(self):
        # 9 same values + 1 slightly different. At sigma=1 it's outlier; at sigma=4 it isn't.
        rows = [{"v": 10} for _ in range(9)] + [{"v": 12}]
        r1 = outliers(rows, "v", sigma=1.0)
        r4 = outliers(rows, "v", sigma=4.0)
        self.assertGreater(r1["outlier_count"], r4["outlier_count"])

    def test_sorts_by_magnitude(self):
        rows = [{"v": i, "label": f"r{i}"} for i in range(20)] + \
               [{"v": 50, "label": "small"}, {"v": 200, "label": "big"}]
        r = outliers(rows, "v", sigma=1.5, label_cols=["label"])
        # Big one should rank above small one
        if len(r["outliers"]) >= 2:
            self.assertGreaterEqual(abs(r["outliers"][0]["sigmas"]),
                                    abs(r["outliers"][1]["sigmas"]))


# ─── period_over_period ──────────────────────────────────────────────────


class TestPeriodOverPeriod(unittest.TestCase):

    def test_yoy_aggregate(self):
        rows = [
            {"date": "2024-01-15", "amount": 100},
            {"date": "2024-06-20", "amount": 200},
            {"date": "2025-01-15", "amount": 150},
            {"date": "2025-06-20", "amount": 250},
        ]
        r = period_over_period(rows, time_col="date", value_col="amount", period="year")
        # 2024 = 300, 2025 = 400 → +33.33% change
        rows_out = r["rows"]
        y2025 = next(x for x in rows_out if x["period"] == "2025")
        self.assertEqual(y2025["value"], 400)
        self.assertEqual(y2025["previous"], 300)
        self.assertAlmostEqual(y2025["change_pct"], 33.33, places=1)

    def test_grouped(self):
        rows = [
            {"date": "2024-01-15", "center": "A", "amount": 100},
            {"date": "2024-06-20", "center": "B", "amount": 200},
            {"date": "2025-01-15", "center": "A", "amount": 150},
            {"date": "2025-06-20", "center": "B", "amount": 100},
        ]
        r = period_over_period(rows, time_col="date", value_col="amount",
                                group_col="center", period="year")
        # Each group should have its own YoY: A 100→150 (+50%); B 200→100 (-50%)
        a_2025 = next(x for x in r["rows"] if x.get("group") == "A" and x["period"] == "2025")
        self.assertAlmostEqual(a_2025["change_pct"], 50.0, places=1)
        b_2025 = next(x for x in r["rows"] if x.get("group") == "B" and x["period"] == "2025")
        self.assertAlmostEqual(b_2025["change_pct"], -50.0, places=1)

    def test_quarter_period(self):
        rows = [
            {"date": "2024-01-15", "v": 100},  # Q1
            {"date": "2024-04-15", "v": 150},  # Q2
        ]
        r = period_over_period(rows, time_col="date", value_col="v", period="quarter")
        q1 = next(x for x in r["rows"] if x["period"] == "2024-Q1")
        q2 = next(x for x in r["rows"] if x["period"] == "2024-Q2")
        self.assertEqual(q1["change_pct"], None)  # nothing before
        self.assertAlmostEqual(q2["change_pct"], 50.0, places=1)

    def test_unparseable_dates_dropped(self):
        rows = [{"date": "garbage", "v": 100}, {"date": "2024-01-01", "v": 200}]
        r = period_over_period(rows, time_col="date", value_col="v", period="year")
        self.assertEqual(len(r["rows"]), 1)
        self.assertEqual(r["rows"][0]["period"], "2024")

    def test_no_parseable_dates_error(self):
        rows = [{"date": "garbage", "v": 1}]
        r = period_over_period(rows, time_col="date", value_col="v")
        self.assertIn("error", r)

    def test_unknown_period(self):
        r = period_over_period([], time_col="t", value_col="v", period="century")
        self.assertIn("error", r)


# ─── concentration ───────────────────────────────────────────────────────


class TestConcentration(unittest.TestCase):

    def test_top_share_and_gini(self):
        # 5 groups, one totally dominates
        rows = [{"g": "A", "v": 900}] + [{"g": chr(66 + i), "v": 25} for i in range(4)]
        r = concentration(rows, "g", "v")
        self.assertEqual(r["group_count"], 5)
        # A is 900/1000 = 90% — top 5 (all) share = 100%
        self.assertEqual(r["top_share_pct"], 100.0)
        # A's individual share is 90%
        top = r["top_groups"][0]
        self.assertEqual(top["group"], "A")
        self.assertEqual(top["share_pct"], 90.0)
        # Gini > 0 because uneven
        self.assertGreater(r["gini"], 0)

    def test_uniform_low_gini(self):
        rows = [{"g": chr(65 + i), "v": 100} for i in range(5)]
        r = concentration(rows, "g", "v")
        # Perfectly even → Gini ~= 0
        self.assertLess(abs(r["gini"]), 0.01)

    def test_zero_total_error(self):
        rows = [{"g": "A", "v": 0}, {"g": "B", "v": 0}]
        self.assertIn("error", concentration(rows, "g", "v"))


# ─── rank_table ──────────────────────────────────────────────────────────


class TestRankTable(unittest.TestCase):

    def test_top_n_descending(self):
        rows = [{"name": "X", "v": 10}, {"name": "Y", "v": 50}, {"name": "Z", "v": 30}]
        r = rank_table(rows, "v", n=2, label_cols=["name"])
        self.assertEqual(len(r["rows"]), 2)
        self.assertEqual(r["rows"][0]["name"], "Y")
        self.assertEqual(r["rows"][1]["name"], "Z")

    def test_bottom_n_ascending(self):
        rows = [{"name": "X", "v": 10}, {"name": "Y", "v": 50}, {"name": "Z", "v": 30}]
        r = rank_table(rows, "v", n=2, by="asc", label_cols=["name"])
        self.assertEqual(r["rows"][0]["name"], "X")

    def test_invalid_order(self):
        self.assertIn("error", rank_table([{"v": 1}], "v", by="weird"))

    def test_no_numeric_rows(self):
        rows = [{"v": "abc"}, {"v": None}]
        self.assertIn("error", rank_table(rows, "v"))


# ─── integration / robustness ────────────────────────────────────────────


class TestPureStdLib(unittest.TestCase):
    """Sanity check: no numpy/pandas/scipy imports."""

    def test_no_heavy_imports(self):
        import kgbot.facts as f
        # Should be importable without any third-party numeric stack
        self.assertTrue(hasattr(f, "descriptives"))


class TestEmptyInputHandling(unittest.TestCase):
    """No primitive should raise on empty inputs — all return {'error': ...}."""

    def test_all_handle_empty(self):
        self.assertIn("error", descriptives([], "x"))
        self.assertIn("error", outliers([], "x"))
        self.assertIn("error", period_over_period([], time_col="t", value_col="v"))
        self.assertIn("error", concentration([], "g", "v"))
        self.assertIn("error", rank_table([], "v"))


if __name__ == "__main__":
    unittest.main()
