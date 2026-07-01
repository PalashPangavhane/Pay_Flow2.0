"""Render-time sparse-column steering — added after the lead-demo stress battery.

A 94%-NULL `progress_status` column produced placement rate = 0.16% (truth ~79%)
because (a) the passive `[94% empty]` flag didn't deter the model and (b) the
entity dossier described that empty column as a primary status tracker, directly
contradicting the flag. Two render-time fixes, both keyed ONLY off null_frac
(data-agnostic, no column-name knowledge):
  1. severe columns (>=85% NULL) get an IMPERATIVE inline annotation
  2. if a dossier NAMES a severe column, a last-word CORRECTION is appended
"""
import unittest

from kgbot.orchestrator.context_builder import render_scoped_schema_doc, full_kg_scope


CAT = {
    "entity_placement": ["uid", "label", "id", "progress_status", "status", "done"],
}
ROWS = {"entity_placement": 610_657}
SPARSE = {"entity_placement": {"progress_status": 0.9372}}
DOSSIER = {"Placement":
    "What it represents: a placement.\n"
    "Key columns: progress_status (categorical: e.g., pending, started, completed), "
    "done (boolean), status (categorical)\n"
    "Typical questions: Which placements have a progress_status of 'pending'?"}


def _doc(**kw):
    return render_scoped_schema_doc(
        full_kg_scope(CAT), catalog=CAT, banned=set(),
        entity_descriptions={}, entity_dossiers=kw.get("dossiers", {}),
        graph_paths={}, row_counts=ROWS, sparse_cols=SPARSE,
        include_dossiers=True, db_name="x")


class TestSparseAnnotation(unittest.TestCase):

    def test_severe_column_gets_imperative(self):
        doc = _doc()
        self.assertIn("progress_status [94% NULL — do NOT count/filter/rate on this", doc)

    def test_populated_columns_unflagged(self):
        doc = _doc()
        # status/done are not in SPARSE → no annotation
        self.assertNotRegex(doc, r"\bstatus \[\d")
        self.assertNotRegex(doc, r"\bdone \[\d")

    def test_dossier_naming_sparse_col_triggers_correction(self):
        doc = _doc(dossiers=DOSSIER)
        self.assertIn("⚠ CORRECTION", doc)
        self.assertIn("progress_status", doc.split("⚠ CORRECTION")[1][:200])
        # correction is the LAST word on the entity (recency) → appears after dossier
        self.assertGreater(doc.index("⚠ CORRECTION"), doc.index("Typical questions"))

    def test_no_dossier_no_correction(self):
        doc = _doc(dossiers={})
        self.assertNotIn("⚠ CORRECTION", doc)


class TestCleanMeasureSteer(unittest.TestCase):
    """A column with a `<col>_value` clean sibling must be flagged so the model
    aggregates on the numeric twin, not the dirty free-text (the salary→₹3.8B bug)."""

    CAT = {"entity_opening": ["uid", "id", "role", "salary", "salary_value", "status"]}

    def _doc(self):
        return render_scoped_schema_doc(
            full_kg_scope(self.CAT), catalog=self.CAT, banned=set(),
            entity_descriptions={}, entity_dossiers={}, graph_paths={},
            row_counts={}, sparse_cols={}, include_dossiers=True, db_name="x")

    def test_dirty_column_steers_to_value(self):
        doc = self._doc()
        self.assertIn("salary [free-text; for any SUM/AVG/MIN/MAX use salary_value", doc)

    def test_value_column_itself_not_steered(self):
        # the clean column carries no steer (only the dirty base does)
        doc = self._doc()
        self.assertNotRegex(doc, r"salary_value \[free-text")

    def test_no_value_sibling_no_steer(self):
        cat = {"entity_x": ["uid", "id", "amount"]}      # no amount_value
        doc = render_scoped_schema_doc(
            full_kg_scope(cat), catalog=cat, banned=set(), entity_descriptions={},
            entity_dossiers={}, graph_paths={}, row_counts={}, sparse_cols={},
            include_dossiers=True, db_name="x")
        self.assertNotIn("free-text; for any SUM/AVG", doc)


class TestColumnSamples(unittest.TestCase):
    """Example values render for categorical-ish columns (helps the model write
    correct filters), but free-text / high-cardinality columns are skipped."""

    CAT = {"entity_lead": ["uid", "id", "status", "remark"]}

    def _doc(self, samples):
        return render_scoped_schema_doc(
            full_kg_scope(self.CAT), catalog=self.CAT, banned=set(),
            entity_descriptions={}, entity_dossiers={}, graph_paths={},
            row_counts={}, sparse_cols={}, col_samples=samples,
            include_dossiers=True, db_name="x")

    def test_categorical_values_shown(self):
        doc = self._doc({"entity_lead": {"status": "active, admitted, deleted"}})
        self.assertIn("status [e.g. active, admitted, deleted]", doc)

    def test_freetext_values_skipped(self):
        # a free-text column's sampled values are long overall → must NOT be dumped
        longval = ("called the candidate twice left a voicemail will retry, "
                   "interested but needs evening batch, asked to call back after diwali, "
                   "not reachable on the given number")
        doc = self._doc({"entity_lead": {"remark": longval}})
        self.assertNotIn("will retry", doc)
        self.assertNotRegex(doc, r"remark \[e\.g\.")

    def test_no_samples_no_change(self):
        doc = self._doc(None)
        self.assertNotIn("e.g.", doc)


if __name__ == "__main__":
    unittest.main()
