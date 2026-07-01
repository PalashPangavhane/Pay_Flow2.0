"""Tests for exposing + routing to pre-aggregated summary_* rollup tables.

The materializer builds summary_<entity>_totals / summary_<entity>_by_<fk>.
These tests verify kgbot surfaces the relevant ones (for in-scope entities) in
the schema doc and tells the model to prefer them — without capturing the wrong
entity's summaries (batch vs batch_session).
"""
from __future__ import annotations

import unittest

from kgbot.orchestrator.context_builder import ScopedSchema, render_scoped_schema_doc
from kgbot.orchestrator.prompts import system_prompt_for
from kgbot.orchestrator.tools import ToolContext, dispatch


_CATALOG = {
    "entity_attendance": ["uid", "label", "attendance", "batch_session_id"],
    "entity_batch": ["uid", "label", "code"],
    "entity_batch_session": ["uid", "label", "date"],
    # rollups produced by the materializer:
    "summary_attendance_totals": ["category", "n"],
    "summary_attendance_by_batch_session_id": ["batch_session_id", "category", "n"],
    "summary_batch_session_totals": ["status", "n"],
    "summary_batch_by_center_id": ["center_id", "n"],   # belongs to 'batch', not 'batch_session'
}


def _scope(*entity_snakes):
    return ScopedSchema(
        entity_names=[s.title() for s in entity_snakes],
        entity_tables=[f"entity_{s}" for s in entity_snakes],
        edge_tables=[], fail_open=False, rationale="t",
    )


class TestSummaryRendering(unittest.TestCase):

    def test_summaries_rendered_for_in_scope_entity(self):
        doc = render_scoped_schema_doc(_scope("attendance"), catalog=_CATALOG, db_name="x")
        self.assertIn("pre-aggregated SUMMARY tables", doc)
        self.assertIn("summary_attendance_totals", doc)
        self.assertIn("summary_attendance_by_batch_session_id", doc)

    def test_out_of_scope_summaries_omitted(self):
        # only attendance in scope → batch_session's summary not shown
        doc = render_scoped_schema_doc(_scope("attendance"), catalog=_CATALOG, db_name="x")
        self.assertNotIn("summary_batch_session_totals", doc)

    def test_no_summaries_no_block(self):
        doc = render_scoped_schema_doc(_scope("batch"), catalog={
            "entity_batch": ["uid", "label", "code"],
        }, db_name="x")
        self.assertNotIn("pre-aggregated SUMMARY", doc)

    def test_prefix_collision_batch_vs_batch_session(self):
        # 'batch' in scope must NOT capture summary_batch_session_* (different entity),
        # but SHOULD capture summary_batch_by_center_id.
        doc = render_scoped_schema_doc(_scope("batch"), catalog=_CATALOG, db_name="x")
        self.assertIn("summary_batch_by_center_id", doc)
        self.assertNotIn("summary_batch_session_totals", doc)

    def test_batch_session_gets_its_own(self):
        doc = render_scoped_schema_doc(_scope("batch_session"), catalog=_CATALOG, db_name="x")
        self.assertIn("summary_batch_session_totals", doc)
        self.assertNotIn("summary_batch_by_center_id", doc)

    def test_banned_columns_stripped_from_summary(self):
        doc = render_scoped_schema_doc(
            _scope("attendance"), catalog=_CATALOG, banned={"category"}, db_name="x")
        # category banned → not shown, but the table + n still appear
        self.assertIn("summary_attendance_totals", doc)
        self.assertNotIn("category", doc)


class TestSummaryPromptGuidance(unittest.TestCase):

    def test_prefer_summaries_instruction_present(self):
        from dataclasses import dataclass
        @dataclass
        class _T:
            name: str
            description: str
        p = system_prompt_for(shape="quick_count", db="x", schema_doc="s",
                              tools=[_T("query_sql", "q")], history_lines=[])
        self.assertIn("SUMMARY TABLES", p)
        self.assertIn("PREFER", p)
        self.assertIn("MUST call `query_sql`", p)


class _Manifest:
    tunnels = ["sql"]


class _Gateway:
    m = _Manifest()

    def __init__(self):
        self.calls = []

    def query_sql(self, db, sql, *, tier=1):
        self.calls.append((db, sql, tier))
        return type("R", (), {
            "refused": False,
            "columns": ["employer", "placements"],
            "rows": [("Quess Corp Limited", 23896)],
        })()


class TestSummaryQueryGuard(unittest.TestCase):

    def test_blocks_bare_n_ordering_on_summary_by_table(self):
        gw = _Gateway()
        ctx = ToolContext(db="x", tier=2, gateway=gw)

        out = dispatch("query_sql", {
            "sql": (
                "SELECT e.name, s.n FROM summary_placement_by_employer_id s "
                "JOIN entity_employer e ON e.id=s.employer_id "
                "ORDER BY s.n DESC LIMIT 5"
            )
        }, ctx)

        self.assertIn("unsafe summary ranking", out)
        self.assertEqual(gw.calls, [])

    def test_allows_summed_summary_ranking(self):
        gw = _Gateway()
        ctx = ToolContext(db="x", tier=2, gateway=gw)

        out = dispatch("query_sql", {
            "sql": (
                "SELECT e.name, SUM(s.n) AS placements "
                "FROM summary_placement_by_employer_id s "
                "JOIN entity_employer e ON e.id=s.employer_id "
                "GROUP BY e.name ORDER BY placements DESC LIMIT 5"
            )
        }, ctx)

        self.assertIn("Quess Corp Limited", out)
        self.assertEqual(len(gw.calls), 1)


if __name__ == "__main__":
    unittest.main()
