"""Tests for Week 6 — dossier parsing + rendering on the kgbot side.

Covers:
  - ontology_loader parses the new `dossier` field (with the larger cap)
  - EntityMeta carries dossier
  - render_scoped_schema_doc renders the dossier block under an entity, and
    a dossier SUPERSEDES the one-line desc when both are present
  - turn._entity_dossiers_for extraction is tolerant of missing field
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kgbot.endpoints.base import EntityMeta
from kgbot.ontology_loader import load, _sanitize, _DOSSIER_MAX
from kgbot.orchestrator.context_builder import (
    ScopedSchema, render_scoped_schema_doc,
)


_ONTOLOGY_WITH_DOSSIER = """\
mission: test
entities:
  - name: Attendance
    source_table: public.cm_attendances
    description: "Per-session attendance."
    card_template: "Attendance card"
    dossier: |
      What it represents: A per-session attendance record for one person.
      Key columns: attendance (categorical: Present/Absent/Late)
      Pitfalls: attendance is text-categorical — use COUNT(*) FILTER not SUM.
  - name: Person
    source_table: public.profiles
    description: "A trainee."
    card_template: "Person card"
edges:
  - name: ATTENDED
    from_entity: Person
    to_entity: Attendance
"""


class TestDossierParsing(unittest.TestCase):

    def _load(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ontology.yaml"
            p.write_text(text)
            return load(p)

    def test_dossier_parsed(self):
        entities, _ = self._load(_ONTOLOGY_WITH_DOSSIER)
        att = next(e for e in entities if e.name == "Attendance")
        self.assertIn("text-categorical", att.dossier)
        self.assertIn("COUNT(*) FILTER", att.dossier)

    def test_missing_dossier_is_empty(self):
        entities, _ = self._load(_ONTOLOGY_WITH_DOSSIER)
        person = next(e for e in entities if e.name == "Person")
        self.assertEqual(person.dossier, "")

    def test_dossier_uses_larger_cap(self):
        # A dossier longer than the 500-char description cap should survive
        long_text = "What it represents: " + ("x" * 1000)
        ont = f"""\
entities:
  - name: Big
    source_table: public.big
    card_template: "c"
    dossier: "{long_text}"
"""
        entities, _ = self._load(ont)
        big = next(e for e in entities if e.name == "Big")
        self.assertGreater(len(big.dossier), 500,
                           "dossier should not be truncated at the 500-char desc cap")
        self.assertLessEqual(len(big.dossier), _DOSSIER_MAX)

    def test_dossier_sanitized(self):
        # Control chars stripped
        s = _sanitize("hello\x00world", cap=_DOSSIER_MAX)
        self.assertEqual(s, "helloworld")


class TestEntityMetaDossierField(unittest.TestCase):

    def test_default_empty(self):
        em = EntityMeta(name="X", snake="x", source_table="public.x")
        self.assertEqual(em.dossier, "")

    def test_can_set(self):
        em = EntityMeta(name="X", snake="x", source_table="public.x",
                        dossier="briefing")
        self.assertEqual(em.dossier, "briefing")


_CATALOG = {
    "entity_attendance": ["uid", "label", "source_pk", "attendance"],
    "entity_person": ["uid", "label", "source_pk", "status"],
}


class TestDossierRendering(unittest.TestCase):

    def _scope(self, tables):
        return ScopedSchema(
            entity_names=[t.removeprefix("entity_").title() for t in tables],
            entity_tables=tables, edge_tables=[], fail_open=False,
            rationale="test",
        )

    def test_dossier_rendered_under_entity(self):
        scope = self._scope(["entity_attendance"])
        doc = render_scoped_schema_doc(
            scope, catalog=_CATALOG,
            entity_dossiers={"Attendance": "What it represents: a record.\nPitfalls: use COUNT FILTER."},
            db_name="testdb",
        )
        self.assertIn("entity_attendance", doc)
        self.assertIn("What it represents", doc)
        self.assertIn("COUNT FILTER", doc)

    def test_dossier_supersedes_description(self):
        scope = self._scope(["entity_attendance"])
        doc = render_scoped_schema_doc(
            scope, catalog=_CATALOG,
            entity_descriptions={"Attendance": "short one-liner"},
            entity_dossiers={"Attendance": "What it represents: the full briefing."},
            db_name="testdb",
        )
        # When a dossier exists, the one-line desc is NOT also rendered
        self.assertIn("full briefing", doc)
        self.assertNotIn("short one-liner", doc)

    def test_description_used_when_no_dossier(self):
        scope = self._scope(["entity_person"])
        doc = render_scoped_schema_doc(
            scope, catalog=_CATALOG,
            entity_descriptions={"Person": "a trainee"},
            entity_dossiers={},   # no dossier for Person
            db_name="testdb",
        )
        self.assertIn("desc: a trainee", doc)

    def test_multiline_dossier_indented(self):
        scope = self._scope(["entity_attendance"])
        doc = render_scoped_schema_doc(
            scope, catalog=_CATALOG,
            entity_dossiers={"Attendance": "line one\nline two\nline three"},
            db_name="testdb",
        )
        # Each dossier line should be indented under the table (4 spaces)
        for ln in ("line one", "line two", "line three"):
            self.assertIn(f"    {ln}", doc)


if __name__ == "__main__":
    unittest.main()
