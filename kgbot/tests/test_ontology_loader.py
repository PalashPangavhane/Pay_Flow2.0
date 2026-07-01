"""Tests for the ontology.yaml loader + Profile enrichment.

Covers the three failure modes that matter:
  1. Missing file → empty meta lists (silent, kgbot still works on
     synthetic / pre-adaptive-kg DBs)
  2. Malformed YAML → empty meta lists (silent, no crash)
  3. Valid file → entity + edge descriptions reach the schema_doc

Plus the sanitization invariants (control chars stripped, length capped).
"""
from __future__ import annotations

import unittest
from pathlib import Path
import tempfile

from kgbot.endpoints.base import EdgeMeta, EntityMeta, Profile
from kgbot.ontology_loader import _sanitize, _snake, load


def _write(tmpdir: Path, name: str, content: str) -> Path:
    p = tmpdir / name
    p.write_text(content)
    return p


class SnakeConversion(unittest.TestCase):
    def test_pascal_to_snake_matches_adaptive_kg_convention(self):
        # Mirrors adaptive_kg/generate/sql_generator.py:_snake — entity table
        # names must match between propose-time output and runtime lookup.
        self.assertEqual(_snake("Person"), "person")
        self.assertEqual(_snake("BatchAssessment"), "batch_assessment")
        self.assertEqual(_snake("BatchAssessmentSubject"), "batch_assessment_subject")

    def test_collapses_run_of_underscores(self):
        # Critical: ENROLLED_IN → enrolled_in (single underscore), not
        # enrolled__in. Aligns with sql_generator's collapse fix.
        self.assertEqual(_snake("ENROLLED_IN"), "enrolled_in")
        self.assertEqual(_snake("HAS_SUBJECT"), "has_subject")


class Sanitization(unittest.TestCase):
    def test_strips_control_chars(self):
        self.assertEqual(_sanitize("hello\x00world\x07"), "helloworld")

    def test_length_caps_at_500(self):
        long = "x" * 1000
        self.assertEqual(len(_sanitize(long)), 500)

    def test_none_and_empty_return_empty(self):
        self.assertEqual(_sanitize(None), "")
        self.assertEqual(_sanitize(""), "")

    def test_preserves_normal_punctuation(self):
        s = "Use COUNT(*) FILTER (WHERE attendance = 'Present'), not SUM."
        self.assertEqual(_sanitize(s), s)


class Load(unittest.TestCase):
    def test_missing_file_returns_empty_lists(self):
        ents, edges = load(Path("/no/such/path/ontology.yaml"))
        self.assertEqual(ents, [])
        self.assertEqual(edges, [])

    def test_malformed_yaml_returns_empty_lists(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _write(tmp, "ontology.yaml", "this is: not: valid: yaml: [\n}}\n")
            ents, edges = load(p)
            self.assertEqual(ents, [])
            self.assertEqual(edges, [])

    def test_minimal_valid_file(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _write(tmp, "ontology.yaml", """
entities:
  - name: Attendance
    source_table: public.cm_attendances
    primary_key: id
    description: |
      Per-session attendance record. The `attendance` column is text-categorical.
    card_template: "Attendance on {{ date }} marked {{ attendance }}"
    natural_keys: [enrollment_id, date]
edges:
  - name: ENROLLED_IN
    from_entity: Person
    to_entity: Batch
    via_table: public.cm_enrollments
    from_column: candidate_id
    to_column: batch_id
    description: A person enrolled in a training batch.
""")
            ents, edges = load(p)
            self.assertEqual(len(ents), 1)
            e = ents[0]
            self.assertEqual(e.name, "Attendance")
            self.assertEqual(e.snake, "attendance")
            self.assertIn("text-categorical", e.description)
            self.assertEqual(e.natural_keys, ["enrollment_id", "date"])
            self.assertEqual(len(edges), 1)
            self.assertEqual(edges[0].name, "ENROLLED_IN")
            self.assertEqual(edges[0].from_entity, "Person")
            self.assertEqual(edges[0].from_column, "candidate_id")

    def test_skips_entities_missing_required_fields(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _write(tmp, "ontology.yaml", """
entities:
  - source_table: public.foo
    # no `name` — should be skipped
  - name: GoodOne
    source_table: public.good
""")
            ents, _ = load(p)
            self.assertEqual(len(ents), 1)
            self.assertEqual(ents[0].name, "GoodOne")

    def test_empty_document_returns_empty(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            p = _write(tmp, "ontology.yaml", "")
            ents, edges = load(p)
            self.assertEqual(ents, [])
            self.assertEqual(edges, [])


class ProfileLookup(unittest.TestCase):
    def test_entity_meta_by_snake_returns_matching_entity(self):
        prof = Profile(
            db_name="x",
            entity_meta=[
                EntityMeta(name="Person", snake="person", source_table="public.profiles"),
                EntityMeta(name="Batch",  snake="batch",  source_table="public.cm_batches"),
            ],
        )
        self.assertEqual(prof.entity_meta_by_snake("person").name, "Person")
        self.assertEqual(prof.entity_meta_by_snake("batch").name, "Batch")
        self.assertIsNone(prof.entity_meta_by_snake("missing"))

    def test_edges_from_snake_filters_by_from_entity(self):
        prof = Profile(
            db_name="x",
            edge_meta=[
                EdgeMeta(name="ENROLLED_IN", from_entity="Person", to_entity="Batch"),
                EdgeMeta(name="LIVES_AT",    from_entity="Person", to_entity="Address"),
                EdgeMeta(name="TRAINED_BY",  from_entity="Batch",  to_entity="Trainer"),
            ],
        )
        person_edges = prof.edges_from_snake("person")
        self.assertEqual({e.name for e in person_edges}, {"ENROLLED_IN", "LIVES_AT"})
        batch_edges = prof.edges_from_snake("batch")
        self.assertEqual({e.name for e in batch_edges}, {"TRAINED_BY"})


class ProfileDefaultsBackwardsCompat(unittest.TestCase):
    def test_old_callers_constructing_Profile_without_meta_fields_still_work(self):
        # Ensures existing test_pseudo / test_postgres callers aren't broken.
        p = Profile(db_name="x", source_schema="public", n_tables=0, tables=[])
        self.assertEqual(p.entity_meta, [])
        self.assertEqual(p.edge_meta, [])


if __name__ == "__main__":
    unittest.main()
