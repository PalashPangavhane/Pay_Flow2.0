"""Array-aware join keys + schema-doc annotation: a denormalized multi-valued FK
(e.g. trainer.center_id = int[]) must join with `parent.id = ANY(child.col)`, not
a scalar `=` that errors. Data-agnostic — keyed off the column TYPE + conventions."""
import unittest
from kgbot.orchestrator.context_builder import (
    build_adjacency_join_keys, render_scoped_schema_doc, full_kg_scope)

CAT = {
    "entity_trainer": ["uid", "label", "id", "name", "center_id", "course_ids"],
    "entity_center": ["uid", "label", "id", "name"],
    "entity_course": ["uid", "label", "id", "name"],
    "entity_enrollment": ["uid", "label", "id", "batch_id"],
    "entity_batch": ["uid", "label", "id", "name"],
}
ARR = {"entity_trainer": {"center_id": "int[]", "course_ids": "int[]"}}


class TestArrayJoinKeys(unittest.TestCase):
    def test_array_fk_uses_any(self):
        out = build_adjacency_join_keys(["Trainer", "Center"], {}, CAT, array_cols=ARR)
        self.assertEqual(len(out), 1)
        _, _, clause = out[0]
        self.assertEqual(clause, "entity_center.id = ANY(entity_trainer.center_id)")

    def test_plural_ids_array_fk(self):
        out = build_adjacency_join_keys(["Trainer", "Course"], {}, CAT, array_cols=ARR)
        self.assertEqual(out[0][2], "entity_course.id = ANY(entity_trainer.course_ids)")

    def test_scalar_fk_unchanged_when_not_array(self):
        # batch_id is a scalar FK (not in array_cols) → plain equality, as before.
        out = build_adjacency_join_keys(["Batch", "Enrollment"], {}, CAT, array_cols=ARR)
        self.assertEqual(out[0][2], "entity_enrollment.batch_id = entity_batch.id")

    def test_no_array_meta_falls_back_to_scalar(self):
        # Without array metadata we can't know it's an array → scalar form (old behavior).
        out = build_adjacency_join_keys(["Trainer", "Center"], {}, CAT)
        self.assertEqual(out[0][2], "entity_trainer.center_id = entity_center.id")


class TestArrayAnnotation(unittest.TestCase):
    def test_schema_doc_flags_array_with_any(self):
        scope = full_kg_scope(CAT)
        doc = render_scoped_schema_doc(scope, catalog=CAT, banned=set(),
                                       array_cols=ARR, db_name="x")
        self.assertIn("ANY(center_id)", doc)
        self.assertIn("int[]", doc)


if __name__ == "__main__":
    unittest.main()
