"""Unit tests for the denormalized-dimension steer in render_scoped_schema_doc:
a `<X>_name` column on a table whose `entity_<X>` also exists means that entity's
name is inlined (a denormalized BI fact) → tell the model to GROUP BY / filter on
it directly instead of join-hunting (and mis-naming edges). Data-agnostic."""
import unittest

from kgbot.orchestrator.context_builder import full_kg_scope, render_scoped_schema_doc


def _doc(cat):
    return render_scoped_schema_doc(full_kg_scope(cat), catalog=cat, banned=set(), db_name="x")


class TestDenormSteer(unittest.TestCase):

    def test_note_when_entity_name_is_inlined(self):
        cat = {
            "entity_bva": ["uid", "label", "funder_name", "project_name", "project_id", "budget_total"],
            "entity_funder": ["uid", "label", "name"],
            "entity_project": ["uid", "label", "name"],
        }
        doc = _doc(cat)
        self.assertIn("denormalized: funder_name, project_name", doc)
        self.assertIn("entity_{funder/project}", doc)      # which joins to avoid
        self.assertIn("GROUP BY / filter / display", doc)

    def test_no_note_on_normalized_schema(self):
        # Only FK ids inline (center_id), NOT center_name — a join IS needed for the
        # name, so no denorm steer should fire.
        cat = {
            "entity_enrollment": ["uid", "label", "center_id", "batch_id"],
            "entity_center": ["uid", "label", "name"],
            "entity_batch": ["uid", "label", "name"],
        }
        self.assertNotIn("denormalized:", _doc(cat))

    def test_entitys_own_name_column_not_flagged(self):
        # A bare `name` (the entity's own) is not `<X>_name` → must not trigger.
        cat = {"entity_funder": ["uid", "label", "name", "amount"]}
        self.assertNotIn("denormalized:", _doc(cat))

    def test_xname_without_matching_entity_not_flagged(self):
        # `b_name` has no `entity_b` → it's not a denormalized entity reference.
        cat = {"entity_bva": ["uid", "label", "b_name", "amount"]}
        self.assertNotIn("denormalized:", _doc(cat))


if __name__ == "__main__":
    unittest.main()
