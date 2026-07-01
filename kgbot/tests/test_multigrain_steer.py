"""Multi-grain dimension steer (Tier 1) in render_scoped_schema_doc: a
`<name>_canonical` column (added by the ingestion `conform` step) means this entity
holds many rows per real-world thing — the same company under many ids AND spelling
variants. The schema doc must tell the model to GROUP BY the canonical key for a
per-entity total, else it scatters one company across dozens of buckets. Data-agnostic
— keyed only off the `_canonical` suffix, no domain knowledge."""
import unittest

from kgbot.orchestrator.context_builder import full_kg_scope, render_scoped_schema_doc


def _doc(cat):
    return render_scoped_schema_doc(full_kg_scope(cat), catalog=cat, banned=set(), db_name="x")


class TestMultigrainSteer(unittest.TestCase):

    def test_note_when_canonical_column_present(self):
        cat = {"entity_employer": ["uid", "label", "id", "name", "sector", "name_canonical"]}
        doc = _doc(cat)
        self.assertIn("multi-grain", doc)
        self.assertIn("GROUP BY name_canonical", doc)     # the conformed key
        self.assertIn("MIN(name)", doc)                    # display-label trick
        self.assertIn("employer", doc.lower())             # entity named in the steer

    def test_no_note_without_canonical_column(self):
        # a normal dimension (no _canonical) must not get the steer
        cat = {"entity_employer": ["uid", "label", "id", "name", "sector"]}
        self.assertNotIn("multi-grain", _doc(cat))

    def test_canonical_suffix_drives_base_name(self):
        # the steer points at the right base column even when it isn't `name`
        cat = {"entity_ledger": ["uid", "label", "id", "label_t1", "label_t1_canonical"]}
        doc = _doc(cat)
        self.assertIn("GROUP BY label_t1_canonical", doc)
        self.assertIn("MIN(label_t1)", doc)


if __name__ == "__main__":
    unittest.main()
