"""kgbot side: the CODE GLOSSARY renders into the schema doc so the model expands
codes (South Region), and only in-scope concepts show."""
import unittest
from kgbot.orchestrator.context_builder import render_scoped_schema_doc, full_kg_scope

CAT = {
    "entity_budget_vs_actual": ["uid", "label", "region", "actual_total"],
    "entity_item": ["uid", "label", "region_fd", "region"],
}
GLOSS = {
    "region": {
        "columns": ["BudgetVsActual.region", "Item.region_fd"],
        "codes": {
            "SR": {"label": "South Region", "confidence": 0.95, "basis": "southern states"},
            "NR": {"label": "North Region", "confidence": 0.9, "basis": "northern states"},
        },
    },
}


class TestGlossaryRender(unittest.TestCase):
    def _doc(self, gloss=GLOSS, cat=CAT):
        return render_scoped_schema_doc(full_kg_scope(cat), catalog=cat, banned=set(),
                                        entity_descriptions={}, entity_dossiers={},
                                        graph_paths=[], code_glossary=gloss, db_name="finance")

    def test_glossary_section_present(self):
        d = self._doc()
        self.assertIn("CODE GLOSSARY", d)
        self.assertIn("SR=South Region", d)
        self.assertIn("NR=North Region", d)

    def test_no_glossary_no_section(self):
        self.assertNotIn("CODE GLOSSARY", self._doc(gloss={}))

    def test_out_of_scope_concept_hidden(self):
        # a concept whose columns aren't in this catalog must not render
        g = {"funding": {"columns": ["Grant.fund_code"],
                         "codes": {"FC": {"label": "Foreign Contribution"}}}}
        self.assertNotIn("CODE GLOSSARY", self._doc(gloss=g))
