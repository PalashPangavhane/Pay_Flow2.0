"""Overlapping-table family detection (same facts, different grain/export)."""
from kgbot.orchestrator.context_builder import _overlap_families

STRUCT = ["uid", "label", "source_pk"]


def test_duplicate_fact_exports_grouped():
    # two near-identical BI exports sharing many dimension keys -> one family
    shared = ["project_id", "funder_id", "category_id", "employee_id",
              "region", "financial_year", "budget", "actuals"]
    cat = {
        "entity_fact_a": STRUCT + shared,
        "entity_fact_b": STRUCT + shared + ["extra_note"],
        "entity_project": STRUCT + ["project_id", "project_name"],
        "entity_funder": STRUCT + ["funder_id", "funder_name"],
        "entity_category": STRUCT + ["category_id", "category_name"],
        "entity_employee": STRUCT + ["employee_id"],
        "entity_vendor": STRUCT + ["vendor_code", "vendor_name"],
        "entity_invoice": STRUCT + ["invoice_id"],
    }
    fams = _overlap_families(sorted(cat), cat, set())
    assert fams == [["entity_fact_a", "entity_fact_b"]]


def test_sibling_relational_tables_not_grouped():
    # person vs employer share only boilerplate + ubiquitous tenant key
    common = ["id", "name", "address", "status", "site_id", "created_at", "updated_at"]
    cat = {
        "entity_person": STRUCT + common + ["dob", "gender", "candidate_id"],
        "entity_employer": STRUCT + common + ["sector", "placement_group_id"],
        # site_id everywhere -> ubiquitous -> not discriminative
        "entity_center": STRUCT + ["id", "name", "site_id", "code"],
        "entity_batch": STRUCT + ["id", "name", "site_id", "center_id"],
    }
    assert _overlap_families(sorted(cat), cat, set()) == []
