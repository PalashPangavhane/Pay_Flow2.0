"""Tests for the deterministic 'list all X' enumeration path."""
import unittest

from kgbot.orchestrator import list_all as L


_CATALOG = {
    "entity_funder": ["uid", "label", "source_pk", "id", "scheme", "type",
                      "category", "organization", "created_at", "updated_at"],
    "entity_center": ["uid", "label", "source_pk", "id", "name", "code",
                      "status", "site_id", "manager_id", "created_at"],
    "entity_batch_session": ["uid", "label", "source_pk", "id", "name",
                             "batch_id", "date", "status", "created_at"],
}


class TestResolve(unittest.TestCase):
    def test_list_all_funders(self):
        self.assertEqual(L.resolve_entity("list all the funders and their role", _CATALOG),
                         "entity_funder")

    def test_british_centres(self):
        self.assertEqual(L.resolve_entity("show all the centres and their status", _CATALOG),
                         "entity_center")

    def test_multiword_entity(self):
        self.assertEqual(L.resolve_entity("list every batch session", _CATALOG),
                         "entity_batch_session")

    def test_count_question_not_triggered(self):
        self.assertIsNone(L.resolve_entity("how many funders are there?", _CATALOG))

    def test_offtopic_not_triggered(self):
        self.assertIsNone(L.resolve_entity("what's the weather like", _CATALOG))

    def test_ranked_aggregation_not_triggered(self):
        # "list/show the ... X" but with ranking/aggregation cues → defer to LLM,
        # NOT a full enumeration.
        for q in ("give the list of the top 5 funders with the amount",
                  "list the funders with the highest spend",
                  "show all funders by total actuals",
                  "list the 3 biggest centres"):
            self.assertIsNone(L.resolve_entity(q, _CATALOG), q)


class TestDescriptiveCols(unittest.TestCase):
    def test_excludes_ids_audit_keeps_descriptive(self):
        cols = L._descriptive_cols("entity_funder", _CATALOG, banned=set())
        self.assertEqual(cols[0], "label")            # label first
        self.assertIn("type", cols)
        self.assertIn("category", cols)
        for bad in ("uid", "source_pk", "id", "created_at", "updated_at"):
            self.assertNotIn(bad, cols)

    def test_excludes_fk_and_banned(self):
        cols = L._descriptive_cols("entity_center", _CATALOG, banned={"manager_id"})
        self.assertNotIn("site_id", cols)             # *_id foreign key
        self.assertNotIn("manager_id", cols)          # banned
        self.assertIn("status", cols)


# ── a scripted gateway for build()/try_list_all() ──
class _Res:
    def __init__(self, rows): self.rows = rows


class _FakeGW:
    """Answers the specific SQL build() issues for a 3-row funder set."""
    FUNDERS = [  # label, scheme, type, category, organization
        ("Accenture", "Accenture", "Funder::Private", "CSR Project", None),
        ("Apollo", "Apollo", "Funder::Private", None, None),
        ("WPP", "WPP", "Funder::Private", "CSR Project", None),
    ]

    def query_sql(self, db, sql, *, tier=1):
        s = sql.lower()
        if "count(*)" in s and "group by" not in s:
            return _Res([(3,)])
        if "group by category" in s:
            return _Res([("CSR Project", 2), (None, 1)])
        if "group by type" in s:
            return _Res([("Funder::Private", 3)])
        if "group by scheme" in s:
            return _Res([("Accenture", 1), ("Apollo", 1), ("WPP", 1)])
        if "group by organization" in s:
            return _Res([(None, 3)])
        if "from entity_funder" in s:        # the full SELECT
            return _Res(list(self.FUNDERS))
        return _Res([])

    def get_freshness(self, db):
        raise RuntimeError("no freshness in test")


class TestBuildAndFormat(unittest.TestCase):
    def test_build_complete_and_drops_null_col(self):
        data = L.build(_FakeGW(), "mydb", "entity_funder", _CATALOG, set(), 1)
        self.assertEqual(data["total"], 3)
        self.assertEqual(len(data["rows"]), 3)               # ALL rows, nothing dropped
        self.assertNotIn("organization", data["cols"])       # all-null col dropped
        self.assertIn("category", data["cols"])
        # category breakdown is the real "role" answer
        self.assertEqual(dict(data["breakdowns"]["category"]),
                         {"CSR Project": 2, "(none)": 1})

    def test_format_lists_every_row(self):
        data = L.build(_FakeGW(), "mydb", "entity_funder", _CATALOG, set(), 1)
        out = L.format_answer("entity_funder", data)
        self.assertIn("All 3 funders", out)
        for name in ("Accenture", "Apollo", "WPP"):
            self.assertIn(name, out)                          # complete enumeration
        self.assertIn("**category**", out)                   # breakdown surfaced

    def test_try_list_all_end_to_end(self):
        res = L.try_list_all("list all the funders and their role",
                             _FakeGW(), "mydb", _CATALOG, set(), 1)
        self.assertIsNotNone(res)
        text, table, total = res
        self.assertEqual(table, "entity_funder")
        self.assertEqual(total, 3)
        self.assertIn("Accenture", text)


if __name__ == "__main__":
    unittest.main()
