"""Feature test: categorical value-hints in schema_doc (grounding for text-to-SQL).

Security-critical assertions: banned/PII columns are NEVER probed or shown,
high-cardinality columns reveal no values, and the probe is tenant/soft-delete
scoped. The probe is now ONE batched scan per table (not per column).
"""

import re
import unittest

from kgbot.endpoints.base import Catalog, Result
from kgbot.gateway.manifest import Manifest
from kgbot.gateway.proxy import GuardedGateway

KEY = "k"


class _Ep:
    """Stub endpoint: answers the batched per-table probe and records it.
    `distinct[(table,col)]` is a list of values | 'highcard' | 'fail'."""
    def __init__(self, distinct, catalog=None):
        self.distinct = distinct
        self.probes = []          # list of (table, (col, col, ...))
        self.seen_sql = []
        self._catalog = catalog or {
            "entity_attendance": ["uid", "label", "attendance", "father_name", "status", "notes"]}

    def column_catalog(self, db):
        return self._catalog

    def query_sql(self, db, sql):
        self.seen_sql.append(sql)
        m = re.search(r'SELECT (.+?) FROM "(\w+)"', sql, re.S)
        cols = re.findall(r'"(\w+)"', m.group(1))
        table = m.group(2)
        self.probes.append((table, tuple(cols)))
        per_col = []
        for c in cols:
            d = self.distinct.get((table, c))
            if d == "fail":
                return Result(refused=True, refused_kind="execution", reason="query could not run: boom")
            per_col.append([f"v{i}" for i in range(15)] if d == "highcard" else list(d or []))
        n = max((len(p) for p in per_col), default=0)
        rows = [tuple(p[r % len(p)] if p else None for p in per_col) for r in range(n)]
        return Result(columns=cols, rows=rows)

    def get_metadata(self, db):
        return Catalog(db=db, entities=["attendance"])


def _gw(ep, filter_inject=None):
    m = Manifest(db="x", schema="akg_x", tunnels=["sql", "metadata", "freshness"],
                 banned={"0": ["father_name"], "1": ["father_name"], "2": []},
                 filter_inject=filter_inject or {}).sign(KEY)
    return GuardedGateway(ep, m, KEY)


def _probed_cols(ep):
    return {c for _, cols in ep.probes for c in cols}


class TestValueHints(unittest.TestCase):
    def test_shows_categorical_values(self):
        ep = _Ep({("entity_attendance", "attendance"): ["Present", "Absent"],
                  ("entity_attendance", "status"): ["active", "closed"]})
        doc = _gw(ep).schema_doc("x", tier=1)
        self.assertIn("attendance [Present, Absent]", doc)
        self.assertIn("status [active, closed]", doc)

    def test_banned_column_never_probed_or_shown(self):
        ep = _Ep({("entity_attendance", "attendance"): ["Present", "Absent"]})
        doc = _gw(ep).schema_doc("x", tier=1)
        self.assertNotIn("father_name", doc)                  # banned -> not rendered
        self.assertNotIn("father_name", _probed_cols(ep))     # and NEVER probed

    def test_one_query_per_table(self):
        ep = _Ep({("entity_attendance", "attendance"): ["Present", "Absent"],
                  ("entity_attendance", "status"): ["active", "closed"]})
        _gw(ep).schema_doc("x", tier=1)
        self.assertEqual(len(ep.probes), 1)                   # batched, not per-column
        self.assertEqual(ep.probes[0][1], ("attendance", "status"))

    def test_high_cardinality_shows_no_values(self):
        ep = _Ep({("entity_attendance", "attendance"): "highcard",
                  ("entity_attendance", "status"): "highcard"})
        doc = _gw(ep).schema_doc("x", tier=1)
        self.assertNotIn("attendance [", doc)                 # no value list
        self.assertIn("attendance", doc)                      # column still present

    def test_probe_failure_is_silent(self):
        ep = _Ep({("entity_attendance", "attendance"): "fail"})
        doc = _gw(ep).schema_doc("x", tier=1)                  # must not raise
        self.assertNotIn("attendance [", doc)

    def test_non_categorical_columns_not_probed(self):
        ep = _Ep({})
        _gw(ep).schema_doc("x", tier=1)
        probed = _probed_cols(ep)
        self.assertNotIn("notes", probed)
        self.assertNotIn("uid", probed)

    def test_cardinality_catches_oddly_named_column(self):
        # 'outcome' would NOT match a name heuristic, but it's low-cardinality
        # text -> the cardinality-based probe still grounds it.
        cat = {"entity_case": ["uid", "label", "outcome", "blob_id"]}
        ep = _Ep({("entity_case", "outcome"): ["win", "loss", "settled"]}, catalog=cat)
        doc = _gw(ep).schema_doc("x", tier=1)
        self.assertIn("outcome [win, loss, settled]", doc)
        self.assertNotIn("blob_id", _probed_cols(ep))            # *_id skipped

    def test_free_text_column_not_hinted(self):
        cat = {"entity_case": ["uid", "label", "summary_text"]}
        long = "a very long free-text value well beyond the maxlen cutoff here"
        ep = _Ep({("entity_case", "summary_text"): [long, long + "x"]}, catalog=cat)
        doc = _gw(ep).schema_doc("x", tier=1)
        self.assertNotIn("summary_text [", doc)                  # long values -> not categorical

    def test_probe_is_tenant_and_softdelete_scoped(self):
        # the probe SQL must carry the manifest's filter-inject predicates
        ep = _Ep({("entity_attendance", "attendance"): ["Present", "Absent"]})
        _gw(ep, filter_inject={"tenant_column": "org_id", "tenant_value": "7",
                               "soft_delete_column": "deleted_at"}).schema_doc("x", tier=1)
        sql = ep.seen_sql[0]
        self.assertIn('"org_id" = \'7\'', sql)
        self.assertIn('"deleted_at" IS NULL', sql)


if __name__ == "__main__":
    unittest.main()
