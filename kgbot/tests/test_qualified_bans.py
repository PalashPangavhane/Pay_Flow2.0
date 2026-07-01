"""Table-qualified PII bans: a qualified ban (entity_person.name) blocks only its
table, so an innocuous same-named column elsewhere (entity_center.name) is allowed
— fixing the bare-name over-block — while real PII stays banned. Bare bans
(aadhaar) still hit on every table."""
import unittest
from kgbot.gateway.guards import guard
from kgbot.gateway.manifest import Manifest


def _g(sql, *, qualified=(), bare=()):
    return guard(sql, banned_columns=bare, banned_qualified=qualified)


class TestQualifiedGuard(unittest.TestCase):
    QUAL = ["entity_person.name"]

    def test_person_name_blocked(self):
        r = _g("SELECT p.name FROM entity_person p", qualified=self.QUAL)
        self.assertFalse(r.ok)
        self.assertIn("entity_person.name", r.blocked)

    def test_center_name_allowed(self):
        # Same column name, different table — must NOT be blocked (the over-block fix).
        r = _g("SELECT c.name FROM entity_center c", qualified=self.QUAL)
        self.assertTrue(r.ok, r.reason)

    def test_unqualified_single_table_resolves(self):
        # No alias, one table → resolves exactly: person blocked, center allowed.
        self.assertFalse(_g("SELECT name FROM entity_person", qualified=self.QUAL).ok)
        self.assertTrue(_g("SELECT name FROM entity_center", qualified=self.QUAL).ok)

    def test_ambiguous_unqualified_multitable_fails_safe(self):
        # `name` unqualified across a join touching the banned table → block (safe).
        r = _g("SELECT name FROM entity_person p JOIN entity_center c ON c.id=p.center_id",
               qualified=self.QUAL)
        self.assertFalse(r.ok)

    def test_qualified_in_where_blocked(self):
        r = _g("SELECT p.id FROM entity_person p WHERE p.name = 'x'", qualified=self.QUAL)
        self.assertFalse(r.ok)

    def test_bare_ban_hits_every_table(self):
        self.assertFalse(_g("SELECT c.aadhaar FROM entity_center c", bare=["aadhaar"]).ok)


class TestRecompileSplit(unittest.TestCase):
    def test_qualified_vs_bare_split_and_tiering(self):
        m = Manifest(db="x", pii_policy={
            "entity_person.name": {"min_tier": 1},   # qualified, staff+
            "aadhaar": {"min_tier": 2},              # bare, admin only
        })
        m.recompile_banned()
        self.assertIn("aadhaar", m.banned["0"])
        self.assertIn("aadhaar", m.banned["1"])
        self.assertNotIn("aadhaar", m.banned["2"])
        self.assertIn("entity_person.name", m.banned_qualified["0"])
        self.assertNotIn("entity_person.name", m.banned_qualified["1"])  # visible at staff+
        self.assertNotIn("entity_person.name", m.banned["0"])            # not in the bare list

    def test_no_qualified_keeps_dict_empty_for_sig_stability(self):
        m = Manifest(db="x", pii_policy={"aadhaar": {"min_tier": 2}})
        m.recompile_banned()
        self.assertEqual(m.banned_qualified, {})        # so _body drops it

    def test_signature_stable_when_no_qualified_bans(self):
        # A bare-only manifest signs/verifies exactly as before the field existed.
        m = Manifest(db="x", schema="akg_x", pii_policy={"aadhaar": {"min_tier": 2}})
        m.recompile_banned().sign("k")
        self.assertTrue(m.verify("k"))

    def test_signature_covers_qualified_when_present(self):
        m = Manifest(db="x", pii_policy={"entity_person.name": {"min_tier": 2}})
        m.recompile_banned().sign("k")
        self.assertTrue(m.verify("k"))
        m.banned_qualified["0"].append("entity_center.name")   # tamper
        self.assertFalse(m.verify("k"))


if __name__ == "__main__":
    unittest.main()


class TestPhantomPrune(unittest.TestCase):
    def test_prunes_only_with_groundtruth_and_keeps_real(self):
        from kgbot.guardrail_gen.approve import prune_phantom_bans
        m = Manifest(db="x", pii_policy={
            "score_value": {"min_tier": 2},          # phantom
            "entity_person.name": {"min_tier": 1},   # real (qualified)
            "salary": {"min_tier": 2},               # real
        })
        dropped = prune_phantom_bans(m, known_columns={"name", "salary", "id"})
        self.assertEqual(dropped, ["score_value"])
        self.assertIn("entity_person.name", m.pii_policy)
        self.assertIn("salary", m.pii_policy)

    def test_no_groundtruth_prunes_nothing(self):
        from kgbot.guardrail_gen.approve import prune_phantom_bans
        m = Manifest(db="x", pii_policy={"score_value": {"min_tier": 2}})
        self.assertEqual(prune_phantom_bans(m, None), [])   # never drop a real ban blind
        self.assertIn("score_value", m.pii_policy)


class TestRenderQualified(unittest.TestCase):
    def test_qualified_col_hidden_only_on_its_table(self):
        from kgbot.orchestrator.context_builder import full_kg_scope, render_scoped_schema_doc
        cat = {"entity_person": ["uid", "label", "name", "status"],
               "entity_center": ["uid", "label", "name", "city"]}
        scope = full_kg_scope(cat)
        doc = render_scoped_schema_doc(scope, catalog=cat, banned=set(),
                                       banned_qualified={"entity_person.name"}, db_name="x")
        # person.name hidden; center.name shown
        self.assertNotIn("entity_person(uid, label, name", doc)
        self.assertIn("entity_center(uid, label, name", doc)
