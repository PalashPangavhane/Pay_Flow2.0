"""The LLM should be TOLD the guardrail rules so it acts on them up front instead
of fabricating around silent masking: cause-specific refusal hints, the gateway
surfacing the blocked column name, and a hidden-column marker in the schema doc."""
import unittest
from kgbot.orchestrator.turn import _refusal_hint
from kgbot.orchestrator.context_builder import full_kg_scope, render_scoped_schema_doc


class TestRefusalHint(unittest.TestCase):
    def test_kanon_hint_says_aggregate(self):
        h = _refusal_hint("REFUSED: k-anonymity: result below k=5")
        self.assertIn("K-ANON", h.upper())
        self.assertIn("aggregate", h.lower())
        self.assertNotIn("personal-identifier", h)   # not the banned-column branch

    def test_banned_hint_names_the_column(self):
        h = _refusal_hint("REFUSED: blocked: query references banned PII column(s) [entity_person.name]")
        self.assertIn("entity_person.name", h)        # the gateway-surfaced column
        self.assertIn("GROUP BY", h)

    def test_banned_hint_without_column_still_actionable(self):
        h = _refusal_hint("REFUSED: blocked: query references banned PII column(s)")
        self.assertIn("restricted", h.lower())

    def test_unknown_reason_falls_back(self):
        from kgbot.orchestrator.turn import _REFUSAL_NUDGE
        self.assertEqual(_refusal_hint("REFUSED: something odd"), _REFUSAL_NUDGE)


class TestHiddenMarker(unittest.TestCase):
    def test_restricted_columns_named_with_role_from_policy(self):
        cat = {"entity_person": ["uid", "label", "name", "phone", "status"],
               "entity_center": ["uid", "label", "name", "city"]}
        scope = full_kg_scope(cat)
        doc = render_scoped_schema_doc(
            scope, catalog=cat, banned=set(),
            banned_qualified={"entity_person.name", "entity_person.phone"},
            pii_why={"entity_person.name": "person's full name",
                     "entity_person.phone": "contact phone"},  # ingestion-authored role text
            db_name="x")
        # restricted columns are NAMED with their role, not just counted...
        self.assertIn("restricted PII", doc)
        self.assertIn("name (person's full name)", doc)
        self.assertIn("phone (contact phone)", doc)
        # ...but never appear in the selectable signature, and center (unbanned) is clean
        self.assertNotIn("entity_person(uid, label, name", doc)
        center_line = [ln for ln in doc.splitlines() if ln.strip().startswith("entity_center(")][0]
        self.assertIn("name", center_line)
        self.assertNotIn("restricted PII", center_line)

    def test_restricted_falls_back_to_bare_name_without_why(self):
        cat = {"entity_user": ["uid", "label", "email", "status"]}
        scope = full_kg_scope(cat)
        doc = render_scoped_schema_doc(scope, catalog=cat, banned={"email"},
                                       db_name="x")   # no pii_why supplied
        self.assertIn("restricted PII", doc)
        self.assertIn("email", doc)


class TestGatewaySurfacesBlocked(unittest.TestCase):
    def test_guard_reason_carries_blocked_into_proxy_reason(self):
        # The guard returns blocked=[...]; the gateway must fold it into the reason.
        from kgbot.gateway.guards import guard
        g = guard("SELECT p.name FROM entity_person p", banned_qualified=["entity_person.name"])
        self.assertFalse(g.ok)
        self.assertIn("entity_person.name", g.blocked)


if __name__ == "__main__":
    unittest.main()
