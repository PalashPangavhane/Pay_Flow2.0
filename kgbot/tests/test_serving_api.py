"""HTTP API guard tests — auth, tier capping, unknown-db, discovery safety.

These do NOT hit the LLM: we stub the gateway map and turn() so the tests are
fast and deterministic. They lock the SECURITY-critical behaviour: no key → 401,
client cannot exceed the server's max tier, unknown db → 404, unauthenticated
/health is safe.
"""
import os
import unittest

os.environ.setdefault("KGBOT_API_KEY", "test-key")
os.environ.setdefault("KGBOT_API_TIER", "2")

from fastapi.testclient import TestClient
from kgbot.serving import api


class TestApi(unittest.TestCase):
    def setUp(self):
        # capture the tier turn() is actually called with, and avoid the LLM
        self.calls = []

        class _Ans:
            text = "stub answer"; refused = False; reason = ""; shape = "x"; steps = 1

        def fake_turn(question, *, db, tier, gateway, llm, memory, **kw):
            self.calls.append({"db": db, "tier": tier, "q": question})
            return _Ans()

        self._orig_turn = api.run_turn
        self._orig_gw = api._gateways
        api.run_turn = fake_turn
        api._gateways = {"mydb": object(), "finance": object()}
        self.c = TestClient(api.app)

    def tearDown(self):
        api.run_turn = self._orig_turn
        api._gateways = self._orig_gw

    def test_health_no_auth(self):
        r = self.c.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ok"])

    def test_chat_requires_key(self):
        r = self.c.post("/chat", json={"db": "finance", "question": "x"})
        self.assertEqual(r.status_code, 401)

    def test_chat_with_key(self):
        r = self.c.post("/chat", json={"db": "finance", "question": "total budget"},
                        headers={"X-API-Key": "test-key"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["answer"], "stub answer")
        self.assertEqual(self.calls[-1]["tier"], 2)        # server max applied

    def test_bearer_auth_works(self):
        r = self.c.post("/chat", json={"db": "finance", "question": "x"},
                        headers={"Authorization": "Bearer test-key"})
        self.assertEqual(r.status_code, 200)

    def test_client_cannot_exceed_server_tier(self):
        # client asks tier 5 → capped to server max (2); asking 0 is honoured
        self.c.post("/chat", json={"db": "finance", "question": "x", "tier": 5},
                    headers={"X-API-Key": "test-key"})
        self.assertEqual(self.calls[-1]["tier"], 2)
        self.c.post("/chat", json={"db": "finance", "question": "x", "tier": 0},
                    headers={"X-API-Key": "test-key"})
        self.assertEqual(self.calls[-1]["tier"], 0)

    def test_unknown_db_404(self):
        r = self.c.post("/chat", json={"db": "nope", "question": "x"},
                        headers={"X-API-Key": "test-key"})
        self.assertEqual(r.status_code, 404)
