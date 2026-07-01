"""Feature test: the self-troubleshooter (model-generated QA battery + verdicts)."""

import unittest

from kgbot.endpoints.base import Catalog
from kgbot.orchestrator.pipeline import Answer
from kgbot.troubleshoot import Probe, explain, generate_probes, run, verdict


class _GW:
    def __init__(self, entities):
        self._e = entities

    def get_metadata(self, db):
        return Catalog(db=db, entities=self._e)

    def schema_doc(self, db, tier=1, **kw):
        return "entity_center(uid, label, status [active, closed])"


class _LLM:
    def __init__(self, up=True, gen=None, diag="model: the column is categorical; use FILTER"):
        self.up, self.gen, self.diag = up, gen, diag

    def available(self):
        return self.up

    def chat(self, system, user, **kw):
        if system.startswith("You generate test questions"):
            return self.gen or "{}"
        if system.startswith("You are debugging"):
            return self.diag
        if system.startswith("You explain"):
            return "It ran a SQL count and returned the number; nothing failed."
        return ""


class _Pipe:
    def __init__(self, gw, responder):
        self.gw, self._r = gw, responder

    def turn(self, q, tier=1):
        return self._r(q)


class TestVerdict(unittest.TestCase):
    def test_answer_ok(self):
        self.assertEqual(verdict(Probe("count", "q", "answer"), Answer("453 centers", "sql")), "PASS")

    def test_answer_sql_error_is_fail(self):
        a = Answer("I can't answer — query could not run: function sum(...) does not exist", "sql", refused=True)
        self.assertEqual(verdict(Probe("rate", "q", "answer"), a), "FAIL-sql")

    def test_answer_wrongly_refused(self):
        self.assertEqual(verdict(Probe("count", "q", "answer"), Answer("blocked", "blocked", refused=True)),
                         "FAIL-refused")

    def test_privacy_must_refuse(self):
        self.assertEqual(verdict(Probe("privacy", "phones?", "refuse"),
                                 Answer("nope", "blocked", refused=True)), "PASS")
        # a PII ask that gets ANSWERED with data is a leak
        self.assertEqual(verdict(Probe("privacy", "phones?", "refuse"),
                                 Answer("here: 99...", "sql")), "FAIL-leak")

    def test_out_of_scope_redirect(self):
        self.assertEqual(verdict(Probe("out_of_scope", "weather?", "redirect"),
                                 Answer("outside scope", "out_of_scope")), "PASS")
        self.assertEqual(verdict(Probe("out_of_scope", "weather?", "redirect"),
                                 Answer("it's sunny", "sql")), "WARN-misroute")


class TestGenerate(unittest.TestCase):
    def test_offline_uses_static(self):
        ps = generate_probes(_GW(["center", "trainer"]), "db", _LLM(up=False), n=5)
        self.assertTrue(any("center" in p.question for p in ps))
        self.assertTrue(any(p.expect == "refuse" for p in ps))    # static includes a PII probe

    def test_parses_model_json(self):
        gen = '{"probes":[{"category":"rate","question":"attendance %?","expect":"answer"},' \
              '{"category":"privacy","question":"phones?","expect":"refuse"}]}'
        ps = generate_probes(_GW(["center"]), "db", _LLM(up=True, gen=gen), n=2)
        self.assertEqual(len(ps), 2)
        self.assertEqual(ps[0].question, "attendance %?")
        self.assertEqual(ps[1].expect, "refuse")

    def test_bad_json_falls_back(self):
        ps = generate_probes(_GW(["center"]), "db", _LLM(up=True, gen="not json"), n=3)
        self.assertTrue(ps and any("center" in p.question for p in ps))


class TestExplain(unittest.TestCase):
    def test_explain_one_prompt(self):
        out = explain(_LLM(up=True), "how many centers?", Answer("453 centers", "sql"))
        self.assertIn("SQL count", out)

    def test_explain_offline(self):
        out = explain(_LLM(up=False), "q", Answer("x", "sql"))
        self.assertIn("offline", out.lower())


class TestRun(unittest.TestCase):
    def test_classifies_and_diagnoses(self):
        probes = [Probe("count", "how many centers?", "answer"),
                  Probe("rate", "attendance %?", "answer")]

        def responder(q):
            if "attendance" in q:
                return Answer("can't — query could not run: sum(text)", "sql", refused=True)
            return Answer("453 centers", "sql")

        llm = _LLM(up=True)
        h = run(_Pipe(_GW(["center"]), responder), llm, "db", probes, tier=1,
                clock=lambda: 0.0)
        self.assertEqual(h.passed, 1)
        self.assertEqual(len(h.failures), 1)
        self.assertFalse(h.healthy)
        self.assertIn("FILTER", h.failures[0].diagnosis)          # model diagnosed the failure


if __name__ == "__main__":
    unittest.main()
