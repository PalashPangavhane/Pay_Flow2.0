"""Nemotron-drafted PII policy (with regex fallback + safety net)."""
import types
import unittest

from kgbot.guardrail_gen.derive import derive, _llm_draft_policy, _parse_json


def _col(name, type="text", samples=None, pii=None):
    return types.SimpleNamespace(name=name, type=type, sample_values=samples or [], pii=pii)


def _tbl(name, cols):
    return types.SimpleNamespace(name=name, table=name.split(".")[-1], columns=cols)


def _profile(*tbls):
    return types.SimpleNamespace(db_name="t", source_schema="public", tables=list(tbls))


class FakeLLM:
    def __init__(self, reply, up=True):
        self.reply, self.up = reply, up

    def available(self):
        return self.up

    def chat(self, system, user, **kw):
        return self.reply


class TestParse(unittest.TestCase):
    def test_extracts_json_from_prose_and_fences(self):
        self.assertEqual(_parse_json('here:\n```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(_parse_json('<think>hmm</think> {"x": {"min_tier": 2}}')["x"]["min_tier"], 2)
        self.assertIsNone(_parse_json("no json here"))


class TestDraft(unittest.TestCase):
    def test_llm_draft_builds_policy(self):
        reply = ('{"employee_name": {"min_tier": 1, "kind": "name", "why": "person"},'
                 ' "funder_name": {"min_tier": 0, "kind": "org", "why": "org name"}}')
        prof = _profile(_tbl("public.f", [_col("employee_name"), _col("funder_name")]))
        pol, ev = _llm_draft_policy(prof, FakeLLM(reply))
        self.assertEqual(pol["employee_name"]["min_tier"], 1)
        self.assertEqual(pol["funder_name"]["min_tier"], 0)
        self.assertEqual(ev["employee_name"]["source"], "nemotron")

    def test_derive_uses_llm_when_given(self):
        reply = '{"x": {"min_tier": 2, "why": "secret"}}'
        m = derive(_profile(_tbl("public.t", [_col("x")])), llm=FakeLLM(reply))
        self.assertEqual(m.pii_policy["x"]["min_tier"], 2)
        self.assertIn("x", m.banned["0"])              # compiled into banned

    def test_derive_falls_back_to_regex_when_no_llm(self):
        # email is a direct identifier → regex draft restricts it
        m = derive(_profile(_tbl("public.t", [_col("email")])), llm=None)
        self.assertIn("email", m.pii_policy)

    def test_derive_falls_back_when_llm_returns_garbage(self):
        m = derive(_profile(_tbl("public.t", [_col("email")])), llm=FakeLLM("not json"))
        self.assertIn("email", m.pii_policy)           # regex fallback kicked in

    def test_safety_net_direct_id_never_public(self):
        # the LLM wrongly marks aadhaar public; the safety net forces it to admin-only
        m = derive(_profile(_tbl("public.t", [_col("aadhaar")])),
                   llm=FakeLLM('{"aadhaar": {"min_tier": 0, "why": "oops"}}'))
        self.assertEqual(m.pii_policy["aadhaar"]["min_tier"], 2)


if __name__ == "__main__":
    unittest.main()
