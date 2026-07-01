"""Unit tests for the lexical/vector/hybrid card-search dispatch + RRF fusion +
graceful fallback, and the query-embedding helpers. No DB or embedder needed —
the two search primitives are stubbed so we test the pure routing/fusion logic."""
from __future__ import annotations

import unittest

from kgbot.embeddings import prep, vec_literal
from kgbot.endpoints.base import Card
from kgbot.endpoints.postgres import PostgresEndpoints


def _card(uid, rank=1.0):
    return Card(db="d", uid=uid, label=uid, text=f"text {uid}", rank=rank)


def _ep(lex=None, vec=None):
    """A PostgresEndpoints with the two primitives stubbed (no DB)."""
    ep = PostgresEndpoints.__new__(PostgresEndpoints)
    ep.search_semantic = lambda db, text, k=8, *, tier=1: list(lex or [])[:k]
    ep.search_vector = lambda db, qv, k=8, *, tier=1: list(vec or [])[:k]
    return ep


class TestDispatch(unittest.TestCase):
    def test_lexical_mode_never_uses_vector(self):
        ep = _ep(lex=[_card("A")], vec=[_card("Z")])
        out = ep.search_cards("d", "q", "[0.1]", mode="lexical")
        self.assertEqual([c.uid for c in out], ["A"])

    def test_no_query_vec_falls_back_to_lexical(self):
        ep = _ep(lex=[_card("A")], vec=[_card("Z")])
        out = ep.search_cards("d", "q", None, mode="hybrid")
        self.assertEqual([c.uid for c in out], ["A"])

    def test_vector_mode_uses_vector(self):
        ep = _ep(lex=[_card("A")], vec=[_card("V")])
        out = ep.search_cards("d", "q", "[0.1]", mode="vector")
        self.assertEqual([c.uid for c in out], ["V"])

    def test_vector_mode_falls_back_when_no_embeddings(self):
        # search_vector returns [] when a KG isn't embedded → lexical
        ep = _ep(lex=[_card("A")], vec=[])
        out = ep.search_cards("d", "q", "[0.1]", mode="vector")
        self.assertEqual([c.uid for c in out], ["A"])

    def test_hybrid_falls_back_when_no_embeddings(self):
        ep = _ep(lex=[_card("A"), _card("B")], vec=[])
        out = ep.search_cards("d", "q", "[0.1]", mode="hybrid")
        self.assertEqual([c.uid for c in out], ["A", "B"])

    def test_hybrid_rrf_rewards_agreement(self):
        # C appears in BOTH lists (rank2 lexical, rank0 vector) → should win;
        # A is rank0 lexical only, V is rank2 vector only.
        lex = [_card("A"), _card("B"), _card("C")]
        vec = [_card("C"), _card("D"), _card("V")]
        ep = _ep(lex=lex, vec=vec)
        out = ep.search_cards("d", "q", "[0.1]", k=3, mode="hybrid")
        self.assertEqual(out[0].uid, "C")          # agreement ranks first
        self.assertEqual(len(out), 3)

    def test_hybrid_dedups_uids(self):
        lex = [_card("A"), _card("B")]
        vec = [_card("A"), _card("B")]
        ep = _ep(lex=lex, vec=vec)
        out = ep.search_cards("d", "q", "[0.1]", k=8, mode="hybrid")
        self.assertEqual(sorted(c.uid for c in out), ["A", "B"])  # no duplicate A/B


class TestEmbedHelpers(unittest.TestCase):
    def test_prep_substitutes_mask(self):
        # the bge-m3 NaN trigger: ••• must become a real token, not an empty gap
        self.assertIn("[redacted]", prep("pays ••• monthly"))
        self.assertNotIn("•", prep("a • b ••• c"))

    def test_prep_never_empty(self):
        self.assertTrue(prep("").strip() == "" or prep("") == " ")
        self.assertEqual(prep(None), " ")

    def test_vec_literal_format(self):
        self.assertEqual(vec_literal([0.1, -0.2, 0.3]), "[0.100000,-0.200000,0.300000]")


if __name__ == "__main__":
    unittest.main()
