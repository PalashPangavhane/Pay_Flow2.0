"""Tests for Week 8 — ambient card pre-fetch + memory enrichment.

Covers:
  - turn._prefetch_cards gating (shape, proper-noun, tunnel, error paths)
  - prompts.system_prompt_for renders a cards section when given card_lines
  - memory.Anchor carries text; note() accepts 3- and 4-tuples; resolve()
    surfaces card text while preserving the tier invariant
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass, field

from kgbot.memory import Memory, Anchor
from kgbot.orchestrator.prompts import system_prompt_for
from kgbot.orchestrator.turn import _prefetch_cards, turn
from kgbot.orchestrator.context_builder import classify_shape


# ─── fakes ───────────────────────────────────────────────────────────────


@dataclass
class _FakeCard:
    label: str = "Center"
    text: str = "Pune Hub Training Centre, established 2018, serves west Pune."
    uid: str = "abc123def456ghi"
    rank: float = 0.8


@dataclass
class _FakeManifest:
    tunnels: list = field(default_factory=lambda: ["sql", "semantic", "metadata", "freshness"])
    def banned_for(self, tier): return []


@dataclass
class _FakeGateway:
    m: _FakeManifest = field(default_factory=_FakeManifest)
    cards: list = field(default_factory=lambda: [_FakeCard()])
    raise_on_search: bool = False

    def search_semantic(self, db, text, k=8, *, tier=1):
        if self.raise_on_search:
            raise RuntimeError("semantic tunnel down")
        return self.cards[:k]


@dataclass
class _T:
    name: str
    description: str


_TOOLS = [_T("query_sql", "Run SQL"), _T("search_cards", "Search cards"), _T("answer", "Answer")]


# ─── _prefetch_cards gating ──────────────────────────────────────────────


class TestPrefetchGating(unittest.TestCase):

    def test_fetches_when_proper_noun_present(self):
        info = classify_shape("how is Pune Hub doing?")
        self.assertTrue(info.has_proper_nouns)
        lines = _prefetch_cards(_FakeGateway(), "x", "how is Pune Hub doing?", info, tier=1)
        self.assertTrue(lines)
        self.assertIn("Pune Hub", lines[0])

    def test_no_fetch_without_proper_noun(self):
        info = classify_shape("how many trainers?")
        self.assertFalse(info.has_proper_nouns)
        lines = _prefetch_cards(_FakeGateway(), "x", "how many trainers?", info, tier=1)
        self.assertEqual(lines, [])

    def test_no_fetch_for_metadata_shape(self):
        # Even if a proper noun sneaks in, metadata shape skips pre-fetch
        info = classify_shape("what tables mention Pune?")
        # force metadata-ish — classify may route this to metadata
        lines = _prefetch_cards(_FakeGateway(), "x", "what tables mention Pune?", info, tier=1)
        if info.shape == "metadata":
            self.assertEqual(lines, [])

    def test_no_fetch_when_semantic_tunnel_off(self):
        gw = _FakeGateway(m=_FakeManifest(tunnels=["sql", "metadata"]))  # no semantic
        info = classify_shape("tell me about Pune Hub")
        lines = _prefetch_cards(gw, "x", "tell me about Pune Hub", info, tier=1)
        self.assertEqual(lines, [])

    def test_error_in_search_yields_empty(self):
        gw = _FakeGateway(raise_on_search=True)
        info = classify_shape("tell me about Pune Hub")
        lines = _prefetch_cards(gw, "x", "tell me about Pune Hub", info, tier=1)
        self.assertEqual(lines, [])

    def test_blank_card_text_skipped(self):
        gw = _FakeGateway(cards=[_FakeCard(text="")])
        info = classify_shape("about Pune Hub")
        lines = _prefetch_cards(gw, "x", "about Pune Hub", info, tier=1)
        self.assertEqual(lines, [])

    def test_respects_k(self):
        gw = _FakeGateway(cards=[_FakeCard(label=f"C{i}", uid=f"u{i}") for i in range(10)])
        info = classify_shape("about Pune Hub and Mumbai Central")
        lines = _prefetch_cards(gw, "x", "about Pune Hub and Mumbai Central", info, tier=1, k=3)
        self.assertLessEqual(len(lines), 3)


# ─── prompt rendering ────────────────────────────────────────────────────


class TestCardsInPrompt(unittest.TestCase):

    def test_cards_section_rendered_when_present(self):
        p = system_prompt_for(
            shape="exploration", db="x", schema_doc="entity_center(uid)",
            tools=_TOOLS, history_lines=[],
            card_lines=["- [Center] Pune Hub Training Centre (uid=abc…)"],
        )
        self.assertIn("RELEVANT ENTITIES", p)
        self.assertIn("Pune Hub", p)

    def test_cards_section_omitted_when_empty(self):
        p = system_prompt_for(
            shape="exploration", db="x", schema_doc="entity_center(uid)",
            tools=_TOOLS, history_lines=[], card_lines=[],
        )
        self.assertNotIn("RELEVANT ENTITIES", p)

    def test_cards_section_omitted_when_none(self):
        p = system_prompt_for(
            shape="exploration", db="x", schema_doc="entity_center(uid)",
            tools=_TOOLS, history_lines=[],
        )
        self.assertNotIn("RELEVANT ENTITIES", p)

    def test_cards_appear_before_tools(self):
        p = system_prompt_for(
            shape="exploration", db="x", schema_doc="s",
            tools=_TOOLS, history_lines=[],
            card_lines=["- [Center] Pune Hub"],
        )
        self.assertLess(p.index("RELEVANT ENTITIES"), p.index("query_sql"),
                        "cards should be read before the tools how-to")


# ─── memory enrichment ───────────────────────────────────────────────────


class TestMemoryCardText(unittest.TestCase):

    def test_anchor_has_text_field(self):
        a = Anchor(entity_type="center", entity_id="42", label="Pune Hub",
                   text="established 2018")
        self.assertEqual(a.text, "established 2018")

    def test_note_accepts_three_tuple(self):
        m = Memory()
        m.note([("center", "42", "Pune Hub")], tier=1)
        self.assertEqual(m._anchors[-1].text, "", "3-tuple should leave text empty")

    def test_note_accepts_four_tuple(self):
        m = Memory()
        m.note([("center", "42", "Pune Hub", "established 2018, west Pune")], tier=1)
        self.assertEqual(m._anchors[-1].text, "established 2018, west Pune")

    def test_resolve_surfaces_card_text(self):
        m = Memory()
        m.write("how is Pune Hub doing?", track="exploration", tier=1)
        m.note([("center", "42", "Pune Hub", "established 2018, serves west Pune")], tier=1)
        resolved = m.resolve("and that centre's placement rate?", tier=1)
        self.assertIn("Pune Hub", resolved)
        self.assertIn("established 2018", resolved,
                      "card text should be surfaced in the follow-up hint")

    def test_resolve_without_text_still_works(self):
        m = Memory()
        m.write("how is Pune Hub doing?", track="exploration", tier=1)
        m.note([("center", "42", "Pune Hub")], tier=1)
        resolved = m.resolve("and that centre?", tier=1)
        self.assertIn("Pune Hub", resolved)

    def test_tier_invariant_preserved_with_text(self):
        # A tier-2 anchor with text must NOT surface for a tier-0 follow-up
        m = Memory()
        m.write("show CEO comp", track="exploration", tier=2)
        m.note([("salary", "1", "CEO comp", "sensitive figure here")], tier=2)
        resolved = m.resolve("and that?", tier=0)
        self.assertNotIn("sensitive figure", resolved,
                         "tier-2 card text must not leak into a tier-0 turn")


# ─── end-to-end: pre-fetch reaches the system prompt ─────────────────────


@dataclass
class _ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    raw_message: dict | None = None


@dataclass
class _ToolCall:
    id: str
    name: str
    arguments: dict


class _LLM:
    def __init__(self): self.calls = []
    def chat_tools(self, system, messages, *, tools, think=False, temperature=0.2):
        self.calls.append(system)
        return _ChatResult(tool_calls=[_ToolCall("c1", "answer", {"text": "Pune Hub is active."})],
                           raw_message={"tool_calls": [{"id": "c1", "function": {"name": "answer", "arguments": "{}"}}]})


@dataclass
class _Prof:
    entity_meta: list = field(default_factory=list)
    edge_meta: list = field(default_factory=list)


@dataclass
class _EP:
    def column_catalog(self, db): return {"entity_center": ["uid", "label", "city"]}
    def get_schema_profile(self, db): return _Prof()


@dataclass
class _GW:
    m: _FakeManifest = field(default_factory=_FakeManifest)
    ep: _EP = field(default_factory=_EP)
    def search_semantic(self, db, text, k=8, *, tier=1): return [_FakeCard()]
    def get_freshness(self, db):
        @dataclass
        class _W:
            def render(self): return "KG built: 2026-05-31"
        return _W()


class TestEndToEndPrefetch(unittest.TestCase):

    def test_prefetched_cards_reach_system_prompt(self):
        llm = _LLM()
        ans = turn("tell me about Pune Hub", db="x", tier=1, gateway=_GW(), llm=llm)
        self.assertFalse(ans.refused)
        # The system prompt the LLM saw should contain the pre-fetched card
        self.assertIn("RELEVANT ENTITIES", llm.calls[0])
        self.assertIn("Pune Hub", llm.calls[0])
        # And the trace records the pre-fetch
        self.assertTrue(any(s.kind == "prefetch" for s in ans.trace))


if __name__ == "__main__":
    unittest.main()
