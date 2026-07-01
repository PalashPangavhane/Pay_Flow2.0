"""Tests for prompts.py — per-shape system prompts.

Each shape must produce a prompt with:
  - the schema doc embedded
  - the tools listed
  - the citation rules
  - shape-specific behavioral instructions

We don't test exact wording (prompts evolve) — we test STRUCTURE and that
the right shape-specific guidance is present.
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass

from kgbot.orchestrator.prompts import available_shapes, system_prompt_for


@dataclass
class _T:
    name: str
    description: str


_TOOLS = [
    _T("query_sql", "Run read-only SQL"),
    _T("answer", "Emit the final answer"),
]


class TestAvailableShapes(unittest.TestCase):

    def test_returns_known_shapes(self):
        shapes = set(available_shapes())
        self.assertIn("quick_count", shapes)
        self.assertIn("comparison", shapes)
        self.assertIn("exploration", shapes)
        self.assertIn("followup", shapes)
        self.assertIn("metadata", shapes)
        # smalltalk is NOT in available shapes — handled outside the LLM
        self.assertNotIn("smalltalk", shapes)


class TestPromptStructure(unittest.TestCase):
    """Every shape's prompt has the shared frame: schema + tools + rules."""

    def _make(self, shape):
        return system_prompt_for(
            shape=shape, db="testdb",
            schema_doc="entity_person(uid, label)",
            tools=_TOOLS, history_lines=[],
        )

    def test_quick_count_has_schema(self):
        p = self._make("quick_count")
        self.assertIn("entity_person", p)

    def test_quick_count_has_tools(self):
        p = self._make("quick_count")
        self.assertIn("query_sql", p)
        self.assertIn("answer", p)

    def test_citation_rules_in_every_shape(self):
        # The ANSWER RULES block must reach every shape. PII exposure is decided
        # by the GATEWAY per-tier (PII redesign) — the prompt no longer says
        # "refer to people by uid"; instead it bans showing internal uid/hash
        # join keys and pasting raw tool-result tokens into the answer.
        for shape in available_shapes():
            p = system_prompt_for(shape=shape, db="x",
                                    schema_doc="entity_person(uid)", tools=_TOOLS,
                                    history_lines=[])
            self.assertIn("ANSWER RULES", p,
                          f"shape={shape}: answer rules block missing")
            self.assertIn("gateway already stripped", p,
                          f"shape={shape}: gateway-decides-PII rule missing")
            self.assertIn("uid/hash", p,
                          f"shape={shape}: no-internal-uid rule missing")
            self.assertIn("【 and 】 must NEVER appear", p,
                          f"shape={shape}: no-citation-bracket rule missing")
            self.assertIn("NO data rows", p,
                          f"shape={shape}: no-empty-table rule missing")


class TestShapeSpecificContent(unittest.TestCase):
    """Each shape must include language that distinguishes it from others."""

    def test_quick_count_says_brief(self):
        p = system_prompt_for(shape="quick_count", db="x",
                                schema_doc="", tools=_TOOLS, history_lines=[])
        self.assertIn("QUICK COUNT", p)
        self.assertIn("one or two sentences", p.lower())

    def test_comparison_says_paragraph(self):
        p = system_prompt_for(shape="comparison", db="x",
                                schema_doc="", tools=_TOOLS, history_lines=[])
        self.assertIn("COMPARISON", p)
        self.assertIn("paragraph", p.lower())

    def test_exploration_says_compose_not_template(self):
        p = system_prompt_for(shape="exploration", db="x",
                                schema_doc="", tools=_TOOLS, history_lines=[])
        self.assertIn("EXPLORATION", p)
        self.assertTrue(any(x in p.lower() for x in ("compose", "structure that fits")))

    def test_metadata_no_follow_ups(self):
        p = system_prompt_for(shape="metadata", db="x",
                                schema_doc="", tools=_TOOLS, history_lines=[])
        self.assertIn("METADATA", p)
        self.assertIn("No follow-up", p)

    def test_followup_references_history(self):
        p = system_prompt_for(shape="followup", db="x",
                                schema_doc="", tools=_TOOLS,
                                history_lines=["- Q: how many trainers?"])
        # Both the prompt and the history should reference prior context
        self.assertIn("FOLLOW-UP", p)
        self.assertIn("how many trainers", p)


class TestUnknownShapeFailsOpen(unittest.TestCase):

    def test_unknown_shape_uses_exploration(self):
        # Should silently fall back to exploration rather than crashing
        p1 = system_prompt_for(shape="garbage_shape", db="x",
                                 schema_doc="", tools=_TOOLS, history_lines=[])
        p2 = system_prompt_for(shape="exploration", db="x",
                                 schema_doc="", tools=_TOOLS, history_lines=[])
        # Same shape-specific content
        self.assertIn("EXPLORATION", p1)
        self.assertEqual(p1, p2)


class TestHistoryInclusion(unittest.TestCase):

    def test_empty_history_omits_block(self):
        p = system_prompt_for(shape="exploration", db="x",
                                schema_doc="", tools=_TOOLS, history_lines=[])
        self.assertNotIn("CONVERSATION SO FAR", p)

    def test_with_history_includes_block(self):
        p = system_prompt_for(shape="exploration", db="x",
                                schema_doc="", tools=_TOOLS,
                                history_lines=["- Q: how many trainers? | A: 42"])
        self.assertIn("CONVERSATION SO FAR", p)
        self.assertIn("42", p)


if __name__ == "__main__":
    unittest.main()


class TestStressBatteryRules(unittest.TestCase):
    """Rules added after the lead-demo stress battery (2026-06-12): rates off
    sparse columns, literal-value-vs-concept terms, raw citation tokens, and
    header-only empty tables all produced wrong/ugly answers."""

    def _prompt(self, shape="exploration"):
        return system_prompt_for(shape=shape, db="x",
                                 schema_doc="entity_person(uid)", tools=_TOOLS,
                                 history_lines=[])

    def test_rate_rule_present(self):
        # placement rate came out 0.16% (truth ~79%) because the numerator was
        # counted from a 94%-NULL progress column instead of the populated
        # status/done column.
        p = self._prompt()
        self.assertIn("RATES & DERIVED METRICS", p)
        self.assertIn("POPULATED", p)

    def test_literal_value_rule_present(self):
        # "expenses for unallocated" was read as NULL-allocation rows; the data
        # has a project literally named "UnAllocated" with ₹66.4M of actuals.
        p = self._prompt()
        self.assertIn("LITERAL VALUE, NOT A STRUCTURAL CONCEPT", p)

    def test_rules_reach_all_shapes(self):
        for shape in available_shapes():
            p = self._prompt(shape)
            self.assertIn("RATES & DERIVED METRICS", p, f"shape={shape}")


class TestVocabularyRule(unittest.TestCase):
    def test_vocab_rule_in_every_shape(self):
        for shape in available_shapes():
            p = system_prompt_for(shape=shape, db="x", schema_doc="entity_person(uid)",
                                  tools=_TOOLS, history_lines=[])
            self.assertIn("Query vocabulary", p, f"shape={shape}")
            self.assertIn("TRANSLATE THE USER'S WORDS FIRST", p, f"shape={shape}")
