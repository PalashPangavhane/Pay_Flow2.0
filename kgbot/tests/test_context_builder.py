"""Tests for context_builder.classify_shape — the deterministic question-shape
classifier that replaces the per-turn-LLM classifier on the perimeter.

Coverage: each of the 6 shapes, plus borderline cases that look like one shape
but should be classified as another (e.g. "how many vs last year" → comparison,
not quick_count).
"""
from __future__ import annotations

import unittest

from kgbot.orchestrator.context_builder import (
    Shape, TurnShape, classify_shape, _has_proper_nouns, _has_temporal,
)


class TestSmalltalk(unittest.TestCase):
    """Smalltalk delegates to the existing module — verify the bridge works."""

    def test_hi(self):
        self.assertEqual(classify_shape("hi").shape, "smalltalk")

    def test_hello_with_punctuation(self):
        self.assertEqual(classify_shape("hello!").shape, "smalltalk")

    def test_thanks(self):
        self.assertEqual(classify_shape("thanks").shape, "smalltalk")

    def test_help_question(self):
        self.assertEqual(classify_shape("help").shape, "smalltalk")

    def test_namaste(self):
        self.assertEqual(classify_shape("namaste").shape, "smalltalk")

    def test_greeting_prefix_does_not_swallow_question(self):
        # a greeting PREFIX on a real analytical question must NOT route to
        # smalltalk (regression: "hey …" used to discard the whole question)
        for q in [
            "hey for the board — which funders are we underspending the most on",
            "hi how many active trainers are there",
            "hello, compare Q3 vs Q2 enrollments",
        ]:
            self.assertNotEqual(classify_shape(q).shape, "smalltalk", q)


class TestMetadata(unittest.TestCase):

    def test_what_data(self):
        self.assertEqual(classify_shape("what data do you have?").shape, "metadata")

    def test_what_tables(self):
        self.assertEqual(classify_shape("what tables are in the database?").shape, "metadata")

    def test_list_entities(self):
        self.assertEqual(classify_shape("list the entities").shape, "metadata")

    def test_show_schema(self):
        self.assertEqual(classify_shape("show me the schema").shape, "metadata")

    def test_describe_database(self):
        self.assertEqual(classify_shape("describe the database").shape, "metadata")

    def test_which_tables(self):
        self.assertEqual(classify_shape("which tables hold attendance?").shape, "metadata")


class TestQuickCount(unittest.TestCase):

    def test_how_many_enrollments(self):
        self.assertEqual(classify_shape("how many enrollments are there?").shape, "quick_count")

    def test_count_of_persons(self):
        self.assertEqual(classify_shape("count of persons").shape, "quick_count")

    def test_total_number_of_centers(self):
        self.assertEqual(classify_shape("total number of centers").shape, "quick_count")

    def test_sum_of_attendances(self):
        self.assertEqual(classify_shape("sum of attendances per batch").shape, "quick_count")

    def test_how_much_revenue(self):
        self.assertEqual(classify_shape("how much revenue did we collect?").shape, "quick_count")


class TestComparison(unittest.TestCase):

    def test_compare_q3_q2(self):
        self.assertEqual(classify_shape("compare Q3 vs Q2 enrollments").shape, "comparison")

    def test_yoy(self):
        self.assertEqual(classify_shape("enrollments YoY growth").shape, "comparison")

    def test_better_than(self):
        self.assertEqual(classify_shape("which centers are better than average?").shape, "comparison")

    def test_compared_to_last_year(self):
        self.assertEqual(
            classify_shape("how many enrollments compared to last year?").shape,
            "comparison",
            "should be comparison, not quick_count — the 'compared to' overrides",
        )

    def test_difference_between(self):
        self.assertEqual(
            classify_shape("difference between Pune Hub and Mumbai Central").shape,
            "comparison",
        )

    def test_quarter_over_quarter(self):
        self.assertEqual(
            classify_shape("show enrollment growth quarter over quarter").shape,
            "comparison",
        )


class TestFollowup(unittest.TestCase):

    def test_and_what_about(self):
        self.assertEqual(classify_shape("and what about Mumbai Central?").shape, "followup")

    def test_what_about(self):
        self.assertEqual(classify_shape("what about their placement rate?").shape, "followup")

    def test_that_one(self):
        self.assertEqual(classify_shape("show me that one in detail").shape, "followup")

    def test_pronoun_subject(self):
        self.assertEqual(
            classify_shape("their placement rate").shape,
            "followup",
            "anaphoric pronoun + noun should be followup",
        )

    def test_those_centers(self):
        self.assertEqual(classify_shape("those centers' completion?").shape, "followup")

    def test_also(self):
        self.assertEqual(classify_shape("also, what's the trend?").shape, "followup")


class TestExploration(unittest.TestCase):
    """The fallback shape. Anything genuinely open-ended."""

    def test_why_did_enrollment_drop(self):
        self.assertEqual(classify_shape("why did enrollment drop in April?").shape, "exploration")

    def test_explain_trends(self):
        self.assertEqual(classify_shape("explain enrollment trends across centers").shape, "exploration")

    def test_open_question(self):
        self.assertEqual(classify_shape("what's driving Pune Hub's success?").shape, "exploration")


class TestExtractionHints(unittest.TestCase):
    """The has_temporal / has_proper_nouns hints downstream code uses."""

    def test_proper_noun_detected(self):
        s = classify_shape("How is Pune Hub doing?")
        self.assertTrue(s.has_proper_nouns, "Pune Hub should be detected")

    def test_no_false_proper_noun_for_leading_cap(self):
        # First word of a question is always capitalized (sentence start)
        # — should NOT count as a proper noun.
        s = classify_shape("How many enrollments?")
        self.assertFalse(s.has_proper_nouns, "leading 'How' should not register")

    def test_temporal_quarter(self):
        s = classify_shape("compare Q3 vs Q2 enrollments")
        self.assertTrue(s.has_temporal_words)

    def test_temporal_year(self):
        s = classify_shape("how many in 2024 vs 2023")
        self.assertTrue(s.has_temporal_words)

    def test_no_temporal(self):
        s = classify_shape("how many trainers are there?")
        self.assertFalse(s.has_temporal_words)


class TestEmptyAndEdge(unittest.TestCase):

    def test_empty_string(self):
        self.assertEqual(classify_shape("").shape, "exploration")
        self.assertEqual(classify_shape("").confidence, 0.0)

    def test_whitespace_only(self):
        self.assertEqual(classify_shape("   \n\t  ").shape, "exploration")

    def test_evidence_attached(self):
        s = classify_shape("how many trainers?")
        self.assertGreater(len(s.evidence), 0)


class TestPerformance(unittest.TestCase):
    """The classifier must be deterministic and fast — sanity check."""

    def test_no_llm_call(self):
        # Trivially passes — no LLM client used. Documenting intent.
        s1 = classify_shape("how many enrollments?")
        s2 = classify_shape("how many enrollments?")
        self.assertEqual(s1.shape, s2.shape)

    def test_microsecond_runtime(self):
        import time
        questions = [
            "how many enrollments?",
            "compare Q3 vs Q2",
            "and what about Pune Hub?",
            "why did enrollment drop?",
            "what data do you have?",
            "hi",
        ]
        start = time.perf_counter()
        for q in questions * 1000:
            classify_shape(q)
        elapsed = time.perf_counter() - start
        # 6000 invocations should comfortably finish under 1s — confirms no
        # accidental I/O. Generous bound; real perf is microseconds per call.
        self.assertLess(elapsed, 1.0,
                        f"6000 classifications took {elapsed:.3f}s — too slow")


# ─── scope_schema_doc tests ─────────────────────────────────────────────────

from kgbot.orchestrator.context_builder import (
    scope_schema_doc, _tokenize, _entity_aliases, _pascal_from_table,
    _snake_from_pascal,
)


# Realistic mydb-shaped catalog for tests (subset).
_MB_CATALOG = {
    "entity_person":           ["uid", "label", "source_pk", "status", "badge_number"],
    "entity_enrollment":       ["uid", "label", "source_pk", "candidate_id"],
    "entity_batch":            ["uid", "label", "source_pk", "starts_at", "ends_at"],
    "entity_attendance":       ["uid", "label", "source_pk", "attendance"],
    "entity_center":           ["uid", "label", "source_pk", "city"],
    "entity_trainer":          ["uid", "label", "source_pk"],
    "entity_placement":        ["uid", "label", "source_pk", "date_time"],
    "entity_employer":         ["uid", "label", "source_pk"],
    "entity_course":           ["uid", "label", "source_pk"],
    "entity_subject":          ["uid", "label", "source_pk"],
    "edge_person_enrolled_in_batch":   ["from_uid", "to_uid", "label"],
    "edge_enrollment_belongs_to_batch": ["from_uid", "to_uid", "label"],
    "edge_enrollment_belongs_to_course": ["from_uid", "to_uid", "label"],
    "edge_batch_belongs_to_center":    ["from_uid", "to_uid", "label"],
    "edge_attendance_belongs_to_enrollment": ["from_uid", "to_uid", "label"],
    "edge_trainer_trained_by_batch":   ["from_uid", "to_uid", "label"],
    "edge_placement_belongs_to_employer": ["from_uid", "to_uid", "label"],
}

# Edge endpoint map (kgbot's gateway already has this resolver; we pre-resolve
# for the test).
_MB_EDGE_ENDPOINTS = {
    "edge_person_enrolled_in_batch":         ("Person", "Batch"),
    "edge_enrollment_belongs_to_batch":      ("Enrollment", "Batch"),
    "edge_enrollment_belongs_to_course":     ("Enrollment", "Course"),
    "edge_batch_belongs_to_center":          ("Batch", "Center"),
    "edge_attendance_belongs_to_enrollment": ("Attendance", "Enrollment"),
    "edge_trainer_trained_by_batch":         ("Trainer", "Batch"),
    "edge_placement_belongs_to_employer":    ("Placement", "Employer"),
}


class TestTokenize(unittest.TestCase):

    def test_strips_stopwords(self):
        # Stopwords removed; remaining nouns normalized to SINGULAR
        tokens = _tokenize("the trainers")
        self.assertNotIn("the", tokens)
        self.assertIn("trainer", tokens)   # plural normalized to singular

    def test_lowercases(self):
        self.assertIn("person", _tokenize("Person"))

    def test_keeps_domain_words(self):
        # "person" / "trainer" must NOT be stopwords (they're our entity names)
        self.assertIn("person", _tokenize("person count"))
        self.assertIn("trainer", _tokenize("trainer list"))

    def test_empty_input(self):
        self.assertEqual(_tokenize(""), set())
        self.assertEqual(_tokenize("the of and"), set())


class TestEntityAliases(unittest.TestCase):

    def test_entity_name_lowercased(self):
        self.assertIn("person", _entity_aliases("Person", "public.profiles"))

    def test_pascal_to_snake(self):
        a = _entity_aliases("BatchAssessment", "public.cm_batch_assessments")
        self.assertIn("batch_assessment", a)

    def test_source_table_tail_included(self):
        a = _entity_aliases("Person", "public.profiles")
        self.assertIn("profiles", a)

    def test_domain_prefix_stripped(self):
        # "cm_enrollments" → "enrollments" is included as an alias
        a = _entity_aliases("Enrollment", "public.cm_enrollments")
        self.assertIn("enrollments", a)
        self.assertIn("cm_enrollments", a)

    def test_singular_plural(self):
        # "Trainer" → also "trainers"
        a = _entity_aliases("Trainer", "public.cm_trainers")
        self.assertIn("trainer", a)
        self.assertIn("trainers", a)


class TestPascalSnakeRoundtrip(unittest.TestCase):

    def test_pascal_from_simple_table(self):
        self.assertEqual(_pascal_from_table("entity_person"), "Person")

    def test_pascal_from_compound_table(self):
        self.assertEqual(_pascal_from_table("entity_batch_assessment_subject"),
                         "BatchAssessmentSubject")

    def test_snake_from_pascal_simple(self):
        self.assertEqual(_snake_from_pascal("Person"), "person")

    def test_snake_from_pascal_compound(self):
        self.assertEqual(_snake_from_pascal("BatchAssessmentSubject"),
                         "batch_assessment_subject")


class TestScopeFocusedQuestions(unittest.TestCase):
    """A focused question should produce a small scope."""

    def test_simple_count_picks_one_entity(self):
        s = scope_schema_doc(
            "how many trainers are there?",
            catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        self.assertIn("Trainer", s.entity_names)
        # Should not be fail-open (we DID match Trainer)
        self.assertFalse(s.fail_open)
        # Edge expansion: Trainer connects to Batch via TRAINED_BY → Batch joins
        self.assertIn("Batch", s.entity_names, "1-hop should include connected Batch")

    def test_enrollment_question(self):
        s = scope_schema_doc(
            "how many enrollments per batch?",
            catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        self.assertIn("Enrollment", s.entity_names)
        self.assertIn("Batch", s.entity_names)
        # The connecting edge should be in scope
        self.assertIn("edge_enrollment_belongs_to_batch", s.edge_tables)

    def test_scope_is_smaller_than_full_catalog(self):
        s = scope_schema_doc(
            "how many trainers?",
            catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        # Scope picks Trainer + 1-hop, NOT all 10 entities
        self.assertLess(len(s.entity_names), 10)
        self.assertGreater(len(s.entity_names), 0)


class TestScopeFailOpen(unittest.TestCase):
    """When no entity matches, scope should fail OPEN (return full catalog)."""

    def test_question_with_no_entity_mention(self):
        s = scope_schema_doc(
            "what's the meaning of life?",
            catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        # Falls open — every entity included
        self.assertTrue(s.fail_open)
        self.assertEqual(len(s.entity_names), len([t for t in _MB_CATALOG if t.startswith("entity_")]))

    def test_empty_catalog_fails_open(self):
        s = scope_schema_doc("how many trainers?", catalog={})
        self.assertTrue(s.fail_open)
        self.assertEqual(s.entity_names, [])

    def test_only_stopwords_fails_open(self):
        s = scope_schema_doc("the of and", catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS)
        self.assertTrue(s.fail_open)


class TestScopeDescriptionMatch(unittest.TestCase):
    """An entity should match when the question's words overlap with the
    entity's description, even if the entity name itself isn't mentioned."""

    def test_description_overlap_matches(self):
        descriptions = {
            "Attendance": "Per-session attendance record. The attendance column is "
                          "text-categorical ('Present', 'Absent', 'Late'). Use COUNT FILTER.",
        }
        s = scope_schema_doc(
            "what percentage of sessions are present?",
            catalog=_MB_CATALOG,
            entity_descriptions=descriptions,
            edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        # "session" and "present" should both pull Attendance via description tokens
        self.assertIn("Attendance", s.entity_names)


class TestScopeOrdering(unittest.TestCase):
    """The top-ranked entity must be the one the question literally names."""

    def test_explicit_match_outranks_description(self):
        descriptions = {
            "Trainer": "An instructor who teaches batches.",
            "Batch": "A cohort of trainers and persons.",
        }
        s = scope_schema_doc(
            "how many trainers?",                       # explicitly names Trainer
            catalog=_MB_CATALOG,
            entity_descriptions=descriptions,
            edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        self.assertEqual(s.entity_names[0], "Trainer", "explicit match should rank first")


class TestScopeRationale(unittest.TestCase):

    def test_rationale_is_human_readable(self):
        s = scope_schema_doc(
            "how many trainers?",
            catalog=_MB_CATALOG, edge_endpoints=_MB_EDGE_ENDPOINTS,
        )
        self.assertIn("Trainer", s.rationale)
        self.assertIn("matched", s.rationale)


# ─── relevant_history tests ─────────────────────────────────────────────────

from dataclasses import dataclass as _dc
from kgbot.orchestrator.context_builder import relevant_history


@_dc
class _FakeTurn:
    """Minimal duck-typed turn for testing relevant_history (memory-implementation agnostic)."""
    question: str
    shape: str = "exploration"


class TestRelevantHistory(unittest.TestCase):

    def test_returns_relevant_turns_only(self):
        history = [
            _FakeTurn("how many trainers are there?", "quick_count"),
            _FakeTurn("what's the weather?", "exploration"),         # unrelated
            _FakeTurn("trainer count by center", "quick_count"),     # relevant
        ]
        relevant = relevant_history("compare trainer counts across centers", history)
        questions = [t.question for t in relevant]
        # Both trainer-related turns should be included, weather turn dropped
        self.assertIn("how many trainers are there?", questions)
        self.assertIn("trainer count by center", questions)
        self.assertNotIn("what's the weather?", questions)

    def test_returns_chronological_order(self):
        history = [
            _FakeTurn("trainer count", "quick_count"),               # older
            _FakeTurn("trainer breakdown by center", "exploration"), # newer
        ]
        relevant = relevant_history("compare trainer growth", history)
        self.assertEqual(
            [t.question for t in relevant],
            ["trainer count", "trainer breakdown by center"],
            "should preserve chronological (oldest-first) order in output",
        )

    def test_skips_smalltalk(self):
        history = [
            _FakeTurn("hello", "smalltalk"),
            _FakeTurn("trainer count", "quick_count"),
        ]
        relevant = relevant_history("compare trainer growth", history)
        questions = [t.question for t in relevant]
        self.assertNotIn("hello", questions)
        self.assertIn("trainer count", questions)

    def test_skips_metadata(self):
        history = [
            _FakeTurn("what tables do you have?", "metadata"),
            _FakeTurn("trainer count by year", "quick_count"),
        ]
        relevant = relevant_history("trainer growth this year", history)
        questions = [t.question for t in relevant]
        self.assertNotIn("what tables do you have?", questions)
        self.assertIn("trainer count by year", questions)

    def test_caps_at_max_turns(self):
        history = [_FakeTurn(f"trainer center {i} batches", "quick_count")
                   for i in range(10)]
        relevant = relevant_history("trainer center batches", history, max_turns=3)
        self.assertLessEqual(len(relevant), 3)

    def test_strict_min_overlap_excludes_weak_match(self):
        # With explicit min_overlap=2, a single shared word is not enough
        history = [
            _FakeTurn("trainer count", "quick_count"),               # 1 token match: 'trainer'
        ]
        relevant = relevant_history("trainer placement rate", history, min_overlap=2)
        self.assertEqual(relevant, [], "1-token overlap should be filtered at min_overlap=2")

    def test_zero_overlap_always_excluded(self):
        # No shared tokens at all — excluded regardless of min_overlap
        history = [_FakeTurn("trainer count", "quick_count")]
        relevant = relevant_history("placement rate", history)
        self.assertEqual(relevant, [], "no shared tokens → never included")

    def test_empty_history(self):
        self.assertEqual(relevant_history("anything", []), [])
        self.assertEqual(relevant_history("anything", None), [])

    def test_empty_question(self):
        history = [_FakeTurn("trainer count", "quick_count")]
        self.assertEqual(relevant_history("", history), [])

    def test_duck_typed_input_works(self):
        """A turn object only needs .question and optionally .shape."""
        class MinimalTurn:
            def __init__(self, q, s="exploration"):
                self.question = q
                self.shape = s
        history = [MinimalTurn("trainer count by center")]
        relevant = relevant_history("compare trainer centers", history)
        self.assertEqual(len(relevant), 1)


if __name__ == "__main__":
    unittest.main()
