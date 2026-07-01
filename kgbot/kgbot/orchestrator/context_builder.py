"""Per-turn context builder.

Decide WHAT context to send the LLM for THIS specific question. Today's
pipeline sends the same massive schema_doc for every turn — wasted prefill
on focused questions and (worse) noise the model has to filter through.

The builder classifies the question shape, then scopes the schema_doc,
conversation history, and tool set to match. All deterministic — no LLM
calls, microsecond cost.

This is Component 1 of the analytical-assistant rewrite. It runs BEFORE
text-to-SQL, replacing the uniform schema_doc with a question-scoped one.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Literal

from kgbot.orchestrator.smalltalk import classify_smalltalk


# Question shapes the rest of the pipeline cares about. Each shape gets a
# different prompt (per-shape prompts come in Week 3) and a different
# context budget (this module).
Shape = Literal[
    "smalltalk",      # greetings/thanks/help — canned response, no SQL
    "metadata",       # "what data do you have" — list_tables, no SQL
    "quick_count",    # "how many X" — single-table count or simple aggregate
    "comparison",     # "compare X vs Y" — needs multiple sub-queries
    "followup",       # "and Y?" — references a prior turn's subject
    "exploration",    # open-ended — needs multiple queries + narrative
]


# Phrases that signal each non-smalltalk shape. Order matters: more specific
# patterns first. Empty-handed default at the end is exploration.

# A genuine quick-count starts with a counting/aggregating verb.
# We deliberately don't include "how many" alone — "how many people compared
# to last year" is a comparison, not a quick count.
_QUICK_COUNT_RE = re.compile(
    r"^\s*(?:"
    r"how\s+many|how\s+much|count\s+(?:of|the)|total\s+(?:number\s+)?(?:of)?|"
    r"number\s+of|sum\s+of"
    r")\b",
    re.IGNORECASE,
)

# Comparisons explicitly invoke a contrast.
_COMPARISON_RE = re.compile(
    r"\b(?:"
    r"compare|comparison|compared\s+to|vs|versus|"
    r"better\s+than|worse\s+than|higher\s+than|lower\s+than|"
    r"difference\s+between|"
    r"this\s+(?:year|month|quarter|week)\s+(?:vs|versus|compared)|"
    r"(?:year|month|quarter)[-\s]?over[-\s]?(?:year|month|quarter)|"
    r"\byo[-\s]?y\b|\bm-?o-?m\b|\bq-?o-?q\b"
    r")\b",
    re.IGNORECASE,
)

# Metadata: "what data", "list entities", "what tables", "show me the schema"
_METADATA_RE = re.compile(
    r"\b(?:"
    r"what\s+(?:data|tables?|entities?|edges?|relationships?|columns?|schema)|"
    r"which\s+(?:tables?|entities?|edges?|columns?)|"
    r"list\s+(?:the\s+)?(?:tables?|entities?|edges?|relationships?)|"
    r"show\s+(?:me\s+)?(?:the\s+)?(?:schema|database\s+structure|tables?\s+available)|"
    r"describe\s+the\s+(?:schema|database|data)|"
    r"available\s+(?:data|tables?|entities?)"
    r")\b",
    re.IGNORECASE,
)

# Follow-up cues that MUST be at the start of the question. "What about Y" mid-
# sentence rarely means a follow-up; at sentence start it almost always does.
_FOLLOWUP_START_RE = re.compile(
    r"^\s*(?:"
    r"and\s+(?:what|how|why|when|where|which|who)|"
    r"what\s+about|how\s+about|"
    r"(?:also|then|next),?\s+"
    r")",
    re.IGNORECASE,
)

# Demonstratives + entity nouns that signal follow-up ANYWHERE in the sentence.
# "show me that one in detail" — "that one" anywhere is a follow-up signal.
_FOLLOWUP_DEMONSTRATIVE_RE = re.compile(
    r"\b(?:"
    r"that\s+(?:one|center|batch|person|trainer|enrollment|placement|course|attendance)|"
    r"those\s+(?:ones|centers|batches|persons|trainers|enrollments|placements)|"
    r"these\s+(?:ones|centers|batches|persons|trainers|enrollments|placements)"
    r")\b",
    re.IGNORECASE,
)

# Pronouns standing alone as subjects also signal follow-up.
_PRONOUN_SUBJECT_RE = re.compile(
    r"\b(?:it|they|them|their|its|this|that)\b\s*(?:'s)?\s+(?:placement|count|enrolment|enrollment|status|rate|trend|number)",
    re.IGNORECASE,
)


@dataclass
class TurnShape:
    """The shape decision + the evidence that produced it. Carries through
    the pipeline so downstream components (per-shape prompts, scope_schema_doc)
    can act on the same classification."""
    shape: Shape
    confidence: float = 1.0       # 1.0 for hard regex matches, lower for fallbacks
    evidence: list[str] = field(default_factory=list)
    # Optional hints the builder extracts in passing (cheap, useful downstream)
    has_proper_nouns: bool = False
    has_temporal_words: bool = False


def classify_shape(question: str) -> TurnShape:
    """Classify a user question into one of six shapes. Pure regex/heuristic —
    no LLM, microsecond cost. Falls open to 'exploration' for anything that
    doesn't match a specific pattern.

    The smalltalk classifier is delegated to (it's the existing module's job).
    """
    q = (question or "").strip()
    if not q:
        return TurnShape(shape="exploration", confidence=0.0,
                         evidence=["empty question"])

    # 1) Smalltalk delegates to the dedicated module (regex)
    if classify_smalltalk(q) is not None:
        return TurnShape(shape="smalltalk", evidence=["smalltalk module matched"])

    # 2) Metadata BEFORE quick_count, because "list tables" could partially
    #    match "list" in other contexts. Most-specific first.
    if _METADATA_RE.search(q):
        return TurnShape(shape="metadata",
                         evidence=[f"metadata pattern matched"])

    # 3) Follow-up is structural — start-anchored cues, demonstrative-anywhere
    #    cues, or pronoun-as-subject anaphora. Order: any of them counts.
    if (_FOLLOWUP_START_RE.search(q)
            or _FOLLOWUP_DEMONSTRATIVE_RE.search(q)
            or _PRONOUN_SUBJECT_RE.search(q)):
        return TurnShape(shape="followup",
                         evidence=["follow-up cue detected"])

    # 4) Comparison overrides quick_count even if "how many" is in the question
    #    ("how many enrollments compared to last year" is a comparison).
    if _COMPARISON_RE.search(q):
        return TurnShape(shape="comparison",
                         evidence=[f"comparison cue"],
                         has_temporal_words=_has_temporal(q),
                         has_proper_nouns=_has_proper_nouns(q))

    # 5) Quick count
    if _QUICK_COUNT_RE.search(q):
        return TurnShape(shape="quick_count",
                         evidence=[f"counting verb at start"],
                         has_proper_nouns=_has_proper_nouns(q))

    # 6) Default: open-ended exploration
    return TurnShape(shape="exploration",
                     confidence=0.5,
                     evidence=["no specific pattern matched"],
                     has_proper_nouns=_has_proper_nouns(q),
                     has_temporal_words=_has_temporal(q))


# ─── lightweight extraction helpers (also microsecond cost) ─────────────────

_TEMPORAL_RE = re.compile(
    r"\b(?:"
    r"today|yesterday|tomorrow|"
    r"this\s+(?:year|month|quarter|week)|"
    r"last\s+(?:year|month|quarter|week)|next\s+(?:year|month|quarter|week)|"
    r"q[1-4]|fy[-\s]?\d{2,4}|"
    r"\d{4}|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|"
    r"monthly|weekly|quarterly|annually|annual"
    r")\b",
    re.IGNORECASE,
)


def _has_temporal(q: str) -> bool:
    """Rough check for time-bearing words. Used by scope_schema_doc later to
    decide whether to surface time columns."""
    return bool(_TEMPORAL_RE.search(q))


# A proper-noun is loosely any Capitalized Word in the middle of the question
# (so the leading word doesn't count). Used to gate card pre-fetch.
_PROPER_NOUN_RE = re.compile(r"\b(?<!^)([A-Z][a-z]{2,})\b")


def _has_proper_nouns(q: str) -> bool:
    """Heuristic: does the question name a specific instance (Pune Hub,
    Tata, etc.)? Triggers card pre-fetch downstream."""
    # Strip leading capital (often just sentence-start) — focus on inner caps
    return bool(_PROPER_NOUN_RE.search(q[1:]))


# ─── scope_schema_doc — pick the right entities for THIS question ───────────

# Words to ignore when tokenizing a question for matching against entities.
# Tight stopword list — only the truly meaningless tokens. Domain words like
# "person" / "trainer" must NOT be stripped (they're our entity names).
_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "of", "in", "on", "at", "to",
    "for", "with", "by", "from", "and", "or", "but", "not", "no",
    "as", "if", "then", "so", "this", "these", "those", "that",
    "i", "we", "you", "they", "he", "she", "it", "me", "us", "them", "my",
    "your", "our", "their", "his", "her", "its",
    "how", "many", "much", "what", "which", "when", "where", "why", "who",
    "show", "list", "give", "tell", "find", "get", "see", "view",
    "all", "any", "some", "every",
})

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def _tokenize(text: str) -> set[str]:
    """Lower-case word tokens with stopwords stripped. All tokens normalized
    to crude SINGULAR form, so 'trainers' and 'trainer' map to the same lemma
    and intersection-based matching works. Used for matching question against
    entity names, descriptions, and past turns."""
    tokens: set[str] = set()
    for raw in _WORD_RE.findall(text or ""):
        t = raw.lower()
        if t in _STOPWORDS or len(t) < 2:
            continue
        # Crude singularize — covers 95% of English plurals without NLTK.
        if len(t) > 3 and t.endswith("ies"):
            t = t[:-3] + "y"                          # batteries → battery
        elif len(t) > 3 and t.endswith("ses"):
            t = t[:-2]                                # classes → class
        elif len(t) > 2 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]                                # trainers → trainer
        tokens.add(t)
    return tokens


def _entity_aliases(entity_name: str, source_table: str) -> set[str]:
    """All the strings that could refer to this entity in a user's question.
    Singular + plural + source-table forms."""
    aliases: set[str] = set()
    # PascalCase entity name → both whole + snake_case variants
    aliases.add(entity_name.lower())
    # snake_case slug of the entity name
    snake = re.sub(r"_+", "_",
                   re.sub(r"(?<!^)(?=[A-Z])", "_", entity_name)).lower().strip("_")
    aliases.add(snake)
    # source-table tail (e.g. "public.cm_attendances" → "cm_attendances", "attendances")
    if "." in source_table:
        tail = source_table.split(".", 1)[1]
        aliases.add(tail.lower())
        # If the tail has a domain-prefix like cm_/fm_/pm_, the stripped
        # version often matches a user's word (cm_enrollments → enrollments)
        m = re.match(r"^(?:cm|fm|pm|hr|kg|akg)_(.+)$", tail.lower())
        if m:
            aliases.add(m.group(1))
    # Crude singular/plural — both forms count
    for base in list(aliases):
        if base.endswith("ies") and len(base) > 3:
            aliases.add(base[:-3] + "y")
        elif base.endswith("s") and len(base) > 2 and not base.endswith("ss"):
            aliases.add(base[:-1])
        else:
            aliases.add(base + "s")
    return {a for a in aliases if len(a) > 1}


@dataclass
class _EntityCandidate:
    """One entity scored against the question."""
    name: str                 # PascalCase entity name, e.g. "Person"
    table: str                # materialized table name, e.g. "entity_person"
    score: float              # higher = more relevant
    matched_aliases: list[str] = field(default_factory=list)


def _score_entity(entity_name: str, source_table: str, description: str,
                  question_tokens: set[str]) -> _EntityCandidate:
    """Score one entity's relevance to a tokenized question. Returns a
    candidate with score 0 if no match — caller filters."""
    aliases = _entity_aliases(entity_name, source_table)
    matched = sorted(aliases & question_tokens)
    score = 0.0
    if matched:
        # Strong signal: the question literally names the entity
        score += 2.0 * len(matched)
    # Soft signal: description word overlap (description-token ∩ question-token)
    if description:
        desc_tokens = _tokenize(description)
        overlap = desc_tokens & question_tokens
        if overlap:
            score += 0.5 * len(overlap)
    return _EntityCandidate(
        name=entity_name,
        table=f"entity_{re.sub(r'_+', '_', re.sub(r'(?<!^)(?=[A-Z])', '_', entity_name)).lower().strip('_')}",
        score=score,
        matched_aliases=matched,
    )


@dataclass
class ScopedSchema:
    """Result of scope_schema_doc: which entities/edges to render and why.
    The caller still does the rendering — this just decides the SET."""
    entity_names: list[str]                      # PascalCase, in priority order
    entity_tables: list[str]                     # e.g. ["entity_person", ...]
    edge_tables: list[str]                       # connecting edges to include
    fail_open: bool = False                      # True when no entity matched / broad
    rationale: str = ""                          # human-readable why
    # The high-signal entities that warrant a FULL dossier in the rendered doc.
    # None → every entity in entity_names gets its dossier (the focused case).
    # When the scope is deliberately WIDENED for a complex question, this holds
    # just the matched/focal entities so the prompt shows all tables (to join)
    # but only the focal dossiers (to keep prefill bounded).
    focus_entities: list | None = None


# A question with this many content tokens the lexical matcher COULDN'T resolve
# is asking about things scoping can't name (synonyms like "CLC"→Center,
# values like "Bihar", "students"→Person). Widen to the full schema so the
# model can find + join those tables itself.
_COMPLEXITY_WIDEN_THRESHOLD = 4


def _cosine(a: list[float], b: list[float]) -> float:
    """Plain cosine — no numpy dependency (vectors are 1024-d, called ~38×)."""
    dot = s = t = 0.0
    for x, y in zip(a, b):
        dot += x * y; s += x * x; t += y * y
    if s == 0 or t == 0:
        return 0.0
    return dot / ((s ** 0.5) * (t ** 0.5))


# A 1-hop neighbor that's only LOOSELY connected (a leaf off one chosen entity)
# is kept only if its own cosine is at least this fraction of the weakest chosen
# entity's cosine. On dense graphs this drops the long tail of join-valid-but-
# irrelevant tables that would otherwise balloon the scope to nearly everything.
# Bridges (neighbors joining TWO chosen entities) are kept regardless — dropping
# one would break a join path.
_NEIGHBOR_COSINE_FRAC = 0.85


def _neighbor_expand(chosen_names: list[str], edge_tables_all: list[str],
                     edge_endpoints: dict, max_entities: int,
                     *, scores: dict | None = None, floor: float | None = None):
    """1-hop graph expansion: pull in entities reachable by one edge from the
    chosen set (so JOINs stay valid) + the connecting edges.

    When `scores` (entity→cosine) and `floor` are given, a neighbor is kept only
    if it BRIDGES two chosen entities OR its own cosine clears `floor` — so an
    irrelevant leaf no longer drags its table into a dense-graph scope. Without
    scores it keeps every 1-hop neighbor (the original lexical-path behavior)."""
    chosen_set = set(chosen_names)
    links: dict[str, set] = {}        # neighbor -> set of chosen entities it touches
    edges_of: dict[str, list] = {}    # neighbor -> connecting edge tables
    intra_edges: list[str] = []       # edges between two chosen entities (always kept)
    for edge_tbl in edge_tables_all:
        frm, to = edge_endpoints.get(edge_tbl, (None, None))
        if not frm or not to:
            continue
        fin, tin = frm in chosen_set, to in chosen_set
        if fin and tin:
            intra_edges.append(edge_tbl)
        elif fin or tin:
            nb = to if fin else frm
            chosen_end = frm if fin else to
            links.setdefault(nb, set()).add(chosen_end)
            edges_of.setdefault(nb, []).append(edge_tbl)

    def _keep(nb: str) -> bool:
        if len(links[nb]) >= 2:                       # bridge — never drop
            return True
        if scores is None or floor is None:           # lexical path — keep all
            return True
        return scores.get(nb, 1.0) >= floor           # relevant leaf only

    kept = [nb for nb in links if _keep(nb)]
    # Fill the capped neighbor slots by RELEVANCE (cosine desc) when we have
    # scores — so the few slots go to the most on-topic neighbors, not whichever
    # sort alphabetically first. Falls back to name order on the lexical path.
    if scores is not None:
        kept.sort(key=lambda nb: (-scores.get(nb, 0.0), nb))
    else:
        kept.sort()
    expanded = list(chosen_names)
    relevant_edges = list(intra_edges)
    neighbors: set[str] = set()
    for nb in kept:
        if len(expanded) >= max_entities + 4:
            break
        expanded.append(nb)
        neighbors.add(nb)
        relevant_edges.extend(edges_of[nb])
    return expanded, sorted(set(relevant_edges)), neighbors


def scope_schema_doc(
    question: str,
    *,
    catalog: dict,                       # {table_name: [columns]} — kgbot's gateway.column_catalog
    entity_descriptions: dict | None = None,  # {entity_name: description} from ontology.yaml
    edge_endpoints: dict | None = None,  # {edge_table: (from_entity, to_entity)}
    max_entities: int = 20,
    entity_vectors: dict | None = None,  # {entity_name: vector} — enables SEMANTIC scoping
    question_vector: list | None = None, # the question embedded in the same space
    value_seeds: list[str] | None = None,  # entity_* tables whose SAMPLED VALUES match
                                            # the question (column_vec) — forced into scope
) -> ScopedSchema:
    """Decide which entity_* and edge_* tables are relevant for THIS question.

    Algorithm:
      1. Tokenize the question
      2. Score every entity by alias matching + description word overlap
      3. Take the top max_entities by score
      4. Add 1-hop neighbors (entities reachable by a single edge from the
         scored set) so multi-table JOINs stay valid
      5. Include all edges that connect any pair in the chosen set
      6. If nothing scored → fail open (return full catalog) — never hide
         relevant tables when the heuristic is uncertain

    DB-agnostic: no entity names hardcoded; everything driven by `catalog`
    and `entity_descriptions`.
    """
    entity_descriptions = entity_descriptions or {}
    edge_endpoints = edge_endpoints or {}

    entity_tables_all = sorted(t for t in catalog if t.startswith("entity_"))
    edge_tables_all = sorted(t for t in catalog if t.startswith("edge_"))

    if not entity_tables_all:
        return ScopedSchema(
            entity_names=[], entity_tables=[], edge_tables=[],
            fail_open=True, rationale="catalog has no entity_ tables",
        )

    # ── SEMANTIC scoping ──────────────────────────────────────────────────
    # When entity vectors (one per entity, embedded from name+description+
    # dossier) and a question vector are available, rank entities by cosine
    # instead of lexical token-overlap. This catches relevance lexical misses
    # ("jobs" → Opening, "earnings" → Salary) without naming anything, at ~38
    # vectors / KG. Falls through to the lexical path when vectors are absent
    # (embedder down / KG not vectorized), so it's never worse than before.
    if entity_vectors and question_vector:
        scored = []
        for t in entity_tables_all:
            name = _pascal_from_table(t)
            vec = entity_vectors.get(name)
            if vec:
                scored.append((name, _cosine(question_vector, vec)))
        if scored:
            scored.sort(key=lambda nv: (-nv[1], nv[0]))
            score_map = dict(scored)
            chosen = [n for n, _ in scored[:max_entities]]
            # VALUE-BASED seeds: tables whose SAMPLED VALUES match the question
            # (a place / name / code the user typed lives in a column, not an
            # entity name). Force them into the focal set at top priority so the
            # right table — and its connecting edges — are scoped in. Entity-vector
            # cosine alone misses these (Location's name/dossier ≠ "Gurgaon").
            top_score = scored[0][1]
            for vt in (value_seeds or []):
                vn = _pascal_from_table(vt)
                if f"entity_{_snake_from_pascal(vn)}" not in entity_tables_all:
                    continue
                if vn not in chosen:
                    chosen.insert(0, vn)
                score_map.setdefault(vn, top_score)   # keep it + its neighbors
            cut = scored[min(max_entities, len(scored)) - 1][1]   # weakest chosen
            floor = _NEIGHBOR_COSINE_FRAC * cut
            expanded, relevant_edges, neighbors = _neighbor_expand(
                chosen, edge_tables_all, edge_endpoints, max_entities,
                scores=score_map, floor=floor)
            top = scored[0][1]
            return ScopedSchema(
                entity_names=expanded,
                entity_tables=[f"entity_{_snake_from_pascal(n)}" for n in expanded],
                edge_tables=relevant_edges,
                fail_open=False,
                focus_entities=chosen,
                rationale=(
                    f"semantic scope (cosine over dossiers): top {len(chosen)} "
                    f"by similarity (best={top:.2f}: {scored[0][0]}); "
                    f"+{len(neighbors)} 1-hop neighbor(s); {len(relevant_edges)} edge(s)"
                ),
            )

    q_tokens = _tokenize(question)
    if not q_tokens:
        return ScopedSchema(
            entity_names=_pascals_from_tables(entity_tables_all),
            entity_tables=entity_tables_all,
            edge_tables=edge_tables_all,
            fail_open=True,
            rationale="no meaningful tokens in question — full catalog",
        )

    # Score every entity. We need (entity_name, source_table) pairs — entity_name
    # is PascalCase of the table-name suffix; source_table info isn't strictly
    # needed if descriptions cover it.
    candidates: list[_EntityCandidate] = []
    for t in entity_tables_all:
        ent_name = _pascal_from_table(t)
        desc = entity_descriptions.get(ent_name, "")
        c = _score_entity(ent_name, source_table=t, description=desc,
                          question_tokens=q_tokens)
        if c.score > 0:
            candidates.append(c)

    if not candidates:
        return ScopedSchema(
            entity_names=_pascals_from_tables(entity_tables_all),
            entity_tables=entity_tables_all,
            edge_tables=edge_tables_all,
            fail_open=True,
            rationale="no entity matched question tokens — full catalog (fail open)",
        )

    # Top N by score (deterministic by name on tie)
    candidates.sort(key=lambda c: (-c.score, c.name))
    chosen = candidates[:max_entities]
    chosen_names = {c.name for c in chosen}

    # 1-hop neighbor expansion: any edge that has one endpoint in chosen_names
    # contributes its OTHER endpoint to the scope (so JOINs work). Cap at the
    # max_entities budget so we don't explode the scope.
    neighbors: set[str] = set()
    relevant_edges: list[str] = []
    for edge_tbl in edge_tables_all:
        frm, to = edge_endpoints.get(edge_tbl, (None, None))
        if not frm or not to:
            continue
        if frm in chosen_names or to in chosen_names:
            relevant_edges.append(edge_tbl)
            if frm not in chosen_names:
                neighbors.add(frm)
            if to not in chosen_names:
                neighbors.add(to)

    # Complexity check: how many content tokens did NOT resolve to any entity?
    # A question rich in unresolved tokens ("Bihar", "CLC", "students",
    # "dashboard", "flag"...) references things lexical scoping can't name —
    # starving it would force the model to guess joins blind. Widen to the full
    # schema, but keep full DOSSIERS only for the focal matched entities so the
    # prompt shows every table (to join) without ballooning to all dossiers.
    matched_tokens = set()
    for c in candidates:
        matched_tokens.update(c.matched_aliases)
    unmatched = q_tokens - matched_tokens
    if len(unmatched) >= _COMPLEXITY_WIDEN_THRESHOLD:
        focus = [c.name for c in chosen]
        return ScopedSchema(
            entity_names=_pascals_from_tables(entity_tables_all),
            entity_tables=entity_tables_all,
            edge_tables=edge_tables_all,
            fail_open=True,
            focus_entities=focus,
            rationale=(
                f"complex question ({len(unmatched)} unresolved terms) — broad "
                f"schema shown; full dossiers for focal entit"
                f"{'y' if len(focus)==1 else 'ies'}: {', '.join(focus) or '(none)'}"
            ),
        )

    # Add neighbors (up to budget) — preserve priority of explicit hits
    expanded = [c.name for c in chosen]
    for n in sorted(neighbors):
        if len(expanded) >= max_entities + 4:    # small headroom past max
            break
        expanded.append(n)

    return ScopedSchema(
        entity_names=expanded,
        entity_tables=[
            f"entity_{_snake_from_pascal(n)}" for n in expanded
        ],
        edge_tables=relevant_edges,
        fail_open=False,
        rationale=(
            f"matched {len(chosen)} entit{'y' if len(chosen)==1 else 'ies'} directly "
            f"({', '.join(c.name for c in chosen)}); "
            f"expanded with {len(neighbors)} 1-hop neighbor(s); "
            f"{len(relevant_edges)} edge(s)"
        ),
    )


# A schema with at most this many entities is conveyed IN FULL to the model
# every turn (all entities, columns, edges, dossiers, paths, summaries). Larger
# schemas fall back to per-question scoping (scope_schema_doc).
#
# Measured (2026-06-15) on real multi-step turns: scoping a mid-size KG (38
# entities) cut end-to-end turn latency ~1.7x (up to 2.3x) AND held correctness
# (85/89 vs the full-KG 86/89 regression baseline — within run-to-run noise, no
# new failure class; a tighter doc even FIXED one previously-wrong answer by
# reducing distraction). So the default scopes anything beyond a genuinely tiny
# demo KG; full-KG is kept only where the doc is small and the savings are
# negligible. Override via KGBOT_FULL_KG_MAX_ENTITIES (set high, e.g. 999, to
# restore the old always-full-KG behavior for rollback).
FULL_KG_MAX_ENTITIES = int(os.environ.get("KGBOT_FULL_KG_MAX_ENTITIES", "24"))


def full_kg_scope(catalog: dict) -> ScopedSchema:
    """A scope covering the ENTIRE KG — every entity_ and edge_ table.

    render_scoped_schema_doc then emits the COMPLETE schema (all columns + all
    dossiers + all relationship paths + all summaries) with no focal-gating.
    Used when the schema is small enough to convey in full (FULL_KG_MAX_ENTITIES),
    so the model never has to work from a partial view of the graph.
    """
    entity_tables = sorted(t for t in catalog if t.startswith("entity_"))
    edge_tables = sorted(t for t in catalog if t.startswith("edge_"))
    return ScopedSchema(
        entity_names=_pascals_from_tables(entity_tables),
        entity_tables=entity_tables,
        edge_tables=edge_tables,
        fail_open=True,            # render emits the full catalog
        focus_entities=None,       # no focal-gating → every dossier renders
        rationale=(
            f"full KG conveyed: {len(entity_tables)} entities, "
            f"{len(edge_tables)} edges (all columns + dossiers + paths + summaries)"
        ),
    )


def _pascal_from_table(table_name: str) -> str:
    """entity_batch_assessment → BatchAssessment."""
    stem = table_name.removeprefix("entity_")
    return "".join(p.capitalize() for p in stem.split("_") if p)


def _snake_from_pascal(name: str) -> str:
    """BatchAssessment → batch_assessment."""
    return re.sub(r"_+", "_",
                  re.sub(r"(?<!^)(?=[A-Z])", "_", name)).lower().strip("_")


def _pascals_from_tables(table_names) -> list:
    """Convenience: list of PascalCase names for a list of entity_ tables."""
    return [_pascal_from_table(t) for t in table_names]


# ─── render_scoped_schema_doc — produce the text the model actually reads ───


def _render_join_template(path) -> str:
    """Render a GraphPath's hop chain as a deterministic FROM/JOIN skeleton
    using the materialized naming convention (entity_<snake> with uid;
    edge_<from>_<verb>_<to> with from_uid/to_uid). The `forward` flag on each
    hop selects the correct join direction so the chain is always valid."""
    from kgbot.ontology_loader import _snake
    lines = [f"FROM entity_{_snake(path.from_entity)} t0"]
    prev = "t0"
    for i, h in enumerate(path.hops, start=1):
        edge_tbl = f"edge_{_snake(h.from_entity)}_{_snake(h.edge)}_{_snake(h.to_entity)}"
        je, jt = f"e{i}", f"t{i}"
        if h.forward:
            arrive = h.to_entity
            lines.append(f"  JOIN {edge_tbl} {je} ON {je}.from_uid = {prev}.uid")
            lines.append(f"  JOIN entity_{_snake(arrive)} {jt} ON {jt}.uid = {je}.to_uid")
        else:
            arrive = h.from_entity
            lines.append(f"  JOIN {edge_tbl} {je} ON {je}.to_uid = {prev}.uid")
            lines.append(f"  JOIN entity_{_snake(arrive)} {jt} ON {jt}.uid = {je}.from_uid")
        prev = jt
    return "\n".join(lines)


def _bfs_edge_path(adj: dict, start: str, goal: str, max_hops: int):
    """Shortest edge path start→goal as [(neighbor, edge_table, forward), …], or
    None. BFS, so it returns the fewest-hop chain. `adj[entity]` is a list of
    (neighbor_entity, edge_table, forward) where forward=True means the edge's
    from_uid is on the `entity` side."""
    from collections import deque
    q = deque([(start, [])])
    seen = {start}
    while q:
        node, path = q.popleft()
        if len(path) >= max_hops:
            continue
        for nb, etbl, fwd in adj.get(node, ()):  # type: ignore[arg-type]
            if nb == goal:
                return path + [(nb, etbl, fwd)]
            if nb not in seen:
                seen.add(nb)
                q.append((nb, path + [(nb, etbl, fwd)]))
    return None


def build_focal_join_paths(focal_entities, edge_endpoints, *,
                           max_hops: int = 4, max_paths: int = 6) -> list:
    """Connect the FOCAL entities with deterministic multi-hop JOIN templates,
    computed ON-DEMAND via BFS over the available edges.

    Fills the gap left by the pre-computed graph_paths, which only cover short
    (1–2 hop) chains: a question linking two entities 3–4 hops apart
    (Trainer → … → Assessment) otherwise has no join scaffold, so the model
    hand-rolls — and mis-joins — the chain. Returns
    [(from_entity, to_entity, join_template_str), …] for DEEP (≥2-hop) focal
    pairs only (1-hop pairs are trivial / already in graph_paths). Edge-uid
    convention, identical to _render_join_template. Fully data-agnostic: nothing
    but `edge_endpoints` ({edge_table: (from_entity, to_entity)}) drives it."""
    adj: dict = {}
    for etbl, ends in (edge_endpoints or {}).items():
        if not ends or len(ends) != 2:
            continue
        a, b = ends
        adj.setdefault(a, []).append((b, etbl, True))
        adj.setdefault(b, []).append((a, etbl, False))

    focal = [f for f in (focal_entities or []) if f in adj]
    out: list = []
    seen_pairs: set = set()
    for i in range(len(focal)):
        for j in range(i + 1, len(focal)):
            src, dst = focal[i], focal[j]
            if (src, dst) in seen_pairs:
                continue
            hops = _bfs_edge_path(adj, src, dst, max_hops)
            if not hops or len(hops) < 2:    # only DEEP chains; 1-hop is trivial
                continue
            seen_pairs.add((src, dst))
            tlines = [f"FROM entity_{_snake_from_pascal(src)} t0"]
            prev = "t0"
            for h, (nb, etbl, fwd) in enumerate(hops, start=1):
                je, jt = f"e{h}", f"t{h}"
                if fwd:
                    tlines.append(f"  JOIN {etbl} {je} ON {je}.from_uid = {prev}.uid")
                    tlines.append(f"  JOIN entity_{_snake_from_pascal(nb)} {jt} ON {jt}.uid = {je}.to_uid")
                else:
                    tlines.append(f"  JOIN {etbl} {je} ON {je}.to_uid = {prev}.uid")
                    tlines.append(f"  JOIN entity_{_snake_from_pascal(nb)} {jt} ON {jt}.uid = {je}.from_uid")
                prev = jt
            out.append((src, dst, "\n".join(tlines)))
            if len(out) >= max_paths:
                return out
    return out


def build_adjacency_join_keys(scope_entities, edge_endpoints, catalog, *,
                              banned: set | None = None, array_cols: dict | None = None,
                              max_pairs: int = 24) -> list:
    """The ONE concrete, type-correct join key for each ADJACENT pair of in-scope
    entities — so the model copies it verbatim instead of guessing and crashing on
    a `uid`(text)=`<x>_id`(int) mismatch (g07/g14) or a scalar `=` against an ARRAY
    FK (the trainers-centerwise failure). Covers the 1-hop pairs that
    build_focal_join_paths skips and graph_paths may not include.

    Emits, in preference order: a direct FK — `parent.id = ANY(child.<base>_id)`
    when the FK column is a Postgres ARRAY (a denormalized multi-valued FK like
    trainer.center_id = int[]), else the scalar `child.<base>_id = parent.id` —
    then the edge-uid join. Returns [(A, B, clause), …].

    Fully data-agnostic: driven only by edge_endpoints, the
    `<base>_id`/`<base>_ids`/`id`/`uid` materialization conventions, and the
    column's TYPE (array vs scalar) — no table-name or domain knowledge."""
    banned = {b.lower() for b in (banned or set())}
    array_cols = array_cols or {}
    names = list(scope_entities or [])
    nameset = set(names)

    def _snake(p):
        return _snake_from_pascal(p)

    def _cols(p):
        return {c.lower() for c in catalog.get(f"entity_{_snake(p)}", [])}

    def _is_array(child_snake, col):
        return col in {c.lower() for c in (array_cols.get(f"entity_{child_snake}", {}) or {})}

    def _find_fk(child, parent):
        """A clause joining `child` to `parent` via child's FK column (scalar or
        array), or None. Tries both `<parent>_id` and the plural `<parent>_ids`."""
        cs, ps = _snake(child), _snake(parent)
        ccols = _cols(child)
        for col in (f"{ps}_id", f"{ps}_ids"):
            if col in ccols and col not in banned:
                if _is_array(cs, col):
                    return f"entity_{ps}.id = ANY(entity_{cs}.{col})"
                return f"entity_{cs}.{col} = entity_{ps}.id"
        return None

    out: list = []
    seen: set = set()

    # 1) Direct FK joins among in-scope entities (scalar or array, type-correct).
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            key = frozenset((a, b))
            if key in seen:
                continue
            clause = _find_fk(b, a) or _find_fk(a, b)   # b-child-of-a preferred (old order)
            if clause:
                out.append((a, b, clause))
                seen.add(key)

    # 2) Edge-uid joins for adjacent in-scope pairs that lack a direct FK.
    for etbl, ends in (edge_endpoints or {}).items():
        if not ends or len(ends) != 2:
            continue
        frm, to = ends
        if frm in nameset and to in nameset and frozenset((frm, to)) not in seen:
            seen.add(frozenset((frm, to)))
            out.append((frm, to,
                        f"entity_{_snake(frm)}.uid = {etbl}.from_uid "
                        f"AND {etbl}.to_uid = entity_{_snake(to)}.uid"))
        if len(out) >= max_pairs:
            break

    return out[:max_pairs]


def _overlap_families(entity_tables: list, catalog: dict, banned: set) -> list[list[str]]:
    """Groups of entity tables whose column sets overlap heavily — the signature
    of denormalized/BI sources exporting the SAME facts at several grains
    (bva_fact vs extended_bva_v5 vs budget_vs_actual). The model must pick ONE
    deliberately; silently varying its pick across runs is a main source of
    inconsistent answers. Generic: pure column-set Jaccard, no name knowledge."""
    skip = {"uid", "label", "source_pk", "label_t1", "label_t2"}
    all_colsets = {}
    for t in entity_tables:
        all_colsets[t] = {c.lower() for c in catalog.get(t, [])
                          if c.lower() not in skip and c.lower() not in banned}
    # Pairing candidates need enough columns to overlap meaningfully; tiny
    # dimension tables (key+name) are excluded from PAIRING but still count
    # toward key ubiquity below.
    colsets = {t: cs for t, cs in all_colsets.items() if len(cs) >= 4}
    tables = list(colsets)
    parent = {t: t for t in tables}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Document frequency of each key-shaped column across ALL entity tables
    # (dimensions included — basing this only on wide tables skews the cutoff).
    # Ubiquitous keys (site_id/tenant_id-style, present in most tables) carry
    # no "same facts" signal — only DISCRIMINATIVE keys (<= half the tables)
    # count toward grouping.
    df: dict = {}
    for cs in all_colsets.values():
        for c in cs:
            if c != "id" and (c.endswith("_id") or c.endswith("_code") or c.endswith("_key")):
                df[c] = df.get(c, 0) + 1
    cutoff = max(2, len(all_colsets) // 2)
    disc_keys = {c for c, n in df.items() if n <= cutoff}

    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            inter = colsets[a] & colsets[b]
            # Same-facts duplicates share MANY discriminative dimension keys
            # (bva_fact vs extended_bva_v5 share 5-6), while merely-related
            # sibling tables (person vs employer, journal vs ledger) share <=2
            # (a tenant key + one association). >=3 separates them cleanly on
            # both relational and BI schemas.
            if (len(inter) >= 4
                    and len(inter & disc_keys) >= 3
                    and len(inter) / len(colsets[a] | colsets[b]) >= 0.5):
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[ra] = rb
    groups: dict = {}
    for t in tables:
        groups.setdefault(_find(t), []).append(t)
    return [sorted(g) for g in groups.values() if len(g) > 1]


def render_scoped_schema_doc(
    scope: ScopedSchema,
    *,
    catalog: dict,                       # {table_name: [columns]}
    banned: set | None = None,           # bare banned column names (PII on every table)
    banned_qualified: set | None = None,  # {"entity_person.name"} — banned only on that table
    pii_why: dict | None = None,          # {col|table.col: role} from the manifest's pii_policy (ingestion-authored)
    entity_descriptions: dict | None = None,
    entity_dossiers: dict | None = None,  # {EntityName: dossier text}
    graph_paths: list | None = None,      # GraphPath objects (filtered to scope)
    focal_paths: list | None = None,      # [(from,to,template)] computed deep joins
    direct_join_keys: list | None = None,  # [(A,B,clause)] exact 1-hop keys for adjacent pairs
    max_paths: int = 100,                 # effectively all paths (nothing dropped)
    include_dossiers: bool = True,        # False for count/metadata shapes (latency)
    row_counts: dict | None = None,       # {table: approx_rows} — sizes in the doc
    sparse_cols: dict | None = None,      # {table: {col: null_frac}} — emptiness flags
    code_glossary: dict | None = None,    # {concept: {columns, codes:{code:{label}}}}
    col_samples: dict | None = None,      # {table: {col: 'v1, v2, …'}} — example values
    array_cols: dict | None = None,       # {table: {col: 'int[]'}} — ARRAY-typed cols (match with = ANY)
    db_name: str = "",
) -> str:
    """Render a focused schema doc from a scope decision. The OUTPUT is what
    actually reaches the model — keep it compact and structured. Banned
    columns are stripped here too (defense in depth alongside the gateway).

    For fail-open scopes, this renders the FULL catalog (so we never hide
    relevant tables when the heuristic is uncertain).

    `include_dossiers=False` drops the verbose dossiers entirely (a COUNT
    question doesn't need entity briefings) — a big prefill saving.
    """
    banned = {b.lower() for b in (banned or set())}
    banned_qualified = {q.lower() for q in (banned_qualified or set())}
    # Role text for restricted columns comes from the manifest's pii_policy (an
    # ingestion/derive output, human-owned) — never hand-authored here.
    pii_why = {str(k).lower(): str(v) for k, v in (pii_why or {}).items()}
    entity_descriptions = entity_descriptions or {}
    entity_dossiers = entity_dossiers or {}
    # Dossiers are high-value context (semantics + pitfalls). The model has a
    # large window, so we load FULL dossiers for EVERY in-scope entity — output
    # quality beats prefill economy. (include_dossiers=False only for the rare
    # caller that wants a bare schema.) No focal-gating: render them all.
    dossier_targets = None if include_dossiers else set()

    lines: list[str] = []
    header = (
        f"Postgres schema for {db_name!r}. Read-only SELECT only." if db_name
        else "Knowledge graph schema. Read-only SELECT only."
    )
    lines.append(header)
    lines.append(
        "JOIN KEYS — every entity row has BOTH an integer `id` (plus integer foreign "
        "keys named `<parent>_id`) AND a text `uid`. Join EITHER way, but keep both "
        "sides the SAME type — never compare a `*_id`/`id` (integer) to a `uid` (text):\n"
        "  • FK / integer (simplest — prefer when the child has a `<parent>_id`): "
        "child.<parent>_id = parent.id\n"
        "  • edge / text uid: parent.uid = edge.from_uid  AND  edge.to_uid = child.uid"
    )
    if scope.fail_open:
        lines.append(
            "(full schema shown — every entity, column and relationship)"
        )

    entity_tables = scope.entity_tables or sorted(
        t for t in catalog if t.startswith("entity_"))
    # Bases of every entity (for denormalization detection): a `<X>_name` column on
    # a table whose `entity_<X>` ALSO exists means that entity's name is inlined
    # here (a denormalized BI fact, e.g. budget_vs_actual carrying funder_name +
    # project_name + category_name). The model otherwise reaches for entity+edge
    # joins (and mis-names edges) when a plain GROUP BY on the inline column works.
    _entity_bases = {t[len("entity_"):] for t in catalog if t.startswith("entity_")}
    for tbl in entity_tables:
        cols = catalog.get(tbl, [])
        _tbl_l = tbl.lower()
        kept, restricted = [], []
        for c in cols:
            cl = c.lower()
            if cl in banned:
                restricted.append((c, pii_why.get(cl, "")))
            elif f"{_tbl_l}.{cl}" in banned_qualified:
                restricted.append((c, pii_why.get(f"{_tbl_l}.{cl}", pii_why.get(cl, ""))))
            else:
                kept.append(c)
        if not kept:
            continue
        # Render ALL columns — the model must see every column to write correct
        # SQL (a truncated list hides analytical/filter columns and causes
        # "column does not exist" guesses). The window is large; nothing is cut.
        # Flag mostly-empty columns inline so the model doesn't aggregate a
        # near-empty column (a sparse totalbudget) over a fully-populated one.
        # A passive "[94% empty]" flag sitting next to the column was NOT enough
        # — the model still counted a placement rate off a 94%-NULL pipeline
        # column. So for severely-empty columns (>=85%) the annotation is now an
        # imperative right where the SQL gets written: don't count/filter/rate on
        # it. Data-agnostic: keyed only off null_frac, no column-name knowledge.
        tsparse = (sparse_cols or {}).get(tbl, {})
        # Clean-measure steer: a column with a `<col>_value` sibling is dirty
        # free-text (e.g. salary "14K + PF", ranges "50000-60000") whose `_value`
        # twin is the bounded numeric the build extracted. Without this, the model
        # runs SUM/AVG on the raw text and digit-concatenation explodes the result
        # (avg salary → ₹3.8B). Point every aggregation at the clean column.
        kept_set = set(kept)
        value_bases = {c[: -len("_value")] for c in kept
                       if c.endswith("_value") and c[: -len("_value")] in kept_set}
        tsamples = (col_samples or {}).get(tbl, {})
        tarray = (array_cols or {}).get(tbl, {})

        def _examples(c: str) -> str:
            """Show real example values so the model writes correct WHERE clauses
            — but ONLY for categorical-ish columns (few short values). Free-text /
            high-cardinality columns are skipped (noise + avoids dumping PII-ish
            free text). Banned columns never reach here (kept is tier-filtered)."""
            sv = tsamples.get(c)
            if not sv:
                return ""
            vals = [v.strip() for v in sv.split(",") if v.strip()]
            # Skip free-text (long individual values) and high-cardinality sets.
            # Gate on PER-VALUE length, not the total string: a medium-card enum
            # like lead.source (8 short values) is exactly what we WANT to show.
            if not vals or len(vals) > 12 or any(len(v) > 30 for v in vals):
                return ""
            if all(re.fullmatch(r"-?\d+(\.\d+)?", v) for v in vals):
                return ""                       # pure numbers (IDs/counts) → not a useful filter hint
            return "e.g. " + ", ".join(vals[:6]) + ("…" if len(vals) > 6 else "")

        def _annot(c: str) -> str:
            notes = []
            atype = tarray.get(c.lower(), tarray.get(c))
            if atype:                       # ARRAY column → must be matched with = ANY()
                notes.append(f"{atype} — multi-valued; match with `= ANY({c})`, not a scalar `=`")
            nf = tsparse.get(c.lower(), tsparse.get(c))
            if nf is not None:
                pct = round(nf * 100)
                notes.append(f"{pct}% NULL — do NOT count/filter/rate on this; "
                             f"use a populated column" if pct >= 85 else f"{pct}% empty")
            if c in value_bases:
                notes.append(f"free-text; for any SUM/AVG/MIN/MAX use {c}_value "
                             f"(clean numeric), never this column")
            ex = _examples(c)
            if ex:
                notes.append(ex)
            return f"{c} [{'; '.join(notes)}]" if notes else c

        rendered = ", ".join(_annot(c) for c in kept)
        rc = (row_counts or {}).get(tbl)
        # An ESTIMATE (pg_class.reltuples) — labelled so the model sizes tables with it
        # but never quotes it as a count answer (it runs COUNT(*) for that; see ANSWER RULES).
        size = f"  [~{rc:,} rows, est.]" if rc is not None else ""
        lines.append(f"  {tbl}({rendered}){size}")
        # Multi-grain dimension steer: a `<name>_canonical` column (added by the
        # ingestion `conform` step) means this entity holds MANY rows per real-world
        # thing — the same company under many ids AND spelling variants. The model
        # must GROUP BY the canonical key for a per-entity TOTAL ("top employers"),
        # else it scatters one company across dozens of buckets. Keyed only off the
        # column name → data-agnostic, appears for any conformed dimension.
        canon = [c for c in kept if c.endswith("_canonical")]
        if canon:
            base = canon[0][: -len("_canonical")]
            ent = _pascal_from_table(tbl).lower()
            lines.append(
                f"    [multi-grain: `{base}` has many spelling variants AND many ids for the "
                f"SAME real {ent} (e.g. 'X Ltd' / 'X Limited' / 'X (client)'). EVERY time you "
                f"aggregate, rank, count, average, or filter BY {ent} — 'top {ent}s', 'most … "
                f"per {ent}', 'average per {ent}', 'which {ent} has the most …', or a {ent} "
                f"nested inside a bigger question — you MUST GROUP BY {canon[0]} (the "
                f"deduplicated key) and use MIN({base}) as the display label. Grouping or "
                f"counting by id or raw `{base}` splits one {ent} across dozens of buckets and "
                f"undercounts it. Use id/`{base}` ONLY for per-engagement detail.]")
        # Name the restricted columns that EXIST but aren't selectable at this tier,
        # with their role (from pii_policy.why). The model then KNOWS what's there —
        # so it routes/aggregates around it instead of inventing a plausible PII
        # column (score_value) or wrongly declaring the data absent. Column NAMES +
        # roles only, never values; the gateway still blocks every query that
        # references them, so this leaks nothing it protects.
        if restricted:
            shown = restricted[:10]
            items = ", ".join(f"{c} ({w})" if w else c for c, w in shown)
            if len(restricted) > 10:
                items += f", …(+{len(restricted) - 10} more)"
            lines.append("    [restricted PII — exist but NOT selectable at your access tier; "
                         f"do not query them, aggregate/route around them: {items}]")
        # Denormalized-dimension steer: if this table inlines another entity's NAME
        # (`<X>_name` and `entity_<X>` exists), GROUP BY / filter on the column
        # directly — don't join to entity_<X> (which sends the model hunting for —
        # and mis-naming — edges). Data-agnostic: keyed only off `_name` + the
        # entity set, no table-name knowledge.
        denorm = sorted({c[: -len("_name")] for c in kept
                         if c.endswith("_name") and c[: -len("_name")] in _entity_bases})
        if denorm:
            cols = ", ".join(f"{b}_name" for b in denorm)
            lines.append(f"    [denormalized: {cols} are inline — GROUP BY / filter / display "
                         f"on these directly; no join to entity_{{{'/'.join(denorm)}}} needed]")
        ent_name = _pascal_from_table(tbl)
        # A dossier (richer briefing) supersedes the one-line desc when present
        # — it already covers what the entity represents, key columns, typical
        # questions, and pitfalls. Indent its lines under the table.
        show_dossier = dossier_targets is None or ent_name in dossier_targets
        dossier = entity_dossiers.get(ent_name, "") if show_dossier else ""
        if dossier:
            for dline in dossier.strip().splitlines():
                if dline.strip():        # skip internal blank lines (prompt noise)
                    lines.append(f"    {dline.rstrip()}")
        else:
            # Focal entities prefer the dossier; everyone else (and entities
            # with no dossier) fall back to the one-line description.
            desc = entity_descriptions.get(ent_name, "")
            if desc:
                lines.append(f"    desc: {desc.strip()}")
        # CORRECTION beats CONTRADICTION. A dossier was authored by an LLM that
        # never saw null_fracs, so it can describe a 94%-NULL column as a primary
        # "status: pending/started/completed" tracker — directly contradicting the
        # `[94% NULL]` flag on the column line above. The model then trusts the
        # richer prose and counts a rate off the empty column (placement rate came
        # out 0.16% instead of ~79%). So when a dossier NAMES a severely-empty
        # column, append a last-word correction (recency + it overrides the prose).
        # Data-agnostic: triggered only by null_frac, names no column patterns.
        if dossier:
            bad = [c for c in kept
                   if (tsparse.get(c.lower(), tsparse.get(c)) or 0) >= 0.85
                   and re.search(rf"\b{re.escape(c)}\b", dossier)]
            if bad:
                cols = ", ".join(sorted(bad))
                lines.append(
                    f"    ⚠ CORRECTION: {cols} is mostly NULL despite the briefing "
                    f"above — do NOT count, filter, or compute a rate on it. For an "
                    f"outcome/rate, use a fully-populated column (a plain COUNT(*) "
                    f"FILTER shows which), and sanity-check the result against this "
                    f"table's [~rows] count.")

    # Overlapping-table families: same facts at different grain/detail. Without
    # this the model silently picks a DIFFERENT member per run (each with its own
    # column names for the same measure) → inconsistent answers run-to-run.
    families = _overlap_families(entity_tables, catalog, banned)
    if families:
        lines.append("")
        lines.append(
            "OVERLAPPING TABLES — each group below holds the SAME underlying "
            "facts at different grain/detail. PICK ONE table per question (the "
            "one whose columns directly name the measure asked); NEVER mix or "
            "sum across tables of one group (double-counting):")
        for fam in families:
            labelled = [f"{t} (~{(row_counts or {}).get(t):,} rows)"
                        if (row_counts or {}).get(t) is not None else t for t in fam]
            lines.append("  ~ " + "  |  ".join(labelled))

    if scope.edge_tables:
        lines.append("")
        lines.append("Edge tables (use for JOINs — each has from_uid, to_uid):")
        for edge in scope.edge_tables:        # ALL edges — every relationship
            lines.append(f"  {edge}")

    # Direct (1-hop) join keys for adjacent in-scope pairs. The generic FK-vs-uid
    # header + bare edge names left the model to GUESS the exact key for a single
    # hop, and it picked a type-mismatched one (`batch.uid = enrollment.batch_id`)
    # that crashes. These are the precomputed, same-type keys — use verbatim.
    if direct_join_keys:
        in_scope = set(scope.entity_names or [])
        pairs = [(a, b, c) for (a, b, c) in direct_join_keys
                 if a in in_scope and b in in_scope]
        if pairs:
            lines.append("")
            lines.append("Direct join keys (the EXACT key for each adjacent pair — copy "
                         "verbatim; both sides are already the same type):")
            for a, b, clause in pairs[:max_paths]:
                lines.append(f"  {a} ↔ {b}:  {clause}")

    # Pre-aggregated summary tables: for any in-scope entity that has rollups
    # (summary_<entity>_totals / summary_<entity>_by_<fk>), surface them so the
    # model answers aggregate questions from a tiny pre-rolled table instead of
    # scanning the full entity. Owned-by matching uses the exact _totals/_by_
    # suffix so "batch" doesn't capture "batch_session"'s summaries.
    # Render summaries for ALL in-scope entities (the big window makes the old
    # focal-gating unnecessary — more pre-aggregated routing options = better,
    # cheaper answers).
    scoped_snakes = [t.removeprefix("entity_") for t in (scope.entity_tables or [])]
    summary_lines: list[str] = []
    for tbl in sorted(t for t in catalog if t.startswith("summary_")):
        rest = tbl[len("summary_"):]
        owner = next((s for s in scoped_snakes
                      if rest == f"{s}_totals" or rest.startswith(f"{s}_by_")), None)
        if owner is None:
            continue
        cols = [c for c in catalog.get(tbl, []) if c.lower() not in banned]
        summary_lines.append(f"  {tbl}({', '.join(cols)})")
    if summary_lines:
        lines.append("")
        lines.append("Optional pre-aggregated SUMMARY tables. A plain COUNT(*) ... GROUP BY on "
                     "the base entity is reliable and preferred for totals/rankings. If you DO "
                     "use a `_by_<fk>` summary, note it has MULTIPLE rows per entity (one per "
                     "breakdown col such as status) — `n` is each breakdown's count, so a "
                     "per-entity total/ranking REQUIRES `SUM(n) ... GROUP BY <entity>`; a bare "
                     "`n` with ORDER BY returns one breakdown row and mis-ranks:")
        lines.extend(summary_lines)

    # Relationship paths: pre-computed multi-hop JOIN templates. Render only
    # those whose BOTH endpoints are in the current scope, so the block stays
    # relevant + compact. The model picks one of these instead of inventing a
    # join chain.
    if graph_paths:
        in_scope = set(scope.entity_names or [])
        relevant = [p for p in graph_paths
                    if getattr(p, "from_entity", None) in in_scope
                    and getattr(p, "to_entity", None) in in_scope]
        if relevant:
            lines.append("")
            lines.append("Relationship paths (ready join chains — adapt the SELECT/WHERE):")
            for p in relevant[:max_paths]:
                purpose = (getattr(p, "purpose", "") or "").strip()
                head = f"  {p.from_entity} → {p.to_entity}"
                if purpose:
                    head += f"  — {purpose}"
                lines.append(head)
                for jl in _render_join_template(p).splitlines():
                    lines.append(f"  {jl}")

    # Computed multi-hop paths: BFS-derived join chains between the focal entities
    # for the cases the pre-computed graph_paths don't cover (3-4 hop chains). The
    # model picks one of these instead of inventing — and mis-joining — a deep chain.
    if focal_paths:
        in_scope = set(scope.entity_names or [])
        deep = [(s, d, tmpl) for (s, d, tmpl) in focal_paths
                if s in in_scope and d in in_scope]
        if deep:
            lines.append("")
            lines.append("Multi-hop join paths (computed for the focal entities — adapt SELECT/WHERE):")
            for s, d, tmpl in deep[:max_paths]:
                lines.append(f"  {s} → {d}")
                for jl in tmpl.splitlines():
                    lines.append(f"  {jl}")

    # Code glossary: decode coded column values (SR → South Region). Curated +
    # human-approved (akg glossary), so it's grounded, not the model guessing. The
    # model must EXPAND codes in its answer and may filter by them. Only concepts
    # whose columns are in scope are shown, to keep it compact.
    if code_glossary:
        in_scope_cols = set()
        for t in (scope.entity_tables or []):
            ent = _pascal_from_table(t)
            for c in catalog.get(t, []):
                in_scope_cols.add(f"{ent}.{c}")
        gloss_lines: list[str] = []
        for concept, info in code_glossary.items():
            if not isinstance(info, dict):
                continue
            cols = info.get("columns", []) or []
            if in_scope_cols and not any(c in in_scope_cols for c in cols):
                continue
            codes = info.get("codes", {}) or {}
            pairs = [f"{code}={v.get('label')}" for code, v in codes.items()
                     if isinstance(v, dict) and v.get("label")]
            if not pairs:
                continue
            uniq_cols = sorted({c.split(".", 1)[-1] for c in cols})
            gloss_lines.append(f"  {concept} (columns: {', '.join(uniq_cols)}): " + "; ".join(pairs))
        if gloss_lines:
            lines.append("")
            lines.append("CODE GLOSSARY — these columns store CODES; when you show such a "
                         "value, prefer its full label (e.g. 'South Region (SR)'). You may "
                         "GROUP BY / filter on the raw code. Same code = same meaning across "
                         "the listed columns:")
            lines.extend(gloss_lines)

    if scope.rationale:
        lines.append("")
        lines.append(f"# scope: {scope.rationale}")
    return "\n".join(lines)


# ─── relevant_history — pick the past turns this question actually needs ────

# Shapes that carry no useful prior context (smalltalk turn + metadata turn
# don't tell you anything about the current analytical thread).
_DROP_SHAPES_FROM_HISTORY = frozenset({"smalltalk", "metadata"})


def relevant_history(
    question: str,
    history,                       # iterable of past turn objects (duck-typed)
    *,
    max_turns: int = 3,
    min_overlap: int = 1,
) -> list:
    """Return the past turns whose topic overlaps the current question.

    Today's pipeline dumps the last N turns into the prompt regardless of
    relevance. That's noise when the user pivots topics ("how many trainers"
    → "what's the weather"). This function:
      - skips smalltalk / metadata turns (no analytical context to carry)
      - scores remaining turns by token overlap with the current question
      - returns up to `max_turns`, most recent first, that meet `min_overlap`

    `min_overlap=1` because stopwords are already stripped — one shared
    domain word (e.g. "trainer") is a real topic-continuity signal. Tighten
    to 2+ when the caller wants stricter matching.

    Duck-typed: each turn object only needs a `.question` attribute (and
    optionally `.shape`). Works with any memory implementation.
    """
    q_tokens = _tokenize(question)
    if not q_tokens:
        return []

    selected = []
    # Walk history newest → oldest (memory is usually a chronological list)
    for turn in reversed(list(history or [])):
        if getattr(turn, "shape", None) in _DROP_SHAPES_FROM_HISTORY:
            continue
        past_q = getattr(turn, "question", "") or ""
        past_tokens = _tokenize(past_q)
        overlap = q_tokens & past_tokens
        if len(overlap) >= min_overlap:
            selected.append(turn)
            if len(selected) >= max_turns:
                break

    # A follow-up ("what about Cisco?", "and last year?") may share NO tokens with
    # the turn it continues, yet NEEDS it to be resolvable. Guarantee the immediate
    # prior substantive turn is carried for follow-ups — so a topic-PIVOT follow-up
    # keeps its referent instead of becoming a dangling "what about <X>?".
    from kgbot.memory import is_followup
    if is_followup(question):
        newest = next((t for t in reversed(list(history or []))
                       if getattr(t, "shape", None) not in _DROP_SHAPES_FROM_HISTORY), None)
        if newest is not None and newest not in selected:
            selected.insert(0, newest)
            selected = selected[:max_turns]

    # Return in chronological order (oldest first) so the prompt reads naturally
    return list(reversed(selected))
