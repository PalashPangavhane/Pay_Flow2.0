"""turn() — the single entry point for one chat turn.

Integrates Weeks 1-2: context_builder (scope) + tools (gateway dispatch) +
prompts (per-shape system message). The model gets per-shape instructions
+ scoped schema + relevant history + tool definitions, then runs a tool-
calling loop until it emits `answer(text=...)` or hits max_steps.

This replaces the old multi-stage pipeline (classify→guard→write SQL→
exec→summarize). Now: ONE LLM session per turn, model decides which tools
to call.

Design rules:
  - DB and tier are bound at session start; the model NEVER picks them
  - The gateway is the security boundary; every tool dispatch goes through it
  - Output: an Answer dataclass — text, refused?, reason, trace
  - The agent is the LLM; this function orchestrates around it
  - LLM and memory are dependency-injected (duck-typed) — testable with mocks
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from kgbot.orchestrator.sql_ground import ground_sql, grounded_hint
from kgbot.orchestrator.context_builder import (
    FULL_KG_MAX_ENTITIES, build_adjacency_join_keys, build_focal_join_paths,
    classify_shape, full_kg_scope,
    relevant_history, render_scoped_schema_doc, scope_schema_doc,
)
from kgbot.orchestrator.entity_vectors import entity_vectors_for
from kgbot.orchestrator.list_all import try_list_all
from kgbot.orchestrator.prompts import system_prompt_for
from kgbot.orchestrator.smalltalk import classify_smalltalk
from kgbot.orchestrator.tools import (
    ToolContext, build_tools_for, dispatch, is_terminator, tool_to_openai_schema,
)


# ─── result type ─────────────────────────────────────────────────────────


@dataclass
class TraceStep:
    """One step the agent took during this turn. Useful for debugging /
    audit / future evaluation. Not consumed by users."""
    kind: str              # 'tool_call', 'final', 'refused', 'classify'
    name: str = ""         # tool name, shape, etc.
    detail: str = ""       # brief detail (truncated for log size)
    elapsed_ms: int = 0
    args: dict = field(default_factory=dict)


@dataclass
class Answer:
    """The result of one chat turn."""
    text: str = ""
    refused: bool = False
    reason: str = ""
    shape: str = ""         # the question shape the classifier picked
    steps: int = 0          # tool calls the agent made
    trace: list = field(default_factory=list)


# ─── canned smalltalk paths ──────────────────────────────────────────────

_SMALLTALK_REPLIES = {
    "greet":   "Hi — I help with questions about this knowledge graph. Ask about counts, comparisons, or specific entities.",
    "thanks":  "You're welcome.",
    "help":    "I answer analytical questions against a knowledge graph: counts, comparisons, trends, lookups. I won't show PII. Try: 'how many active trainers?' or 'compare Q3 vs Q2 enrollments'.",
    "bye":     "Goodbye.",
}


def _smalltalk_text(question: str) -> str:
    kind = classify_smalltalk(question)
    return _SMALLTALK_REPLIES.get(kind, _SMALLTALK_REPLIES["help"])


# ─── memory access helpers (duck-typed) ──────────────────────────────────


def _history_from_memory(memory, question: str, tier: int) -> list:
    """Pull recent turns from a duck-typed memory and filter by relevance."""
    if memory is None:
        return []
    # Try common memory shapes
    raw = []
    if hasattr(memory, "_buf"):
        raw = list(getattr(memory, "_buf"))
    elif hasattr(memory, "turns"):
        raw = list(memory.turns)
    elif hasattr(memory, "recent"):
        raw = list(memory.recent())
    # Filter to current tier or below (defense in depth — memory.write already does this)
    raw = [t for t in raw if getattr(t, "tier", tier) <= tier]
    return relevant_history(question, raw)


def _format_history_lines(turns) -> list[str]:
    """Render past turns as bullet lines for the system prompt."""
    if not turns:
        return []
    lines = []
    for t in turns:
        q = getattr(t, "question", "")
        # Some memory shapes have answer_summary; if not, just show the question
        ans = getattr(t, "answer_summary", "") or ""
        if ans:
            lines.append(f"- Q: {q} | A: {ans[:120]}")
        else:
            lines.append(f"- Q: {q}")
    return lines


# ─── catalog + descriptions extraction ───────────────────────────────────


def _catalog_for(gateway, db: str) -> dict:
    """Pull the column catalog through the gateway's endpoints layer."""
    try:
        return gateway.ep.column_catalog(db)
    except Exception:
        return {}


def _row_counts_for(gateway, db: str) -> dict:
    """{table: approx_row_count} so the schema doc can show table sizes (helps
    the model pick the right member of an overlapping-table family)."""
    try:
        return gateway.ep.get_table_rows(db)
    except Exception:
        return {}


def _sparse_for(gateway, db: str) -> dict:
    """{table: {col: null_frac}} for mostly-empty columns — annotated in the
    schema doc so the model avoids aggregating near-empty columns."""
    try:
        return gateway.ep.get_sparse_columns(db)
    except Exception:
        return {}


def _skills_for(gateway, db: str) -> str:
    """The data-agnostic domain brief (skills.md) for this KG, injected into the
    system prompt so answers are framed for the data's actual audience."""
    try:
        return gateway.get_skills(db) or ""
    except Exception:
        return ""


def _glossary_for(gateway, db: str) -> dict:
    """The approved code glossary for this KG — decodes coded column values so the
    model shows 'South Region (SR)' instead of bare 'SR'. {} if none."""
    try:
        return gateway.get_code_glossary(db) or {}
    except Exception:
        return {}


def _col_samples_for(gateway, db: str) -> dict:
    """{table: {col: 'v1, v2, …'}} sampled column values (from `akg embed-columns`)
    so the schema doc can show real example values. {} if not column-embedded."""
    try:
        return gateway.ep.column_samples(db)
    except Exception:
        return {}


def _array_cols_for(gateway, db: str) -> dict:
    """{table: {col: 'int[]'}} ARRAY-typed columns, so the schema doc can flag a
    denormalized array FK (trainer.center_id = int[]) → match with `= ANY(col)`,
    and the join-key generator can emit the array-safe join. {} if unavailable."""
    try:
        return gateway.ep.array_columns(db)
    except Exception:
        return {}


def _entity_descriptions_for(gateway, db: str) -> dict:
    """Extract {EntityName: description} from the profile's entity_meta."""
    try:
        prof = gateway.ep.get_schema_profile(db)
        return {em.name: em.description for em in (prof.entity_meta or []) if em.description}
    except Exception:
        return {}


def _entity_dossiers_for(gateway, db: str) -> dict:
    """Extract {EntityName: dossier} from the profile's entity_meta. Dossiers
    are richer per-entity briefings authored by adaptive-kg's dossier pass;
    empty when that pass hasn't run for this DB (older getattr guard keeps
    this working against EntityMeta versions without the field)."""
    try:
        prof = gateway.ep.get_schema_profile(db)
        return {em.name: getattr(em, "dossier", "")
                for em in (prof.entity_meta or []) if getattr(em, "dossier", "")}
    except Exception:
        return {}


def _entity_texts_for(catalog: dict, descriptions: dict, dossiers: dict) -> dict:
    """Build {EntityName: "name. description. dossier"} for EVERY entity in the
    catalog — the text embedded (once, cached) for semantic scoping. The dossier
    is the richest signal; description + name carry the rest. Entities without a
    dossier still get a vector from their name + description."""
    from kgbot.orchestrator.context_builder import _pascal_from_table
    texts = {}
    for t in catalog:
        if not t.startswith("entity_"):
            continue
        name = _pascal_from_table(t)
        parts = [name, descriptions.get(name, ""), dossiers.get(name, "")]
        texts[name] = ". ".join(p.strip() for p in parts if p and p.strip())
    return texts


def _graph_paths_for(gateway, db: str) -> list:
    """Pull pre-computed graph paths from the profile. Empty when the
    graph-path pass hasn't run for this DB (getattr guard keeps this working
    against older Profile versions without the field)."""
    try:
        prof = gateway.ep.get_schema_profile(db)
        return list(getattr(prof, "graph_paths", []) or [])
    except Exception:
        return []


def _edge_endpoints_for(gateway, db: str) -> dict:
    """Build {edge_table: (from_entity, to_entity)} from the profile's edge_meta.
    Falls back to longest-prefix-match against entity names if edge_meta absent."""
    try:
        prof = gateway.ep.get_schema_profile(db)
        if prof.edge_meta:
            out = {}
            for em in prof.edge_meta:
                # edge_meta names verbs and endpoints — we need the materialized table name
                # Use the kgbot convention: edge_<from_snake>_<verb_snake>_<to_snake>
                from kgbot.ontology_loader import _snake as _s
                tbl = f"edge_{_s(em.from_entity)}_{_s(em.name)}_{_s(em.to_entity)}"
                out[tbl] = (em.from_entity, em.to_entity)
            return out
    except Exception:
        pass
    return {}


# ─── ambient card pre-fetch ──────────────────────────────────────────────

# Shapes that never benefit from card pre-fetch: smalltalk is canned (handled
# earlier), metadata wants a structural listing not entity descriptions.
_NO_PREFETCH_SHAPES = frozenset({"smalltalk", "metadata"})

# Card text is free-text from SOURCE records — untrusted. Bound its length and
# scrub control chars before it lands in the (trusted) system prompt, matching
# memory.resolve()'s bounding pattern. Prevents prompt-injection / terminal-
# escape bytes from reaching the prompt or the REPL trace.
_CARD_TEXT_MAX = 300
_CARD_CTRL_RE = __import__("re").compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_card_field(s, cap: int) -> str:
    """Scrub control chars, collapse newlines, cap length — for untrusted card
    text/labels rendered into the prompt."""
    cleaned = _CARD_CTRL_RE.sub(" ", str(s or "")).replace("\n", " ").strip()
    return cleaned[:cap]


def _prefetch_cards(gateway, db: str, question: str, info, tier: int,
                    k: int = 4, memory=None) -> list[str]:
    """When the question names a specific instance, fetch the top-k matching
    cards through the gateway and render them as bullet lines for the prompt.

    Returns [] when: the shape doesn't want pre-fetch, no proper noun was
    detected, the semantic tunnel is off, or any error occurs. Pre-fetch is a
    quality enhancement, NEVER a blocker — every failure path yields [].
    """
    if info.shape in _NO_PREFETCH_SHAPES:
        return []
    if not getattr(info, "has_proper_nouns", False):
        return []
    if "semantic" not in (getattr(gateway.m, "tunnels", None) or []):
        return []
    # Search ONLY the named instances (proper nouns), NOT the whole question.
    # Passing the full sentence makes plainto_tsquery AND together common words
    # ("attendance", "center", "count") that match MILLIONS of rows in large
    # per-row card tables (e.g. card_attendance), turning a lookup into a ~90s
    # ts_rank+sort. The proper noun ("Pune Hub") is what this lookup is for.
    from kgbot.orchestrator.context_builder import _PROPER_NOUN_RE
    terms = " ".join(_PROPER_NOUN_RE.findall(question[1:])[:6]).strip()
    if not terms:
        return []
    try:
        cards = gateway.search_semantic(db, terms, k, tier=tier)
    except Exception:
        return []
    lines, anchors = [], []
    for c in cards or []:
        text = _clean_card_field(getattr(c, "text", ""), _CARD_TEXT_MAX)
        label = _clean_card_field(getattr(c, "label", "") or "?", 80)
        uid = _CARD_CTRL_RE.sub("", str(getattr(c, "uid", "") or ""))[:12]
        if not text:
            continue
        lines.append(f"- [{label}] {text} (uid={uid}…)")
        anchors.append(("", uid, label, text[:160]))   # (type, id, label, text) for follow-up resolve
    # Record the named instances this turn surfaced, tagged with the TIER they were
    # seen at, so a later follow-up ("and its budget?") resolves to the right entity.
    if memory is not None and anchors and hasattr(memory, "note"):
        try:
            memory.note(anchors, tier=tier, track=getattr(info, "shape", ""))
        except Exception:
            pass
    return lines


# Hard cap on guard refusals before we stop retrying and force an answer.
# ─── compound-SQL detector → escalate to reasoning ───────────────────────
# The FP4 model is reliable at simple single-table SQL but botches COMPOUND
# queries (deep joins + conditional aggregation + per-group + HAVING) — and
# enabling Nemotron's "detailed thinking" rescues exactly those (measured:
# a deep trainer-rate query failed think-off, succeeded think-on). But thinking
# is ~3-4x slower AND can drift on simple questions, so we turn it on ONLY when
# the question looks compound. Pure linguistic markers — data-agnostic, no entity
# or DB names — so it works on any KG.
_COMPOUND_RE = re.compile(
    r"\brates?\b|\bratios?\b|utiliz\w*|conversion|percentage|proportion|\bshare\b"  # conditional aggregation
    r"|divided by|\bfor each\b|(?<!as )\bper\s+\w+"                                  # per-group / derived
    r"|year[\s-]over[\s-]year|\btrend\b|\bcompared?\s+to\b|\bversus\b|\bvs\.?\b"      # comparison / time-series
    r"|\bat least\b|\bmore than\b|\bgreater than\b|\bfewer than\b|\bless than\b"      # HAVING thresholds
    r"|over[\s-]?budget|under[\s-]?budget|exceed\w*|surpass\w*|oversp\w*|overrun"     # variance / over-under a column
    r"|shortfall|deficit|surplus|\bvariance\b|went over|gone over"
    r"|above (?:the\s+)?(?:average|mean|median)|below (?:the\s+)?(?:average|mean|median)"  # aggregate-of-aggregate
    r"|for (?:the\s+)?(?:top|bottom|highest|lowest)\s+\d+.*\b(?:their|its|each)\b",   # top-N then per-group
    re.IGNORECASE,
)

# A superlative ("most/highest/…") whose answer is restricted to a SUB-POPULATION
# ("…for learners enrolled in X course") is a nested filter+aggregation+ranking — a
# multi-layer query the FP4 model botches think-off. Both halves must be present.
_SUPERLATIVE_RE = re.compile(
    r"\b(most|highest|largest|greatest|top|maximum|fewest|lowest|smallest|minimum"
    r"|average|median)\b", re.IGNORECASE)
_SUBFILTER_RE = re.compile(
    r"\benrolled in\b|\bregistered (?:in|for)\b|\bplaced (?:in|at|with)\b"
    r"|\bwho (?:were|are|have|had|got)\b|\bthat (?:were|are|have|had)\b"
    r"|\bin the \w+ (?:course|programme|program|batch|cohort|region|cent(?:er|re))\b",
    re.IGNORECASE)


def needs_compound_sql(question: str, shape: str = "") -> bool:
    """Heuristic: does this question likely need COMPOUND SQL (a rate/ratio, a per-
    group derived metric, a HAVING threshold, a variance/over-budget filter, a
    comparison/trend, a top-N-then-per-group, or a superlative over a sub-population)?
    Those are where 'thinking' pays off; plain counts and single-dimension rankings
    ('top 5 funders by spend') do NOT and stay fast."""
    if shape == "comparison":          # comparisons are inherently multi-part
        return True
    if shape in ("smalltalk", "metadata"):
        return False
    q = question or ""
    if _COMPOUND_RE.search(q):
        return True
    return bool(_SUPERLATIVE_RE.search(q) and _SUBFILTER_RE.search(q))   # nested filter+rank


# ─── report/insight detector + grounding directive ───────────────────────
# Open-ended narrative requests ("write a board insight…") let the model choose
# WHAT to query, and it then under-scopes (one slice / line item) and writes a
# confident, wrong report. We detect these and force figures to come from FULL
# aggregates over all rows, and "top/largest" to be ranked by a real aggregate.
_REPORT_RE = re.compile(
    r"\b(report|briefing|brief|insight|summary|summari[sz]e|overview|executive|"
    r"narrative|takeaways?|write[-\s]?up|memo|board)\b"
    r"|what'?s? working|where (?:should|to|we).{0,20}focus|red flags?"
    r"|concerns?.{0,15}recommendation",
    re.IGNORECASE,
)

_REPORT_GROUNDING = (
    "\n\nREPORT MODE — this is a narrative/insight request, so accuracy of every "
    "figure matters more than prose. RULES:\n"
    "1. EVERY number you cite must come from a query you actually ran that "
    "aggregates over ALL relevant rows (SUM/COUNT/AVG with GROUP BY over the whole "
    "table) — never a LIMIT-ed sample, a single row, or one line item.\n"
    "2. If you mention 'top', 'largest', or 'biggest' entities, FIRST rank them "
    "with an aggregate ORDER BY over the full table and use the real top — do NOT "
    "guess which entities are largest.\n"
    "3. Do not state any number you have not computed; omit it rather than estimate. "
    "Prefer fewer, verified figures over a fuller-but-unverified narrative."
)

# Lighter grounding for every analytical (non-report) turn — the report rules are
# a stronger superset. Targets the fabrication failures: inventing a column/score
# (g16), showing SQL that was never run (g18), and falsely claiming the data can't
# be queried when the schema clearly has it (g09).
_ANTIFAB_GROUNDING = (
    "\n\nGROUNDING: state only numbers, columns, and SQL that come from THIS schema "
    "and from queries you actually ran and saw return rows. Never invent a column, "
    "score, metric, or figure, and never display SQL you did not run. If something "
    "asked for is genuinely missing, name the specific table/column that's absent — "
    "do not claim a broad 'no such data' when the schema above contains it."
)

_SQL_BLOCK_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_FROMJOIN_RE = re.compile(r"\b(?:from|join)\s+([a-zA-Z_][\w.]*)", re.IGNORECASE)


def _tables_in(sql: str) -> set:
    """Bare table identifiers referenced after FROM/JOIN (schema-qualifier dropped)."""
    return {m.group(1).lower().rsplit(".", 1)[-1] for m in _FROMJOIN_RE.finditer(sql or "")}


def _strip_fabricated_sql(text: str, executed_sqls: list) -> tuple[str, int]:
    """Remove fenced SQL blocks from a user-facing answer that reference tables
    NONE of the turn's executed queries touched — SQL the model fabricated and
    presented as if it produced the answer (the g18 failure: a MySQL `cm_batches`
    `DATEDIFF` block shown while the real query was different). High precision: a
    reworded version of a real query still names the same `entity_*` tables and is
    kept; only genuinely un-run SQL (different tables / wrong dialect) is dropped."""
    if "```" not in (text or ""):
        return text, 0
    exec_tables: set = set()
    for s in executed_sqls or []:
        exec_tables |= _tables_in(s)
    n = 0

    def _repl(m):
        nonlocal n
        block = m.group(1)
        if not re.search(r"\bselect\b", block, re.IGNORECASE):
            return m.group(0)                         # not a SQL block — leave it
        btables = _tables_in(block)
        if btables and not (btables & exec_tables):   # names only un-run tables
            n += 1
            return "_(illustrative query omitted — it was not run)_"
        return m.group(0)

    return _SQL_BLOCK_RE.sub(_repl, text), n


def is_report_request(question: str) -> bool:
    """True for narrative/insight/report requests (which risk under-scoped,
    confident-but-wrong prose) → trigger full-aggregate grounding + reasoning."""
    return bool(_REPORT_RE.search(question or ""))


# ─── live progress streaming ──────────────────────────────────────────────
class _LiveTrace(list):
    """A trace list that also pushes each step to a callback the moment it's
    appended — so the REPL can show what the agent is doing mid-turn (classify
    → run SQL → rows back → write answer) instead of dumping it all at the end.
    Still a plain list, so Answer.trace and every existing consumer are unchanged.
    The callback is best-effort: a failing display never breaks the turn."""

    def __init__(self, cb: Optional[Callable] = None):
        super().__init__()
        self._cb = cb

    def append(self, step) -> None:
        super().append(step)
        if self._cb is not None:
            try:
                self._cb(step)
            except Exception:
                pass


def _result_preview(result: Any) -> str:
    """One-line human summary of a tool result for the live trace, e.g.
    '453 rows · cols: region,total · West,1200000'. Parses the CSV shape
    query_sql returns; falls back to a short slice for everything else."""
    s = str(result or "")
    if s.startswith("REFUSED") or s.startswith("QUERY ERROR"):
        return s[:100]
    if s.startswith("(no rows)"):
        return "0 rows"
    lines = [ln for ln in s.splitlines() if ln.strip()]
    if not lines:
        return "(empty)"
    header, body = lines[0], lines[1:]
    truncated = any(ln.startswith("…(") for ln in body)
    data = [ln for ln in body if not ln.startswith("…(")]
    n = f"{len(data)}+" if truncated else str(len(data))
    first = data[0][:60] if data else ""
    return f"{n} row{'' if n == '1' else 's'} · cols: {header[:50]} · {first}"


# Soft prompt guidance ("don't retry") isn't reliably obeyed, so the loop
# enforces it: after this many REFUSED results, bail to the forced answer.
_MAX_REFUSALS = 3

_REFUSAL_NUDGE = (
    "STOP. Your last query was refused by a guardrail. Do NOT retry the same "
    "approach. The cause is one of: SELECT * (list explicit columns instead); "
    "a banned PII column (use only the columns in the table signatures — ids, "
    "codes, status/categorical, and aggregates); or k-anonymity (return an "
    "AGGREGATE — COUNT/percentage/GROUP BY — not individual rows). If no valid "
    "query is possible, call `answer` now and state plainly what you cannot do."
)


def _refusal_hint(reason: str) -> str:
    """Cause-specific, actionable guidance for a guardrail REFUSAL — so the model
    fixes the RIGHT thing (drop a NAMED restricted column vs. switch to an
    aggregate) instead of self-diagnosing from a generic nudge. Injected on EVERY
    refusal (like _repair_hint), so a second, different-cause block still gets
    fresh, targeted guidance — guardrail blocks were previously recovered worse
    than ordinary SQL typos."""
    r = reason.lower()
    if "k-anon" in r or "below k" in r:
        return (
            "k-ANONYMITY block: that query would return too few INDIVIDUAL rows. "
            "Aggregates are EXEMPT — re-run as an aggregate over the cohort: a COUNT "
            "and/or PERCENTAGE per group, or a GROUP BY summary, never a list of "
            "individuals. Do NOT retry the row-level query. If the user genuinely "
            "needs individual detail, call `answer` and say individual-level detail "
            "isn't permitted at this access level.")
    if "banned" in r or "pii" in r:
        cols = (reason.split("[", 1)[1].rstrip("] ")
                if "[" in reason else "a personal/PII column")
        return (
            f"RESTRICTED-COLUMN block: your query referenced {cols}, which is masked "
            "at your access tier and effectively does not exist for you. Do NOT retry "
            "with it (or any other personal-identifier column). Re-run selecting only "
            "columns shown in the signatures (ids, codes, dates, status/categorical) "
            "plus aggregates; GROUP BY a code or id, never a name. If the question "
            "can't be answered without it, call `answer` and say that field is "
            "restricted at this access level.")
    return _REFUSAL_NUDGE

# A failed-to-EXECUTE query is fixable, so we DON'T count it as a guard refusal.
# Instead we feed the error back with a targeted hint and let the model rethink
# and retry (bounded self-repair) — far better than a blind retry.
_MAX_REPAIRS = 3

# Count-intent integrity: a "how many / count / total number" question must be
# answered from a live COUNT, never a stale ~rows estimate or a fabricated number.
# If the model tries to finalize a numeric count answer without running ANY query
# this turn, we reject once and force it to query.
_COUNT_Q = re.compile(r"\b(how many|number of|count of|total number|how much)\b", re.I)
_COUNT_GUARD_HINT = (
    "You answered a count / 'how many' question with a number but ran NO query this "
    "turn — that value is not trustworthy (it may be a stale ~rows estimate or a "
    "guess). Run a real SELECT COUNT(*) (add WHERE / COUNT(DISTINCT …) as needed) on "
    "the relevant entity table, then answer with that EXACT value.")


def _is_count_question(q: str) -> bool:
    return bool(_COUNT_Q.search(q or ""))


def _ran_any_query(trace: list) -> bool:
    return any(s.kind == "tool_call" and s.name == "query_sql" for s in trace)


# Shapes whose "how many" is about the SCHEMA (tables/columns), answerable from the
# schema doc — not a data COUNT — so the guard must not force a query on them.
_COUNT_GUARD_SKIP_SHAPES = {"metadata", "smalltalk"}


def _count_answer_unbacked(question: str, text: str, trace: list, shape: str = "") -> bool:
    """True when a data count question is being answered with a number but no query ran."""
    return (shape not in _COUNT_GUARD_SKIP_SHAPES and _is_count_question(question)
            and bool(re.search(r"\d", text or "")) and not _ran_any_query(trace))


def _repair_hint(error: str) -> str:
    """Turn a SQL execution error into an actionable repair instruction."""
    low = error.lower()
    hint = ("Your SQL did NOT execute — this is a FIXABLE query error, not a "
            "guardrail block. Read the error, re-check the schema (exact table/"
            "column names + the edge-join rules), correct the query, and call "
            "query_sql again.\nError: " + error)
    if "operator does not exist" in low and "text" in low and ("integer" in low or "bigint" in low):
        hint += ("\nLIKELY CAUSE: a JOIN compares a TEXT column to an INTEGER. Every entity "
                 "row has BOTH an integer `id` (plus integer foreign keys named `<parent>_id`) "
                 "AND a text `uid`. Pick ONE join convention and keep BOTH sides the SAME type:\n"
                 "  • FK / integer (simplest): child.<parent>_id = parent.id\n"
                 "  • edge / text uid: parent.uid = edge.from_uid  AND  edge.to_uid = child.uid\n"
                 "NEVER compare a `*_id`/`id` (integer) to a `uid` (text). Rewrite the offending "
                 "join so both columns are the same type — do NOT just resubmit the same SQL.")
    elif 'type "uid"' in low or "type uid" in low:
        hint += ("\nLIKELY CAUSE: 'uid' is a COLUMN, not a type — don't cast to uid. "
                 "Join entity.uid = edge.from_uid/to_uid directly.")
    elif "does not exist" in low and ("column" in low or "relation" in low):
        hint += ("\nLIKELY CAUSE: a column or table name is wrong. Use the EXACT "
                 "names from the schema; entity tables are entity_<snake>, edges "
                 "edge_<from>_<verb>_<to> with from_uid/to_uid.")
    elif "syntax error" in low:
        hint += "\nLIKELY CAUSE: SQL syntax — re-read the statement carefully."
    elif "ambiguous" in low:
        hint += "\nLIKELY CAUSE: an unqualified column — prefix every column with its table alias."
    return hint


# ─── forced final answer (graceful degradation on budget exhaustion) ──────


def _force_final_answer(llm, system_prompt: str, messages: list) -> str:
    """When the tool budget is spent without an `answer`, ask the model ONE
    more time — with NO tools — to write the best answer it can from the
    evidence gathered so far. Returns "" if the LLM has no plain chat() method
    or the call fails (caller then keeps the max_steps refusal)."""
    chat = getattr(llm, "chat", None)
    if not callable(chat):
        return ""
    evidence = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            evidence.append(f"[question] {m.get('content', '')}")
        elif role == "tool":
            evidence.append(f"[tool result] {str(m.get('content', ''))[:500]}")
    user = (
        "You have used your entire tool budget. Do NOT request more data. Using "
        "ONLY the evidence below, write the best answer you can for the user's "
        "question. If privacy guardrails blocked individual-level detail "
        "(k-anonymity), give the AGGREGATE picture instead (counts, percentages, "
        "per-group summaries). If you genuinely retrieved nothing usable, say "
        "briefly and plainly what you could not get and why.\n\n"
        + "\n".join(evidence)
    )
    try:
        return (chat(system_prompt, user) or "").strip()
    except Exception:
        return ""


# ─── output polish (deterministic) ───────────────────────────────────────


_PII_PATTERNS_TEXT = [
    # Belt-and-suspenders alongside the gateway's PII regex on result rows
    (r"\b\d{4}\s?\d{4}\s?\d{4}\b", "<redacted:aadhaar>"),
    (r"\b[A-Z]{5}\d{4}[A-Z]\b",   "<redacted:pan>"),
    (r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", "<redacted:email>"),
]


def _polish(text: str, *, watermark: str = "") -> str:
    """Final pass: strip CJK citation brackets, PII regex sweep, append freshness.

    Nemotron emits 【...】 citation brackets (a habit from its training data) and
    no prompt rule reliably stops it — it treated even a hard character ban as
    advisory. So we sanitize deterministically here: 【{json}】 tool tokens are
    dropped, 【table_name】 becomes a clean "(table_name)". This is the only place
    that guarantees the reader never sees a 【】.
    """
    import re
    out = text or ""
    out = re.sub(r"\s*【\s*(?:\{.*?\}|\[.*?\])\s*】", "", out)   # 【{"id":..}】 → drop
    out = re.sub(r"\s*【\s*([^】]*?)\s*】", r" (\1)", out)       # 【entity_x】 → " (entity_x)"
    out = out.replace("【", "(").replace("】", ")")              # safety net for strays
    for pat, repl in _PII_PATTERNS_TEXT:
        out = re.sub(pat, repl, out)
    out = out.strip()
    if watermark and watermark not in out:
        out = f"{out}\n\n_({watermark})_"
    return out


# ─── the turn function ──────────────────────────────────────────────────


def turn(
    question: str,
    *,
    db: str,
    tier: int,
    gateway,                       # GuardedGateway
    llm,                           # has chat_tools(system, messages, tools=...)
    memory: Any = None,            # optional Memory-like object
    max_steps: int = 7,
    # 0.0 = deterministic tool-calling: the same question takes the same path
    # every run. Sampling variance here meant the same question succeeded one
    # run and hedged the next — fatal for trust/demos. Creativity isn't needed
    # to write SQL; the answer's prose still reads fine at 0.
    temperature: float = 0.0,
    # Optional live-progress hook: called with each TraceStep the instant it is
    # recorded, so a REPL can show "running SQL → 453 rows → writing answer" as
    # it happens. None (default) = no streaming; behaviour is otherwise identical.
    trace_cb: Optional[Callable] = None,
    # Optional caller-owned TurnCache (persists across turns). Self-contained turns
    # are memoized by db+tier+watermark+question; follow-ups are never cached.
    cache: Any = None,
) -> Answer:
    """Run one chat turn end-to-end. Returns an Answer.

    Flow:
      1. classify shape (regex, microseconds)
      2. if smalltalk → canned reply, no LLM call
      3. scope schema doc + render text
      4. relevant history (filtered by topic overlap)
      5. tools = manifest-allowed tools
      6. build system prompt from per-shape template + context
      7. tool-calling loop until `answer` or max_steps
      8. polish output (PII regex + freshness watermark)
    """
    t0 = time.monotonic()
    trace: list[TraceStep] = _LiveTrace(trace_cb)

    # 1. Perimeter: empty/whitespace question
    if not (question or "").strip():
        return Answer(text="(empty question)", refused=True, reason="empty")

    # 2. Classify shape
    info = classify_shape(question)
    shape = info.shape
    trace.append(TraceStep(kind="classify", name=shape,
                            detail=";".join(info.evidence)))

    # 3. Smalltalk → no LLM, no gateway
    if shape == "smalltalk":
        return Answer(text=_smalltalk_text(question), shape=shape, trace=trace)

    # 3b. Result cache (overall, cross-session within the process): self-contained
    # turns only. A follow-up's answer depends on session memory whose referent
    # changes turn-to-turn, so caching it by text would later return the WRONG
    # answer — those are deliberately never cached. The key carries tier (no
    # cross-tier row leak) and the KG watermark (a rebuild auto-invalidates).
    _cacheable = cache is not None and shape != "followup"
    _ckey = None
    if _cacheable:
        try:
            _wm = gateway.get_freshness(db).render()
        except Exception:
            _wm = ""
        _ckey = cache.key(db, tier, _wm, question)
        _cached = cache.get(_ckey)
        if _cached is not None:
            import dataclasses
            trace.append(TraceStep(kind="cache", name="hit",
                                    detail="served from cache (same question, tier & KG version)"))
            return dataclasses.replace(_cached, trace=list(trace))

    # 3c. Resolve follow-ups: rewrite a deictic question ("what about Cisco?",
    # "and its utilization?") with the referent from session memory (prior entity
    # + question), so scoping AND the model target the right entity instead of a
    # dangling "it"/"that". No-op for non-follow-ups; tier-gated inside resolve()
    # so an entity seen at a higher tier is never surfaced into a lower-tier turn.
    if memory is not None and hasattr(memory, "resolve"):
        try:
            _rq = memory.resolve(question, tier)
        except Exception:
            _rq = question
        if _rq != question:
            trace.append(TraceStep(kind="resolve", name="followup",
                                    detail=_rq[len(question):].strip()[:90]))
            question = _rq

    # Escalate to Nemotron's "thinking" ONLY for compound-SQL questions (rates,
    # per-group, HAVING, comparisons, top-N-per-group) — it rescues the deep
    # queries FP4 otherwise botches, without the ~3-4x latency tax / answer drift
    # on simple ones (KGBOT_THINK=always|never overrides for A/B).
    _think_mode = os.environ.get("KGBOT_THINK", "auto").lower()
    _report = is_report_request(question)
    use_think = (_think_mode == "always") or (
        _think_mode != "never" and (needs_compound_sql(question, shape) or _report))
    if use_think:
        trace.append(TraceStep(kind="think", name="compound-sql",
                                detail="reasoning on (compound/report query detected)"))
    if _report:
        # Report/insight requests give the model latitude — and we measured it
        # then under-scopes ONE query and writes a confident, WRONG narrative
        # (cited a funder's spend at 27% of its true total, mis-named the "top"
        # funders). Force every figure to come from a FULL aggregate.
        trace.append(TraceStep(kind="report", name="grounding",
                                detail="report-mode: full-aggregate grounding enforced"))

    # 4. Scope schema
    catalog = _catalog_for(gateway, db)
    entity_descriptions = _entity_descriptions_for(gateway, db)
    entity_dossiers = _entity_dossiers_for(gateway, db)
    edge_endpoints = _edge_endpoints_for(gateway, db)
    graph_paths = _graph_paths_for(gateway, db)
    # Convey the ENTIRE KG when the schema fits the window. The requirement is
    # that nothing from the KG is missed; a modest schema is cheap against the
    # large context window, so we hand the model the whole graph (all entities,
    # columns, edges, dossiers, paths, summaries). Only larger schemas scope.
    n_entities = sum(1 for t in catalog if t.startswith("entity_"))
    if 0 < n_entities <= FULL_KG_MAX_ENTITIES:
        scope = full_kg_scope(catalog)
    else:
        # SEMANTIC scoping (opt-out: KGBOT_VECTOR_SCOPE=0): rank entities by
        # cosine over their name+description+dossier vectors. Only computed here,
        # on the scoped path, so small KGs never pay the question-embed. Falls
        # back to lexical inside scope_schema_doc when vectors are unavailable.
        entity_vecs: dict = {}
        qvec = None
        value_seeds: list = []
        if os.environ.get("KGBOT_VECTOR_SCOPE", "1").lower() not in ("0", "false", "off"):
            texts = _entity_texts_for(catalog, entity_descriptions, entity_dossiers)
            entity_vecs = entity_vectors_for(db, texts)
            from kgbot.embeddings import embed_query, vec_literal
            qvec = embed_query(question)
            # VALUE-BASED scoping: a literal the user named (a place / person /
            # code) lives in a COLUMN VALUE, not an entity name — and embedding
            # the WHOLE question dilutes that literal's signal. So embed each
            # PROPER NOUN ("Gurgaon") on its own and find the table whose sampled
            # values match via the column_vec embeddings, forcing it into scope
            # (so "Gurgaon" pulls in entity_location). Best-effort → entity-only.
            search_cols = getattr(gateway.ep, "search_columns_by_value", None)
            if callable(search_cols):
                try:
                    from kgbot.orchestrator.context_builder import _PROPER_NOUN_RE
                    terms = list(dict.fromkeys(_PROPER_NOUN_RE.findall(question[1:])))[:4]
                    for term in terms:
                        tv = embed_query(term)
                        if tv is None:
                            continue
                        for tbl in search_cols(db, vec_literal(tv), k=2):
                            if tbl not in value_seeds:
                                value_seeds.append(tbl)
                        if len(value_seeds) >= 3:
                            break
                except Exception:
                    value_seeds = []
        scope = scope_schema_doc(
            question,
            catalog=catalog,
            entity_descriptions=entity_descriptions,
            edge_endpoints=edge_endpoints,
            entity_vectors=entity_vecs,
            question_vector=qvec,
            value_seeds=value_seeds,
        )
    banned = set(gateway.m.banned_for(tier) or []) if hasattr(gateway.m, "banned_for") else set()
    banned_qualified = (set(gateway.m.banned_qualified_for(tier) or [])
                        if hasattr(gateway.m, "banned_qualified_for") else set())
    # Role text for restricted columns, straight from the manifest's pii_policy
    # (an ingestion/derive output, human-owned) — so the schema doc can name a
    # restricted column AND what it is, without ever exposing its values.
    pii_why = {k: (v.get("why") or "")
               for k, v in (getattr(gateway.m, "pii_policy", None) or {}).items()}

    # Deterministic enumeration: "list all X" / "show all the X (and their <attr>)"
    # is a recall task the LLM tends to summarize-and-drop (or fixate on one
    # column). Pull the FULL result set + accurate categorical breakdowns straight
    # from the gateway and format it complete — the model never decides what to
    # include, so nothing is dropped and no column is invented. Falls through to
    # the LLM path if the entity can't be resolved or the gateway refuses.
    _la = try_list_all(question, gateway, db, catalog, banned, tier, llm=llm)
    if _la is not None:
        _text, _table, _total = _la
        trace.append(TraceStep(kind="list_all", name=_table,
                                detail=f"enumerate {_total} rows + model overview"))
        _wm = ""
        try:
            _wm = gateway.get_freshness(db).render()
        except Exception:
            pass
        return Answer(text=_polish(_text, watermark=_wm), shape="list_all",
                      steps=0, trace=trace)

    # Load rich context for every real turn — the big window (num_ctx) makes
    # full dossiers worth it even for counts (pitfalls like COUNT FILTER prevent
    # wrong SQL). Output quality over prefill economy.
    # Computed deep join paths between the focal entities — BFS over the edges,
    # for the 3-4 hop chains the pre-computed graph_paths miss (so the model
    # doesn't hand-roll and mis-join a long chain). Cheap (~tiny prefill) and
    # data-agnostic; supplements graph_paths, never replaces them.
    focal_paths = build_focal_join_paths(scope.entity_names[:6], edge_endpoints)
    # Exact 1-hop join keys for adjacent in-scope pairs (the gap focal_paths/
    # graph_paths leave) — kills the uid=<x>_id type-mismatch crashes. Off-switch
    # KGBOT_DIRECT_JOINKEYS=0 for A/B against the old generic-header-only behavior.
    array_cols = _array_cols_for(gateway, db)
    direct_join_keys = ([] if os.environ.get("KGBOT_DIRECT_JOINKEYS") == "0"
                        else build_adjacency_join_keys(
                            scope.entity_names, edge_endpoints, catalog,
                            banned=banned, array_cols=array_cols))
    schema_doc = render_scoped_schema_doc(
        scope, catalog=catalog,
        banned=banned,
        banned_qualified=banned_qualified,
        pii_why=pii_why,
        entity_descriptions=entity_descriptions,
        entity_dossiers=entity_dossiers,
        graph_paths=graph_paths,
        focal_paths=focal_paths,
        direct_join_keys=direct_join_keys,
        row_counts=_row_counts_for(gateway, db),
        sparse_cols=_sparse_for(gateway, db),
        code_glossary=_glossary_for(gateway, db),
        col_samples=_col_samples_for(gateway, db),
        array_cols=array_cols,
        include_dossiers=True,
        db_name=db,
    )

    # 5. Relevant history
    history_turns = _history_from_memory(memory, question, tier)
    history_lines = _format_history_lines(history_turns)

    # 5b. Ambient card pre-fetch — when the question names a specific instance
    #     ("Pune Hub", "Tata"), fetch the relevant cards NOW and inject them as
    #     ambient context, so the model writes about them in the KG's own
    #     language instead of re-deriving from raw rows. Best-effort: any
    #     failure (semantic tunnel off, gateway error) just yields no cards.
    card_lines = _prefetch_cards(gateway, db, question, info, tier, memory=memory)
    if card_lines:
        trace.append(TraceStep(kind="prefetch", name="cards",
                                detail=f"{len(card_lines)} card(s) pre-fetched"))

    # 6. Build tools list
    tools = build_tools_for(getattr(gateway.m, "tunnels", None))
    tool_schemas = [tool_to_openai_schema(t) for t in tools]
    tool_ctx = ToolContext(db=db, tier=tier, gateway=gateway)

    # 7. System prompt (per-shape)
    system_prompt = system_prompt_for(
        shape=shape, db=db, schema_doc=schema_doc,
        tools=tools, history_lines=history_lines, card_lines=card_lines,
        skills=_skills_for(gateway, db),
    )
    if _report:
        system_prompt += _REPORT_GROUNDING
    elif shape not in ("smalltalk", "metadata"):
        system_prompt += _ANTIFAB_GROUNDING

    # 8. Agent loop
    messages = [{"role": "user", "content": question}]
    steps = 0
    final_text = ""
    refusals = 0          # guard refusals seen (REFUSED tool results)
    repairs = 0           # SQL execution errors self-repaired (QUERY ERROR results)
    count_guard_used = 0  # times we forced a count question to run a real COUNT

    for step in range(max_steps):
        try:
            res = llm.chat_tools(system_prompt, messages, tools=tool_schemas,
                                  temperature=temperature, think=use_think)
        except Exception as e:
            elapsed = int((time.monotonic() - t0) * 1000)
            return Answer(text=f"LLM unavailable: {e}", refused=True,
                          reason="llm_error", shape=shape, steps=steps,
                          trace=trace + [TraceStep("refused", "llm_error",
                                                     str(e), elapsed)])

        if not res.tool_calls:
            # Model produced final text without using the `answer` tool
            final_text = res.content
            if count_guard_used < 1 and _count_answer_unbacked(question, final_text, trace, shape):
                count_guard_used += 1
                trace.append(TraceStep("guard", "count_needs_sql",
                                        "count answer with no query — forcing COUNT(*)"))
                messages.append({"role": "assistant", "content": final_text})
                messages.append({"role": "user", "content": _COUNT_GUARD_HINT})
                continue
            trace.append(TraceStep("final", "no_tool_call", final_text[:120]))
            break

        # Append assistant message including tool_calls (OpenAI protocol)
        asst = {"role": "assistant", "content": res.content or ""}
        if res.raw_message and res.raw_message.get("tool_calls"):
            asst["tool_calls"] = res.raw_message["tool_calls"]
        messages.append(asst)

        # Process each tool call
        terminated = False
        for call in res.tool_calls:
            steps += 1
            step_t0 = time.monotonic()
            if is_terminator(call.name):
                _ft = call.arguments.get("text", "") or ""
                if count_guard_used < 1 and _count_answer_unbacked(question, _ft, trace, shape):
                    count_guard_used += 1
                    trace.append(TraceStep("guard", "count_needs_sql",
                                            "count answer with no query — forcing COUNT(*)"))
                    # Respond to the answer tool_call (protocol) with the rejection, then
                    # re-prompt; terminated stays False so the outer loop continues.
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": "REJECTED: a count question must be "
                                                "answered from a real COUNT(*) query."})
                    messages.append({"role": "user", "content": _COUNT_GUARD_HINT})
                    break
                final_text = _ft
                trace.append(TraceStep("final", "answer", final_text[:120],
                                        int((time.monotonic() - step_t0) * 1000)))
                terminated = True
                break
            # Schema-grounded pre-execution fix: rewrite an UNAMBIGUOUS column
            # near-miss (actuals → actual_total) against the live catalog before it
            # hits the DB — deterministic, stable run-to-run. Ambiguous ones aren't
            # touched (they fall to the grounded repair hint below).
            if call.name == "query_sql" and (call.arguments or {}).get("sql"):
                _gsql, _ = ground_sql(call.arguments["sql"], catalog)
                if _gsql != call.arguments["sql"]:
                    trace.append(TraceStep("ground", "autocorrect",
                                            "rewrote a column near-miss to its real name"))
                    call.arguments["sql"] = _gsql
            result = dispatch(call.name, call.arguments, tool_ctx)
            trace_detail = str(result)[:120]
            if call.name == "query_sql" and call.arguments.get("sql"):
                trace_detail = str(call.arguments.get("sql", ""))[:240]
            trace.append(TraceStep("tool_call", call.name,
                                    trace_detail,
                                    int((time.monotonic() - step_t0) * 1000),
                                    dict(call.arguments or {})))
            # For query_sql the tool_call step shows the SQL; add a second step
            # showing what came BACK (row count + first row) so the live trace
            # answers "what did the SQL return", not just "what did it ask".
            if call.name == "query_sql":
                trace.append(TraceStep("sql_result", call.name,
                                        _result_preview(result),
                                        int((time.monotonic() - step_t0) * 1000)))
            messages.append({"role": "tool", "tool_call_id": call.id,
                              "content": result})
            if str(result).startswith("QUERY ERROR"):
                # Fixable SQL error → SELF-REPAIR: feed the error + a targeted
                # hint back and let the model rethink + retry. Only after the
                # repair budget is spent does it count as a (terminal) refusal.
                if repairs < _MAX_REPAIRS:
                    repairs += 1
                    hint = _repair_hint(str(result))
                    # Anchor the re-prompt: if the failed query referenced invalid
                    # columns, hand the model the REAL column MENU (not just the bare
                    # "does not exist") so it picks an exact name instead of guessing.
                    if call.name == "query_sql" and (call.arguments or {}).get("sql"):
                        _, _inv = ground_sql(call.arguments["sql"], catalog)
                        gh = grounded_hint(_inv)
                        if gh:
                            hint += "\n" + gh
                    messages.append({"role": "user", "content": hint})
                    trace.append(TraceStep("repair", call.name,
                                            f"sql self-repair {repairs}/{_MAX_REPAIRS}"))
                else:
                    refusals += 1
            elif str(result).startswith("REFUSED"):
                refusals += 1
                # Feed back a CAUSE-SPECIFIC, actionable remedy immediately (named
                # column to drop, or "switch to an aggregate") — repeatable per
                # refusal, so a guardrail block recovers as well as a SQL typo does.
                if refusals <= _MAX_REFUSALS:
                    messages.append({"role": "user", "content": _refusal_hint(str(result))})
                    trace.append(TraceStep("refusal_hint", call.name,
                                            f"policy-refusal guidance {refusals}/{_MAX_REFUSALS}"))

        if terminated:
            break

        # Hard retry guard — models can ignore soft "don't retry" prompt text, so
        # enforce it in code: once refusals pile up, stop burning the budget and go
        # straight to the forced final answer (graceful "here's what I can't do").
        # (The per-refusal cause-specific hint above replaces the old one-shot nudge.)
        if refusals >= _MAX_REFUSALS:
            trace.append(TraceStep("refused", "retry_cap",
                                    f"{refusals} refusals — stopping early"))
            break

    if not final_text:
        # Tool budget exhausted without the model calling `answer`. Rather than
        # dump a bare "max_steps" refusal on the user, make ONE tool-free call
        # forcing the model to answer from the evidence already gathered — and
        # to fall back to an AGGREGATE/partial answer when guardrails blocked
        # the detailed query. Best-effort: if the LLM has no plain chat() or it
        # errors, we keep the original refusal.
        forced = _force_final_answer(llm, system_prompt, messages)
        if forced:
            final_text = forced
            trace.append(TraceStep("final", "forced", forced[:120]))
        else:
            return Answer(text="(no answer — max_steps reached without final response)",
                          refused=True, reason="max_steps", shape=shape,
                          steps=steps, trace=trace)

    # 9. Polish output (deterministic; freshness optional)
    watermark = ""
    try:
        wm = gateway.get_freshness(db).render()
        watermark = wm
    except Exception:
        pass
    # Evidence gate: drop any SQL the answer SHOWS but the turn never ran (g18).
    executed_sqls = [s.args.get("sql") for s in trace
                     if s.kind == "tool_call" and s.name == "query_sql"
                     and getattr(s, "args", None)]
    final_text, _stripped = _strip_fabricated_sql(final_text, executed_sqls)
    if _stripped:
        trace.append(TraceStep("grounding", "stripped_sql",
                                f"removed {_stripped} unexecuted SQL block(s)"))

    polished = _polish(final_text, watermark=watermark)

    ans = Answer(text=polished, shape=shape, steps=steps, trace=trace)
    # Store a clean, self-contained answer for reuse (never a refusal/follow-up).
    if _cacheable and _ckey is not None and not ans.refused:
        cache.put(_ckey, ans)
    return ans
