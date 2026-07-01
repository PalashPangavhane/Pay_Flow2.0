"""Generate `skills.md` — a per-KG DOMAIN BRIEF for the chatbot.

DATA-AGNOSTIC: the domain (finance / programmatic-M&E / HR / sales / …), the
audience, the terminology, and the output conventions are INFERRED by the LLM
from the actual entities, columns and sample values — nothing is hardcoded to
any one domain. kgbot loads this brief into its system prompt so answers are
framed for whoever actually uses this data (e.g. a finance officer gets currency
+ variance framing; a programme manager gets enrolment/placement framing).

Produced during KG making (alongside dossiers/graph-paths) and re-runnable.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from adaptive_kg.llm.client import LLMClient

_SYSTEM = (
    "You are a data analyst writing a short operating brief for an analytical "
    "chatbot that will answer business questions over ONE knowledge graph. Infer "
    "everything from the schema + sample values you are given — do NOT assume a "
    "domain; detect it. Be specific to THIS data; write nothing generic. CRITICAL: "
    "every table or column name you cite MUST appear VERBATIM in the schema you are "
    "given — never abbreviate, pluralize, rename, or invent a name. A wrong column "
    "name in this brief makes the chatbot write queries that fail."
)

_USER = """\
Here is the knowledge graph: its mission, entities (with columns), and a few
sample values per table.

MISSION: {mission}

SCHEMA + SAMPLES:
{schema}

Write `skills.md` — a concise (~250-450 word) markdown brief with these sections,
each SPECIFIC to this data:

## Domain
What kind of data this is (e.g. finance/grant accounting, programmatic/M&E, HR,
retail). One or two sentences, grounded in the actual tables/columns.

## Audience & framing
Who asks questions here and their expertise; how to address them. State the
OUTPUT conventions for that audience — what they care about (variance, trends,
ratios, totals, per-unit), and tone. For money, name the currency symbol and
say to use STANDARD comma grouping (1,234,567) plus a rounded scale word when
useful (e.g. ₹23.3 crore / $1.2M). Do NOT prescribe lakh/crore DIGIT-grouping
patterns like 1,23,456 — models mis-group them and misstate the value.

## Key concepts & terms
Domain vocabulary and ACRONYMS a user might type, mapped to the actual tables/
columns (e.g. "BVA = budget vs actual → entity_budget_vs_actual"). Only ones
THIS data supports.

## Answering well
2-4 concrete tips for great answers on this data (which table is authoritative
for which measure, how to name/label results, common groupings). If the data
holds BOTH a planned and a realized form of a measure (detect it from paired
columns — e.g. budget/actual, target/achieved, planned/incurred, forecast/actual),
say which everyday words map to which, and that the two are never interchangeable.

## Pitfalls
2-3 domain-specific gotchas a careless answer would hit. ALWAYS include the ones
that apply to THIS data: (a) OVERLOADED MEASURE WORDS — an everyday term that
could resolve to more than one column (e.g. a planned vs a realized amount, a
per-record vs a rolled-up total), and which column is the correct one; (b) PERIOD
SCOPING — if a period / fiscal-year / month column exists, a single-period total
MUST filter on it and the answer MUST state the period, because an unfiltered SUM
silently mixes every period together; (c) EMBEDDED TOTAL ROWS — if the data carries
its own total/subtotal rows (e.g. a "grand total" row), exclude them from aggregates.

Output ONLY the markdown, starting at `## Domain`. No preamble.
"""


# A SEPARATE focused call produces the machine-readable metric_config — embedding
# it in the freeform brief was unreliable (the model skipped the fence / duplicated
# it). Structured output → we wrap it in the one canonical fence the parser reads.
_METRIC_SYSTEM = (
    "You output ONLY a YAML object — no prose, no code fence, no commentary. It "
    "configures a chatbot's calculator with this dataset's domain numbers."
)
_METRIC_USER = """\
From this schema + sample values, output a YAML object with EXACTLY these keys:
  currency: the ISO code you infer (e.g. INR, USD) or null
  currency_symbol: e.g. ₹ or $ or null
  measure_bounds: a mapping of each money/measure concept you see to its plausible
    PER-RECORD [min, max] (e.g. monthly_salary: [1000, 500000]). {{}} if none.
  runway_implausible_months: months beyond which a budget "runway" is implausibly
    long for this domain (integer, e.g. 60)
  lexicons: this LOCALE's vocab, so detection isn't English/India-biased —
    unit_scales (number-scale WORDS this locale writes → multiplier, e.g.
    {{lakh: 100000, crore: 10000000}} for India, {{M: 1000000, B: 1000000000}} for
    the US — only the ones THIS data actually uses), currency_symbols (e.g. [₹]),
    benefit_terms (payroll add-ons that are NOT base pay, e.g. [pf, esi]),
    total_words (embedded total-row labels in this locale, e.g. [grand total]).
    Omit a key if the data gives no signal.
Base every value on the ACTUAL samples + domain. Output ONLY the YAML.

SCHEMA + SAMPLES:
{schema}
"""

_DEFAULT_METRIC_CONFIG = {
    "currency": None, "currency_symbol": None, "measure_bounds": {},
    "runway_implausible_months": 60, "lexicons": {},
}


def _generate_metric_config(schema: str, llm: LLMClient) -> dict:
    """Focused structured call → the domain's metric config (currency, plausible
    bounds, runway threshold). Falls back to a generic config on any failure."""
    try:
        # Nemotron spends heavily on reasoning before emitting; a small budget
        # returns empty (→ fallback). Give it room.
        resp = llm.chat(system=_METRIC_SYSTEM, user=_METRIC_USER.format(schema=schema),
                        max_tokens=8000, temperature=0.0)
        import yaml
        txt = (resp.content or "").strip()
        if txt.startswith("```"):
            txt = re.sub(r"^```[a-zA-Z]*\n?|```$", "", txt).strip()
        loaded = yaml.safe_load(txt) or {}
        if isinstance(loaded, dict) and loaded:
            cfg = dict(_DEFAULT_METRIC_CONFIG)
            cfg.update({k: v for k, v in loaded.items() if k in _DEFAULT_METRIC_CONFIG})
            return cfg
    except Exception:
        pass
    return dict(_DEFAULT_METRIC_CONFIG)


def _render_metric_block(cfg: dict) -> str:
    import yaml
    body = yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True).strip()
    return "## Metric config (machine-read by the calc tool — keep the fence)\n" \
           "```metric_config\n" + body + "\n```\n"


# A focused call for the QUERY VOCABULARY — the words a user types mapped to the
# data's terms. The main brief's prose missed these (a user's "jobs" never reached
# Opening.role; "Skilling Impact Bond" never reached the "SIB" the data stores), so
# a dedicated pass enumerates them thoroughly and grounds each in a real target.
_VOCAB_SYSTEM = (
    "You map the WORDS a business user types to the terms THIS dataset stores, so a "
    "chatbot can translate a question before querying. Ground every mapping in a "
    "real entity/column/value from the schema. Be thorough but invent nothing."
)
_VOCAB_USER = """\
List the QUERY VOCABULARY for this data as concise markdown bullets, each:
  `<user word(s)> → <data target>` (entity, entity.column, or a stored value)
Cover BOTH directions of mismatch:
- ACRONYMS / abbreviations: the full phrase a user types vs the short code the data
  stores, OR vice-versa (e.g. if the data stores "SIB", map "Skilling/Skill Impact
  Bond → SIB"; if it stores "FC", map "Foreign Contribution → FC").
- SYNONYMS: everyday words for an entity/measure that differ from the column names
  (e.g. "jobs / positions / vacancies → <opening-like entity>.role"; "students /
  learners → <person/enrollment entity>"; "company / firm → <employer entity>";
  "spend / expenditure → <actuals column>").
- OVERLOADED MEASURE WORDS: if an everyday money/metric word could map to MORE THAN
  ONE column — most often a planned vs a realized amount (budget/actual, target/
  achieved) — map it to the AUTHORITATIVE column and name the one it is NOT. But if
  NO column faithfully represents the word (e.g. a request for "income / receipts"
  when the data only tracks budget and spend, not money received), map it to the
  nearest available measure and mark it explicitly a PROXY — never present a stand-in
  as if it were an exact match. Never map one word to two measures silently.
Only mappings THIS schema supports (use the real entity/column/value names you see,
copied VERBATIM — never abbreviate or invent a column name).
Output ONLY the bullet list, no preamble.

SCHEMA + SAMPLES:
{schema}
"""


def _generate_vocabulary(schema: str, llm: LLMClient, avoid: str = "") -> str:
    """Focused call → a '## Query vocabulary' section mapping user terms to data
    targets. Empty string on failure (the brief still works without it)."""
    try:
        resp = llm.chat(system=_VOCAB_SYSTEM,
                        user=_VOCAB_USER.format(schema=schema) + avoid,
                        max_tokens=12000, temperature=0.0)
        body = (resp.content or "").strip()
        # keep mapping bullets; accept → or -> (models vary on the arrow)
        body = body.replace("->", "→")
        bullets = [ln for ln in body.splitlines()
                   if ln.lstrip().startswith(("-", "*", "•")) and "→" in ln]
        if bullets:
            return ("## Query vocabulary (expand the user's words to these before "
                    "querying)\n" + "\n".join("- " + b.lstrip("-*• ").strip()
                                              for b in bullets) + "\n")
    except Exception:
        pass
    return ""


# Sentinel columns the materializer adds to every entity — never user-meaningful,
# so they don't belong in a domain brief.
_SENTINEL_COLS = {"uid", "label", "label_t1", "label_t2", "source_pk", "id"}


def _materialized_cols(dsn: str, schema: str, ont, dbname: str | None = None) -> dict:
    """Real columns of each MATERIALIZED `entity_*` table — the truth the chatbot
    actually queries. profile.json lists SOURCE columns, and some (e.g. a `budget` or
    `open_po` that got aggregated/renamed) DON'T survive into the entity; a brief that
    cites them makes the chatbot write failing queries. Returns {EntityName: [col,...]};
    empty on ANY failure, so generation gracefully falls back to source columns."""
    try:
        import psycopg
        from adaptive_kg.review.code_glossary import _entity_tables
        ent = _entity_tables(ont)                # {entity_table: (EntityName, src)}
        kw = {"dbname": dbname} if dbname else {}
        out: dict = {}
        with psycopg.connect(dsn, connect_timeout=10, autocommit=True, **kw) as conn:
            rows = conn.execute(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema=%s AND table_name LIKE 'entity_%%' "
                "ORDER BY table_name, ordinal_position", (schema,)).fetchall()
        for tbl, col in rows:
            if tbl in ent:
                out.setdefault(ent[tbl][0], []).append(col)
        return out
    except Exception:
        return {}


def _schema_brief(ont, profile: dict, max_tables: int = 40, samples_per: int = 4,
                  materialized: dict | None = None) -> str:
    cols_by_table = {t.get("name"): t for t in (profile or {}).get("tables", [])}
    lines: list[str] = []
    for e in ont.entities[:max_tables]:
        t = cols_by_table.get(e.source_table, {})
        prof_cols = t.get("columns", [])
        samples = {c.get("name"): (c.get("sample_values") or []) for c in prof_cols}
        mat = (materialized or {}).get(e.name)
        if mat:
            # Ground in the MATERIALIZED entity the chatbot queries — both the COLUMN
            # list (drop sentinels) AND the TABLE NAME. The chatbot's SQL hits
            # `entity_<snake>`, NOT the source table; showing the source table (e.g.
            # public.cm_enrollments) makes the brief send the model to an unqueryable
            # name, while attaching sample values from the profile where names match.
            from adaptive_kg.review.code_glossary import _snake
            names = [c for c in mat if c not in _SENTINEL_COLS]
            table_label = f"entity_{_snake(e.name)}"
        else:
            names = [c.get("name") for c in prof_cols]   # fallback: source columns
            table_label = e.source_table
        col_strs = []
        for name in names:
            sv = ", ".join(str(s) for s in (samples.get(name) or [])[:samples_per])
            col_strs.append(f"{name}" + (f" e.g.[{sv}]" if sv else ""))
        desc = (e.description or "").strip()
        lines.append(f"- {e.name} ({table_label}): " + "; ".join(col_strs[:18]))
        if desc:
            lines.append(f"    desc: {desc[:160]}")
    if ont.edges:
        rels = ", ".join(f"{x.from_entity}->{x.to_entity}" for x in ont.edges[:25])
        lines.append(f"\nRelationships: {rels}")
    return "\n".join(lines)


def validate_brief(md: str, materialized: dict | None, ont) -> list:
    """Backticked column/table tokens in the brief that do NOT exist in the served
    schema — names the chatbot can't query. Empty list = clean. Used as a post-
    generation guard so a bad LLM roll (or a source-fallback brief) can't silently
    ship phantom names. Conservative: only flags snake_case backticked tokens (the
    brief's convention is backticks for identifiers, single-quotes for values), so
    prose and value literals aren't false-flagged."""
    if not materialized:
        return []                        # nothing materialized to check against
    from adaptive_kg.review.code_glossary import _snake
    real_cols = {c for cols in materialized.values() for c in cols}
    real_tbls = {f"entity_{_snake(e.name)}" for e in ont.entities}
    bad = []
    for t in sorted(set(re.findall(r"`([a-z][a-z0-9_.]{2,50})`", md))):
        if t in real_cols or t in real_tbls or f"entity_{t}" in real_tbls:
            continue
        if "." in t:
            a, b = t.split(".", 1)
            if a in real_tbls or f"entity_{a}" in real_tbls or b in real_cols:
                continue
        bad.append(t)
    return bad


def generate_skills(ont, profile: dict, mission: str, llm: LLMClient,
                    max_tokens: int = 3000, materialized: dict | None = None,
                    max_retries: int = 1) -> str:
    """Return the skills.md markdown for this KG (LLM-inferred domain brief).

    `materialized` (optional {EntityName: [col,...]}) grounds the brief in the real
    columns of the served entity tables instead of profile.json's source columns, so
    every column the brief cites is one the chatbot can actually query.

    If `materialized` is given, the brief is VALIDATED against it after generation;
    when it still cites names the chatbot can't query, generation is retried (up to
    `max_retries`) with those exact names fed back as a do-not-cite constraint. The
    fewest-phantom roll is kept if no roll comes fully clean."""
    schema = _schema_brief(ont, profile, materialized=materialized)

    def _build(avoid: str) -> str:
        resp = llm.chat(system=_SYSTEM,
                        user=_USER.format(mission=mission or "(not specified)",
                                          schema=schema) + avoid,
                        max_tokens=max_tokens, temperature=0.0)
        md = (resp.content or "").strip()
        i = md.find("## Domain")                     # strip any preamble before heading
        if i > 0:
            md = md[i:]
        # drop any metric_config the prose call improvised — the focused call below is
        # the single source of truth, in the one canonical fence.
        md = re.split(r"\n#+\s*Metric config", md)[0].strip() + "\n"
        vocab = _generate_vocabulary(schema, llm, avoid=avoid)   # acronyms/synonyms
        if vocab:
            md += "\n" + vocab
        md += "\n" + _render_metric_block(_generate_metric_config(schema, llm))
        return md

    avoid, best = "", None
    for _ in range(max(0, max_retries) + 1):
        md = _build(avoid)
        phantom = validate_brief(md, materialized, ont)
        if not phantom:
            return md                                # clean → ship it
        if best is None or len(phantom) < best[1]:
            best = (md, len(phantom))
        avoid = ("\n\nCRITICAL: these names do NOT exist in this schema — never cite "
                 "them; use ONLY names shown in SCHEMA + SAMPLES above: "
                 + ", ".join(phantom))
    return best[0]                                   # no clean roll → fewest-phantom one
