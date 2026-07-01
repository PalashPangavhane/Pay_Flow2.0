"""ontology.yaml -> a single .sql file the materializer applies.

Generates:
  - schema setup (target schema + postgres_fdw to source DB)
  - per-entity table:  <schema>.entity_<snake>   (uid, label, source_pk, attrs)
  - per-edge table:    <schema>.edge_<snake>     (from_uid, to_uid, label)
  - per-entity card:   <schema>.card_<snake>     (uid, label, text) + GIN tsv

Card text is materialized by substituting {{ column }} placeholders against the
entity's source-table columns using Postgres string concatenation. This avoids
per-row Python rendering; everything happens server-side in one CREATE TABLE AS.
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Iterable

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from adaptive_kg.config import TomlConfig
from adaptive_kg.ontology.schema import Edge, Entity, Ontology
from adaptive_kg.registry.db_registry import RegisteredDB

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _ident(s: str) -> str:
    """Postgres-quote an identifier (safe even if already lowercase)."""
    if _IDENT_RE.match(s):
        return f'"{s}"'
    raise ValueError(f"refusing to quote suspicious identifier {s!r}")


def _snake(s: str) -> str:
    out = []
    for i, ch in enumerate(s):
        if ch.isupper() and i > 0 and not s[i - 1].isupper():
            out.append("_")
        out.append(ch.lower())
    # Collapse runs of underscores: ENROLLED_IN → enrolled__in → enrolled_in.
    # Without this, validate-reference fuzzy matching misses obvious matches
    # like adaptive `person_enrolled__in_batch` vs reference `person_enrolled_in`.
    return re.sub(r"_+", "_", "".join(out)).strip("_")


def _short(table: str) -> str:
    return table.split(".", 1)[1]


def _env(templates_dir: Path) -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        autoescape=False,
    )
    env.filters["sql_ident"] = _ident
    return env


def _card_select_expr(entity: Entity, redact: set | None = None,
                      absent: set | None = None) -> str:
    """Turn '{{ first_name }} joined on {{ joined_date }}.' into
    a CONCAT(...) expression operating on columns of entity_<snake>.

    `redact` is the set of columns to mask (replace value with '•••'). Materialize
    passes None → PII-BLIND (real values). The re-mask step passes the per-tier
    restricted set (columns whose min_tier exceeds the tier) so cards are masked
    by the official's POLICY, not by AI guessing.

    `absent` = card-referenced columns that were NOT materialized (all-null in
    the source) — rendered as '' so the card SQL never references a column that
    doesn't exist on the entity table."""
    redact = redact or set()
    absent = absent or set()
    parts: list[str] = []
    last_end = 0
    for m in _PLACEHOLDER_RE.finditer(entity.card_template):
        if m.start() > last_end:
            literal = entity.card_template[last_end:m.start()]
            parts.append(f"'{literal.replace(chr(39), chr(39) * 2)}'")
        col = m.group(1)
        if col in absent:
            parts.append("''")
        elif col in redact:
            parts.append("'•••'")
        elif col == "uid":
            parts.append("e.uid")
        else:
            parts.append(f"COALESCE(e.{_ident(col)}::text, '')")
        last_end = m.end()
    if last_end < len(entity.card_template):
        tail = entity.card_template[last_end:]
        parts.append(f"'{tail.replace(chr(39), chr(39) * 2)}'")
    if not parts:
        parts = ["''"]
    return " || ".join(parts)


# ─── column-keep policy for materialization ──────────────────────────────
#
# Historically a column was materialized ONLY if the card_template mentioned it
# (plus PK / natural keys / PII). Cards are descriptive prose, so they rarely
# mention dates, FKs, or status codes — which silently dropped exactly the
# columns analytical SQL needs (the chatbot couldn't answer "this week" because
# every timestamp was gone). We now ALSO keep analytically-useful columns.

# Audit/system columns that are never analytically useful — always dropped.
_AUDIT_COLS = frozenset({"creator_id", "updater_id", "deleter_id", "gid",
                         "lock_version"})
# Free-text / blob columns: not queryable, only bloat the table — dropped.
_BLOB_COLS = frozenset({"other_info", "profile_info", "extras", "meta", "more",
                        "avatar", "config", "summary", "payload", "old_other_info",
                        "pending_docs", "profile_info"})
_BLOB_TYPES = ("json", "jsonb", "bytea")
# Name hints for categorical/status columns worth keeping (drive GROUP BY/filter).
_CATEGORICAL_HINTS = ("status", "stage", "level", "type", "category", "gender",
                      "channel", "kind", "mode", "engagement", "relation")
# A date is PERSONAL PII (stays redacted) only if it's a birth/death date.
_PERSONAL_DATE_RE = re.compile(r"(dob|birth|death|date_of_birth|\bdod\b)", re.I)
# Operational/event date columns — NOT personal PII. These must materialize so
# temporal queries work; an over-cautious propose pass often mislabels them PII.
_EVENT_DATE_RE = re.compile(
    r"(_at$|_on$|date|datetime|timestamp|starts|ends|expires|finished|"
    r"completion|certified|admitted|freeze|frozen|generated)", re.I)


def _is_event_date(name: str, typ: str = "") -> bool:
    """True for operational/event timestamps (created_at, starts_at, session
    date) that are safe + necessary to materialize. False for personal dates
    (dob/birth) which remain PII."""
    n = (name or "").lower()
    t = (typ or "").lower()
    if _PERSONAL_DATE_RE.search(n):
        return False
    return bool(_EVENT_DATE_RE.search(n)) or any(k in t for k in ("date", "time", "timestamp"))


def _is_audit_or_blob(name: str, typ: str = "") -> bool:
    n = (name or "").lower()
    t = (typ or "").lower()
    return (n in _AUDIT_COLS or n.endswith("_hash") or n in _BLOB_COLS
            or any(b in t for b in _BLOB_TYPES))


_NUMERIC_TYPE_RE = re.compile(
    r"(numeric|decimal|integer|bigint|smallint|double|real|float|money)", re.I)


def _analytical_columns(source_cols) -> list[str]:
    """Columns worth materializing for ANALYTICAL queries beyond the card refs:
    dates, meaningful FKs, categorical/status columns, and numeric MEASURES
    (amounts/totals — what aggregation questions SUM). `source_cols` is a
    list of {name, type, fk} dicts (from profile.json); empty → returns []
    (back-compat: behaves like the old card-only selection)."""
    out: list[str] = []
    for col in source_cols or []:
        name = col.get("name", "")
        typ = col.get("type", "") or ""
        if not name or _is_audit_or_blob(name, typ):
            continue
        is_fk = bool(col.get("fk")) or name.lower().endswith("_id")
        # numeric measure: a non-key numeric column (totalbudget, amount, qty).
        # Dropping these starved aggregations — the model could only SUM what a
        # card happened to mention.
        is_measure = (_NUMERIC_TYPE_RE.search(typ)
                      and not is_fk
                      and not name.lower().endswith(("_code", "_key", "_no", "_number")))
        # Same robust categorical detection used for indexing/rollups, so a
        # low-cardinality column (e.g. attendance Present/Absent) is materialized
        # even when no card_template mentions it.
        if _is_event_date(name, typ) or is_fk or is_measure or _is_categorical(col):
            out.append(name)
    return out


def _all_null_columns(source_cols) -> set:
    """Columns the profile shows as (essentially) ALL NULL in the source. They
    carry zero information but their NAMES actively mislead the chatbot (an
    all-null `budget` column lures aggregation queries into 'no data' dead ends)
    — so they are not materialized at all."""
    out = set()
    for col in source_cols or []:
        nf = col.get("null_frac")
        if nf is not None and float(nf) >= 0.999:
            out.add(col.get("name", ""))
    return out


# Embedded summary/total rows: many BI exports append a "Grand Total" / "Subtotal"
# row INSIDE the data — e.g. a budget fact whose category_name is literally
# "Grand total:" and whose monthly measures hold the PRE-SUMMED total, or a fake
# "Grand Total" project_id. Left in, they DOUBLE-COUNT every SUM (a naive total
# becomes 2×) and pollute "top/which X" answers with a phantom "Grand Total"
# entity. We strip them at materialize-time so every downstream query is clean by
# construction — DATA-AGNOSTICALLY: we match only a text DIMENSION cell that is,
# by itself, ENTIRELY a total-word (strict full-cell anchor), so a real name like
# "Total Quality Management Pvt Ltd" or a vendor "Totals Inc" is never caught.
_SUMMARY_ROW_RE = r"^(grand\s+|sub[\s-]*)?total[s]?\s*[:.]?\s*$"


def _summary_row_regex(total_words=None) -> str:
    """Full-cell total-word regex, built from the locale's `total_words` lexicon
    (so a non-English KG can add its own). Internal spaces become \\s* so
    'grand  total' still matches; each word is anchored full-cell."""
    if not total_words:
        return _SUMMARY_ROW_RE
    alts = set()
    for w in total_words:
        w = w.strip().lower()                     # the SQL lowercases the cell
        if w:
            alts.add(re.escape(w).replace(r"\ ", r"\s*").replace(" ", r"\s*"))
    return r"^(" + "|".join(sorted(alts, key=len, reverse=True)) + r")\s*[:.]?\s*$"


def _summary_row_filter(materialized_cols, label_column, entity: Entity,
                        source_cols=None, total_words=None) -> str:
    """SQL boolean predicate (no leading WHERE/AND), TRUE for real rows and FALSE
    for embedded summary/grand-total rows — or "" when there's no text column to
    test. Tests the entity's identifier + label + text dimension columns: a row
    is a summary artifact when ANY of them is, on its own, a total-word."""
    types = {c.get("name"): (c.get("type") or "").lower()
             for c in (source_cols or [])}
    cols, seen = [], set()
    for c in [entity.primary_key, label_column, *(materialized_cols or [])]:
        if not c or c in seen:
            continue
        seen.add(c)
        typ = types.get(c)
        # text-typed, or type unknown (no profile) → test it. Numerics/dates can
        # never equal a total-word, so they're skipped to keep the SQL lean.
        if typ is None or any(t in typ for t in _TEXTISH):
            cols.append(c)
    if not cols:
        return ""
    rx = _summary_row_regex(total_words)
    clauses = [f"lower(btrim(coalesce({_ident(c)}::text, ''))) ~ '{rx}'"
               for c in cols]
    return "NOT (" + " OR ".join(clauses) + ")"


# A measure stored as text: e.g. total_cost_amount = '11138.0'. Postgres can't
# SUM(text), so an aggregation question either errors or forces the model to cast
# by hand. We detect these from the profile sample and cast them to numeric AT
# materialize, so they behave like any other measure.
_NUM_SQL_RE = r"^-?[0-9]+(\.[0-9]+)?$"
_NUM_STR_RE = re.compile(_NUM_SQL_RE)


def _numeric_text_columns(materialized_cols, entity: Entity, source_cols=None) -> set:
    """Text-typed columns that actually hold numbers (a measure stored as text).
    DATA-AGNOSTIC: type is text AND every non-empty profile sample parses as a
    number AND the column is not an identifier (pk / fk / _id / _code / _key /
    _no / _number) or a date. Returns the set to cast to numeric at materialize."""
    by = {c.get("name"): c for c in (source_cols or [])}
    out: set = set()
    for col in materialized_cols or []:
        meta = by.get(col)
        if not meta:
            continue
        typ = (meta.get("type") or "").lower()
        if not any(t in typ for t in _TEXTISH):
            continue
        low = (col or "").lower()
        if (col == entity.primary_key or meta.get("fk")
                or low.endswith(("_id", "_code", "_key", "_no", "_number"))
                or _is_event_date(col, typ)):
            continue
        samples = [str(s).strip() for s in (meta.get("sample_values") or [])]
        samples = [s for s in samples if s and s.lower() != "none"]
        if len(samples) >= 3 and all(_NUM_STR_RE.match(s) for s in samples):
            out.add(col)
    return out


def _dirty_measure_columns(materialized_cols, source_cols, clean_numeric) -> list[str]:
    """Text columns that are a MEASURE stored messily — mostly numeric but with
    units/benefits/ranges/garbage ('14K + PF', '11,100-15,000', 'Technician').
    A strict cast fails on these (so they're NOT in clean_numeric), and the model
    mis-parses them. We add a clean `<col>_value` so the answer reads a number.
    Detected purely from value FORMS — data-agnostic, no column names."""
    from adaptive_kg.generate.measures import classify_form
    by_name = {c.get("name"): c for c in (source_cols or [])}
    _NUMERICISH = {"clean_number", "unit_suffixed", "with_benefits", "range",
                   "multi_value", "other_numeric"}
    # identifiers/codes are numeric-looking but NOT measures — never give them a
    # `_value` column (badge_number, *_id, pincode, phone, gst…).
    _ID_NAME_RE = re.compile(
        r"(^|_)(id|no|num|number|code|pin|pincode|zip|phone|mobile|contact|"
        r"aadhaar|aadhar|pan|gst|account|ifsc|reg|roll|seq)$", re.I)
    out = []
    for col in materialized_cols or []:
        if col in (clean_numeric or set()):
            continue   # already a clean ::numeric cast (Fix 2)
        meta = by_name.get(col, {})
        if _ID_NAME_RE.search(col) or meta.get("fk"):
            continue   # an identifier, not a measure
        if not any(t in (meta.get("type") or "").lower() for t in _TEXTISH):
            continue
        sv = [str(s) for s in (meta.get("sample_values") or []) if str(s).strip()]
        if len(sv) < 4:
            continue
        forms = [classify_form(s) for s in sv]
        numericish = sum(1 for f in forms if f in _NUMERICISH)
        pure_number = sum(1 for f in forms if f == "clean_number")
        # A MEASURE stored messily: mostly numeric AND has ≥1 BARE number (a value
        # that IS just a number) — which codes like 'VD000181' never have (always
        # prefixed) — yet NOT cleanly castable (Fix 2 left it) because of units /
        # '/-' / ranges / a stray 'Technician'. That gap needs a clean column.
        if pure_number >= 1 and numericish >= 0.6 * len(sv):
            out.append(col)
    return out


def _column_select(materialized_cols, numeric_cast_cols, dirty_measure_cols=(),
                   lex=None, measure_bounds=None) -> list[str]:
    """Pre-render each materialized column's SELECT item. Numeric-text columns
    get a GUARDED cast (non-numeric → NULL via CASE, so a stray dirty value can
    never abort the CREATE TABLE AS); dirty-measure columns ALSO get a normalized
    `<col>_value` numeric column (first number × unit scale, NULL for garbage/out-
    of-band) so the chatbot reads a clean amount; everything else is verbatim."""
    from adaptive_kg.generate.measures import clean_measure_sql
    items: list[str] = []
    for col in materialized_cols or []:
        ident = _ident(col)
        if col in (numeric_cast_cols or set()):
            items.append(
                f"CASE WHEN btrim({ident}::text) ~ '{_NUM_SQL_RE}' "
                f"THEN btrim({ident}::text)::numeric END AS {ident}")
        else:
            items.append(ident)
    from adaptive_kg.generate.lexicons import DEFAULT_LEXICONS
    from adaptive_kg.generate.measures import bound_for
    for col in dirty_measure_cols or []:
        expr = clean_measure_sql(col, lex or DEFAULT_LEXICONS,
                                 bound=bound_for(col, measure_bounds))
        items.append(f"{expr} AS {_ident(col + '_value')}")
    return items


# STRONG markers that only apply to an individual person. If an entity's PII
# set contains any of these, it represents a person → its name/address ARE
# personal. An entity WITHOUT them (Center, Funder, Course) is an organisation
# /thing → its name + address are organisational, not personal.
_PERSON_MARKER_RE = re.compile(
    r"(dob|date_of_birth|birth|father_name|mother_name|guardian|spouse|"
    r"\bgender\b|\bsex\b|aadhaar|aadhar|\bpan\b|passport|caste|religion|"
    r"blood_group|marital|disab)", re.I)

# Person CONCEPT words for an entity's base/name. A `<base>_name` column whose
# base denotes a person (employee_name on Employee) is a PERSON's name → stays
# PII even when _PERSON_MARKER_RE misses the entity (e.g. its only PII column is
# the bare name). Org/thing bases (project, funder, vendor) are absent here, so
# their names ARE exposed. Errs toward protecting names when ambiguous.
_PERSON_BASE_RE = re.compile(
    r"\b(employee|staff|person|people|contact|candidate|student|trainee|trainer|"
    r"teacher|mentor|member|user|customer|client|applicant|beneficiary|individual|"
    r"officer|manager|owner|author|creator|donor|volunteer|guardian|parent|father|"
    r"mother|spouse|nominee|hod|representative|agent|coordinator|worker|faculty|"
    r"participant|attendee|patient|employ|person|people)\b", re.I)


def _is_person_entity(entity: Entity) -> bool:
    """True when the entity represents an individual — detected by co-occurring
    STRONG personal markers among its PII columns. Data-driven + dataset-
    agnostic: no entity names hardcoded."""
    return bool(_PERSON_MARKER_RE.search(" ".join(entity.pii_columns)))


def _entity_bases(entity: Entity) -> set[str]:
    """Token(s) that name the entity itself — from its source table, primary-key
    prefix, and PascalCase name — so `<base>_name` can be recognised as the
    entity's OWN name (project_name on Project), not a referenced person's."""
    bases = set()
    st = (entity.source_table or "").split(".")[-1].lower()
    if st:
        bases.add(st)
    pk = (entity.primary_key or "").lower()
    for suf in ("_id", "_code", "_key"):
        if pk.endswith(suf):
            bases.add(pk[: -len(suf)])
            break
    bases.add(re.sub(r"(?<!^)(?=[A-Z])", "_", entity.name).lower())
    return {b for b in bases if b}


def _is_org_name_col(col: str, entity: "Entity | None" = None) -> bool:
    """The entity's OWN name/title/address — organisational when the entity is
    not a person. Matches exact name/title/address, AND the entity's own prefixed
    name (project_name on Project, funder_name on Funder). A person's name on a
    non-person entity (father_name, manager_name) is NOT matched → stays PII."""
    c = (col or "").lower()
    if (c in ("name", "title")
            or c == "address" or c.startswith("address_line") or c == "address_latlong"):
        return True
    if entity is not None and (c.endswith("_name") or c.endswith("_title")):
        base = c.rsplit("_", 1)[0]
        # The entity's OWN name — but a PERSON's name (employee_name on Employee)
        # MUST stay PII even though the base matches, because _is_person_entity
        # can miss person entities whose only PII column is the bare name.
        return (base in _entity_bases(entity)
                and not _PERSON_BASE_RE.search(base)
                and not _PERSON_BASE_RE.search(entity.name or ""))
    return False


def _effective_pii(entity: Entity) -> set[str]:
    """The entity's PII set minus columns that were over-flagged:
      * operational/event dates (session date, created_at) — never personal;
      * for a NON-person entity, its own name/title/address — organisational,
        not personal (a centre's or funder's name is public-facing).
    Personal dates (dob/birth) and all PII on person entities stay redacted."""
    person = _is_person_entity(entity)
    out: set[str] = set()
    for c in entity.pii_columns:
        if _is_event_date(c):
            continue
        if not person and _is_org_name_col(c, entity):
            continue
        out.add(c)
    return out


def _label_column(nonpii: list[str], entity: Entity, source_cols=None) -> str | None:
    """The materialized column to use as the human-readable `label` (the
    instance's real descriptor) instead of the constant entity-type tag. Only a
    NON-PII, POPULATED column qualifies — so person names never leak via label,
    and a 100%-null column (e.g. Person.gender) is never picked.

    Priority:
      1. a literal name/title column (Center.name);
      2. an IDENTIFIER column — badge_number/code/*_number/*_code — for entities
         whose real handle is an id, not a name (Person → badge_number);
      3. the FIRST card_template placeholder that's a non-PII, non-id column —
         the LLM's own chosen lead descriptor (Funder leads with {{scheme}});
      4. a name/title-like natural key.
    Returns None → label falls back to the entity-type tag (e.g. Person)."""
    nonpii_set = set(nonpii)
    # null_frac per column (mostly-null columns make a useless label)
    nf = {}
    for c in (source_cols or []):
        v = c.get("null_frac")
        nf[c.get("name")] = 0.0 if v is None else v

    def ok(col: str) -> bool:
        return col in nonpii_set and nf.get(col, 0.0) < 0.5

    for cand in ("name", "title"):
        if ok(cand):
            return cand
    # the entity's own prefixed name (project_name, funder_name) — a person's
    # name is PII so it's already excluded from `nonpii`; only org/entity names
    # remain here, and a name beats a code as the human-readable label.
    for col in nonpii:
        cl = col.lower()
        if ok(col) and (cl.endswith("_name") or cl.endswith("_title")):
            return col
    # identifier handle (badge/code) — good label when there's no non-PII name
    for col in nonpii:
        cl = col.lower()
        if ok(col) and (cl in ("badge_number", "code") or cl.endswith(("_code", "_number"))):
            return col
    # the card's lead descriptor — the LLM picked it to identify the instance
    for ph in _PLACEHOLDER_RE.findall(entity.card_template):
        if ok(ph) and ph != "uid" and ph != entity.primary_key and not ph.lower().endswith("_id"):
            return ph
    for nk in entity.natural_keys:
        if ok(nk) and ("name" in nk.lower() or "title" in nk.lower()):
            return nk
    return None


def _org_label_columns(entity: Entity, source_cols) -> list[str]:
    """For a NON-person entity, always keep its own name/title column (if the
    source has one) so it can become the human-readable label — even when the
    LLM never flagged it PII and no card references it. Person entities return
    [] (their name stays excluded)."""
    if _is_person_entity(entity):
        return []
    have = {(c.get("name") or "").lower(): c.get("name") for c in (source_cols or [])}
    for cand in ("name", "title"):
        if cand in have:
            return [have[cand]]
    return []


def _used_columns(entity: Entity, source_cols=None) -> list[str]:
    refs = _PLACEHOLDER_RE.findall(entity.card_template)
    keep = ([entity.primary_key] + list(entity.natural_keys) + refs
            + entity.pii_columns + _analytical_columns(source_cols)
            + _org_label_columns(entity, source_cols))
    # All-null columns are never materialized (zero information; their names
    # mislead the chatbot into 'no data' dead ends) — pk excepted.
    nulls = _all_null_columns(source_cols)
    nulls.discard(entity.primary_key)
    # dedupe, preserve order
    seen, out = set(), []
    for c in keep:
        if c not in seen and c != "uid" and c not in nulls:
            seen.add(c)
            out.append(c)
    return out


# ─── performance: profile-driven indexes + rollups (DATASET-AGNOSTIC) ──────
#
# Everything below is keyed on column KIND (date / FK / categorical) and table
# STATISTICS (row_count, sample cardinality) — never on entity/column names —
# so it adapts to any plugged-in dataset. The same rules that index + roll up
# attendance-by-session will index + roll up ledger-by-account on a finance DB.

# An entity with more rows than this is a "fact" worth pre-aggregating.
_FACT_ROW_THRESHOLD = 100_000
# Need at least this many sampled values before a distinct-ratio is trustworthy
# (discover caps the sample at ~12, so a tiny sample tells us nothing).
_CATEGORICAL_MIN_SAMPLES = 6
# Categorical = sampled values repeat substantially (distinct/sample ratio low).
_CATEGORICAL_MAX_RATIO = 0.5
# A column with at most this many distinct values (pg_stats n_distinct) is a
# categorical dimension worth grouping/filtering on.
_CATEGORICAL_MAX_DISTINCT = 50
# A column null in more than this fraction of rows is not a useful grouping
# dimension — e.g. a free-text `notes` that's mostly empty has few DISTINCT
# non-null values (so low n_distinct) but is NOT a real categorical.
_CATEGORICAL_MAX_NULL_FRAC = 0.5
_TEXTISH = ("char", "text", "enum", "citext")


def _is_categorical(col_meta: dict) -> bool:
    """Low-cardinality dimension worth grouping/filtering on.

    Priority of signals:
      1. pg_stats n_distinct (exact-ish cardinality) — the reliable one:
         a bounded number of distinct values (e.g. attendance = Present/Absent/
         Late) is categorical; a free-text/high-card column is not.
      2. name hint (status/type/...) — for un-analyzed sources.
      3. low distinct-RATIO in the 12-row value sample — last resort.

    A mostly-null column is never a useful dimension, regardless of cardinality.
    """
    name = (col_meta.get("name") or "").lower()
    typ = (col_meta.get("type") or "").lower()

    # 0) populated-enough gate: a mostly-null column (e.g. free-text notes that
    #    are usually empty) is not a real grouping dimension even if its few
    #    non-null values are low-cardinality.
    nf = col_meta.get("null_frac")
    if nf is not None and nf >= _CATEGORICAL_MAX_NULL_FRAC:
        return False

    # 1) pg_stats cardinality estimate (most reliable)
    nd = col_meta.get("n_distinct")
    if nd is not None:
        # >0 = absolute distinct count; <0 = -(distinct/rows) ratio.
        if 0 < nd <= _CATEGORICAL_MAX_DISTINCT:
            return True
        if nd > _CATEGORICAL_MAX_DISTINCT or nd <= -0.5:
            return False   # too many distinct values / nearly unique → not categorical
        # nd in (-0.5, 0]: ambiguous ratio → fall through to other signals

    # 2) name hint
    if any(h in name for h in _CATEGORICAL_HINTS):
        return True

    # 3) sample distinct-ratio (only when the sample is big enough to trust)
    samples = col_meta.get("sample_values") or []
    if any(t in typ for t in _TEXTISH) and len(samples) >= _CATEGORICAL_MIN_SAMPLES:
        distinct = len({str(s) for s in samples})
        if distinct <= max(2, len(samples) * _CATEGORICAL_MAX_RATIO):
            return True
    return False


def _column_kinds(nonpii: list[str], source_cols) -> tuple[list, list, list]:
    """Split the materialized columns into (dates, fks, categoricals) using the
    profile metadata. Pure kind classification — no names hardcoded."""
    by_name = {c.get("name"): c for c in (source_cols or [])}
    dates, fks, cats = [], [], []
    for col in nonpii:
        meta = by_name.get(col, {"name": col})
        typ = meta.get("type", "")
        if _is_event_date(col, typ):
            dates.append(col)
        elif bool(meta.get("fk")) or col.lower().endswith("_id"):
            fks.append(col)
        elif _is_categorical(meta):
            cats.append(col)
    return dates, fks, cats


def _boolean_columns(nonpii: list[str], source_cols) -> list[str]:
    """Boolean outcome columns (e.g. placement.done). Their per-group RATE is a
    metric users ask for ('placement rate'), so we precompute it in the rollups
    rather than make the chatbot divide at query time."""
    by_name = {c.get("name"): c for c in (source_cols or [])}
    out = []
    for col in nonpii:
        typ = (by_name.get(col, {}).get("type") or "").lower()
        if "bool" in typ:
            out.append(col)
    return out


def _index_columns(nonpii: list[str], source_cols) -> list[str]:
    """Columns worth a btree index: the join keys (FK), range-filter keys
    (date), and group/filter keys (categorical). These are exactly the columns
    queries filter or join on; indexing them turns scans into lookups."""
    dates, fks, cats = _column_kinds(nonpii, source_cols)
    return fks + dates + cats


def _rollup_statements(entity_snake: str, target_schema: str,
                       nonpii: list[str], source_cols, row_count) -> list[str]:
    """Pre-aggregate a high-volume ('fact') entity so aggregate questions hit a
    tiny summary table instead of scanning every row. Generic: rolls up along
    the entity's OWN dimensions (each FK + the categorical measures) plus an
    overall totals breakdown. Table names are derived from the schema; the
    shape (fact × dimension × measure) is universal."""
    if not row_count or row_count < _FACT_ROW_THRESHOLD:
        return []
    dates, fks, cats = _column_kinds(nonpii, source_cols)
    if not cats and not fks:
        return []   # nothing meaningful to aggregate
    ent_tbl = f"{target_schema}.entity_{entity_snake}"
    cat_csv = ", ".join(_ident(c) for c in cats)
    # Precompute the RATE of each boolean outcome (e.g. done) per group, so a
    # "<outcome> rate" question is a SELECT, not a division the model gets wrong.
    bools = _boolean_columns(nonpii, source_cols)
    measure_parts = ["count(*) AS n"]
    for b in bools:
        bi = _ident(b)
        measure_parts.append(f"count(*) FILTER (WHERE {bi}) AS n_{_snake(b)}")
        measure_parts.append(
            f"round(100.0 * count(*) FILTER (WHERE {bi}) / nullif(count(*), 0), 1) "
            f"AS {_snake(b)}_rate_pct")
    measure_csv = ", ".join(measure_parts)
    out: list[str] = []

    def _table(name: str, group_csv: str) -> str:
        # postgres identifier cap is 63 chars
        tbl = name[:60]
        return (
            f"DROP TABLE IF EXISTS {target_schema}.{tbl} CASCADE;\n"
            f"CREATE TABLE {target_schema}.{tbl} AS\n"
            f"SELECT {group_csv}, {measure_csv}\n"
            f"FROM {ent_tbl}\nGROUP BY {group_csv};"
        )

    # 1) overall breakdown by the categorical measures (the full-scan case)
    if cats:
        out.append(_table(f"summary_{entity_snake}_totals", cat_csv))
    # 2) one rollup per FK dimension: breakdown by that dimension (+ categoricals)
    for d in fks:
        group_csv = _ident(d) + ((", " + cat_csv) if cats else "")
        name = f"summary_{entity_snake}_by_{d}"
        out.append(_table(name, group_csv))
        out.append(f"CREATE INDEX IF NOT EXISTS {name[:55]}_idx "
                   f"ON {target_schema}.{name[:60]} ({_ident(d)});")
    return out


def _dsn_parts(dsn: str) -> dict[str, str]:
    p = urllib.parse.urlparse(dsn)
    return {
        "host": p.hostname or "",
        "port": str(p.port or 5432),
        "db":   (p.path or "/").lstrip("/"),
        "user": p.username or "",
        "password": urllib.parse.unquote(p.password or ""),
    }


def _source_tables(ont: Ontology) -> list[str]:
    """All source tables (entities + edges' via_tables), deduped, ordered."""
    seen, out = set(), []
    for e in ont.entities:
        if e.source_table not in seen:
            seen.add(e.source_table); out.append(e.source_table)
    for edge in ont.edges:
        if edge.via_table not in seen:
            seen.add(edge.via_table); out.append(edge.via_table)
    return out


def _dim_backfill_statements(ont, db, src_cols_by_table) -> list[str]:
    """Emit INSERTs that synthesize fact-referenced members into each DIMENSION (an
    edge.to_entity) from EVERY fact that points to it carrying the dim's key + label
    column. Runs AFTER entities and BEFORE edges so the new members get edges. Tier
    label columns (label_t1/t2) are added later by remask, so omitted here. Uses the
    dim's own uid formula (sha256('<EntityName>:'||pk)). Data-agnostic; facts are never
    backfilled (they are edge.from_entity, never to_entity)."""
    schema, fdw = db.target_schema, f"akg_src_{db.name}"
    dim_names = {e.to_entity for e in ont.edges}
    ent_by_name = {e.name: e for e in ont.entities}
    stmts: list[str] = []
    for dim in ont.entities:
        if dim.name not in dim_names:
            continue
        pk = dim.primary_key
        dcols = _used_columns(dim, src_cols_by_table.get(dim.source_table))
        name_col = _label_column(dcols, dim, src_cols_by_table.get(dim.source_table))
        if not (pk and name_col):
            continue
        dim_tbl = f"entity_{_snake(dim.name)}"
        for fname in sorted({e.from_entity for e in ont.edges if e.to_entity == dim.name}):
            fact = ent_by_name.get(fname)
            if not fact:
                continue
            fcols = {(c if isinstance(c, str) else c.get("name", "")).lower()
                     for c in (src_cols_by_table.get(fact.source_table) or [])}
            if pk.lower() not in fcols or name_col.lower() not in fcols:
                continue
            lbl = f"COALESCE(NULLIF(b.\"{name_col}\"::text,''),'{dim.name}')"
            stmts.append(
                f'-- dim backfill: synthesize {fname}-referenced members into {dim_tbl}\n'
                f'INSERT INTO {schema}.{dim_tbl} (uid, label, source_pk, "{pk}", "{name_col}")\n'
                f'SELECT DISTINCT ON (b."{pk}")\n'
                f'    encode(sha256((\'{dim.name}:\' || (b."{pk}")::text)::bytea), \'hex\'),\n'
                f'    {lbl}, b."{pk}", b."{pk}", b."{name_col}"\n'
                f'FROM {fdw}."{_short(fact.source_table)}" b\n'
                f'WHERE b."{pk}" IS NOT NULL\n'
                f'  AND NOT EXISTS (SELECT 1 FROM {schema}.{dim_tbl} d WHERE d."{pk}"::text=b."{pk}"::text)\n'
                f'ORDER BY b."{pk}";'
            )
    return stmts


def _is_array_col(src_cols, col: str) -> bool:
    """True if `col` is an ARRAY-typed source column (profile type == 'ARRAY'). Used to
    pick a `= ANY()` join — a scalar `f.col = t.col` can never match an int[] like {198}."""
    for c in (src_cols or []):
        if isinstance(c, dict) and str(c.get("name", "")).lower() == col.lower():
            return str(c.get("type", "")).upper() == "ARRAY"
    return False


def generate(
    *,
    ont: Ontology,
    db: RegisteredDB,
    cfg: TomlConfig,
    profile: dict | None = None,
) -> str:
    """Render the full SQL script as a single string.

    `profile` is the `akg discover` snapshot (profile.json). When provided, each
    entity also materializes its analytically-useful columns (dates, FKs,
    categoricals) — not just the card_template references. Omitting it falls back
    to the old card-only column selection (back-compat)."""
    env = _env(cfg.paths.templates)
    # Locale lexicons (number-scale words, total-row words…) from THIS KG's
    # skills.md metric_config — so the build uses the KG's locale vocab, not
    # hardcoded India/English words. Multi-locale defaults when absent.
    from adaptive_kg.generate.lexicons import config_from_skills, merged as _merged_lex
    _sk = cfg.paths.ontologies / db.name / "skills.md"
    _kg_cfg = config_from_skills(_sk.read_text()) if _sk.exists() else {}
    _lex = _merged_lex(_kg_cfg)
    # official-owned plausibility bounds per measure (from skills.md) — NULL outliers
    _bounds = _kg_cfg.get("measure_bounds") or {}
    parts: list[str] = []
    # {qualified source table -> [column dicts]} for analytical column selection
    src_cols_by_table: dict[str, list] = {}
    src_rowcount_by_table: dict[str, int] = {}
    for t in (profile or {}).get("tables", []):
        src_cols_by_table[t.get("name", "")] = t.get("columns", []) or []
        src_rowcount_by_table[t.get("name", "")] = t.get("row_count")

    src = _dsn_parts(db.dsn)
    src_tables = _source_tables(ont)
    src_short_csv = ", ".join(_short(t) for t in src_tables)

    parts.append(env.get_template("schema.sql.j2").render(
        db_name=db.name,
        target_schema=db.target_schema,
        fdw_server=f"akg_src_{db.name}",
        fdw_local_schema=f"akg_src_{db.name}",
        src_host=src["host"],
        src_port=src["port"],
        src_db=src["db"],
        src_user=src["user"],
        src_password=src["password"],
        src_schema=db.source_schema,
        src_tables_csv=src_short_csv,
    ))

    json_items_by_entity: dict[str, list] = {}   # entity -> [(alias, select_expr)]
    for entity in ont.entities:
        src_cols = src_cols_by_table.get(entity.source_table)
        cols = _used_columns(entity, src_cols)
        # JSON flattening (data-agnostic): app DBs hide the real data inside json blobs
        # (profile_info → personal.dob, others.income) while the structured columns are
        # empty. Extract the populated scalar leaves as queryable columns so the chatbot
        # can answer "person X's dob/income". Reads the source to learn the JSON shape.
        json_cols = [c["name"] for c in (src_cols or [])
                     if isinstance(c, dict)
                     and str(c.get("type", "")).lower() in ("json", "jsonb")
                     and (c.get("null_frac") or 0) < 0.99]
        json_items = []
        if json_cols:
            try:
                from adaptive_kg.generate.json_flatten import flatten_select
                json_items = flatten_select(
                    db.dsn, entity.source_table, json_cols,
                    reserved=set(cols) | {"uid", "label", "source_pk", entity.primary_key})
            except Exception:
                json_items = []
        if json_items:
            json_items_by_entity[entity.name] = json_items
        colsel = _column_select(
            cols, _numeric_text_columns(cols, entity, src_cols),
            _dirty_measure_columns(
                cols, src_cols, _numeric_text_columns(cols, entity, src_cols)),
            lex=_lex, measure_bounds=_bounds)
        colsel += [expr for _a, expr in json_items]      # append the JSON-extracted columns
        # PII-BLIND materialize: build the fullest, most enriched KG — every used
        # column kept, label + card use REAL values (incl. names). No PII guessing
        # happens here. Exposure is decided entirely by the separate, official-
        # owned masking layer (Nemotron-drafted policy → re-mask step + gateway).
        parts.append(env.get_template("entity.sql.j2").render(
            entity=entity,
            entity_snake=_snake(entity.name),
            target_schema=db.target_schema,
            fdw_local_schema=f"akg_src_{db.name}",
            source_table_short=_short(entity.source_table),
            materialized_columns=cols + [a for a, _e in json_items],
            column_select=colsel,
            # profile-driven btree indexes on join/filter/group keys
            index_columns=_index_columns(cols, src_cols),
            # human-readable label = the instance's real descriptor (a name/title
            # if it has one); masking is applied later by the re-mask step.
            label_column=_label_column(cols, entity, src_cols),
            # drop embedded "Grand Total"/"Subtotal" rows so SUMs don't double-
            # count and "top X" answers don't surface a phantom total entity.
            summary_row_filter=_summary_row_filter(
                cols, _label_column(cols, entity, src_cols), entity, src_cols,
                total_words=_lex["total_words"]),
        ))

    for entity in ont.entities:
        src_cols = src_cols_by_table.get(entity.source_table)
        parts.append(env.get_template("card.sql.j2").render(
            entity=entity,
            entity_snake=_snake(entity.name),
            target_schema=db.target_schema,
            card_select_expr=_card_select_expr(
                entity, absent=_all_null_columns(src_cols)),
        ))

    # Dimension backfill is DISABLED — it over-populates dims whenever the dim's pk
    # column name (e.g. generic 'id') differs from the FK column that references it
    # (e.g. 'center_id'): it then reads the FACT's own id/name and synthesizes millions
    # of stub members. Incomplete dims are surfaced by the edge auditor instead of
    # invented. (Kept _dim_backfill_statements for reference; intentionally not called.)

    # JSON-FK discovery: a flattened JSON leaf named like an FK (<base>_id) whose
    # VALUES resolve to an entity's key is a real relationship buried in a blob that
    # name-based discovery can't see (e.g. a config blob's department_id). Promote it
    # to a direct edge. Name-prior + value-confirmed (see json_fk): a birth-year leaf
    # or an ambiguous id never fabricates one, so it is a no-op on blobs with no real
    # FKs. The alias is a materialized column, so the edge renders as f.<alias>=t.<pk>.
    json_fk_aliases: dict[str, set] = {}
    if json_items_by_entity:
        try:
            from adaptive_kg.generate.json_fk import discover_json_fk_edges
            from adaptive_kg.ontology.schema import Edge
            taken = {(_snake(e.from_entity), _snake(e.name), _snake(e.to_entity))
                     for e in ont.edges}
            all_tbls = (profile or {}).get("tables")
            for ent in ont.entities:
                ji = json_items_by_entity.get(ent.name)
                if not ji:
                    continue
                for f in discover_json_fk_edges(db.dsn, ent.name, ent.source_table,
                                                ji, ont.entities, all_tables=all_tbls):
                    base = (f["alias"][:-3] if f["alias"].lower().endswith("_id")
                            else f["alias"])
                    verb, i = f"HAS_{base.upper()}", 2
                    while (_snake(ent.name), _snake(verb), _snake(f["to_entity"])) in taken:
                        verb = f"HAS_{base.upper()}_{i}"
                        i += 1
                    taken.add((_snake(ent.name), _snake(verb), _snake(f["to_entity"])))
                    # via_table is set to the from-entity's own source table (schema
                    # requires schema.table); the edge still routes DIRECT because the
                    # alias is a materialized column (cols_exist → direct, via_join off).
                    ont.edges.append(Edge(
                        name=verb, from_entity=ent.name, to_entity=f["to_entity"],
                        via_table=ent.source_table,
                        from_column=f["alias"], to_column=f["to_pk"],
                        description=f"auto-derived from JSON leaf "
                                    f"{ent.source_table.split('.')[-1]}.{f['alias']}"))
                    json_fk_aliases.setdefault(ent.name, set()).add(f["alias"])
        except Exception:
            json_fk_aliases = {}

    # Materialized column set per entity — used to decide each edge's join shape.
    ent_cols: dict[str, set] = {}
    for e in ont.entities:
        cols = set(_used_columns(e, src_cols_by_table.get(e.source_table)))
        cols.update(("uid", "label", "source_pk"))
        cols.update(json_fk_aliases.get(e.name, ()))   # JSON-FK from_columns are real cols
        ent_cols[e.name] = cols
    ent_by_name = {e.name: e for e in ont.entities}
    edge_slug_seen: dict[str, int] = {}
    for edge in ont.edges:
        from_snake = _snake(edge.from_entity)
        to_snake = _snake(edge.to_entity)
        name_snake = _snake(edge.name)
        # Slug = from_name_to so semantically-distinct relationships get
        # distinct tables even when the LLM reuses a generic verb (BELONGS_TO
        # was used 30+ times on magicbus_v72; without this, all 30 collapse
        # into one edge_belongs_to table and validate-reference shows 0%
        # edge coverage because per-relationship distinctness is lost).
        edge_snake = f"{from_snake}_{name_snake}_{to_snake}"
        # Collision guard: if two edges produce the same slug (same from+to+name
        # but different via_table), suffix _2, _3, ... so neither silently
        # overwrites the other.
        edge_slug_seen[edge_snake] = edge_slug_seen.get(edge_snake, 0) + 1
        if edge_slug_seen[edge_snake] > 1:
            edge_snake = f"{edge_snake}_{edge_slug_seen[edge_snake]}"
        # Pick the join shape by whether BOTH join columns actually exist on the
        # entity tables. If yes → DIRECT (entity-to-entity on the retained
        # columns: finance fact→dim, child→parent FK, polymorphic). If either
        # column lives elsewhere (a junction/link table, e.g. Person→Batch via
        # enrollments, or a FK whose target column isn't on the to-entity) →
        # JUNCTION: join both entities to the via table by source_pk.
        cols_exist = (edge.from_column in ent_cols.get(edge.from_entity, ())
                      and edge.to_column in ent_cols.get(edge.to_entity, ()))
        # A "direct" join that is really PK=PK across two DIFFERENT entities is NOT a
        # real FK — the propose pass inferred a semantic dim<->dim link, which only
        # co-occurs in a FACT table; a plain join would match 0 rows. So it is NOT
        # direct: route it through the bridging fact — the edge's own via_table if the
        # pipeline set one, else the largest fact whose SOURCE carries BOTH keys.
        # Data-agnostic: primary keys + row-counts only.
        from_pk = getattr(ent_by_name.get(edge.from_entity), "primary_key", None)
        to_pk = getattr(ent_by_name.get(edge.to_entity), "primary_key", None)
        no_real_fk = (cols_exist and edge.from_column == from_pk
                      and edge.to_column == to_pk and edge.from_column != edge.to_column)
        direct = cols_exist and not no_real_fk
        bridge_sources: list[str] = []
        if no_real_fk:
            # Bridge through EVERY fact whose source carries BOTH keys, UNIONed — a
            # non-FK semantic link is realized across multiple facts, each covering a
            # different subset of pairs, so one fact under-covers. Falls back to the
            # via_table, then to the (empty) direct join.
            fc, tc = edge.from_column.lower(), edge.to_column.lower()
            for e in ont.entities:
                names = {(c if isinstance(c, str) else c.get("name", "")).lower()
                         for c in (src_cols_by_table.get(e.source_table) or [])}
                if fc in names and tc in names:
                    bridge_sources.append(_short(e.source_table))
            bridge_sources = sorted(set(bridge_sources))
        bridge_join = bool(bridge_sources)
        via_join = bool(edge.via_table) and not direct and not bridge_join
        # Array-typed FK on a DIRECT join → match with `= ANY(array)` (a scalar `::text`
        # compare can't match an int[] literal like '{198}'). Data-agnostic: type only.
        from_ent, to_ent = ent_by_name.get(edge.from_entity), ent_by_name.get(edge.to_entity)
        from_col_array = bool(direct and from_ent and _is_array_col(
            src_cols_by_table.get(from_ent.source_table), edge.from_column))
        to_col_array = bool(direct and to_ent and _is_array_col(
            src_cols_by_table.get(to_ent.source_table), edge.to_column))
        parts.append(env.get_template("edge.sql.j2").render(
            edge=edge,
            edge_snake=edge_snake,
            from_col_array=from_col_array,
            to_col_array=to_col_array,
            from_entity_snake=from_snake,
            to_entity_snake=to_snake,
            target_schema=db.target_schema,
            fdw_local_schema=f"akg_src_{db.name}",
            via_table_short=_short(edge.via_table),
            via_join=via_join,
            bridge_join=bridge_join,
            bridge_sources=bridge_sources,
        ))

    # JSON ARRAY children: a blob's array-of-objects (education, work_experiences)
    # is a one-to-many the schema never had — flatten it to one child entity row per
    # element + a parent→child edge, so the records become queryable/traversable
    # instead of an opaque blob. Runs after the entity tables exist (the edge joins
    # the child's parent_pk back to entity_<parent>.source_pk). Data-agnostic.
    try:
        from adaptive_kg.generate.json_array import (
            array_child_statements, discover_array_children)
        for entity in ont.entities:
            ecols = src_cols_by_table.get(entity.source_table)
            jcols = [c["name"] for c in (ecols or []) if isinstance(c, dict)
                     and str(c.get("type", "")).lower() in ("json", "jsonb")
                     and (c.get("null_frac") or 0) < 0.99]
            if not jcols:
                continue
            for spec in discover_array_children(db.dsn, entity.source_table, jcols):
                parts.extend(array_child_statements(
                    entity.name, _snake(entity.name), entity.primary_key,
                    _short(entity.source_table), f"akg_src_{db.name}",
                    db.target_schema, spec))
    except Exception:
        pass

    # Rollups LAST — they read the entity_* tables just created. A fact entity
    # (row_count over threshold) gets tiny pre-aggregated summary_* tables so
    # aggregate questions never re-scan millions of rows. Driven entirely by
    # row_count + column-kind, so it fires on whatever dataset is plugged in.
    for entity in ont.entities:
        src_cols = src_cols_by_table.get(entity.source_table)
        cols = _used_columns(entity, src_cols)
        nonpii = [c for c in cols if c not in _effective_pii(entity)]
        stmts = _rollup_statements(
            _snake(entity.name), db.target_schema, nonpii, src_cols,
            src_rowcount_by_table.get(entity.source_table),
        )
        parts.extend(stmts)

    # Refresh planner statistics on the freshly-built entity tables. Without
    # this, a large entity (e.g. 800k-row entity_person) has no stats right
    # after CREATE TABLE AS, so even a LIMIT query can plan a seq-scan and hit
    # the statement timeout. ANALYZE is cheap and runs in the same transaction.
    analyze = [f"ANALYZE {db.target_schema}.entity_{_snake(e.name)};"
               for e in ont.entities]
    if analyze:
        parts.append("\n".join(analyze))

    return "\n\n".join(parts)


def write(sql_text: str, cfg: TomlConfig, name: str) -> Path:
    out_dir = cfg.paths.ontologies / name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "gen.sql"
    out.write_text(sql_text)
    return out
