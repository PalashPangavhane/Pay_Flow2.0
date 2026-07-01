"""Deterministic 'list all X' / 'show all X' enumeration.

When the user asks to enumerate an entity ("list all funders", "show all the
centres and their status"), the LLM tends to summarize-and-drop or fixate on one
attribute column. This path bypasses the model for the DATA: it resolves the
entity, pulls the full result set straight from the gateway, and formats a
COMPLETE table plus accurate categorical breakdowns. The model never decides
what to include, so nothing is dropped and no column is invented.

Falls back to None (→ normal LLM flow) whenever it can't confidently resolve the
entity or the gateway refuses — so it never degrades existing behaviour.
"""
from __future__ import annotations

import re

# Fire only on an explicit enumerate verb + a universal quantifier/determiner.
_TRIGGER = re.compile(
    r"\b(list|show|display|enumerate|name)\b[^.?!]*?\b(all|every|each|the)\b",
    re.IGNORECASE,
)

# ...but NOT when the question is a ranked/aggregated/filtered ask ("top 5 X",
# "X with the highest spend", "X by amount") OR a GROUPED breakdown ("X state-wise",
# "centres per state", "X distribution"). Those want a COMPUTED subset/aggregate, not
# a full row enumeration — defer them to the normal LLM SQL flow (which does GROUP BY).
_RANKED = re.compile(
    r"\b(top|bottom|highest|lowest|most|least|largest|smallest|biggest|max|min|"
    r"maximum|minimum|first|last|best|worst|average|avg|mean|median|total|sum|"
    r"ranked|sorted|more than|over|under|above|below|between)\b"
    r"|\bby\s|\bwith\s+(the\s+)?(amount|total|sum|spend|cost|value|budget|balance|count|number)"
    # grouped-breakdown cues (Indian-English "X-wise" = group by X, NOT list every row):
    r"|wise\b|\bper\s|\bbreakdown\b|\bdistribution\b|\bgroup(ed)?\s+by\b|\b(in|for)\s+each\b",
    re.IGNORECASE,
)

_STRUCTURAL = {"uid", "source_pk", "id"}
_AUDIT = {"created_at", "updated_at", "deleted_at", "inserted_at"}

ROW_CAP = 500            # max rows enumerated inline
MAX_DESC_COLS = 6        # keep the table readable
CAT_MAX_DISTINCT = 15    # show a breakdown for columns with few distinct values

# Minimal spelling normalisation so British spellings resolve to the snake name.
_NORMALISE = (("centres", "centers"), ("centre", "center"), ("programmes", "programs"),
              ("programme", "program"), ("organisation", "organization"))


def _norm(text: str) -> str:
    t = (text or "").lower()
    for a, b in _NORMALISE:
        t = t.replace(a, b)
    return t


def _plural(word: str) -> str:
    if word.endswith("y") and word[-2:-1] not in "aeiou":
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def _surface_forms(snake: str) -> list[str]:
    """Surface phrases that should match this entity in a question.
    'batch_session' -> ['batch session', 'batch sessions']; plural pluralises the
    last word. Longest forms first so multi-word entities win over their parts."""
    phrase = snake.replace("_", " ")
    words = phrase.split()
    plural_phrase = " ".join(words[:-1] + [_plural(words[-1])]) if words else phrase
    forms = {phrase, plural_phrase}
    return sorted(forms, key=len, reverse=True)


def resolve_entity(question: str, catalog: dict) -> str | None:
    """entity_ table the question asks to enumerate, or None. Picks the entity
    whose (longest) surface form appears as a whole phrase in the question."""
    if not _TRIGGER.search(question or "") or _RANKED.search(question or ""):
        return None
    q = _norm(question)
    best_table, best_len = None, 0
    for t in sorted(c for c in catalog if c.startswith("entity_")):
        snake = t[len("entity_"):]
        for form in _surface_forms(snake):
            if re.search(rf"\b{re.escape(form)}\b", q) and len(form) > best_len:
                best_table, best_len = t, len(form)
    return best_table


def _descriptive_cols(table: str, catalog: dict, banned: set) -> list[str]:
    cols = catalog.get(table, [])
    keep = []
    for c in cols:
        cl = c.lower()
        if cl in _STRUCTURAL or cl in _AUDIT or cl in banned:
            continue
        if cl.endswith("_id"):           # foreign keys — not descriptive
            continue
        keep.append(c)
    # label first, then the rest; cap for readability
    keep = (["label"] if "label" in keep else []) + [c for c in keep if c != "label"]
    return keep[:MAX_DESC_COLS]


def build(gateway, db: str, table: str, catalog: dict, banned: set, tier: int) -> dict | None:
    """Pull the full result set + categorical breakdowns. None on refusal."""
    def q(sql):
        res = gateway.query_sql(db, sql, tier=tier)
        return list(getattr(res, "rows", []) or [])

    try:
        total = q(f"SELECT COUNT(*) FROM {table}")[0][0]
    except Exception:
        return None

    cols = _descriptive_cols(table, catalog, banned)
    if not cols:
        return None
    col_list = ", ".join(cols)
    try:
        rows = q(f"SELECT {col_list} FROM {table} ORDER BY 1 LIMIT {ROW_CAP}")
    except Exception:
        return None

    # Drop columns that are entirely empty across the fetched rows.
    keep_idx = [j for j in range(len(cols))
                if any((r[j] is not None and str(r[j]).strip() != "") for r in rows)]
    cols = [cols[j] for j in keep_idx]
    rows = [tuple(r[j] for j in keep_idx) for r in rows]

    # Accurate categorical breakdowns (over ALL rows, not just the capped sample).
    breakdowns = {}
    for c in cols:
        if c == "label":
            continue
        try:
            g = q(f"SELECT {c}, COUNT(*) AS n FROM {table} GROUP BY {c} "
                  f"ORDER BY n DESC LIMIT {CAT_MAX_DISTINCT + 1}")
        except Exception:
            continue
        if 0 < len(g) <= CAT_MAX_DISTINCT:        # low-cardinality → it's a role/category
            breakdowns[c] = [(v if v is not None else "(none)", n) for v, n in g]
    return {"total": int(total), "cols": cols, "rows": rows,
            "breakdowns": breakdowns, "capped": int(total) > len(rows)}


def _fmt_val(v) -> str:
    if v is None:
        return "—"
    s = str(v).replace("\n", " ").replace("|", "\\|").strip()
    return s or "—"


def _noun(table: str) -> str:
    return _plural(table[len("entity_"):].replace("_", " "))


def _breakdown_lines(data: dict) -> list[str]:
    out = []
    for col, pairs in data["breakdowns"].items():
        line = ", ".join(f"{_fmt_val(v)} ({n:,})" for v, n in pairs)
        out.append(f"- **{col}**: {line}")
    return out


def _table_block(table: str, data: dict) -> str:
    """The guaranteed-complete table (header + breakdowns + every row)."""
    out = [f"**All {data['total']:,} {_noun(table)}** (`{table}`)", ""]
    out += _breakdown_lines(data)
    if data["breakdowns"]:
        out.append("")
    cols = data["cols"]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join("---" for _ in cols) + "|")
    for r in data["rows"]:
        out.append("| " + " | ".join(_fmt_val(v) for v in r) + " |")
    if data["capped"]:
        out.append("")
        out.append(f"_Showing the first {len(data['rows']):,} of {data['total']:,}. "
                   f"Add a filter (e.g. by status/category) to narrow._")
    return "\n".join(out)


# Back-compat alias (deterministic-only render).
def format_answer(table: str, data: dict) -> str:
    return _table_block(table, data)


_NARRATE_SYS = (
    "You are a data analyst. You are given the COMPLETE, authoritative data for "
    "every row of one entity — exact counts and the full row list. Write a clear, "
    "comprehensive overview of it. Rules: use ONLY the data given (every number/"
    "name you cite must be present below — invent nothing); do NOT reproduce the "
    "full row table (it is shown separately right after your text); be specific. "
    "Cover, in 2-4 short paragraphs: what these records represent, the role/category "
    "distribution and what it implies, notable entries or patterns, and any caveat "
    "(e.g. uncategorised rows). Lead with a one-line headline."
)


def _data_for_llm(table: str, data: dict) -> str:
    lines = [f"Entity: {table} — {data['total']} total rows.",
             "Category / role breakdowns (exact, over ALL rows):"]
    lines += _breakdown_lines(data) or ["- (no low-cardinality columns)"]
    lines.append("")
    lines.append(f"All rows ({', '.join(data['cols'])}):")
    for r in data["rows"]:
        lines.append("  " + " | ".join(_fmt_val(v) for v in r))
    return "\n".join(lines)


def narrate(llm, table: str, data: dict) -> str:
    """Model writes a comprehensive overview OVER the complete data. '' on failure."""
    if llm is None:
        return ""
    try:
        return (llm.chat(_NARRATE_SYS, _data_for_llm(table, data)) or "").strip()
    except Exception:
        return ""


def try_list_all(question: str, gateway, db: str, catalog: dict,
                 banned: set, tier: int, llm=None) -> tuple[str, str, int] | None:
    """Resolve + fully fetch an entity enumeration. Returns
    (answer, entity_table, total) or None to defer to the normal LLM flow.

    The DATA is deterministic (complete, grounded). When an `llm` is given, the
    model writes a comprehensive analytical overview ON TOP of that data, and the
    guaranteed-complete table is appended beneath it — so the model still thinks,
    but cannot drop rows or invent columns.
    """
    table = resolve_entity(question, catalog)
    if not table:
        return None
    data = build(gateway, db, table, catalog, banned, tier)
    if not data:
        return None
    table_block = _table_block(table, data)
    overview = narrate(llm, table, data)
    answer = f"{overview}\n\n---\n\n{table_block}" if overview else table_block
    return answer, table, data["total"]
