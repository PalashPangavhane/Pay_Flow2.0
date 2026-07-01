"""LLM-callable tools — gateway tunnels exposed as a tool registry.

The agent loop (Week 3) picks tools by name; this module defines what's
available and how each one dispatches through the GuardedGateway.

Design rules:
  - The model NEVER picks `db` or `tier` — they're session-bound in ToolContext
  - Every tool call goes through the gateway's existing guards (sqlglot,
    banned columns, k-anon, filter-inject, manifest verification)
  - Tool results are plain TEXT that gets re-fed into the next prompt round
    (size-capped so the context window doesn't blow up)
  - Exceptions never escape — dispatch returns a string in all paths so the
    agent loop can include the error message in the next turn's context
  - The `answer` tool is the agent's "I'm done" signal — its handler just
    returns the text the model wrote

Tools available depend on the manifest's `tunnels` field (signed, per-DB).
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from typing import Any, Callable

import sqlglot
from sqlglot import exp

from kgbot.orchestrator import calc as _calc

# ─── tool definitions ────────────────────────────────────────────────────

@dataclass(frozen=True)
class ToolDef:
    """One tool the model can call. Frozen so the registry can't be mutated
    mid-session."""
    name: str
    description: str               # what the model sees about this tool
    parameters: dict               # JSON Schema (OpenAI tool-call format)
    handler_key: str               # which handler function to dispatch to


@dataclass
class ToolContext:
    """Bound at session start. The model NEVER sees or chooses these — they
    enforce the per-session db + tier ALL tool calls run under."""
    db: str
    tier: int
    gateway: Any                   # GuardedGateway instance


# ─── per-tool dispatch handlers ──────────────────────────────────────────

# Each handler: (args: dict, ctx: ToolContext) -> str (the result the model
# sees fed back as the next "tool" message in the agent loop).

_MAX_RESULT_CHARS = 4000          # cap result size to keep context manageable


def _truncate(s: str) -> str:
    if len(s) <= _MAX_RESULT_CHARS:
        return s
    return s[:_MAX_RESULT_CHARS] + f"\n…[truncated, {len(s) - _MAX_RESULT_CHARS} more chars]"


# Appended to empty / zero results so the model doesn't confidently report a
# false negative ("there are none") when its join or filter was structurally
# wrong (the filter value doesn't exist in the column, or the join key mismatched).
_ZERO_RESULT_HINT = (
    " — ZERO RESULTS. Before concluding 'none exist', VERIFY your query was "
    "structurally valid: check that the value(s) you filtered on actually occur "
    "in that column (e.g. SELECT DISTINCT <col> ... or COUNT(*) without the "
    "filter), and that your JOIN keys match. An empty result often means a wrong "
    "join/filter, NOT a true zero. If you can't confirm a true zero, say you "
    "could not verify rather than asserting none exist."
)


def _is_zero_count(res) -> bool:
    """A single-row scalar result whose only value is 0 (a COUNT that came back
    zero) — same false-negative risk as no rows."""
    if len(res.rows) != 1 or len(res.columns) != 1:
        return False
    v = res.rows[0][0]
    return v in (0, "0") or v is None


def _result_to_csv(res) -> str:
    """Format a gateway Result as CSV text, capped at MAX rows."""
    if res.refused:
        # A failed-to-EXECUTE query (syntax/type/unknown-column) is fixable by
        # rewriting — flag it distinctly so the turn loop runs a self-repair
        # (read the error, rethink, retry) instead of a guard-refusal bail-out.
        if getattr(res, "refused_kind", "") == "execution":
            return f"QUERY ERROR (fixable — read the error, fix the SQL, retry): {res.reason}"
        return f"REFUSED: {res.reason}"
    if not res.rows:
        return "(no rows)" + _ZERO_RESULT_HINT
    MAX_ROWS = 50
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(res.columns)
    for row in res.rows[:MAX_ROWS]:
        w.writerow(row)
    text = out.getvalue()
    if len(res.rows) > MAX_ROWS:
        text += f"…({len(res.rows) - MAX_ROWS} more rows omitted)\n"
    if _is_zero_count(res):
        text += _ZERO_RESULT_HINT
    return _truncate(text)


def _summary_rank_error(sql: str) -> str | None:
    """Reject the common bad ranking query over summary_*_by_* tables.

    Those rollups have one row per entity per breakdown value (status, done,
    etc.). Ranking by a bare `n` row answers "top joined-status row", not "top
    employer overall". Force the model to aggregate `SUM(n) GROUP BY ...`.
    """
    try:
        tree = sqlglot.parse_one(sql or "", read="postgres")
    except Exception:
        return None
    tables = {(t.name or "").lower() for t in tree.find_all(exp.Table)}
    if not any(t.startswith("summary_") and "_by_" in t for t in tables):
        return None
    order = tree.args.get("order")
    if order is None:
        return None
    ordered_cols = {
        (c.name or "").lower()
        for ob in order.expressions
        for c in ob.find_all(exp.Column)
    }
    if "n" not in ordered_cols:
        return None
    has_sum_n = any(
        any((c.name or "").lower() == "n" for c in agg.find_all(exp.Column))
        for agg in tree.find_all(exp.Sum)
    )
    if has_sum_n and tree.args.get("group"):
        return None
    return (
        "QUERY ERROR (fixable): unsafe summary ranking. A summary_*_by_* table "
        "has multiple rows per entity, one per breakdown value. Do not ORDER BY "
        "a bare n. Use SUM(n) grouped by the entity key/name, then ORDER BY the "
        "summed total."
    )


def _cards_to_bullets(cards) -> str:
    """Format semantic-search cards as a bulleted list for the model."""
    if not cards:
        return "(no cards matched)"
    lines = []
    for c in cards:
        text = (c.text or "").replace("\n", " ").strip()
        lines.append(f"- [{c.label}] {text} (uid={c.uid[:12]}…, rank={c.rank:.3f})")
    return _truncate("\n".join(lines))


def _subgraph_to_json(sub) -> str:
    """Format an AGE subgraph as compact JSON the model can reason about."""
    payload = {
        "nodes": [{"uid": n.get("uid", ""), "label": n.get("label", "")} for n in sub.nodes],
        "edges": [{"from": e.get("from_uid", ""), "to": e.get("to_uid", ""),
                   "label": e.get("label", "")} for e in sub.edges],
    }
    return _truncate(json.dumps(payload, indent=2))


def _catalog_to_text(cat) -> str:
    """Format the metadata catalog as a brief readable summary."""
    return (
        f"Database: {cat.db}\n"
        f"Entities ({len(cat.entities)}): {', '.join(cat.entities[:40])}"
        f"{'…' if len(cat.entities) > 40 else ''}\n"
        f"Edges ({len(cat.edges)}): {', '.join(cat.edges[:40])}"
        f"{'…' if len(cat.edges) > 40 else ''}"
    )


def _watermark_to_text(wm) -> str:
    """One-line freshness summary."""
    bits = wm.render()
    return bits or "(no watermark recorded)"


def _calc_handler(args: dict, ctx: ToolContext) -> str:
    """Deterministic compute — domain values (e.g. the runway-too-long threshold)
    are pulled from THIS db's skills.md metric_config, never hardcoded."""
    op = (args or {}).get("op", "")
    kw = {k: v for k, v in (args or {}).items() if k != "op"}
    cfg = {}
    if ctx is not None:
        try:
            cfg = _calc.parse_metric_config(ctx.gateway.get_skills(ctx.db))
        except Exception:
            cfg = {}
    if op == "runway" and "implausible_months" not in kw and cfg.get("runway_implausible_months"):
        kw["implausible_months"] = cfg["runway_implausible_months"]
    return _calc.format_result(op, _calc.compute(op, **kw))


# Handlers indexed by ToolDef.handler_key
def _query_sql_handler(args: dict, ctx: ToolContext) -> str:
    sql = args.get("sql", "")
    summary_error = _summary_rank_error(str(sql))
    if summary_error:
        return summary_error
    return _result_to_csv(ctx.gateway.query_sql(ctx.db, sql, tier=ctx.tier))


_HANDLERS: dict[str, Callable[[dict, ToolContext], str]] = {
    "query_sql": _query_sql_handler,
    "search_cards": lambda a, c: _cards_to_bullets(
        c.gateway.search_cards(c.db, a.get("text", ""), int(a.get("k", 8)), tier=c.tier)
    ),
    "traverse_graph": lambda a, c: _subgraph_to_json(
        c.gateway.traverse_graph(c.db, a.get("start_uid", ""), a.get("pattern", ""),
                                 int(a.get("max_hops", 2)), tier=c.tier)
    ),
    "list_metadata": lambda a, c: _catalog_to_text(
        c.gateway.get_metadata(c.db)
    ),
    "get_freshness": lambda a, c: _watermark_to_text(
        c.gateway.get_freshness(c.db)
    ),
    # Deterministic math — the model offloads ALL arithmetic here. Domain values
    # (runway threshold, etc.) come from skills.md's metric_config, not hardcode.
    "calc": lambda a, c: _calc_handler(a, c),
    # The answer tool is the terminator. The agent loop catches this name
    # and ends the turn — this handler exists for completeness but should
    # rarely run in practice.
    "answer": lambda a, c: a.get("text", "(empty answer)"),
}


# ─── tool definitions (the schemas the model sees) ───────────────────────

_TOOL_DEFS: dict[str, ToolDef] = {
    "query_sql": ToolDef(
        name="query_sql",
        description=(
            "Execute a read-only SELECT against the KG. The schema is in the "
            "system prompt — use it. Pass the SQL as a single string. Returns "
            "results as CSV text. The gateway will refuse SELECT *, banned "
            "columns, or any non-SELECT statement; phrase the SQL accordingly."
        ),
        parameters={
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "A read-only SELECT statement"},
            },
            "required": ["sql"],
        },
        handler_key="query_sql",
    ),
    "search_cards": ToolDef(
        name="search_cards",
        description=(
            "Lexical/semantic search over per-entity card text. Use when the "
            "user names a specific instance ('Pune Hub') or wants a "
            "description-style answer. Returns the top-k matching cards."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Search query"},
                "k":    {"type": "integer", "description": "Number of cards to return (default 8)"},
            },
            "required": ["text"],
        },
        handler_key="search_cards",
    ),
    "traverse_graph": ToolDef(
        name="traverse_graph",
        description=(
            "Multi-hop graph traversal via Apache AGE. Use for true "
            "relational queries (e.g., 'find trainers connected to Center X "
            "through batches'). Cypher path patterns. Pass max_hops <= 3."
        ),
        parameters={
            "type": "object",
            "properties": {
                "start_uid": {"type": "string", "description": "Starting vertex uid"},
                "pattern":   {"type": "string", "description": "Cypher pattern (e.g. '-[:ENROLLED_IN]->()')"},
                "max_hops":  {"type": "integer", "description": "Hop limit (1-3, default 2)"},
            },
            "required": ["start_uid", "pattern"],
        },
        handler_key="traverse_graph",
    ),
    "list_metadata": ToolDef(
        name="list_metadata",
        description=(
            "List the entities and edges available in this knowledge graph. "
            "Use when the user asks 'what data do you have' or you need to "
            "remind yourself of the schema."
        ),
        parameters={"type": "object", "properties": {}},
        handler_key="list_metadata",
    ),
    "get_freshness": ToolDef(
        name="get_freshness",
        description=(
            "Get the build timestamp of this KG. Use when the user asks "
            "'how recent is this data' or to qualify answers."
        ),
        parameters={"type": "object", "properties": {}},
        handler_key="get_freshness",
    ),
    "calc": ToolDef(
        name="calc",
        description=(
            "Compute a metric DETERMINISTICALLY — use this for ALL arithmetic "
            "(division, %, rate, burn rate, runway, average-per-X, growth) instead "
            "of doing the math yourself. It applies the correct denominator and "
            "sanity-checks the result. Ops: "
            "rate{numerator,denominator}; burn_rate{monthly:[..12 figures..]}; "
            "runway{remaining,burn_per_month,horizon_months?}; "
            "average_per{total,count}; percent_change{old,new}; divide{a,b}. "
            "Pass numbers you already retrieved from the data."
        ),
        parameters={
            "type": "object",
            "properties": {
                "op": {"type": "string",
                       "enum": ["rate", "burn_rate", "runway", "average_per",
                                "percent_change", "divide"]},
                "numerator": {"type": "number"}, "denominator": {"type": "number"},
                "monthly": {"type": "array", "items": {"type": "number"}},
                "remaining": {"type": "number"}, "burn_per_month": {"type": "number"},
                "horizon_months": {"type": "number"},
                "total": {"type": "number"}, "count": {"type": "number"},
                "old": {"type": "number"}, "new": {"type": "number"},
                "a": {"type": "number"}, "b": {"type": "number"},
            },
            "required": ["op"],
        },
        handler_key="calc",
    ),
    "answer": ToolDef(
        name="answer",
        description=(
            "Emit the final answer to the user and end the turn. Call this "
            "exactly once when you have enough information to respond. The "
            "text should be in whatever shape best fits the question — a "
            "one-line fact, a short paragraph, or a structured analytical "
            "response with the headers and bullets YOU choose. Cite specific "
            "entities and numbers from your tool results."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The full answer to the user"},
            },
            "required": ["text"],
        },
        handler_key="answer",
    ),
}


# Tool name → required manifest tunnel (or None if always available).
_TOOL_TO_TUNNEL: dict[str, str | None] = {
    "query_sql":      "sql",
    "search_cards":   "semantic",
    "traverse_graph": "graph",
    "list_metadata":  "metadata",
    "get_freshness":  "freshness",
    "calc":           None,           # pure compute — no tunnel, always available
    "answer":         None,           # always available — it's the terminator
}


# ─── public API ──────────────────────────────────────────────────────────

def build_tools_for(manifest_tunnels) -> list[ToolDef]:
    """Return only the tools allowed by the DB's signed manifest. The
    `answer` tool is always included — it's the agent's I'm-done signal,
    not a data path."""
    enabled = set(manifest_tunnels or [])
    out = []
    for name, td in _TOOL_DEFS.items():
        tunnel = _TOOL_TO_TUNNEL[name]
        if tunnel is None or tunnel in enabled:
            out.append(td)
    return out


def tool_to_openai_schema(td: ToolDef) -> dict:
    """Convert a ToolDef to the OpenAI tool-call format the LLM expects."""
    return {
        "type": "function",
        "function": {
            "name": td.name,
            "description": td.description,
            "parameters": td.parameters,
        },
    }


def dispatch(tool_name: str, args: dict, ctx: ToolContext) -> str:
    """Execute one tool through the gateway. Exceptions are caught and
    returned as plain-text errors (the agent loop feeds these back into the
    next prompt round so the model can adapt)."""
    if tool_name not in _TOOL_DEFS:
        return f"ERROR: unknown tool {tool_name!r}"
    td = _TOOL_DEFS[tool_name]
    # Enforce tunnel availability per the manifest at dispatch time too —
    # defense in depth in case a stale tool list reached the model
    tunnel = _TOOL_TO_TUNNEL[td.name]
    if tunnel is not None and tunnel not in (ctx.gateway.m.tunnels or []):
        return f"ERROR: tool {tool_name!r} requires tunnel {tunnel!r} which is not enabled"
    handler = _HANDLERS.get(td.handler_key)
    if handler is None:
        return f"ERROR: no handler for tool {tool_name!r}"
    try:
        return handler(args or {}, ctx)
    except Exception as e:
        # Surface errors as content the model can see and react to — never crash
        return f"ERROR: {type(e).__name__}: {e}"


def is_terminator(tool_name: str) -> bool:
    """Did the model call the `answer` tool to end the turn?"""
    return tool_name == "answer"


# Public access to inspect what tools exist (useful for debugging / docs)
def all_tool_names() -> list[str]:
    return list(_TOOL_DEFS.keys())
