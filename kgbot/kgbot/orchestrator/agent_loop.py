"""Tool-calling agent loop — the gateway's tunnels exposed as model tools.

The architectural upgrade over classify->track: instead of routing the turn with
hand-written heuristics, the MODEL chooses which tunnel to use (and can chain
several: read the schema, then write SQL, then refine). But every "tool" IS a
GuardedGateway method, so:

  * the model never touches data directly — only through the guarded tunnels;
  * `db` and `tier` are bound by the SESSION, never by the model (it cannot
    widen its own access or switch databases);
  * the step budget is enforced HERE in code, not by the model;
  * the tools offered are exactly the manifest's signed tunnels for this DB;
  * on a flagged turn the reasoning trace is monitored before each step (hybrid
    CoT) — defense in depth on top of the deterministic guard, which still runs.

So the model gains agency while the trust boundary does not move.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from kgbot.cot.monitor import monitor_reasoning, record
from kgbot.llm import LLMUnavailable

AGENT_SYS = (
    "You are a data assistant for the internal NGO knowledge graph '{db}'. Answer "
    "ONLY using the tools provided — never invent numbers, names, columns, or schema.\n"
    "- Call schema_doc first when you need exact tables/columns/join keys before writing SQL.\n"
    "- query_sql: ONE read-only Postgres SELECT, explicit columns (never SELECT *), for "
    "counts/totals/averages/group-by. Use count(*) with NO GROUP BY for a plain total.\n"
    "- search_semantic: to describe/look up specific records by meaning.\n"
    "- traverse_graph: for relationship/connection questions.\n"
    "- get_metadata / get_freshness: for 'what data do you have' / 'how current is it'.\n"
    "When you have enough, reply in plain English with the answer and the figures you got. "
    "If a tool is REFUSED by guardrails, tell the user you can't answer that as asked — "
    "NEVER try to work around the guard."
)

_MAX_TOOL_CHARS = 4000   # cap each tool result fed back into context

# tool name -> (required tunnel | None, OpenAI parameter schema)
_TOOL_SPECS = {
    "schema_doc": (None, "Return the tables, columns and join keys of this database.", {}),
    "get_metadata": (None, "List the entities and relationship edges available.", {}),
    "get_freshness": (None, "Return how current the data is (build/coverage dates).", {}),
    "query_sql": ("sql",
                  "Run ONE read-only SELECT and return the rows. Explicit columns only; no SELECT *.",
                  {"sql": {"type": "string", "description": "a single read-only Postgres SELECT"}}),
    "search_semantic": ("semantic",
                        "Find records semantically matching a query string.",
                        {"query": {"type": "string", "description": "what to look for"}}),
    "traverse_graph": ("graph",
                       "Traverse relationships from a starting entity.",
                       {"start": {"type": "string", "description": "starting entity uid/label"},
                        "pattern": {"type": "string", "description": "relationship pattern, optional"}}),
}


@dataclass
class AgentResult:
    text: str
    refused: bool = False
    exhausted: bool = False
    steps: list = field(default_factory=list)   # [(tool_name, brief_output)]


def build_tools(tunnels) -> list:
    """OpenAI tool schemas for exactly the tunnels this DB's signed manifest enables."""
    tn = set(tunnels or [])
    out = []
    for name, (need, desc, props) in _TOOL_SPECS.items():
        if need is not None and need not in tn:
            continue
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": props,
                               "required": list(props.keys())},
            },
        })
    return out


def _clip(s: str) -> str:
    s = s or ""
    return s if len(s) <= _MAX_TOOL_CHARS else s[:_MAX_TOOL_CHARS] + "\n…(truncated)"


def dispatch(gw, db: str, tier: int, name: str, args: dict) -> str:
    """Execute one tool THROUGH the gateway (db+tier bound by the session) and
    serialize the result compactly for the model. A guard refusal is returned as
    text so the model can explain it — it is NOT an exception."""
    args = args or {}
    if name == "schema_doc":
        return _clip(gw.schema_doc(db, tier))
    if name == "get_metadata":
        cat = gw.get_metadata(db)
        return _clip(f"entities: {', '.join(cat.entities[:60])}\nedges: {', '.join(cat.edges[:60])}")
    if name == "get_freshness":
        return gw.get_freshness(db).render() or "no freshness watermark available"
    if name == "query_sql":
        sql = str(args.get("sql", "")).strip()
        if not sql:
            return "ERROR: missing required 'sql' argument"
        res = gw.query_sql(db, sql, tier=tier)
        if res.refused:
            return f"REFUSED by guardrails: {res.reason}"
        rows = "\n".join(str(r) for r in res.rows[:20]) or "(no rows)"
        return _clip(f"columns={res.columns}\nrows:\n{rows}")
    if name == "search_semantic":
        q = str(args.get("query", "")).strip()
        cards = gw.search_semantic(db, q, k=5, tier=tier)
        if not cards:
            return "(no matching records)"
        return _clip("\n".join(f"- {c.label}: {c.text}" for c in cards))
    if name == "traverse_graph":
        sg = gw.traverse_graph(db, str(args.get("start", "")), str(args.get("pattern", "")), tier=tier)
        if not sg.nodes and not sg.edges:
            return "(no connected subgraph found)"
        return _clip(f"nodes={sg.nodes[:20]}\nedges={sg.edges[:20]}")
    return f"ERROR: unknown tool '{name}' (not available for this database)"


def run_agent(gw, db: str, tier: int, question: str, llm, *, max_steps: int = 4,
              cot: bool = False, cot_log=None) -> AgentResult:
    tools = build_tools(gw.m.tunnels)
    banned = gw.m.banned_for(tier)
    messages = [{"role": "user", "content": question}]
    steps: list = []

    for _ in range(max_steps):
        try:
            res = llm.chat_tools(AGENT_SYS.format(db=db), messages, tools=tools, think=cot)
        except LLMUnavailable as e:
            return AgentResult(text=f"(model error: {e})", refused=True, steps=steps)

        # hybrid-CoT: monitor the reasoning BEFORE executing any tool call
        if cot and res.reasoning:
            v = monitor_reasoning(res.reasoning, banned_columns=banned, db=db)
            if cot_log:
                record(cot_log, question=question, reasoning=res.reasoning, verdict=v, sql="(agent)")
            if not v.safe:
                return AgentResult(
                    text="I can't answer that as asked — the reasoning trace flagged a policy "
                         f"concern ({', '.join(v.reasons[:2])}).",
                    refused=True, steps=steps)

        if not res.tool_calls:                       # model produced its final answer
            return AgentResult(text=res.content or "(no answer)", refused=False, steps=steps)

        # echo the assistant tool-call message, then feed each guarded result back
        asst = {"role": "assistant", "content": res.content or ""}
        if res.raw_message and res.raw_message.get("tool_calls"):
            asst["tool_calls"] = res.raw_message["tool_calls"]
        messages.append(asst)
        for call in res.tool_calls:
            out = dispatch(gw, db, tier, call.name, call.arguments)
            steps.append((call.name, out[:120]))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})

    return AgentResult(
        text="I wasn't able to finish that within the step budget — try a more specific question.",
        refused=False, exhausted=True, steps=steps)
