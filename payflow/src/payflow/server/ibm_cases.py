"""IBM AML FIU case files for the Investigations tab.

Selects representative laundering hubs from the real KG (akg_ibm_aml) — one or
two per typology so there are >=10 distinct fraud cases — and generates the full
FIU / STR report per case with GLM-5.2 under the operator FIU system prompt,
grounded strictly on the case's actual fund-flow subgraph. Reports are cached on
disk so the UI loads them instantly (regenerated on demand if the cache misses).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ..argus.reasoning.llm_client import chat
from ..argus.reasoning.sar_report import _SYSTEM_PROMPT
from ..config import load as load_cfg

_PG_BASE = os.environ.get("PAYFLOW_KG_PG_BASE", "postgresql://postgres@127.0.0.1:5435")
_DSN = f"{_PG_BASE}/ibm_aml_kg"
_SCHEMA = "akg_ibm_aml"

_, _CFG = load_cfg()
_CACHE = _CFG.paths.artifacts / "fiu_cache"

# Which side of the edge the "hub" account sits on for each typology.
_SENDER = {"fan_out", "scatter_gather", "stack"}

# Priority ORDER matches the problem statement's named scenarios:
# circular/round-tripping first, then rapid layering through multiple accounts,
# then fan-in/out aggregation-dispersal, then the remaining structured layers.
_PRIORITY = ["cycle", "stack", "scatter_gather", "gather_scatter",
             "fan_in", "fan_out", "bipartite", "random"]
# Take a 2nd hub for the highest-priority (problem-statement) typologies so the
# prioritised scenarios dominate the list and we clear >=10 distinct cases.
_DOUBLE = {"cycle", "stack", "scatter_gather", "gather_scatter"}

# Map each typology to the problem-statement scenario it demonstrates.
_SCENARIO = {
    "cycle": "Circular transactions (round-tripping)",
    "stack": "Rapid layering through multiple accounts",
    "scatter_gather": "Rapid layering (scatter → gather)",
    "gather_scatter": "Rapid layering (gather → scatter)",
    "fan_in": "Fan-in aggregation (mule collection)",
    "fan_out": "Fan-out dispersal (layering / placement)",
    "bipartite": "Structured cross-set layering",
    "random": "Randomised layering",
}

_POLICY = {
    "fan_out": "Fan-out (POLICY: typology guidance) — a single account rapidly disperses funds to many otherwise-unrelated beneficiaries; a classic layering/placement signature when paired with high velocity and no economic rationale.",
    "fan_in": "Fan-in (POLICY) — many unrelated accounts funnel funds into one collector account; consistent with mule-aggregation.",
    "cycle": "Cycle / round-tripping (POLICY) — funds traverse a chain of accounts and return to or near the originator, with no apparent economic purpose.",
    "gather_scatter": "Gather-scatter (POLICY) — funds are aggregated then re-dispersed to obscure origin (layering).",
    "scatter_gather": "Scatter-gather (POLICY) — funds are dispersed then re-collected to break the audit trail (layering).",
    "stack": "Stack (POLICY) — sequential pass-through hops that stack layers between source and destination.",
    "bipartite": "Bipartite (POLICY) — two disjoint sets of accounts transact across a divide, a structured layering arrangement.",
    "random": "Randomised placement (POLICY) — laundering flows deliberately randomised to defeat simple pattern rules.",
}


def _conn():
    import psycopg
    return psycopg.connect(_DSN, connect_timeout=6)


def _hub_side(typ: str) -> str:
    return "from_account_id" if typ in _SENDER else "to_account_id"


def _case_stats(cur, hub: int, typ: str) -> dict:
    cur.execute(
        f"""SELECT
           count(*) FILTER (WHERE from_account_id={hub}),
           count(*) FILTER (WHERE to_account_id={hub}),
           coalesce(sum(amount) FILTER (WHERE from_account_id={hub}),0),
           coalesce(sum(amount) FILTER (WHERE to_account_id={hub}),0),
           count(*) FILTER (WHERE is_fraud=1),
           count(DISTINCT to_account_id) FILTER (WHERE from_account_id={hub}),
           count(DISTINCT from_account_id) FILTER (WHERE to_account_id={hub}),
           min(created_at), max(created_at)
           FROM entity_transaction WHERE from_account_id={hub} OR to_account_id={hub}""")
    out_n, in_n, out_amt, in_amt, fraud_n, out_cp, in_cp, t0, t1 = cur.fetchone()
    return {
        "account_id": int(hub), "typology": typ,
        "scenario": _SCENARIO.get(typ, typ),
        "priority": _PRIORITY.index(typ) + 1 if typ in _PRIORITY else 99,
        "out_txns": out_n, "in_txns": in_n,
        "out_amount": int(out_amt), "in_amount": int(in_amt),
        "flagged": fraud_n, "out_counterparties": out_cp, "in_counterparties": in_cp,
        "window_start": str(t0) if t0 else None, "window_end": str(t1) if t1 else None,
    }


def list_cases() -> list[dict]:
    """One or two representative hubs per typology (>=10 distinct fraud cases)."""
    cases: list[dict] = []
    seen: set[int] = set()
    with _conn() as c, c.cursor() as cur:
        cur.execute(f'SET search_path TO "{_SCHEMA}"')
        for typ in _PRIORITY:
            side = _hub_side(typ)
            want = 2 if typ in _DOUBLE else 1
            cur.execute(
                f"""SELECT {side} AS hub, count(*) c
                    FROM entity_transaction
                    WHERE is_fraud=1 AND fraud_pattern=%s
                    GROUP BY 1 ORDER BY c DESC LIMIT %s""", (typ, want + 2))
            picked = 0
            for hub, _cnt in cur.fetchall():
                if hub in seen or picked >= want:
                    continue
                seen.add(int(hub))
                cases.append(_case_stats(cur, int(hub), typ))
                picked += 1
    return cases


def _typology_of(cur, account_id: int) -> str:
    cur.execute(
        f"""SELECT fraud_pattern FROM entity_transaction
            WHERE is_fraud=1 AND (from_account_id={account_id} OR to_account_id={account_id})
              AND fraud_pattern <> 'ibm_aml_laundering'
            GROUP BY 1 ORDER BY count(*) DESC LIMIT 1""")
    row = cur.fetchone()
    return row[0] if row else "ibm_aml_laundering"


def _build_user_prompt(cur, hub: int, typ: str) -> str:
    cur.execute(
        f"""SELECT transaction_id, from_account_id, to_account_id, amount, channel,
                   created_at, is_fraud, fraud_pattern
            FROM entity_transaction WHERE from_account_id={hub} OR to_account_id={hub}
            ORDER BY created_at LIMIT 40""")
    edges = cur.fetchall()
    stats = _case_stats(cur, hub, typ)

    glines = [f"Focal account: {hub}   (ground-truth laundering typology: {typ})",
              "Transactions touching the focal account (chronological):"]
    for _tid, fa, ta, amt, ch, ts, isf, pat in edges:
        tag = f"  [LAUNDERING:{pat}]" if isf else ""
        glines.append(f"  {ts}  {fa} -> {ta}  amount={amt:,} via {ch}{tag}")
    GRAPH = "\n".join(glines)

    METRICS = "\n".join([
        f"Outgoing: {stats['out_txns']} transactions to {stats['out_counterparties']} distinct beneficiaries, total {stats['out_amount']:,} (raw source-currency units).",
        f"Incoming: {stats['in_txns']} transactions from {stats['in_counterparties']} distinct originators, total {stats['in_amount']:,}.",
        f"Fraud-labelled transactions on this account: {stats['flagged']}.",
        f"Activity window: {stats['window_start']} to {stats['window_end']}.",
        "NOTE: IBM AML amounts are mixed source currencies stored as raw units; magnitudes are indicative, not INR.",
    ])
    KYC = ("Insufficient data — the IBM AML dataset provides no customer KYC record "
           "(no declared identity, occupation, income, or source of funds) for this account.")
    POLICY = _POLICY.get(typ, f"{typ} (POLICY) — a structured laundering typology per AML red-flag guidance.")

    return (
        "=== INVESTIGATION INPUTS (extracted from the knowledge graph) ===\n\n"
        f"[GRAPH]\n{GRAPH}\n\n[METRICS]\n{METRICS}\n\n[KYC]\n{KYC}\n\n[POLICY]\n{POLICY}\n"
        "Also relevant: velocity/pass-through, layering/round-tripping, and fan-in/fan-out red-flag categories.\n\n"
        "=== TASK ===\n"
        "Produce a Suspicious Transaction Report (STR) / evidence package for the focal account, "
        "following your defined output format exactly. Ground every money-movement claim in GRAPH/METRICS; "
        'where KYC is missing, state "Insufficient data" and explain how it limits the conclusion.'
    )


def get_report(account_id: int, *, regenerate: bool = False) -> dict:
    """Return the full FIU report for an IBM account (cached on disk)."""
    _CACHE.mkdir(parents=True, exist_ok=True)
    f = _CACHE / f"ibm_{account_id}.md"
    with _conn() as c, c.cursor() as cur:
        cur.execute(f'SET search_path TO "{_SCHEMA}"')
        typ = _typology_of(cur, account_id)
        if f.exists() and not regenerate:
            return {"account_id": account_id, "typology": typ,
                    "report": f.read_text(encoding="utf-8"), "cached": True}
        user = _build_user_prompt(cur, account_id, typ)
    report = chat([
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ])
    f.write_text(report, encoding="utf-8")
    return {"account_id": account_id, "typology": typ, "report": report, "cached": False}


_CHAT_SYSTEM = (
    _SYSTEM_PROMPT
    + "\n\n# Follow-up mode\n"
    "You are now answering a compliance manager's follow-up questions about the STR you "
    "produced for this account. Answer conversationally but keep the SAME grounding rules: "
    "use ONLY the evidence (GRAPH/METRICS) and the STR text provided; if a fact is not there, "
    "say \"Insufficient data\". Keep answers concise and cite (GRAPH)/(METRICS) where relevant. "
    "Never invent transactions, amounts, or a customer identity the data does not contain."
)


def chat_about(account_id: int, question: str, history: list[dict] | None = None) -> str:
    """Answer a manager's follow-up question, grounded on the account's STR + evidence."""
    rep = get_report(account_id)  # cached report (generates if missing)
    with _conn() as c, c.cursor() as cur:
        cur.execute(f'SET search_path TO "{_SCHEMA}"')
        typ = _typology_of(cur, account_id)
        evidence = _build_user_prompt(cur, account_id, typ)

    messages = [
        {"role": "system", "content": _CHAT_SYSTEM},
        {"role": "user", "content": f"{evidence}\n\n=== THE STR YOU PRODUCED ===\n{rep['report']}"},
        {"role": "assistant", "content": "Understood — I have this account's evidence and the STR I wrote. What would you like to know?"},
    ]
    for turn in (history or [])[-8:]:  # keep the last few turns for context
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": question})
    return chat(messages)


# ── grounded visual evidence (GLM picks the charts, we supply the data) ─────

def _case_aggregates(cur, hub: int) -> dict:
    """Pre-computed, GROUNDED datasets for one account — the ONLY numbers any
    chart may plot (the LLM chooses which to show, never fabricates values)."""
    cur.execute(f"""SELECT to_account_id, sum(amount) FROM entity_transaction
                    WHERE from_account_id={hub} GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")
    top_out = [{"label": f"acct {r[0]}", "value": int(r[1])} for r in cur.fetchall()]
    cur.execute(f"""SELECT from_account_id, sum(amount) FROM entity_transaction
                    WHERE to_account_id={hub} GROUP BY 1 ORDER BY 2 DESC LIMIT 8""")
    top_in = [{"label": f"acct {r[0]}", "value": int(r[1])} for r in cur.fetchall()]
    cur.execute(f"""SELECT
        coalesce(sum(amount) FILTER (WHERE to_account_id={hub}),0),
        coalesce(sum(amount) FILTER (WHERE from_account_id={hub}),0)
        FROM entity_transaction WHERE from_account_id={hub} OR to_account_id={hub}""")
    inflow, outflow = cur.fetchone()
    in_vs_out = [{"label": "Inflow", "value": int(inflow)},
                 {"label": "Outflow", "value": int(outflow)}]
    cur.execute(f"""SELECT to_char(date_trunc('day', created_at),'MM-DD') d,
                           sum(amount), count(*)
                    FROM entity_transaction WHERE from_account_id={hub} OR to_account_id={hub}
                    GROUP BY 1 ORDER BY 1""")
    rows = cur.fetchall()
    timeline_amount = [{"label": r[0], "value": int(r[1])} for r in rows]
    timeline_count = [{"label": r[0], "value": int(r[2])} for r in rows]
    return {
        "top_out": {"data": top_out, "x_label": "beneficiary", "y_label": "total amount",
                    "desc": "top beneficiaries this account SENT to, by total amount"},
        "top_in": {"data": top_in, "x_label": "originator", "y_label": "total amount",
                   "desc": "top originators this account RECEIVED from, by total amount"},
        "in_vs_out": {"data": in_vs_out, "x_label": "direction", "y_label": "amount",
                      "desc": "total inflow vs outflow (pass-through / retention signal)"},
        "timeline_amount": {"data": timeline_amount, "x_label": "day", "y_label": "amount",
                            "desc": "amount moved per day (velocity / bursts)"},
        "timeline_count": {"data": timeline_count, "x_label": "day", "y_label": "transactions",
                           "desc": "transaction count per day (velocity / bursts)"},
    }


_VIZ_SYSTEM = (
    "You are a financial-crime data-visualization planner for an FIU analyst tool. Given an "
    "account's laundering typology and a set of PRE-COMPUTED, grounded datasets, choose the 1-3 "
    "visualizations that best help a human investigator UNDERSTAND this specific account's "
    "suspicious behaviour. You may ONLY choose from the provided dataset keys — never invent data. "
    "Pick charts that genuinely add insight; if none help, return an empty list. "
    "Return ONLY strict JSON, no prose, no code fences."
)


def _viz_user_prompt(typ: str, aggs: dict) -> str:
    lines = [f"Account laundering typology: {typ}", "",
             "AVAILABLE DATASETS (choose only from these keys; data is already grounded):"]
    for key, d in aggs.items():
        if not d["data"]:
            continue
        preview = ", ".join(f"{p['label']}={p['value']:,}" for p in d["data"][:5])
        lines.append(f"- {key}: {d['desc']}  →  {preview}" + (" …" if len(d["data"]) > 5 else ""))
    lines += ["", (
        'Return JSON exactly like: {"charts":[{"dataset":"<key>","type":"bar"|"line",'
        '"title":"<clear label>","insight":"<one grounded sentence on why it matters for this case>"}]}. '
        "Choose 1-3 charts (or []). Use 'line' for the timeline_* datasets, 'bar' for the rest."
    )]
    return "\n".join(lines)


def case_visualizations(account_id: int, *, regenerate: bool = False) -> dict:
    """GLM chooses which grounded charts explain this case; we attach the data."""
    _CACHE.mkdir(parents=True, exist_ok=True)
    f = _CACHE / f"viz_{account_id}.json"
    if f.exists() and not regenerate:
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            pass

    with _conn() as c, c.cursor() as cur:
        cur.execute(f'SET search_path TO "{_SCHEMA}"')
        typ = _typology_of(cur, account_id)
        aggs = _case_aggregates(cur, account_id)

    raw = chat([
        {"role": "system", "content": _VIZ_SYSTEM},
        {"role": "user", "content": _viz_user_prompt(typ, aggs)},
    ])

    charts: list[dict] = []
    try:
        txt = raw.strip()
        if txt.startswith("```"):
            txt = txt.split("```", 2)[1]
            if txt.lstrip().startswith("json"):
                txt = txt.lstrip()[4:]
        spec = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        for ch in spec.get("charts", [])[:3]:
            key = ch.get("dataset")
            d = aggs.get(key)
            if not d or not d["data"]:
                continue
            charts.append({
                "type": "line" if ch.get("type") == "line" else "bar",
                "title": str(ch.get("title") or key),
                "insight": str(ch.get("insight") or ""),
                "x_label": d["x_label"], "y_label": d["y_label"],
                "data": d["data"],
            })
    except Exception:
        charts = []

    out = {"account_id": account_id, "typology": typ, "charts": charts}
    f.write_text(json.dumps(out), encoding="utf-8")
    return out
