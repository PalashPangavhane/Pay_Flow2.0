"""Live registry of the real knowledge graphs connected to ARGUS.

Unlike the rest of the server (which serves the synthetic parquet demo), this
module reads the ACTUAL materialized KGs in Postgres — the ones adaptive-kg
built from ingested databases (IBM AML, PaySim). The Overview "connected
databases" box calls this so the UI shows what's genuinely wired in, with a
couple of live KG stats each.

Each KG lives in its own target database + `akg_<name>` schema on the KG
cluster (Docker Postgres on :5435 by default; override with PAYFLOW_KG_PG_BASE).
"""

from __future__ import annotations

import os

# Base cluster the materialized KGs live in.
_PG_BASE = os.environ.get("PAYFLOW_KG_PG_BASE", "postgresql://postgres@127.0.0.1:5435")

# (key, display name, target db, akg schema, one-line description)
_KGS = [
    ("ibm_aml", "IBM AML", "ibm_aml_kg", "akg_ibm_aml",
     "IBM anti-money-laundering fund flows"),
    ("paysim", "PaySim", "paysim_kg", "akg_paysim",
     "PaySim mobile-money transfers"),
]


def _compact(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def _stats_for(db: str, schema: str) -> dict:
    import psycopg

    with psycopg.connect(f"{_PG_BASE}/{db}", connect_timeout=4) as conn, conn.cursor() as cur:
        cur.execute(f'SET search_path TO "{schema}"')
        cur.execute("SELECT count(*) FROM entity_account")
        accounts = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM entity_transaction")
        txns = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM edge_account_sent_to_account")
        edges = cur.fetchone()[0]
        # fraud count + number of DISTINCT named laundering typologies (exclude
        # the generic catch-all buckets so the count reflects real typologies).
        cur.execute(
            "SELECT count(*) FILTER (WHERE is_fraud=1), "
            "count(DISTINCT fraud_pattern) FILTER "
            "(WHERE is_fraud=1 AND fraud_pattern NOT IN ('ibm_aml_laundering','paysim_fraud','')) "
            "FROM entity_transaction"
        )
        fraud_n, typ_n = cur.fetchone()
    return {"accounts": accounts, "transactions": txns, "edges": edges,
            "fraud_transactions": fraud_n, "typologies": typ_n}


def connected_kgs() -> list[dict]:
    """One entry per registered KG with live stats + 2-3 headline features.

    Never raises: a KG whose cluster is unreachable is returned with
    status='offline' so the UI can show it greyed-out instead of erroring."""
    out: list[dict] = []
    for key, name, db, schema, desc in _KGS:
        entry = {
            "key": key, "name": name, "db": db, "schema": schema,
            "description": desc, "engine": "adaptive-kg · GLM-5.2",
        }
        try:
            s = _stats_for(db, schema)
            entry.update(s)
            entry["status"] = "connected"
            feats = [
                f"{_compact(s['accounts'])} accounts · {_compact(s['transactions'])} transactions",
                f"{_compact(s['edges'])} SENT_TO edges",
            ]
            if s["typologies"] and s["typologies"] > 1:
                feats.append(
                    f"{s['typologies']} laundering typologies · {_compact(s['fraud_transactions'])} flagged")
            else:
                feats.append(f"{_compact(s['fraud_transactions'])} fraud transactions flagged")
            entry["features"] = feats
        except Exception as e:  # noqa: BLE001 — surface as offline, never 500
            entry["status"] = "offline"
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["features"] = []
        out.append(entry)
    return out


def model_metrics() -> dict:
    """Per-dataset GraphSAGE test metrics (synthetic / ibm_aml / paysim), read
    from the torch-free JSON dumped after training. Empty dict if not present."""
    import json
    from ..config import load as load_cfg
    _, cfg = load_cfg()
    f = cfg.paths.artifacts / "checkpoints" / "model_metrics.json"
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ibm_typologies() -> list[dict]:
    """The IBM laundering-typology breakdown (fraud_pattern -> count) from the KG."""
    import psycopg
    with psycopg.connect(f"{_PG_BASE}/ibm_aml_kg", connect_timeout=4) as conn, conn.cursor() as cur:
        cur.execute('SET search_path TO "akg_ibm_aml"')
        cur.execute("SELECT fraud_pattern, count(*) FROM entity_transaction "
                    "WHERE is_fraud=1 GROUP BY 1 ORDER BY 2 DESC")
        return [{"typology": r[0], "count": int(r[1])} for r in cur.fetchall()]
