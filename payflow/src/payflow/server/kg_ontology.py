"""The fund-flow knowledge graph — the ingestion pipeline's output.

adaptive-kg, pointed at PayFlow's transactional data with GLM-5.2 designing the
ontology, builds exactly this KG (Account + Transaction + Merchant entities;
SENT_TO / HAS_CARD / PAID_TO edges). This module defines that ontology
declaratively so the Knowledge Graph tab can visualize it even before the live
materialization has run, AND emits a small live sample subgraph from the actual
data so judges see real nodes, not just a schema diagram.

Two parts of the response:
  - ontology: entity types + relationship types + their attributes (the schema)
  - sample:   a real subgraph (a few accounts + their transactions) for the viz
"""

from __future__ import annotations

from typing import Any


# ─── the fund-flow ontology (what adaptive-kg + GLM-5.2 generate) ──────────

ENTITY_TYPES: list[dict[str, Any]] = [
    {
        "type": "Account",
        "source_table": "account",
        "primary_key": "account_id",
        "description": "A bank account — the actor in the fund-flow graph. "
                       "Carries the is_fraud label the GNN trains on.",
        "attributes": ["account_id", "customer_name", "account_type", "country",
                       "kyc_status", "opened_at", "is_fraud"],
    },
    {
        "type": "Transaction",
        "source_table": "transaction",
        "primary_key": "transaction_id",
        "description": "A fund movement between two accounts — the edges of the "
                       "fund-flow graph. Carries amount, channel, fraud label.",
        "attributes": ["transaction_id", "from_account_id", "to_account_id",
                       "amount", "channel", "is_fraud", "fraud_pattern", "created_at"],
    },
    {
        "type": "Merchant",
        "source_table": "merchant",
        "primary_key": "merchant_id",
        "description": "A merchant counterparty; risk_tier flags high-risk merchants.",
        "attributes": ["merchant_id", "name", "category", "country", "risk_tier"],
    },
    {
        "type": "Card",
        "source_table": "card",
        "primary_key": "card_id",
        "description": "A debit/credit card linked to an account.",
        "attributes": ["card_id", "account_id", "card_type", "status", "issued_at"],
    },
    {
        "type": "Beneficiary",
        "source_table": "beneficiary",
        "primary_key": "beneficiary_id",
        "description": "A saved payee relationship between accounts.",
        "attributes": ["beneficiary_id", "account_id", "counterparty_account_id", "nickname"],
    },
]

EDGE_TYPES: list[dict[str, Any]] = [
    {
        "type": "SENT_TO",
        "from": "Account", "to": "Account", "via": "transaction",
        "description": "Funds moved from one account to another. The primary "
                       "fund-flow edge; drives the GraphSAGE neighbourhood.",
    },
    {
        "type": "HAS_CARD",
        "from": "Account", "to": "Card", "via": "card.account_id",
        "description": "An account owns a payment card.",
    },
    {
        "type": "PAID_TO",
        "from": "Transaction", "to": "Merchant", "via": "transaction.merchant_id",
        "description": "A transaction was a merchant payment.",
    },
    {
        "type": "HAS_BENEFICIARY",
        "from": "Account", "to": "Account", "via": "beneficiary",
        "description": "A saved payee link between two accounts.",
    },
]


def build_kg_view(state) -> dict[str, Any]:
    """Assemble the ontology + a small live sample subgraph from the data.

    The sample pulls a few real accounts + their transactions so the graph viz
    shows actual nodes/edges, not a static schema mockup. Falls back to just
    the ontology if no data is loaded."""
    ontology = {
        "entities": ENTITY_TYPES,
        "edges": EDGE_TYPES,
        "engine": "adaptive-kg + GLM-5.2 (7-pass ontology design)",
        "store": "PostgreSQL entity_/edge_ tables → Neo4j (sync) → Apache AGE (Cypher)",
    }

    sample = {"nodes": [], "links": []}
    if state.ready and state.accounts is not None and state.transactions is not None:
        sample = _sample_subgraph(state)

    return {
        "ontology": ontology,
        "sample": sample,
        "data_ready": state.ready,
    }


def _sample_subgraph(state) -> dict[str, Any]:
    """A small real subgraph: take a few high-risk accounts + their transactions.

    Keeps the viz readable (~30-60 nodes) while showing real fund flow."""
    import polars as pl

    accounts = state.accounts
    transactions = state.transactions

    # Prefer flagged accounts so the sample shows real fraud topology.
    fraud_col = "is_fraud" if "is_fraud" in accounts.columns else "is_fair"
    flagged = accounts.filter(pl.col(fraud_col) == 1)
    seeds = (
        flagged.select("account_id").head(3).to_series().to_list()
        if flagged.height > 0
        else accounts.select("account_id").head(3).to_series().to_list()
    )
    if not seeds:
        return sample_empty()

    # Pull transactions touching any seed (in or out), capped.
    related = transactions.filter(
        pl.col("from_account_id").is_in(seeds) | pl.col("to_account_id").is_in(seeds)
    ).head(60)

    involved = set(seeds)
    involved.update(related["from_account_id"].to_list())
    involved.update(related["to_account_id"].to_list())

    # Per-account inflow/outflow for node sizing, from the related slice.
    inflow = related.group_by("to_account_id").agg(
        pl.col("amount").sum().alias("in")
    ).rename({"to_account_id": "account_id"})
    outflow = related.group_by("from_account_id").agg(
        pl.col("amount").sum().alias("out")
    ).rename({"from_account_id": "account_id"})

    nodes_df = accounts.filter(pl.col("account_id").is_in(list(involved))).join(
        inflow, on="account_id", how="left"
    ).join(outflow, on="account_id", how="left").with_columns(
        pl.col("in").fill_null(0), pl.col("out").fill_null(0)
    )

    nodes = [
        {
            "id": int(r["account_id"]),
            "label": "Account",
            "is_fraud": int(r["is_fraud"]),
            "is_focal": int(r["account_id"]) in seeds,
            "inflow": int(r["in"]),
            "outflow": int(r["out"]),
        }
        for r in nodes_df.iter_rows(named=True)
    ]
    links = [
        {
            "source": int(r["from_account_id"]),
            "target": int(r["to_account_id"]),
            "amount": int(r["amount"]),
            "channel": str(r["channel"]),
            "is_fraud": bool(r["is_fraud"]),
        }
        for r in related.iter_rows(named=True)
    ]
    return {"nodes": nodes, "links": links}


def sample_empty() -> dict:
    return {"nodes": [], "links": []}


def build_global_subgraph(state, n: int = 300) -> dict:
    """A large cross-account slice of the WHOLE transaction network.

    Unlike the per-account k-hop subgraph (focused on one focal account), this
    spans many accounts so the global topology is visible — the 'sphere' view.
    Bias: seed with flagged accounts + their counterparties so fraud rings /
    layering chains show up; cap at `n` accounts for renderability."""
    import polars as pl

    if not state.ready or state.accounts is None or state.transactions is None:
        return {"nodes": [], "links": [], "n_requested": n, "data_ready": False}

    accounts = state.accounts
    transactions = state.transactions

    fraud_col = "is_fraud" if "is_fraud" in accounts.columns else "is_fair"
    flagged = accounts.filter(pl.col(fraud_col) == 1)
    # Seed: all flagged accounts + a sample of legit ones to give the network body.
    flagged_ids = flagged["account_id"].to_list()
    legit_ids = accounts.filter(pl.col(fraud_col) == 0)["account_id"].head(n).to_list()
    seed_ids = set(flagged_ids) | set(legit_ids)

    # Edges among the seeds (and their direct neighbours), capped.
    in_seeds = transactions.filter(
        pl.col("from_account_id").is_in(list(seed_ids))
        | pl.col("to_account_id").is_in(list(seed_ids))
    )
    # Prioritize FRAUD edges so the red topology is visible — without this the
    # .head() cap cuts them off (fraud rows are appended after legit in the frame).
    fraud_edges = in_seeds.filter(pl.col("is_fraud") == 1)
    legit_edges = in_seeds.filter(pl.col("is_fraud") == 0).head(max(0, n * 6 - fraud_edges.height))
    rel = fraud_edges.vstack(legit_edges) if legit_edges.height > 0 else fraud_edges

    involved = set(seed_ids)
    involved.update(rel["from_account_id"].to_list())
    involved.update(rel["to_account_id"].to_list())
    involved = list(involved)[:n * 2]

    inflow = rel.group_by("to_account_id").agg(
        pl.col("amount").sum().alias("in")
    ).rename({"to_account_id": "account_id"})
    outflow = rel.group_by("from_account_id").agg(
        pl.col("amount").sum().alias("out")
    ).rename({"from_account_id": "account_id"})

    nodes_df = accounts.filter(pl.col("account_id").is_in(involved)).join(
        inflow, on="account_id", how="left"
    ).join(outflow, on="account_id", how="left").with_columns(
        pl.col("in").fill_null(0), pl.col("out").fill_null(0)
    )

    nodes = [
        {
            "id": int(r["account_id"]),
            "label": "Account",
            "is_fraud": int(r[fraud_col]),
            "is_focal": False,  # no single focal node in the global view
            "inflow": int(r["in"]),
            "outflow": int(r["out"]),
        }
        for r in nodes_df.iter_rows(named=True)
    ]
    links = [
        {
            "source": int(r["from_account_id"]),
            "target": int(r["to_account_id"]),
            "amount": int(r["amount"]),
            "channel": str(r["channel"]),
            "is_fraud": bool(r["is_fraud"]),
        }
        for r in rel.iter_rows(named=True)
    ]
    return {
        "nodes": nodes,
        "links": links,
        "n_requested": n,
        "data_ready": True,
        "n_flagged_seeds": len(flagged_ids),
    }
