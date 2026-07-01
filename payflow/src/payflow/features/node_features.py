"""Node features for Account nodes.

Computed purely from the account + transaction frames (polars) — no live DB or
Neo4j needed, so this is unit-testable. Each account gets a fixed-length
behavioural feature vector summarizing its transaction activity:

    [in_degree, out_degree, in_count, out_count,
     in_total, out_total, in_mean, out_mean,
     in_out_ratio, net_flow, velocity_per_day, account_age_days,
     distinct_counterparties, is_high_risk_country]

These are the classic behavioural fraud signals (degree, velocity, in/out
imbalance). ``is_fraud`` is NOT a feature — it's the label, attached separately.

All features are numeric and standardized before training (in build_pyg).
"""

from __future__ import annotations

import polars as pl

# High-risk countries from the synthetic config; kept here as a constant for
# the feature builder so it doesn't need the config object. Matches
# Geography.high_risk_countries default.
_HIGH_RISK_COUNTRIES = {"HK", "SG", "AE"}


def compute_node_features(
    accounts: pl.DataFrame, transactions: pl.DataFrame
) -> pl.DataFrame:
    """Return one row per account with the behavioural feature columns, joined
    on account_id. Order matches ``accounts`` (no rows dropped/added)."""
    if accounts.height == 0:
        return accounts.select("account_id")

    # Per-account in/out aggregates over the transaction graph.
    inflow = (
        transactions.group_by("to_account_id")
        .agg(
            pl.len().alias("in_count"),
            pl.col("amount").sum().alias("in_total"),
            pl.col("from_account_id").n_unique().alias("in_partners"),
        )
        .rename({"to_account_id": "account_id"})
    )
    outflow = (
        transactions.group_by("from_account_id")
        .agg(
            pl.len().alias("out_count"),
            pl.col("amount").sum().alias("out_total"),
            pl.col("to_account_id").n_unique().alias("out_partners"),
        )
        .rename({"from_account_id": "account_id"})
    )

    feats = (
        accounts.select(["account_id", "country", "opened_at"])
        .join(inflow, on="account_id", how="left")
        .join(outflow, on="account_id", how="left")
        .with_columns(
            pl.col("in_count").fill_null(0),
            pl.col("out_count").fill_null(0),
            pl.col("in_total").fill_null(0),
            pl.col("out_total").fill_null(0),
            pl.col("in_partners").fill_null(0),
            pl.col("out_partners").fill_null(0),
        )
        .with_columns(
            # in/out ratio: 0 if no outflow, else in_total/out_total (clipped).
            in_out_ratio=pl.when(pl.col("out_total") > 0)
            .then((pl.col("in_total") / pl.col("out_total")).clip(0, 100))
            .otherwise(0.0),
            net_flow=(pl.col("in_total") - pl.col("out_total")),
            distinct_counterparties=(pl.col("in_partners") + pl.col("out_partners")),
            is_high_risk_country=pl.col("country").is_in(list(_HIGH_RISK_COUNTRIES)).cast(pl.Int8),
        )
    )

    # Velocity = total txns per day of account life. Older accounts naturally
    # have lower velocity, so this normalizes activity by opportunity window.
    now = transactions["created_at"].max()
    feats = feats.with_columns(
        account_age_days=(now - pl.col("opened_at")).dt.total_days().cast(pl.Float64),
    ).with_columns(
        velocity_per_day=pl.when(pl.col("account_age_days") > 0)
        .then((pl.col("in_count") + pl.col("out_count")) / pl.col("account_age_days"))
        .otherwise(0.0),
        # Mean per-edge amount (guard divide-by-zero).
        in_mean=pl.when(pl.col("in_count") > 0)
        .then(pl.col("in_total") / pl.col("in_count")).otherwise(0.0),
        out_mean=pl.when(pl.col("out_count") > 0)
        .then(pl.col("out_total") / pl.col("out_count")).otherwise(0.0),
    )

    return feats.select(FEATURE_COLUMNS)


# The ordered feature vector handed to the GNN. ``account_id`` is kept first as
# the join key (stripped before tensor conversion); the rest are the features.
FEATURE_COLUMNS = [
    "account_id",
    "in_count", "out_count",
    "in_total", "out_total",
    "in_mean", "out_mean",
    "in_out_ratio", "net_flow",
    "velocity_per_day", "account_age_days",
    "distinct_counterparties", "is_high_risk_country",
]
# Dimensionality of the node feature vector (excluding account_id).
NODE_FEATURE_DIM = len(FEATURE_COLUMNS) - 1
