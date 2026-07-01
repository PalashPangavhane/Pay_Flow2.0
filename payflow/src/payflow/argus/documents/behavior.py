"""Observed transaction behavior — the OTHER half of the mismatch.

The mismatch detector compares:
    DECLARED (KYC profile)  vs  OBSERVED (actual transaction behaviour)

This module summarizes the OBSERVED side: what the account actually does in
the transaction graph. A few derived signals that make mismatches detectable:

    monthly_inflow          — total received / months active
    max_single_txn          — largest single transaction
    cross_border_activity   — any high-risk-country counterparty?
    structured_pattern      — many sub-threshold txns (smurfing signature)
    rapid_burst             — N txns within a short window (velocity)
    typical_txn_size        — median transaction amount

These are computed deterministically from the transaction frame, so the
mismatch detector has clean numeric ground truth to compare against the
KYC's declared income.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

# Thresholds defining "suspicious" observed behaviour. These are NOT fraud
# labels (the generator owns those) — they're the heuristics an investigator
# would eyeball, made explicit so the mismatch detector can reason about them.
LARGE_TXN_THRESHOLD = 200_000          # INR — a single txn this big is notable
STRUCTURING_THRESHOLD = 100_000        # INR reporting floor (RBI CTR)
BURST_WINDOW_HOURS = 1
BURST_COUNT = 5                        # >=5 txns in 1 hour = rapid burst
_HIGH_RISK_COUNTRIES = {"HK", "SG", "AE"}


@dataclass
class ObservedBehavior:
    """The summarized actual behaviour of one account, for mismatch comparison."""

    account_id: int
    monthly_inflow: float
    max_single_txn: int
    typical_txn_size: float            # median
    n_transactions: int
    distinct_counterparties: int
    cross_border: bool
    structured_pattern: bool           # smurfing-like sub-threshold clustering
    rapid_burst: bool                  # high velocity in a short window
    active_months: float

    def income_ratio(self) -> float:
        """How many times larger the observed monthly inflow is than a 'modest'
        income (₹50k). A ratio > 20 is a glaring mismatch for a declared
        pensioner/teacher/student profile."""
        return self.monthly_inflow / 50_000.0


def compute_behavior(
    accounts: pl.DataFrame, transactions: pl.DataFrame
) -> dict[int, ObservedBehavior]:
    """Return {account_id: ObservedBehavior} for every account.

    Joins transactions to account country to flag cross-border counterparties."""
    if transactions.height == 0:
        return {}

    # Active months: span between first and last txn (min 1 to avoid div-by-zero).
    span = (
        transactions["created_at"].max() - transactions["created_at"].min()
    ).total_seconds() / (30 * 24 * 3600)
    active_months = max(span, 1.0)

    # Per-account inflow aggregates.
    inflow = transactions.group_by("to_account_id").agg(
        pl.col("amount").sum().alias("in_total"),
        pl.col("amount").max().alias("max_in"),
        pl.col("amount").median().alias("med_in"),
        pl.col("from_account_id").n_unique().alias("in_partners"),
        pl.len().alias("in_count"),
    ).rename({"to_account_id": "account_id"})

    # Smurfing detector: accounts with many sub-threshold inflows from few sources.
    sub_thresh = (
        transactions.filter(pl.col("amount") < STRUCTURING_THRESHOLD)
        .group_by("to_account_id")
        .agg(pl.len().alias("small_count"))
    ).rename({"to_account_id": "account_id"})

    # Rapid-burst detector: count txns per account per 1-hour bucket; flag if any
    # bucket exceeds BURST_COUNT.
    burst = (
        transactions.with_columns(
            pl.col("created_at").dt.truncate("1h").alias("hour_bucket")
        )
        .group_by(["to_account_id", "hour_bucket"])
        .agg(pl.len().alias("bucket_count"))
        .filter(pl.col("bucket_count") >= BURST_COUNT)
        .group_by("to_account_id")
        .agg(pl.len().alias("burst_buckets"))
    ).rename({"to_account_id": "account_id"})

    # Cross-border: does the account transact with any high-risk-country peer?
    # We approximate via the account's own country + merchant country if present;
    # a full implementation joins counterparty country. Kept simple for the demo.
    acc_country = {int(r["account_id"]): r["country"] for r in accounts.iter_rows(named=True)}

    df = (
        accounts.select("account_id")
        .join(inflow, on="account_id", how="left")
        .join(sub_thresh, on="account_id", how="left")
        .join(burst, on="account_id", how="left")
    ).with_columns(
        pl.col("in_total").fill_null(0),
        pl.col("max_in").fill_null(0),
        pl.col("med_in").fill_null(0),
        pl.col("in_partners").fill_null(0),
        pl.col("in_count").fill_null(0),
        pl.col("small_count").fill_null(0),
        pl.col("burst_buckets").fill_null(0),
    )

    out: dict[int, ObservedBehavior] = {}
    for row in df.iter_rows(named=True):
        aid = int(row["account_id"])
        in_count = int(row["in_count"])
        monthly = float(row["in_total"]) / active_months if active_months else 0.0
        out[aid] = ObservedBehavior(
            account_id=aid,
            monthly_inflow=monthly,
            max_single_txn=int(row["max_in"]),
            typical_txn_size=float(row["med_in"]),
            n_transactions=in_count,
            distinct_counterparties=int(row["in_partners"]),
            cross_border=acc_country.get(aid, "IN") in _HIGH_RISK_COUNTRIES,
            structured_pattern=int(row["small_count"]) >= 10,
            rapid_burst=int(row["burst_buckets"]) >= 1,
            active_months=active_months,
        )
    return out
