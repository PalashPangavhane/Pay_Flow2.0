"""Integration tests for the generator end-to-end (small scale, no DB).

Verifies:
  - the five frames have the expected shapes + schemas
  - labels are consistent (every fraud txn references a flagged account)
  - determinism (same seed -> identical data)
  - the config-driven scale knob actually scales output
  - parquet sink round-trips
"""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest

from payflow.config import PayflowConfig, Scale
from payflow.synthetic.generator import generate
from payflow.synthetic.labels import label_summary


def _small_cfg(seed: int = 42, n_accounts: int = 2_000) -> PayflowConfig:
    """A small config so tests run in <2s. Keeps all 4 patterns enabled but
    scales counts down proportionally."""
    cfg = PayflowConfig()
    cfg.scale = Scale(
        n_accounts=n_accounts,
        n_merchants=200,
        n_cards_per_account=(1, 2),
        n_beneficiaries_per_account=(0, 4),
        avg_txn_per_account=6.0,
        target_fraud_fraction=0.05,
        random_seed=seed,
    )
    # Scale pattern counts down for the small dataset.
    p = cfg.synthetic.patterns
    p.mule_ring.n_rings = 10
    p.layering_chain.n_chains = 12
    p.cycle.n_cycles = 8
    p.smurfing.n_smurfs = 15
    return cfg


# ─── shape / schema ───────────────────────────────────────────────────────


def test_generates_five_frames_with_expected_schemas():
    data = generate(_small_cfg())
    assert data.merchant.height == 200
    assert data.account.height == 2_000
    assert data.card.height >= 2_000          # 1-2 per account
    assert data.beneficiary.height >= 0
    assert data.transaction.height >= 2_000 * 6  # >= avg_txn_per_account * n

    # Schema must match schema.sql (these names/types are the contract).
    assert set(["account_id", "is_fraud", "country"]).issubset(data.account.columns)
    assert set(["transaction_id", "from_account_id", "to_account_id",
                "amount", "is_fraud", "fraud_pattern"]).issubset(data.transaction.columns)
    assert data.account["is_fraud"].dtype == pl.Int8
    assert data.transaction["amount"].dtype == pl.Int64


# ─── label consistency ────────────────────────────────────────────────────


def test_fraud_transactions_reference_flagged_accounts():
    """Every fraud txn's from/to must be on an account labelled is_fraud=1.
    This is the invariant the GNN's labels rely on."""
    data = generate(_small_cfg())
    flagged = set(
        data.account.filter(pl.col("is_fraud") == 1)["account_id"].to_list()
    )
    fraud_txns = data.transaction.filter(pl.col("is_fraud") == 1)
    assert fraud_txns.height > 0, "no fraud was injected — pattern config broken"
    for src, dst in fraud_txns.select(["from_account_id", "to_account_id"]).iter_rows():
        assert src in flagged, f"fraud txn from unflagged account {src}"
        assert dst in flagged, f"fraud txn to unflagged account {dst}"


def test_fraud_fraction_in_target_band():
    """Final fraud fraction should be in the right order of magnitude of the
    target. We allow a wide band because pattern reuse + pool exhaustion make
    exact targeting hard."""
    data = generate(_small_cfg())
    frac = data.report["accounts_fraud_fraction"]
    # 0.5% to 25% — generous band; the point is it's non-trivial and not 100%.
    assert 0.005 < frac < 0.25, f"fraud fraction {frac:.2%} is implausible"


def test_all_four_patterns_present():
    """Each pattern type should contribute at least some transactions."""
    data = generate(_small_cfg())
    by_pat = data.report["fraud_txns_by_pattern"]
    for name in ("mule_ring", "layering_chain", "cycle", "smurfing"):
        assert by_pat.get(name, 0) > 0, f"pattern {name} produced no transactions"


# ─── determinism ──────────────────────────────────────────────────────────


def test_same_seed_produces_identical_data():
    cfg = _small_cfg(seed=7)
    a = generate(cfg)
    b = generate(cfg)  # same seed -> same data
    assert a.account.equals(b.account)
    assert a.transaction.equals(b.transaction)


def test_different_seed_produces_different_data():
    a = generate(_small_cfg(seed=1))
    b = generate(_small_cfg(seed=2))
    # Account frames differ (random names/countries); at least the txn graph differs.
    assert not a.transaction.equals(b.transaction)


# ─── scale knob ───────────────────────────────────────────────────────────


def test_scale_knobs_actually_scale_output():
    small = generate(_small_cfg(n_accounts=1_000))
    big = generate(_small_cfg(n_accounts=4_000))
    assert big.account.height == 4 * small.account.height
    # Transactions scale roughly with accounts (legit baseline is per-account).
    assert big.transaction.height > small.transaction.height * 2


# ─── parquet sink ─────────────────────────────────────────────────────────


def test_parquet_sink_roundtrips(tmp_path: Path):
    data = generate(_small_cfg())
    data.to_parquet(tmp_path)
    re_loaded = pl.read_parquet(tmp_path / "account.parquet")
    assert re_loaded.height == data.account.height
    assert (tmp_path / "report.json").exists()
