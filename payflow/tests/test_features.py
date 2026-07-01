"""Tests for feature engineering + PyG assembly.

Uses the synthetic generator (Part 1) as the data source, so these run with no
database or Neo4j. Verifies shapes, the inductive split, label/feature leakage
guards, and determinism.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from payflow.config import PayflowConfig, Scale
from payflow.features.build_pyg import build_from_frames
from payflow.features.edge_features import EDGE_FEATURE_DIM, compute_edge_features
from payflow.features.node_features import NODE_FEATURE_DIM, compute_node_features
from payflow.synthetic.generator import generate


@pytest.fixture(scope="module")
def data():
    """A small generated dataset, shared across tests in this module."""
    cfg = PayflowConfig()
    cfg.scale = Scale(
        n_accounts=3_000, n_merchants=300, n_cards_per_account=(1, 1),
        n_beneficiaries_per_account=(0, 3), avg_txn_per_account=8.0,
        target_fraud_fraction=0.05, random_seed=42,
    )
    cfg.synthetic.patterns.mule_ring.n_rings = 10
    cfg.synthetic.patterns.layering_chain.n_chains = 10
    cfg.synthetic.patterns.cycle.n_cycles = 8
    cfg.synthetic.patterns.smurfing.n_smurfs = 10
    return generate(cfg)


# ─── node features ───────────────────────────────────────────────────────


def test_node_features_shape_matches_accounts(data):
    feats = compute_node_features(data.account, data.transaction)
    assert feats.height == data.account.height
    # account_id column + NODE_FEATURE_DIM feature columns.
    assert feats.width == NODE_FEATURE_DIM + 1


def test_node_features_all_numeric_and_finite(data):
    feats = compute_node_features(data.account, data.transaction)
    arr = feats.drop("account_id").to_numpy().astype(np.float32)
    assert np.all(np.isfinite(arr)), "node features contain NaN/inf"


def test_node_features_zero_for_isolated_account():
    """An account with no transactions must get zero in/out features (not NaN)."""
    import datetime as dt

    accounts = pl.DataFrame({
        "account_id": [1, 2],
        "country": ["IN", "IN"],
        "opened_at": [dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1)],
        "is_fraud": [0, 0],
    })
    txns = pl.DataFrame({
        "from_account_id": [1], "to_account_id": [2],
        "amount": [100], "channel": ["upi"],
        "created_at": [dt.datetime(2026, 6, 1)],
    })
    feats = compute_node_features(accounts, txns)
    # Account 2 has inflow but no outflow -> out_count 0, out_mean 0 (not NaN).
    row2 = feats.filter(pl.col("account_id") == 2)
    assert row2["in_count"][0] == 1
    assert row2["out_count"][0] == 0
    assert row2["out_mean"][0] == 0.0


# ─── edge features ───────────────────────────────────────────────────────


def test_edge_features_shape_and_dim(data):
    fe = compute_edge_features(data.transaction)
    assert fe.height == data.transaction.height
    assert EDGE_FEATURE_DIM == 4


def test_edge_features_log_amount_positive(data):
    """log1p(amount) for amount>=100 is always positive and finite."""
    fe = compute_edge_features(data.transaction)
    assert (fe["log_amount"] > 0).all()
    assert fe["log_amount"].is_not_null().all()


def test_edge_features_channel_codes_in_range(data):
    fe = compute_edge_features(data.transaction)
    codes = fe["channel_code"].to_list()
    assert all(0 <= c <= 4 for c in codes)


# ─── PyG assembly ────────────────────────────────────────────────────────


def test_build_graph_data_shapes(data):
    g = build_from_frames(data.account, data.transaction)
    assert g.x.shape == (g.account_ids.shape[0], NODE_FEATURE_DIM)
    assert g.edge_index.shape[0] == 2
    assert g.edge_index.shape[1] == g.edge_attr.shape[0]
    assert g.edge_attr.shape[1] == 4
    assert g.y.shape == (g.account_ids.shape[0],)
    assert g.n_features == NODE_FEATURE_DIM


def test_inductive_split_partitions_all_nodes(data):
    """Every account is in exactly one of train/val/test, and they're disjoint."""
    g = build_from_frames(data.account, data.transaction)
    total = g.train_mask.sum() + g.val_mask.sum() + g.test_mask.sum()
    assert total == len(g.y)
    # Disjoint: no node in two masks.
    overlap = (g.train_mask & g.val_mask).sum() + (g.val_mask & g.test_mask).sum() \
              + (g.train_mask & g.test_mask).sum()
    assert overlap == 0


def test_inductive_split_ratios_approximate(data):
    g = build_from_frames(data.account, data.transaction)
    n = len(g.y)
    assert abs(g.train_mask.sum() / n - 0.7) < 0.05
    assert abs(g.val_mask.sum() / n - 0.15) < 0.05
    assert abs(g.test_mask.sum() / n - 0.15) < 0.05


def test_test_set_contains_fraud(data):
    """The test split must contain SOME fraud accounts — otherwise we can't
    evaluate fraud detection. (If this fails, the dataset or split is degenerate.)"""
    g = build_from_frames(data.account, data.transaction)
    test_fraud = g.y[g.test_mask].sum()
    assert test_fraud > 0, "no fraud in test set — can't evaluate"


def test_standardization_uses_train_stats_only(data):
    """Train features should be ~zero-mean/unit-std after standardization;
    test features need NOT be (that's the point — no test leakage in scaling)."""
    g = build_from_frames(data.account, data.transaction)
    train_x = g.x[g.train_mask]
    np.testing.assert_allclose(train_x.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(train_x.std(axis=0), 1.0, atol=1e-4)


def test_build_is_deterministic_with_seed(data):
    """Same seed -> identical split + features."""
    a = build_from_frames(data.account, data.transaction, seed=7)
    b = build_from_frames(data.account, data.transaction, seed=7)
    np.testing.assert_array_equal(a.train_mask, b.train_mask)
    np.testing.assert_allclose(a.x, b.x)
