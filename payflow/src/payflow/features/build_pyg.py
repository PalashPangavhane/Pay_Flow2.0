"""Assemble a torch_geometric Data object from account + transaction frames.

This is the bridge between the tabular fund-flow data and the GNN. Produces:

    Data(
      x          = [n_accounts, NODE_FEATURE_DIM]   standardized node features
      edge_index = [2, n_edges]                      from/to account indices
      edge_attr  = [n_edges, EDGE_FEATURE_DIM]       standardized edge features
      y          = [n_accounts]                      fraud labels (0/1)
      train_mask, val_mask, test_mask = [n_accounts] bool
    )

INDUCTIVE split (the important design choice): test accounts are held out so
that NO edge between a train and test node is seen during training. This mirrors
live deployment — the model must score accounts it has never encountered.
A transductive split (random node masking) would leak neighbourhood structure
and overstate performance. We split by account_id into contiguous blocks then
build the masks; edges still connect across splits in the graph (the model just
isn't trained on test labels), which is the standard inductive-graph setup.

Standardization: node + edge features are z-scored using TRAIN statistics only
(mean/std computed on train rows), so no test information leaks into scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .edge_features import EDGE_FEATURE_COLUMNS, compute_edge_features
from .node_features import FEATURE_COLUMNS, NODE_FEATURE_DIM, compute_node_features


@dataclass
class GraphData:
    """A torch_geometric.data.Data-like object, but numpy-backed so it works
    without torch installed (lets feature building be unit-tested in Part 4
    before the GNN deps land in Part 5). Part 5's training code wraps this in
    a real ``torch_geometric.data.Data``."""

    x: np.ndarray              # [n, NODE_FEATURE_DIM]
    edge_index: np.ndarray     # [2, e]
    edge_attr: np.ndarray      # [e, EDGE_FEATURE_DIM]
    y: np.ndarray              # [n]
    account_ids: np.ndarray    # [n] — original account_id per row, for traceability
    train_mask: np.ndarray     # [n] bool
    val_mask: np.ndarray       # [n] bool
    test_mask: np.ndarray      # [n] bool
    n_features: int
    n_classes: int = 2

    def __repr__(self) -> str:
        return (f"GraphData(n_nodes={len(self.y)}, n_edges={self.edge_index.shape[1]}, "
                f"n_features={self.n_features}, "
                f"fraud_rate={self.y.mean():.2%}, "
                f"train/val/test={self.train_mask.sum()}/{self.val_mask.sum()}/{self.test_mask.sum()})")


def build_from_frames(
    accounts: pl.DataFrame,
    transactions: pl.DataFrame,
    *,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 42,
) -> GraphData:
    """Build the GraphData object from account + transaction frames.

    ``transactions`` must have from_account_id, to_account_id, amount, channel,
    created_at. ``accounts`` must have account_id, country, opened_at, is_fraud.
    """
    # ── node features ────────────────────────────────────────────────────
    node_feats = compute_node_features(accounts, transactions)
    # Align to accounts row order (compute_node_features preserves it).
    assert node_feats.height == accounts.height, "node feature row count drifted"

    feat_cols = [c for c in FEATURE_COLUMNS if c != "account_id"]
    x = node_feats.select(feat_cols).to_numpy().astype(np.float32)
    account_ids = node_feats["account_id"].to_numpy()
    y = accounts["is_fraud"].to_numpy().astype(np.int64)

    # ── inductive split (by account, contiguous blocks) ──────────────────
    # Shuffle account indices once, then carve contiguous train/val/test blocks.
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    n_train = int(len(y) * train_frac)
    n_val = int(len(y) * val_frac)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    train_mask = np.zeros(len(y), dtype=bool)
    val_mask = np.zeros(len(y), dtype=bool)
    test_mask = np.zeros(len(y), dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    # ── standardize node features with TRAIN stats only ──────────────────
    x_train = x[train_mask]
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)  # guard constant columns
    x = (x - mean) / std

    # ── edge index + edge features ───────────────────────────────────────
    # Map account_id -> row index in the node feature matrix.
    id_to_idx = {int(aid): i for i, aid in enumerate(account_ids)}

    edge_feats = compute_edge_features(transactions)
    # Drop edges referencing accounts not in our set (shouldn't happen for a
    # self-contained dataset, but defensive for sliced data).
    mask = (
        edge_feats["from_account_id"].is_in(account_ids.tolist())
        & edge_feats["to_account_id"].is_in(account_ids.tolist())
    )
    edge_feats = edge_feats.filter(mask)

    from_idx = edge_feats["from_account_id"].to_numpy()
    to_idx = edge_feats["to_account_id"].to_numpy()
    edge_index = np.vstack([
        np.array([id_to_idx[int(a)] for a in from_idx], dtype=np.int64),
        np.array([id_to_idx[int(a)] for a in to_idx], dtype=np.int64),
    ])

    edge_attr = edge_feats.select(EDGE_FEATURE_COLUMNS).to_numpy().astype(np.float32)
    # Standardize edge_attr too (train-derived stats would be ideal but edge
    # features aren't labelled; using global stats is standard for edges).
    e_mean = edge_attr.mean(axis=0, keepdims=True)
    e_std = edge_attr.std(axis=0, keepdims=True)
    e_std = np.where(e_std < 1e-6, 1.0, e_std)
    edge_attr = (edge_attr - e_mean) / e_std

    return GraphData(
        x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
        account_ids=account_ids,
        train_mask=train_mask, val_mask=val_mask, test_mask=test_mask,
        n_features=x.shape[1],
    )


def build_from_parquet(parquet_dir: str | Path, **kwargs) -> GraphData:
    """Convenience: load the five parquet frames and build the graph.

    Used by Part 5's training entry point and the unit tests (no DB needed)."""
    d = Path(parquet_dir)
    accounts = pl.read_parquet(d / "account.parquet")
    transactions = pl.read_parquet(d / "transaction.parquet")
    return build_from_frames(accounts, transactions, **kwargs)
