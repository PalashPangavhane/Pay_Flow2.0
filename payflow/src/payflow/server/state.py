"""Server state — load the expensive artifacts ONCE and cache them.

Building InvestigationInputs (all KYC profiles + observed behaviors) and
loading the GraphSAGE checkpoint + scoring the whole graph take seconds;
doing it per request would make the UI sluggish. This module loads them once
at startup into a singleton `AppState`.

Graceful degradation: the server starts even if some artifacts are missing
(no checkpoint yet, no parquet data) — the affected endpoints return a clear
"not ready" message instead of crashing. This matters for a demo where you
might run the UI before training finishes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from ..config import PayflowConfig, load as load_config


@dataclass
class AppState:
    """Singleton server state. Holds everything loaded at startup."""

    cfg: PayflowConfig
    data_dir: Path
    ready: bool = False                          # parquet data present?
    checkpoint_loaded: bool = False              # model + scored dict present?
    # Data frames (loaded if data present).
    accounts: Any = None
    transactions: Any = None
    # ARGUS investigation inputs (profiles + behaviors built once).
    investigation_inputs: Any = None
    # GNN model + per-account risk scores (loaded if checkpoint present).
    model: Any = None
    model_cfg: Any = None
    final_metrics: dict = field(default_factory=dict)
    best_val_pr_auc: float = 0.0
    scored: dict = field(default_factory=dict)   # {account_ids, risk_score, ...}
    generation_report: dict = field(default_factory=dict)
    last_error: str = ""


_STATE: AppState | None = None


def get_state() -> AppState:
    global _STATE
    if _STATE is None:
        _STATE = _bootstrap()
    return _STATE


def reset_state() -> None:
    """Force a reload on next get_state() — used by tests."""
    global _STATE
    _STATE = None


def _bootstrap() -> AppState:
    settings, cfg = load_config()
    data_dir = cfg.paths.artifacts / "generated"
    st = AppState(cfg=cfg, data_dir=data_dir)

    # ── parquet data ──────────────────────────────────────────────────────
    acct_path = data_dir / "account.parquet"
    if not acct_path.exists():
        st.ready = False
        st.last_error = f"no data at {data_dir} (run `payflow generate`)"
        return st

    st.accounts = pl.read_parquet(acct_path)
    txn_path = data_dir / "transaction.parquet"
    st.transactions = pl.read_parquet(txn_path) if txn_path.exists() else None
    st.ready = True

    # Generation report (if written by generate).
    report_path = data_dir / "report.json"
    if report_path.exists():
        st.generation_report = json.loads(report_path.read_text())
    else:
        # Derive a minimal report from the frames themselves.
        st.generation_report = _derive_report(st.accounts, st.transactions)

    # ── ARGUS investigation inputs (profiles + behaviors) ─────────────────
    if st.transactions is not None:
        try:
            from ..argus.investigate import InvestigationInputs
            st.investigation_inputs = InvestigationInputs.build(
                st.accounts, st.transactions
            )
        except Exception as e:
            st.last_error = f"investigation inputs build failed: {e}"

    # ── model checkpoint + scored dict ────────────────────────────────────
    ckpt = cfg.paths.artifacts / "checkpoints" / "sage.pt"
    if ckpt.exists():
        try:
            _load_model_and_score(st, ckpt)
            st.checkpoint_loaded = True
        except Exception as e:
            st.last_error = f"checkpoint load failed: {e}"

    return st


def _load_model_and_score(st: AppState, ckpt: Path) -> None:
    """Load the trained GraphSAGE and score every account once."""
    from ..features.build_pyg import build_from_frames
    from ..scoring import load_checkpoint, score_graph

    model, model_cfg, metrics = load_checkpoint(ckpt)
    st.model = model
    st.model_cfg = model_cfg
    st.final_metrics = metrics or {}
    # best_val_pr_auc is at top level of checkpoint, not in final_metrics.
    import torch
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    st.best_val_pr_auc = float(raw.get("best_val_pr_auc", 0.0))

    if st.accounts is not None and st.transactions is not None:
        graph = build_from_frames(st.accounts, st.transactions)
        st.scored = score_graph(model, graph)


def _derive_report(accounts, transactions) -> dict:
    n_acc = accounts.height if accounts is not None else 0
    n_fraud = int(accounts.filter(pl.col("is_fraud") == 1).height) if n_acc else 0
    n_txn = transactions.height if transactions is not None else 0
    n_fraud_txn = (
        int(transactions.filter(pl.col("is_fraud") == 1).height) if n_txn else 0
    )
    return {
        "accounts_total": n_acc,
        "accounts_fraud": n_fraud,
        "accounts_fraud_fraction": (n_fraud / n_acc) if n_acc else 0.0,
        "transactions_total": n_txn,
        "transactions_fraud": n_fraud_txn,
        "transactions_fraud_fraction": (n_txn and n_fraud_txn / n_txn) or 0.0,
    }
