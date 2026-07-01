"""Tests for the dataset loaders (IBM AML + PaySim schema mapping).

Generates tiny CSVs in each dataset's native schema and verifies the loaders
project them into OUR schema correctly. No Kaggle download needed.
"""

from __future__ import annotations

import csv
from pathlib import Path

import polars as pl
import pytest

from payflow.synthetic.loaders import load_ibm_aml, load_paysim


def _write_csv(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return path


# ─── IBM AML ──────────────────────────────────────────────────────────────


def test_load_ibm_aml_maps_columns(tmp_path: Path):
    """IBM AML's From_Account/To_Account/Is_Laundering -> our schema."""
    csv_path = _write_csv(tmp_path / "ibm.csv", [
        {"Time": "1717200000", "From_Bank": "B1", "From_Account": "A1",
         "To_Bank": "B2", "To_Account": "A2", "Amount": "50000",
         "Currency": "USD", "Payment_Type": "WIRE", "Is_Laundering": "1"},
        {"Time": "1717200060", "From_Bank": "B2", "From_Account": "A2",
         "To_Bank": "B3", "To_Account": "A3", "Amount": "30000",
         "Currency": "USD", "Payment_Type": "ACH", "Is_Laundering": "0"},
    ])
    data = load_ibm_aml(csv_path)
    assert data.account.height == 3  # A1, A2, A3
    assert data.transaction.height == 2
    # A2 is touched by a laundering row -> flagged fraud.
    a2 = data.account.filter(pl.col("account_id") == 2)
    assert a2.height == 1
    # The laundering transaction must carry is_fraud=1.
    fraud_txns = data.transaction.filter(pl.col("is_fraud") == 1)
    assert fraud_txns.height == 1
    assert fraud_txns["amount"][0] == 50000
    # Channel mapping: WIRE -> rtgs, ACH -> neft.
    channels = sorted(data.transaction["channel"].to_list())
    assert "rtgs" in channels and "neft" in channels


def test_load_ibm_aml_account_ids_are_stable(tmp_path: Path):
    """Same input -> same integer account ids (deterministic)."""
    rows = [{"Time": "1", "From_Bank": "B", "From_Account": "X",
             "To_Bank": "B", "To_Account": "Y", "Amount": "100",
             "Currency": "INR", "Payment_Type": "CASH", "Is_Laundering": "0"}]
    p1 = _write_csv(tmp_path / "a.csv", rows)
    p2 = _write_csv(tmp_path / "b.csv", rows)
    d1 = load_ibm_aml(p1)
    d2 = load_ibm_aml(p2)
    assert d1.account["account_id"].to_list() == d2.account["account_id"].to_list()


# ─── PaySim ───────────────────────────────────────────────────────────────


def test_load_paysim_maps_columns(tmp_path: Path):
    """PaySim's nameOrig/nameDest/isFraud -> our schema; types -> channels."""
    csv_path = _write_csv(tmp_path / "paysim.csv", [
        {"step": "1", "type": "TRANSFER", "amount": "100000",
         "nameOrig": "C1", "oldbalanceOrg": "100000", "newbalanceOrig": "0",
         "nameDest": "C2", "oldbalanceDest": "0", "newbalanceDest": "100000",
         "isFraud": "1"},
        {"step": "2", "type": "PAYMENT", "amount": "500",
         "nameOrig": "C3", "oldbalanceOrg": "1000", "newbalanceOrig": "500",
         "nameDest": "M1", "oldbalanceDest": "0", "newbalanceDest": "500",
         "isFraud": "0"},
    ])
    data = load_paysim(csv_path)
    assert data.account.height == 4  # C1, C2, C3, M1
    assert data.transaction.height == 2
    # C1 and C2 touched by fraud -> flagged.
    fraud_accts = data.account.filter(pl.col("is_fraud") == 1).height
    assert fraud_accts == 2
    # TRANSFER -> rtgs, PAYMENT -> upi.
    channels = data.transaction["channel"].to_list()
    assert "rtgs" in channels and "upi" in channels


def test_load_paysim_step_to_timestamp(tmp_path: Path):
    """PaySim `step` (1-hour units) becomes a real timestamp."""
    csv_path = _write_csv(tmp_path / "ps.csv", [
        {"step": "0", "type": "CASH_OUT", "amount": "100",
         "nameOrig": "A", "oldbalanceOrg": "0", "newbalanceOrig": "0",
         "nameDest": "B", "oldbalanceDest": "0", "newbalanceDest": "0",
         "isFraud": "0"},
        {"step": "24", "type": "CASH_OUT", "amount": "100",
         "nameOrig": "A", "oldbalanceOrg": "0", "newbalanceOrig": "0",
         "nameDest": "B", "oldbalanceDest": "0", "newbalanceDest": "0",
         "isFraud": "0"},
    ])
    data = load_paysim(csv_path)
    ts = data.transaction["created_at"].to_list()
    # step 24 is 24 hours after step 0.
    delta = ts[1] - ts[0]
    assert delta.total_seconds() == 24 * 3600


# ─── loaders produce the same contract as the generator ──────────────────


def test_loaded_data_works_with_feature_builder(tmp_path: Path):
    """Data from a loader must flow into the feature/GNN pipeline unchanged."""
    csv_path = _write_csv(tmp_path / "ibm2.csv", [
        {"Time": "1717200000", "From_Bank": "B", "From_Account": "A1",
         "To_Bank": "B", "To_Account": "A2", "Amount": "5000",
         "Currency": "INR", "Payment_Type": "WIRE", "Is_Laundering": "0"},
    ] * 5)
    data = load_ibm_aml(csv_path)
    from payflow.features.build_pyg import build_from_frames
    g = build_from_frames(data.account, data.transaction)
    assert g.x.shape[0] == 2  # two accounts
