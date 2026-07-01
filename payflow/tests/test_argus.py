"""Tests for the ARGUS Neuro-Symbolic layer.

Focus on the DETERMINISTIC pieces (mismatch detector, subgraph extraction,
intent routing, KYC generation) — these are the factual core the LLM grounds
on, so they must be correct and auditable. The LLM narrative itself is tested
via skip_llm mode (deterministic evidence assembly), since it needs the live
GLM endpoint.
"""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from payflow.argus.documents.behavior import ObservedBehavior, compute_behavior
from payflow.argus.documents.kyc_generator import generate_profiles
from payflow.argus.investigate import InvestigationInputs, investigate
from payflow.argus.reasoning.mismatch import detect as detect_mismatch
from payflow.argus.retrieval.graphrag import Intent, classify
from payflow.argus.retrieval.subgraph import extract as extract_subgraph


# ─── fixtures ────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def accounts():
    return pl.DataFrame({
        "account_id": [1, 2, 3, 4, 5],
        "customer_name": ["A", "B", "C", "D", "E"],
        "country": ["IN", "IN", "HK", "IN", "IN"],
        "is_fraud": [0, 1, 1, 0, 0],
    })


@pytest.fixture(scope="module")
def transactions():
    # Account 2 is a fraud hub receiving large amounts from many senders.
    base = dt.datetime(2026, 6, 1)
    rows = []
    tid = 1
    # 1 -> 2 large (mule inflow)
    for i in range(12):
        rows.append({
            "transaction_id": tid, "from_account_id": 1, "to_account_id": 2,
            "amount": 80_000, "channel": "upi", "is_fraud": 1,
            "created_at": base + dt.timedelta(minutes=i * 5),
        })
        tid += 1
    # 3 -> 2 (cross-border from HK)
    rows.append({
        "transaction_id": tid, "from_account_id": 3, "to_account_id": 2,
        "amount": 500_000, "channel": "rtgs", "is_fraud": 1,
        "created_at": base + dt.timedelta(hours=1),
    })
    tid += 1
    # legit 4 -> 5 small
    rows.append({
        "transaction_id": tid, "from_account_id": 4, "to_account_id": 5,
        "amount": 1_000, "channel": "upi", "is_fraud": 0,
        "created_at": base,
    })
    return pl.DataFrame(rows)


# ─── KYC generation ──────────────────────────────────────────────────────


def test_fraud_accounts_get_mismatch_profiles(accounts):
    profiles = {p.account_id: p for p in generate_profiles(accounts, seed=1)}
    # Accounts 2, 3 are fraud -> mismatch_planted.
    assert profiles[2].mismatch_planted is True
    assert profiles[3].mismatch_planted is True
    # Legit accounts not planted.
    assert profiles[1].mismatch_planted is False
    assert profiles[4].mismatch_planted is False


def test_fraud_profile_occupation_is_modest(accounts):
    """The planted mismatch uses a low-key occupation (the ARGUS hook: KYC
    says 'retired teacher' while txns show high volume)."""
    profiles = {p.account_id: p for p in generate_profiles(accounts, seed=1)}
    # Fraud accounts should be in the modest/mismatch pool.
    assert profiles[2].declared_risk_appetite == "conservative"
    assert profiles[2].declared_monthly_income < 50_000


# ─── observed behavior ───────────────────────────────────────────────────


def test_behavior_flags_high_volume_hub(accounts, transactions):
    beh = compute_behavior(accounts, transactions)
    # Account 2 received 12x80k + 500k = 1.46M total.
    assert beh[2].n_transactions == 13
    assert beh[2].max_single_txn == 500_000
    # Cross-border: account 2's own country is IN, but it received from HK (3).
    # (Our approximation checks the account's own country; account 3 is HK.)
    assert beh[3].cross_border is True


# ─── mismatch detector ──────────────────────────────────────────────────


def test_mismatch_detector_flags_fraud_account(accounts, transactions):
    profiles = {p.account_id: p for p in generate_profiles(accounts, seed=1)}
    beh = compute_behavior(accounts, transactions)
    rep = detect_mismatch(profiles[2], beh[2])
    # The fraud hub should score high and be flagged with multiple findings.
    assert rep.suspicion_score >= 30
    assert rep.risk_band in ("elevated", "high")
    rule_names = {f.rule for f in rep.findings}
    # Income mismatch or large-txn anomaly expected for a modest-profile hub.
    assert rule_names & {"INCOME_MISMATCH", "LARGE_TXN_ANOMALY",
                         "COUNTERPARTY_SPRAWL", "STRUCTURING"}


def test_mismatch_detector_clears_congruent_legit(accounts, transactions):
    """A legit modest-profile account with small txns should score low."""
    profiles = {p.account_id: p for p in generate_profiles(accounts, seed=1)}
    beh = compute_behavior(accounts, transactions)
    rep = detect_mismatch(profiles[4], beh[4])  # account 4 sent 1 small txn
    assert rep.suspicion_score < 30
    assert rep.risk_band == "low"


def test_mismatch_report_summary_lists_findings(accounts, transactions):
    profiles = {p.account_id: p for p in generate_profiles(accounts, seed=1)}
    beh = compute_behavior(accounts, transactions)
    rep = detect_mismatch(profiles[2], beh[2])
    text = rep.summary()
    assert "Account 2" in text
    assert "/100" in text


# ─── subgraph extraction ─────────────────────────────────────────────────


def test_subgraph_reaches_neighbours(transactions):
    sub = extract_subgraph(transactions, focal_account_id=2, max_depth=2)
    # Account 2 is connected to 1 (12 edges) and 3 (1 edge).
    assert 1 in sub.nodes
    assert 3 in sub.nodes
    assert 2 in sub.nodes
    assert len(sub.edges) >= 13


def test_subgraph_to_text_serializes_edges(transactions):
    sub = extract_subgraph(transactions, focal_account_id=2)
    text = sub.to_text()
    assert "FUND FLOW SUBGRAPH" in text
    assert "Account 1 -> 2" in text
    assert "₹" in text


def test_subgraph_respects_max_nodes(transactions):
    sub = extract_subgraph(transactions, focal_account_id=2, max_nodes=2)
    # Only the focal + one neighbour.
    assert len(sub.nodes) <= 2


# ─── intent router ───────────────────────────────────────────────────────


def test_classify_topological():
    c = classify("Trace the funds from account 402")
    assert c.intent == Intent.TOPOLOGICAL
    assert c.account_id == 402


def test_classify_semantic():
    c = classify("What does the AML policy say about dormant accounts?")
    assert c.intent == Intent.SEMANTIC
    assert c.account_id is None


def test_classify_bare_account_defaults_topological():
    c = classify("account 9999")
    assert c.intent == Intent.TOPOLOGICAL
    assert c.account_id == 9999


# ─── end-to-end investigation (deterministic half) ──────────────────────


def test_investigation_skip_llm_assembles_evidence(accounts, transactions):
    """The full deterministic pipeline (no GLM call) must assemble a complete
    EvidenceContext for a flagged account."""
    inputs = InvestigationInputs.build(accounts, transactions, seed=1)
    ctx, report = investigate(inputs, account_id=2, skip_llm=True)
    assert report is None  # LLM skipped
    assert ctx.profile.account_id == 2
    assert ctx.behavior is not None
    assert ctx.mismatch.suspicion_score >= 30
    assert len(ctx.subgraph.edges) >= 13
    # The context text must contain all three evidence halves.
    txt = ctx.to_context_text()
    assert "DECLARED CUSTOMER PROFILE" in txt
    assert "OBSERVED BEHAVIOR" in txt
    assert "BEHAVIORAL DISCREPANCIES" in txt
    assert "FUND FLOW SUBGRAPH" in txt
