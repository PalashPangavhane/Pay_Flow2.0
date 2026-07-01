"""ARGUS investigation orchestrator — the analyst's entry point.

Ties the layers together for one account:
    KYC profile + observed behavior -> mismatch detector
    + k-hop subgraph -> SAR evidence package

This is what a ``payflow investigate <account_id>`` call runs end-to-end. It
assembles all the deterministic evidence, then (optionally) calls GLM-5.2 to
write the narrative. The deterministic pieces work without any live service;
only the final LLM narrative needs the GLM endpoint.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .documents.behavior import ObservedBehavior, compute_behavior
from .documents.kyc_generator import CustomerProfile
from .reasoning.mismatch import MismatchReport, detect as detect_mismatch
from .reasoning.sar_report import EvidenceContext, generate_report
from .retrieval.subgraph import Subgraph, extract as extract_subgraph


@dataclass
class InvestigationInputs:
    """Precomputed lookup tables so investigations don't recompute the whole
    behavior matrix for every account. Build once per dataset."""

    transactions: pl.DataFrame
    profiles: dict[int, CustomerProfile]
    behaviors: dict[int, ObservedBehavior]

    @classmethod
    def build(cls, accounts: pl.DataFrame, transactions: pl.DataFrame, *, seed: int = 42) -> "InvestigationInputs":
        from .documents.kyc_generator import generate_profiles
        profiles = {p.account_id: p for p in generate_profiles(accounts, seed=seed)}
        behaviors = compute_behavior(accounts, transactions)
        return cls(transactions=transactions, profiles=profiles, behaviors=behaviors)


def investigate(
    inputs: InvestigationInputs,
    account_id: int,
    *,
    max_depth: int = 3,
    llm_cfg=None,
    skip_llm: bool = False,
) -> tuple[EvidenceContext, str | None]:
    """Investigate one account end-to-end. Returns (evidence_context, report).

    ``skip_llm=True`` runs only the deterministic half (mismatch + subgraph +
    evidence assembly) — used in tests and when the GLM endpoint is offline.
    The returned report is then None."""
    profile = inputs.profiles.get(account_id)
    if profile is None:
        raise KeyError(f"no KYC profile for account {account_id}")
    behavior = inputs.behaviors.get(account_id)
    mismatch = detect_mismatch(profile, behavior)
    subgraph = extract_subgraph(inputs.transactions, account_id, max_depth=max_depth)
    ctx = EvidenceContext(profile, behavior, mismatch, subgraph)

    if skip_llm:
        return ctx, None
    report = generate_report(ctx, llm_cfg=llm_cfg)
    return ctx, report
