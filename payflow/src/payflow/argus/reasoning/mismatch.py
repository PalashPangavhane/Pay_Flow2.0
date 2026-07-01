"""Mismatch detector — declared profile vs observed behaviour.

This is the deterministic core of ARGUS's "wow" moment: it compares what a
customer CLAIMED on their KYC form against what their account ACTUALLY does,
and surfaces the specific contradictions. Each mismatch is a structured
finding with a reason string — these become the bullet points in the SAR
report and the basis for the LLM's narrative.

Design choice: the detector is RULE-BASED and DETERMINISTIC, not an LLM call.
Why? Because the rules are the ground truth an investigator would apply, and
we want the SAR report's factual claims to be auditable (the LLM only writes
the prose around them; it never invents a mismatch). This is the Neuro-
Symbolic split: symbolic rules compute the facts, the neuro (LLM) writes the
story. Matches the ARGUS defensive Q&A: "the KG forces the mathematical truth."

Rules (each adds to a weighted suspicion score + emits a Finding):
    INCOME_MISMATCH    declared income << observed monthly inflow
    LARGE_TXN_ANOMALY  a low-risk profile has very large single transactions
    STRUCTURING        many sub-reporting-threshold txns (smurfing signature)
    VELOCITY_BURST     rapid burst of txns inconsistent with declared profile
    CROSS_BORDER       high-risk-country activity inconsistent with declared profile
    COUNTERPARTY_SPRAWL far more distinct counterparties than the profile implies
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..documents.behavior import ObservedBehavior
from ..documents.kyc_generator import CustomerProfile

# ─── findings ─────────────────────────────────────────────────────────────


@dataclass
class Finding:
    """One detected contradiction between declared and observed."""

    rule: str               # UPPER_SNAKE rule name
    severity: str           # 'low' | 'medium' | 'high'
    score: float            # weighted contribution to total suspicion
    reason: str             # human-readable explanation (goes verbatim into SAR)


@dataclass
class MismatchReport:
    """All findings for one account + the rolled-up suspicion score."""

    account_id: int
    findings: list[Finding] = field(default_factory=list)
    suspicion_score: float = 0.0      # 0..100
    risk_band: str = "low"            # 'low' | 'elevated' | 'high'

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)
        self.suspicion_score = min(100.0, self.suspicion_score + finding.score)

    def finalize(self) -> None:
        """Compute the risk band from the accumulated score."""
        if self.suspicion_score >= 60:
            self.risk_band = "high"
        elif self.suspicion_score >= 30:
            self.risk_band = "elevated"
        else:
            self.risk_band = "low"

    def summary(self) -> str:
        self.finalize()
        lines = [
            f"Account {self.account_id}: suspicion {self.suspicion_score:.0f}/100 ({self.risk_band})",
        ]
        for f in sorted(self.findings, key=lambda x: -x.score):
            lines.append(f"  [{f.severity.upper()}] {f.rule}: {f.reason}")
        return "\n".join(lines)


# ─── detector ─────────────────────────────────────────────────────────────

# Low-risk declared profiles that should NEVER see high-volume/cross-border flow.
_LOW_RISK_PROFILES = {
    "conservative",  # KYC-declared risk appetite
}
# Occupations whose income is small and regular.
_MODEST_OCCUPATIONS = {
    "Retired Schoolteacher", "Local Baker", "Temple Priest", "Elderly Widow",
    "College Student", "Small Farmer", "Schoolteacher", "Retired Government Employee",
    "Farmer", "Nurse", "Local Bakery Owner",
}


def detect(
    profile: CustomerProfile, behavior: ObservedBehavior | None
) -> MismatchReport:
    """Run all mismatch rules for one account. Returns a MismatchReport."""
    rep = MismatchReport(account_id=profile.account_id)

    if behavior is None:
        # No transaction history — can't detect behavioural mismatch.
        rep.finalize()
        return rep

    low_risk = profile.declared_risk_appetite in _LOW_RISK_PROFILES
    modest = profile.declared_occupation in _MODEST_OCCUPATIONS
    income = profile.declared_monthly_income

    # ── INCOME_MISMATCH ──────────────────────────────────────────────────
    # Observed monthly inflow many times the declared income. A pensioner
    # getting ₹2M/month is glaring.
    if behavior.monthly_inflow > 0:
        ratio = behavior.monthly_inflow / max(income, 1)
        if modest and ratio >= 20:
            rep.add(Finding(
                "INCOME_MISMATCH", "high", 35.0,
                f"Declared monthly income is ₹{income:,} ({profile.declared_occupation}), "
                f"but observed monthly inflow is ₹{behavior.monthly_inflow:,.0f} "
                f"({ratio:.0f}x the declared income)."
            ))
        elif modest and ratio >= 5:
            rep.add(Finding(
                "INCOME_MISMATCH", "medium", 18.0,
                f"Observed monthly inflow (₹{behavior.monthly_inflow:,.0f}) is "
                f"{ratio:.0f}x the declared income (₹{income:,}) for a "
                f"{profile.declared_occupation.lower()}."
            ))

    # ── LARGE_TXN_ANOMALY ────────────────────────────────────────────────
    # A single transaction far exceeding what a low-risk profile should see.
    if modest and behavior.max_single_txn >= 500_000:
        rep.add(Finding(
            "LARGE_TXN_ANOMALY", "high", 25.0,
            f"A {profile.declared_occupation.lower()} account executed a single "
            f"transaction of ₹{behavior.max_single_txn:,}, far exceeding the "
            f"profile's declared income bracket."
        ))

    # ── STRUCTURING ──────────────────────────────────────────────────────
    if behavior.structured_pattern:
        rep.add(Finding(
            "STRUCTURING", "high", 30.0,
            "Account received ≥10 sub-reporting-threshold (₹1,00,000) transactions — "
            "a classic smurfing/structuring signature consistent with deliberate "
            "evasion of Cash Transaction Report (CTR) filing."
        ))

    # ── VELOCITY_BURST ───────────────────────────────────────────────────
    if behavior.rapid_burst and modest:
        rep.add(Finding(
            "VELOCITY_BURST", "medium", 20.0,
            f"Rapid burst of transactions (≥5 within 1 hour) detected — inconsistent "
            f"with the regular, low-frequency activity expected of a "
            f"{profile.declared_occupation.lower()}."
        ))

    # ── CROSS_BORDER ─────────────────────────────────────────────────────
    if behavior.cross_border and low_risk:
        rep.add(Finding(
            "CROSS_BORDER", "medium", 22.0,
            "Account linked to high-risk jurisdiction activity (HK/SG/AE), "
            "inconsistent with a conservative-risk domestic profile."
        ))

    # ── COUNTERPARTY_SPRAWL ──────────────────────────────────────────────
    if modest and behavior.distinct_counterparties >= 20:
        rep.add(Finding(
            "COUNTERPARTY_SPRAWL", "medium", 15.0,
            f"Account transacted with {behavior.distinct_counterparties} distinct "
            f"counterparties — a fan-in/fan-out pattern uncharacteristic of a "
            f"{profile.declared_occupation.lower()}'s expected peer set."
        ))

    rep.finalize()
    return rep
