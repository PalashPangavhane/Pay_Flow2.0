"""Synthetic KYC document generator.

For each account, produces a structured ``CustomerProfile`` (declared
occupation, income, business type) plus a natural-language KYC narrative
(what an investigator reads on the form). The KEY design choice, straight
from the ARGUS spec:

    Legit accounts  -> declared profile CONGRUENT with transaction behaviour
    Fraud accounts  -> declared profile INCONGRUENT (the mismatch signal)

A fraud mule account's KYC will say "retired schoolteacher, income ₹40k/mo"
while the transaction graph shows ₹2M/day in structured wire transfers — that
gap is exactly what a human FIU investigator would catch, and what ARGUS
automates via the mismatch detector.

The generator is deterministic (seeded) so fraud accounts reproducibly get
the planted mismatches, and the mismatch detector can be tested against them.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

import polars as pl


@dataclass
class CustomerProfile:
    """The structured fields a KYC form captures. ``mismatch_planted`` records
    whether the generator deliberately made this profile incongruent (fraud)."""

    account_id: int
    customer_name: str
    declared_occupation: str
    declared_business_type: str
    declared_monthly_income: int           # INR, what the customer CLAIMS
    declared_source_of_funds: str          # free text from the KYC form
    declared_risk_appetite: str            # 'conservative' | 'moderate' | 'aggressive'
    kyc_date: str                          # ISO date the form was filed
    mismatch_planted: bool = False         # True for fraud accounts with incongruent profile

    def to_kyc_text(self) -> str:
        """Render the profile as the natural-language KYC narrative an
        investigator reads. This is the text that gets embedded for RAG."""
        return (
            f"KYC VERIFICATION FORM — Account {self.account_id}\n"
            f"Customer Name: {self.customer_name}\n"
            f"Occupation: {self.declared_occupation}\n"
            f"Business Type: {self.declared_business_type}\n"
            f"Declared Monthly Income: ₹{self.declared_monthly_income:,}\n"
            f"Source of Funds: {self.declared_source_of_funds}\n"
            f"Declared Risk Appetite: {self.declared_risk_appetite}\n"
            f"Verification Date: {self.kyc_date}"
        )


# ─── profile pools ────────────────────────────────────────────────────────

# Congruent profiles: low-risk occupations whose transaction patterns match a
# modest, regular income. Used for legit accounts.
_LEGIT_OCCUPATIONS = [
    ("Schoolteacher", "Education", "salary", 45_000, "conservative"),
    ("Retired Government Employee", "Pension", "pension", 35_000, "conservative"),
    ("Local Bakery Owner", "Food Retail", "shop sales", 60_000, "conservative"),
    ("Software Engineer", "IT Services", "salary", 120_000, "moderate"),
    ("Farmer", "Agriculture", "crop sales", 30_000, "conservative"),
    ("Nurse", "Healthcare", "salary", 50_000, "conservative"),
    ("Shopkeeper", "Retail", "daily sales", 55_000, "conservative"),
    ("Accountant", "Professional Services", "consulting fees", 90_000, "moderate"),
]

# Incongruent profiles: the classic ARGUS mismatch. The declared profile is
# low-key and inconsistent with high-volume / high-value / cross-border flows.
# Used for fraud accounts (mismatch_planted=True).
_MISMATCH_OCCUPATIONS = [
    ("Retired Schoolteacher", "Pension", "pension and savings", 32_000, "conservative"),
    ("Local Baker", "Food Retail", "daily bread sales", 28_000, "conservative"),
    ("Temple Priest", "Religious Services", "donations", 15_000, "conservative"),
    ("Elderly Widow", "Pension", "deceased husband's pension", 18_000, "conservative"),
    ("College Student", "None", "parental allowance", 12_000, "conservative"),
    ("Small Farmer", "Agriculture", "seasonal crop sales", 22_000, "conservative"),
]

_FIRST = ["Aarav", "Vivaan", "Ananya", "Diya", "Arjun", "Saanvi", "Riya",
          "Krishna", "Pari", "Aditya", "Kavya", "Ishaan", "Myra", "Sai"]
_LAST = ["Sharma", "Patel", "Reddy", "Iyer", "Mehta", "Nair", "Das", "Rao",
         "Khan", "Bose", "Verma", "Gupta", "Joshi", "Singh"]


# ─── generation ───────────────────────────────────────────────────────────


def generate_profiles(
    accounts: pl.DataFrame,
    *,
    seed: int = 42,
) -> list[CustomerProfile]:
    """Generate one KYC profile per account. Fraud accounts (is_fraud=1) get a
    planted mismatch; legit accounts get a congruent profile.

    Reads the fraud label the synthetic generator already wrote, so profiles
    align with the transaction-graph ground truth."""
    rng = random.Random(seed)
    profiles: list[CustomerProfile] = []
    fraud_ids = set(accounts.filter(pl.col("is_fraud") == 1)["account_id"].to_list())

    for row in accounts.iter_rows(named=True):
        aid = int(row["account_id"])
        is_fraud = aid in fraud_ids
        pool = _MISMATCH_OCCUPATIONS if is_fraud else _LEGIT_OCCUPATIONS
        occ, biz, source, income, risk = rng.choice(pool)
        name = f"{rng.choice(_FIRST)} {rng.choice(_LAST)}"
        kyc_date = (datetime(2025, 1, 1) + _days(rng, 0, 500)).strftime("%Y-%m-%d")
        profiles.append(
            CustomerProfile(
                account_id=aid,
                customer_name=name,
                declared_occupation=occ,
                declared_business_type=biz,
                declared_monthly_income=income,
                declared_source_of_funds=source,
                declared_risk_appetite=risk,
                kyc_date=kyc_date,
                mismatch_planted=is_fraud,
            )
        )
    return profiles


def profiles_to_frame(profiles: list[CustomerProfile]) -> pl.DataFrame:
    """Profiles as a polars frame (for joining with accounts / scoring)."""
    if not profiles:
        return pl.DataFrame()
    return pl.DataFrame([asdict(p) for p in profiles])


def _days(rng: random.Random, lo: int, hi: int):
    from datetime import timedelta
    return timedelta(days=rng.randint(lo, hi))
