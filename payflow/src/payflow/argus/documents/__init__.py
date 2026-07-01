"""Unstructured document layer — the "Neuro" half of Neuro-Symbolic.

ARGUS needs unstructured text (KYC forms, policy manuals) alongside the graph.
This module GENERATES the fake KYC documents that make the mismatch detector
demoable, mirroring the ARGUS Phase 1 spec:

    "Generate 50 fake KYC documents. For the fraudulent accounts, intentionally
     create mismatches (KYC says 'retired teacher', txns show crypto day-trading)."

For FRAUDULENT accounts the declared profile is deliberately incongruent with
the account's actual transaction behaviour — that gap is what the mismatch
detector flags and the SAR report narrates. Legit accounts get a congruent
profile (a bakery account whose KYC says bakery, transacting like a bakery).
"""
