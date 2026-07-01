"""Reasoning layer — where Neuro meets Symbolic.

The mismatch detector and SAR report generator live here. These consume the
two halves ARGUS fuses:
    - DECLARED profile (documents/kyc_generator.CustomerProfile)
    - OBSERVED behaviour (documents/behavior.ObservedBehavior)

The mismatch between them is fraud signal that neither tabular ML nor a pure
LLM can produce on its own — it requires grounding the LLM's reasoning in the
graph's mathematical truth. This is ARGUS's central thesis.
"""
