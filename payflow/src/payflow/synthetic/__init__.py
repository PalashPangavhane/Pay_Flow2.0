"""Synthetic fund-flow data generator v2.

Replaces the v1 hardcoded generator with a **declarative**, YAML-driven one:
every threshold / count / distribution is a config knob in
``conf/fraud_scenarios.yaml``. The generator produces realistic legitimate
activity, then injects configurable fraud patterns (mule rings, layering
chains, cycles, smurfing) with deterministic ground-truth labels.
"""
