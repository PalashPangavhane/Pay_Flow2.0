"""HITL review layer.

Surfaces the AI's uncertain decisions to a human engineer, captures answers in
review_overrides.yaml, and applies them mechanically to ontology.yaml.

The flow:
  akg propose   → ontology.yaml (draft) + passes/*.trace.md
  akg review    → walks Q&A, writes review_overrides.yaml, applies → ontology.yaml
  akg validate  → ontology.yaml is the engineer-approved version
  akg materialize
"""
