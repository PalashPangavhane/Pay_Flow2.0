"""Retrieval layer — subgraph extraction + GraphRAG query engine.

ARGUS's GraphRAG workflow (per the doc):
    1. intent classify the question (semantic vs topological)
    2. route to vector DB (semantic) or graph Cypher (topological)
    3. graph-to-text serialization of the returned subgraph
    4. LLM synthesis fusing graph-text + vector chunks

This package implements 1-3 against the local transaction graph + KYC
profiles (no live Neo4j needed for the demo — works off the parquet frames,
so it's testable now). adaptive-kg/kgbot already implements much of this
against the materialized KG; here we provide a focused, demo-ready path.
"""
