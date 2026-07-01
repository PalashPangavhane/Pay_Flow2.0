"""PayFlow v2 — powered by ARGUS, our Neuro-Symbolic Fund Flow Intelligence Engine.

ARGUS fuses two halves of intelligence that no purely-tabular or purely-LLM
system can produce alone:

    Neuro   (semantic): KYC documents, policy manuals -> vector retrieval
    Symbolic (logic):   fund-flow knowledge graph -> mathematical ground truth

The mismatch between what a customer CLAIMS (KYC) and what their account
DOES (graph) is the fraud signal at the core of ARGUS.

Layers (each builds on the last; adaptive_kg/kgbot remain untouched):

    synthetic/    schema-driven fund-flow generator v2 (mules, layering, cycles, smurfing)
    sync/         Neo4j sync — materialized KG -> graph store (mirrors age_sync)
    features/     node + edge feature engineering -> inductive PyG graph
    gnn/          inductive GraphSAGE (test PR-AUC 0.955, recall 94%)
    scoring/      risk scoring + similarity search from trained embeddings
    argus/        the Neuro-Symbolic intelligence engine:
        documents/    KYC generator (declared) + behavior summary (observed)
        retrieval/    subgraph extraction (graph-to-text) + GraphRAG intent router
        reasoning/    mismatch detector (deterministic) + SAR report (GLM-5.2 grounded)

The graph FORCES the truth of where money moved; GLM-5.2 only writes the story.
"""

__version__ = "0.2.0"
