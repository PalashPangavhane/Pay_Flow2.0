"""ARGUS — Advanced Retrieval & Graph Understanding System.

The Neuro-Symbolic intelligence engine powering PayFlow:

    Neuro   (semantic): KYC documents, policy manuals -> vector DB -> RAG
    Symbolic (logic):   fund-flow knowledge graph -> mathematical ground truth

ARGUS fuses the two: a graph path FORCES the truth of where money moved
(A->B->C), while unstructured retrieval provides the SEMANTIC context (what
the customer *claimed* they do). The mismatch between the two is fraud signal
no purely-tabular or purely-LLM system can produce.

This package owns:
  - documents/  : synthetic KYC doc generator (injects declared-vs-actual gaps)
  - retrieval/  : subgraph extraction + vector store + GraphRAG query engine
  - reasoning/  : mismatch detector + SAR/FIU report generator (GLM-5.2)

Built on top of PayFlow's existing layers (synthetic data, GraphSAGE, adaptive-kg).
The adaptive_kg/kgbot packages below remain untouched.
"""

__all__ = ["documents", "retrieval", "reasoning"]
