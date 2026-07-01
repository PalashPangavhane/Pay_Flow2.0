"""Intent router for GraphRAG — classify a question as semantic or topological.

Per the ARGUS spec, a question is classified as either:
    SEMANTIC  -> route to vector DB (policy manuals, KYC text)
    TOPOLOGICAL -> route to the graph (Cypher / subgraph extraction)

A fast, deterministic keyword router — doesn't burn an LLM call. The heavy
reasoning is left to the synthesis LLM (GLM-5.2). Matches ARGUS's "the KG
forces the truth, the LLM writes the story" thesis: we don't ask the LLM to
route OR compute the path, only to narrate.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class Intent(str, Enum):
    SEMANTIC = "semantic"        # asks about meaning/policy -> vector DB
    TOPOLOGICAL = "topological"  # asks about money movement -> graph
    UNKNOWN = "unknown"


@dataclass
class ClassifiedQuery:
    intent: Intent
    question: str
    # Extracted account id if the question mentions one (e.g. "account 402").
    account_id: int | None = None
    rationale: str = ""


# Keywords that signal a topological (fund-flow) question.
_TOPO_KEYWORDS = [
    "trace", "follow", "where did", "where did the money", "flow",
    "transfer", "transferred", "received from", "sent to", "journey",
    "path", "hop", "connected to", "linked to", "route",
]
# Keywords that signal a semantic (policy/KYC) question.
_SEMANTIC_KEYWORDS = [
    "policy", "rule", "compliance", "aml", "regulation", "manual",
    "guideline", "according to", "what does the", "definition",
]
_ACCOUNT_PATTERN = re.compile(r"account[_\s]*(\d+)", re.IGNORECASE)


def classify(question: str) -> ClassifiedQuery:
    """Route a question to semantic / topological / unknown.

    Deterministic keyword router — fast, no LLM call. Tuned to the demo's
    question patterns (per ARGUS Phase 2)."""
    q = question.lower()
    m = _ACCOUNT_PATTERN.search(question)
    account_id = int(m.group(1)) if m else None

    topo_hits = sum(1 for k in _TOPO_KEYWORDS if k in q)
    sem_hits = sum(1 for k in _SEMANTIC_KEYWORDS if k in q)

    if topo_hits > sem_hits:
        return ClassifiedQuery(Intent.TOPOLOGICAL, question, account_id,
                               f"{topo_hits} topological keywords matched")
    if sem_hits > topo_hits:
        return ClassifiedQuery(Intent.SEMANTIC, question, account_id,
                               f"{sem_hits} semantic keywords matched")
    if account_id is not None:
        # A bare account reference with no other signal -> treat as topological
        # (the default investigator intent: "tell me about this account's flow").
        return ClassifiedQuery(Intent.TOPOLOGICAL, question, account_id,
                               "account reference with no keyword signal -> default topological")
    return ClassifiedQuery(Intent.UNKNOWN, question, account_id, "no keyword match")
