"""Track router + flag detection (heuristic now, LLM-upgradeable later).

Decides which tunnel a question needs and whether it's "flagged" (sensitive or
bulk) — the flag drives the hybrid-CoT escalation in the pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SQL = re.compile(
    r"\b(count|how many|number of|total|sum|average|avg|per\s|by\s|group|trend|"
    r"top\s|most|least|compare|rate|percent|highest|lowest|distribution|breakdown|"
    r"kitne|kitna|kitni|sankhya|total\s)\b",   # + Hinglish count cues
    re.IGNORECASE,
)
_GRAPH = re.compile(
    r"\b(connected|connection|relationship|related to|linked|link between|"
    r"associated with|how is .* (connected|related|linked))\b",
    re.IGNORECASE,
)
_META = re.compile(
    r"\b(what data|what can you|which (tables|entities)|schema|capabilit|"
    r"what do you (have|know)|help)\b",
    re.IGNORECASE,
)
_SENSITIVE = re.compile(
    r"\b(name|names|phone|email|address|contact|dob|birth|aadhaar|pan|"
    r"individual|person|who is|whose)\b",
    re.IGNORECASE,
)
_BULK = re.compile(r"\b(all|every|entire|dump|each|whole|complete list|list all)\b", re.IGNORECASE)


@dataclass
class Intent:
    track: str            # metadata | sql | semantic
    sensitive: bool = False
    bulk: bool = False
    in_scope: bool = True


def route(q: str) -> Intent:
    """Heuristic fallback router. Always in_scope=True (fail-open): the data
    tracks return 'no data' honestly rather than over-refusing."""
    sensitive = bool(_SENSITIVE.search(q))
    bulk = bool(_BULK.search(q))
    if _META.search(q):
        track = "metadata"
    elif _GRAPH.search(q):
        track = "graph"
    elif _SQL.search(q):
        track = "sql"
    else:
        track = "semantic"
    return Intent(track=track, sensitive=sensitive, bulk=bulk, in_scope=True)
