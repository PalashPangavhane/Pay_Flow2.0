"""Pick which registered DBs to query for a given question.

v0: dumb fan-out — retrieve from every registered DB and let rank decide.
Later: an LLM router that reads each DB's `description` field and chooses
one or two.
"""

from __future__ import annotations

from adaptive_kg.chat.retriever import Card, retrieve
from adaptive_kg.config import Settings, TomlConfig
from adaptive_kg.registry.db_registry import Registry


def fanout_retrieve(
    *,
    query: str,
    registry: Registry,
    settings: Settings,
    cfg: TomlConfig,
) -> list[Card]:
    pooled: list[Card] = []
    per_db_k = max(2, cfg.chat.top_k // max(1, len(registry.dbs)))
    for db in registry:
        try:
            pooled.extend(retrieve(query=query, db=db, settings=settings, top_k=per_db_k * 2))
        except Exception as e:
            # Don't let one broken DB take the chat down.
            pooled.append(Card(db_name=db.name, uid="_error",
                               label="_error", text=f"retrieval failed: {e}", rank=0.0))
    pooled.sort(key=lambda c: c.rank, reverse=True)
    return pooled[: cfg.chat.top_k]
