"""Pick the answering path for a question: sql | rag | hybrid.

Cheap single LLM call (<1s on the 35B). Returns "rag" on any ambiguity —
RAG is the safer default since it never executes arbitrary SQL and reads
from card text which is always grounded.
"""

from __future__ import annotations

from adaptive_kg.llm.client import LLMClient, LLMError


_VALID = ("sql", "rag", "hybrid")


ROUTE_SYSTEM = """/no_think
You are routing a user question to one of three paths. Output ONLY the
single word: sql, rag, or hybrid. No punctuation, no explanation.

  sql    — needs aggregation, counting, grouping, time-window, top-N,
           comparison, ranking, filter-by-date, filter-by-category,
           "how many", "average", "highest", "lowest", "trend",
           "dashboard", "list of", "per <X>", "by <Y>".

  rag    — about ONE specific entity by name/id or descriptive question:
           "tell me about X", "describe Y", "who is Z", "what is the
           status of W", "details on <named thing>".

  hybrid — needs an aggregation AND descriptive context:
           "summarize the top 5 funders along with what they fund",
           "which centers underperform and what makes them different".
"""


def route(question: str, llm: LLMClient) -> str:
    try:
        resp = llm.chat(
            system=ROUTE_SYSTEM,
            user=f"/no_think\nQuestion: {question}\n\nRoute (one word):",
            # Thinking-model headroom: even with private reasoning disabled,
            # reasoning tokens. 4k is plenty for a one-word answer.
            max_tokens=4000,
            temperature=0.0,
        )
    except LLMError:
        return "rag"  # safest fallback

    raw = resp.content.strip().lower()
    # Prefer the first valid keyword that appears in the response.
    for kw in _VALID:
        if kw in raw.split():
            return kw
    for kw in _VALID:
        if kw in raw:
            return kw
    return "rag"
