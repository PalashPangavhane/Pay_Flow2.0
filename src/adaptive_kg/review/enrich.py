"""LLM-backed enrichment of review questions.

Each enrichable Question gets ONE engineer-facing sentence appended to its
context — specific to the entities/columns involved, not boilerplate. Adds
model latency per question (so a 40-question review may take several minutes),
but the engineer gets concrete suggestions per question instead of the same
'pick a specific verb' paragraph 33 times.

Kept separate from checkpoints.py so the checkpoint generators stay pure /
fast / testable. Enrichment is opt-in via llm != None.
"""
from __future__ import annotations

from adaptive_kg.llm.client import LLMClient, LLMError

from . import checkpoints


# Short system prompt — keep the model out of bullet-list mode.
_SYSTEM = (
    "You are an editorial assistant helping a data engineer review an AI-built "
    "knowledge-graph schema. Answer in ONE SHORT SENTENCE (max ~30 words). "
    "No bullet points. No prefatory phrases like 'Here is'. Just the sentence."
)


def enrich(questions: list[checkpoints.Question], llm: LLMClient | None,
           *, on_progress=None, on_skip=None) -> int:
    """Mutate `questions` in place: append `AI note: <sentence>` to context.

    Returns the count of questions actually enriched (so the CLI can warn the
    engineer if enrichment was mostly a no-op).

    `llm=None` is a no-op (tests / opt-out). Per-question LLM errors are
    recorded via `on_skip(q, reason)` and the loop continues — a flaky
    network or one bad prompt shouldn't fail the whole review.

    max_tokens=4000 leaves room for the configured Nemotron endpoint to produce
    a grounded one-sentence answer without truncation.
    """
    if llm is None:
        return 0
    enrichable = [q for q in questions if _prompt_for(q) is not None]
    enriched = 0
    for i, q in enumerate(enrichable, start=1):
        prompt = _prompt_for(q)
        if on_progress:
            on_progress(i, len(enrichable))
        try:
            resp = llm.chat(system=_SYSTEM, user=prompt, max_tokens=4000,
                            temperature=0.3)
        except LLMError as e:
            if on_skip:
                on_skip(q, f"{type(e).__name__}: {e}")
            continue
        # First non-empty line of content wins — strips any prefatory artifacts.
        line = next((ln.strip() for ln in resp.content.splitlines() if ln.strip()), "")
        if not line:
            if on_skip:
                on_skip(q, "empty content")
            continue
        q.context.append(f"AI note: {line}")
        enriched += 1
    return enriched


def _prompt_for(q: checkpoints.Question) -> str | None:
    """Per-kind question to the LLM. Returns None for kinds that don't benefit
    from enrichment (gold_partial already has the LLM's own verdict; bypass_drop
    is rule-based; coverage_add already carries the LLM's `reason`)."""
    p = q.payload
    if q.kind == "edge_verb":
        return (
            f"An edge in the ontology is currently labeled '{p['old_name']}' and "
            f"connects '{p['from_entity']}' to '{p['to_entity']}' via the source "
            f"table '{p['via_table']}'. Suggest 2-3 specific verb names (UPPER_SNAKE_CASE) "
            f"that would describe this relationship more concretely than '{p['old_name']}', "
            f"and briefly say why one of them is best."
        )
    if q.kind == "entity_merge":
        return (
            f"The pipeline proposes merging entities {p['sources']} into a single "
            f"entity called '{p['merged_into']}'. In one sentence, what nuance or "
            f"risk should the engineer be aware of before approving this merge "
            f"(e.g. different lifecycles, separate source-of-truth tables)?"
        )
    if q.kind == "weak_join":
        return (
            f"An edge from '{p['from_entity']}' to '{p['to_entity']}' uses a join "
            f"column with high null_frac (many rows have NULL there). In one "
            f"sentence, what's the consequence at materialize time, and when "
            f"would the engineer want to keep the edge anyway?"
        )
    return None  # gold_partial, bypass_drop, coverage_add → skip enrichment
