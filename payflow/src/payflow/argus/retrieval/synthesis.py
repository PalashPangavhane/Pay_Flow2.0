"""GraphRAG synthesis engine — the query answerer.

Completes the ARGUS Phase 2 GraphRAG workflow end-to-end:

    user question
      -> intent classify (semantic | topological)
      -> route:
           semantic    -> PolicyStore.search (vector RAG)
           topological -> extract_subgraph + mismatch (graph)
      -> assemble context (graph-text + policy chunks + KYC)
      -> GLM-5.2 synthesis (grounded answer with citations)

This is the "ask ARGUS a question" entry point. Every answer cites its
sources: policy chunks get [Section X.Y] tags, graph facts reference account
ids and amounts. If information isn't in the context, the LLM is told to say
"Insufficient data" — the anti-hallucination guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..reasoning.llm_client import chat
from .graphrag import ClassifiedQuery, Intent, classify


@dataclass
class GraphRAGAnswer:
    """The result of a GraphRAG query — the answer + the retrieved evidence."""

    question: str
    intent: Intent
    answer: str
    policy_refs: list[dict]        # cited policy chunks
    subgraph_used: bool
    account_id: int | None = None


# The synthesis prompt — strict grounding rules, same philosophy as the SAR.
_SYNTH_SYSTEM = """You are ARGUS, a Neuro-Symbolic fund-flow intelligence assistant for FIU investigators.

GROUNDING RULES:
1. Answer using ONLY the provided context: the policy manual excerpts and/or the fund-flow subgraph.
2. Cite policy rules as [Section X.Y] and graph facts by account number + amount.
3. If the context does not contain the answer, say "Insufficient data to answer this question."
4. The fund-flow subgraph is mathematical truth from the knowledge graph — never contradict it.
5. Be precise and concise. Investigators need facts, not speculation."""


def answer(
    question: str,
    *,
    policy_store,
    inputs=None,
    llm_cfg=None,
) -> GraphRAGAnswer:
    """Answer a natural-language question via GraphRAG.

    ``policy_store``: a PolicyStore for semantic queries.
    ``inputs``: an InvestigationInputs (for topological queries about accounts).
    """
    cq: ClassifiedQuery = classify(question)

    policy_refs: list[dict] = []
    subgraph_used = False
    context_parts: list[str] = []

    # ── semantic route: retrieve policy chunks ───────────────────────────
    if cq.intent in (Intent.SEMANTIC, Intent.UNKNOWN):
        policy_refs = policy_store.search(question, k=3)
        if policy_refs:
            context_parts.append("=== RELEVANT POLICY EXCERPTS ===")
            for r in policy_refs:
                context_parts.append(f"[{r['section']}] {r['text']}")

    # ── topological route: extract the account's subgraph + mismatch ─────
    if cq.intent == Intent.TOPOLOGICAL and cq.account_id is not None and inputs is not None:
        from ..investigate import investigate
        ctx, _ = investigate(inputs, cq.account_id, skip_llm=True)
        subgraph_used = True
        context_parts.append("=== FUND FLOW SUBGRAPH ===")
        context_parts.append(ctx.subgraph.to_text(max_edges=20))
        context_parts.append("=== DECLARED KYC PROFILE ===")
        context_parts.append(ctx.profile.to_kyc_text())
        context_parts.append("=== BEHAVIORAL DISCREPANCIES ===")
        if ctx.mismatch.findings:
            for f in ctx.mismatch.findings:
                context_parts.append(f"- [{f.rule}] {f.reason}")
        else:
            context_parts.append("No discrepancies detected.")

    if not context_parts:
        return GraphRAGAnswer(
            question=question, intent=cq.intent,
            answer="Insufficient data to answer this question. "
                   "Provide a policy store or an account reference.",
            policy_refs=[], subgraph_used=False, account_id=cq.account_id,
        )

    user_prompt = (
        f"Question: {question}\n\n"
        + "\n\n".join(context_parts)
        + "\n\nAnswer the question, citing your sources."
    )
    answer_text = chat(
        [{"role": "system", "content": _SYNTH_SYSTEM},
         {"role": "user", "content": user_prompt}],
        cfg=llm_cfg,
    )

    return GraphRAGAnswer(
        question=question, intent=cq.intent, answer=answer_text,
        policy_refs=policy_refs, subgraph_used=subgraph_used,
        account_id=cq.account_id,
    )
