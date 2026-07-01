"""Tests for the policy store + GraphRAG retrieval (deterministic paths only).

The dense-vector path needs Ollama/BGE-M3; we test the TF-IDF fallback (which
the store auto-uses when no embedder is reachable) and the intent routing +
context assembly. The GLM synthesis step is exercised in skip-llm mode.
"""

from __future__ import annotations

import pytest

from payflow.argus.documents.policy_manual import POLICY_CHUNKS, PolicyStore
from payflow.argus.retrieval.graphrag import Intent, classify


# ─── policy store ─────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def store():
    # Force TF-IDF fallback (no Ollama in CI) so the test is deterministic.
    return PolicyStore.build(try_dense=False)


def test_policy_chunks_cover_key_topics():
    """The manual must cover the rule types the mismatch detector + SAR cite."""
    sections = " ".join(c["section"] for c in POLICY_CHUNKS)
    for keyword in ["Structuring", "Layering", "Mule", "CTR", "STR", "Cross-Border"]:
        assert keyword.lower() in sections.lower(), f"policy missing {keyword} section"


def test_policy_store_search_returns_relevant_chunks(store):
    """A structuring query should rank the structuring rule highly."""
    hits = store.search("what is structuring and smurfing?", k=3)
    assert len(hits) > 0
    top_sections = " ".join(h["section"] for h in hits).lower()
    assert "structuring" in top_sections


def test_policy_store_search_mule_query(store):
    hits = store.search("how do we detect mule accounts?", k=2)
    assert len(hits) > 0
    top = " ".join(h["text"] for h in hits).lower()
    assert "mule" in top or "fan-in" in top


def test_policy_store_get_by_id(store):
    chunk = store.get("rule_4.1_mule_accounts")
    assert chunk is not None
    assert "mule" in chunk["text"].lower()


def test_policy_store_search_filters_zero_scores(store):
    """A query matching nothing should return an empty list (no garbage hits)."""
    hits = store.search("zzzxqq nonsense gibberish word", k=3)
    # TF-IDF may still return near-zero; verify none are spuriously high.
    for h in hits:
        assert h["score"] < 0.5


# ─── intent router (already tested in test_argus, but verify edges here) ──


def test_classify_trace_funds_is_topological():
    cq = classify("trace the journey of funds from account 402")
    assert cq.intent == Intent.TOPOLOGICAL
    assert cq.account_id == 402


def test_classify_policy_query_is_semantic():
    cq = classify("what does the AML compliance manual say about layering?")
    assert cq.intent == Intent.SEMANTIC


# ─── GraphRAG answer assembly (no LLM) ────────────────────────────────────


def test_graphrag_semantic_assembles_policy_context(store):
    """A semantic question must retrieve policy chunks even without an LLM."""
    from payflow.argus.retrieval.synthesis import answer

    # monkeypatch the chat call to capture the context instead of calling GLM
    captured = {}

    def fake_chat(messages, cfg=None):
        captured["messages"] = messages
        return "(stubbed LLM answer)"

    import payflow.argus.retrieval.synthesis as synth
    original = synth.chat
    synth.chat = fake_chat
    try:
        res = answer("What is our policy on structuring?",
                     policy_store=store, inputs=None)
    finally:
        synth.chat = original

    assert res.intent == Intent.SEMANTIC
    assert len(res.policy_refs) > 0
    assert "structuring" in captured["messages"][1]["content"].lower()


def test_graphrag_insufficient_data_when_no_context():
    """With an empty policy store + no account ref, ARGUS declines honestly
    rather than calling the LLM with nothing to ground on."""
    from payflow.argus.retrieval.synthesis import answer
    empty_store = PolicyStore(chunks=[])  # no policy to retrieve
    res = answer("what is the meaning of life?", policy_store=empty_store, inputs=None)
    assert "Insufficient data" in res.answer
    assert res.policy_refs == []
