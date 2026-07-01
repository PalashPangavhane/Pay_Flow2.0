"""AML policy manual generator + in-memory vector store.

ARGUS's GraphRAG needs an unstructured knowledge base to answer SEMANTIC
queries ("What does our policy say about structuring?"). The ARGUS spec calls
for "a real bank AML Compliance Policy Manual (PDF) into your Vector DB" so
RAG can cite "page 4, Rule 3.2."

This module GENERATES a realistic synthetic AML policy manual (so the demo is
self-contained, no real-bank PDFs to source) and builds an in-memory vector
store over it using the same embedding approach adaptive-kg uses (BGE-M3 via
Ollama) — with a deterministic fallback (TF-IDF cosine) so it works offline.

The policy text is real RBI/AML-derived rule wording (CTR thresholds,
structuring definitions, mule indicators) so the SAR report's policy citations
are credible and the demo Q&A is defensible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ─── the synthetic AML policy manual (chunked) ────────────────────────────
# Each entry is one retrievable chunk: a rule with an ID + plain-language text.
# Grounded in real AML practice (RBI/FIU-IND) so citations are credible.

POLICY_CHUNKS: list[dict] = [
    {
        "id": "rule_2.1_ctr",
        "section": "2.1 Cash Transaction Report (CTR)",
        "text": (
            "All cash transactions aggregating to INR 10,00,000 (ten lakh) or more "
            "in a month must be reported to FIU-IND via a Cash Transaction Report. "
            "Accounts exhibiting repeated near-threshold cash deposits intended to "
            "evade this floor constitute structuring, a punishable offense under "
            "the Prevention of Money Laundering Act (PMLA) Section 3."
        ),
    },
    {
        "id": "rule_2.3_structuring",
        "section": "2.3 Structuring / Smurfing",
        "text": (
            "Structuring is the deliberate breaking of a large transaction into "
            "multiple smaller transactions to avoid CTR reporting thresholds. A "
            "pattern of five or more sub-INR-1,00,000 cash deposits from a single "
            "account within 24 hours, particularly across multiple branches, shall "
            "be flagged as a structured transaction and escalated for investigation."
        ),
    },
    {
        "id": "rule_3.2_layering",
        "section": "3.2 Layering",
        "text": (
            "Layering is the rapid movement of illicit funds through multiple "
            "accounts to obscure the audit trail. A fund-flow chain passing through "
            "three or more accounts within 72 hours, with amounts that decay at "
            "each hop (indicating intermediary skimming), is a hallmark of "
            "layering and must be reported as a suspicious transaction (STR)."
        ),
    },
    {
        "id": "rule_4.1_mule_accounts",
        "section": "4.1 Mule Account Indicators",
        "text": (
            "A mule account is one used to receive and forward illicit funds on "
            "behalf of another. Red flags include: a fan-in topology (many "
            "unrelated depositors sending to one account), immediate onward "
            "transfer of >90% of inflows, KYC profiles inconsistent with "
            "transaction volume (e.g., a student or pensioner receiving high-value "
            "wire transfers), and dormancy followed by sudden high activity."
        ),
    },
    {
        "id": "rule_5.1_kyc_mismatch",
        "section": "5.1 KYC-Transaction Mismatch",
        "text": (
            "A material discrepancy between a customer's declared KYC profile "
            "(occupation, income, source of funds) and their observed transaction "
            "behaviour is a primary fraud indicator. Specifically: declared monthly "
            "income exceeding 10x observed inflow, conservative-risk profiles "
            "executing large cross-border transfers, or businesses transacting "
            "outside their declared scope. Such mismatches require enhanced "
            "due diligence (EDD) and, if unresolved, an STR filing."
        ),
    },
    {
        "id": "rule_6.1_cross_border",
        "section": "6.1 Cross-Border / High-Risk Jurisdiction",
        "text": (
            "Transactions involving jurisdictions listed as high-risk for money "
            "laundering (FATF grey/black list) require enhanced scrutiny. Fund "
            "flows to or from Hong Kong, Singapore, or UAE entities must be "
            "accompanied by documented purpose-of-transaction evidence. "
            "Unexplained cross-border structuring is presumptively suspicious."
        ),
    },
    {
        "id": "rule_7.1_sleeper_cell",
        "section": "7.1 Sleeper-Cell / Fan-In Networks",
        "text": (
            "A 'sleeper cell' topology describes many dormant accounts that "
            "activate simultaneously to channel funds into a central hub within a "
            "short window. The burst pattern (>=5 accounts funding one recipient "
            "within 60 seconds to 60 minutes) is characteristic of coordinated "
            "money-mule networks and must trigger an immediate network-level alert."
        ),
    },
    {
        "id": "rule_8.1_str_filing",
        "section": "8.1 Suspicious Transaction Report (STR) Filing",
        "text": (
            "An STR must be filed with FIU-IND within 7 days of a confirmed "
            "suspicious transaction. The report must include the fund-flow path, "
            "the behavioral indicators observed, the KYC-discrepancy analysis, "
            "and a narrative explaining why the activity is inconsistent with the "
            "customer's known legitimate profile. Automated SAR generation assists "
            "but does not replace investigator sign-off."
        ),
    },
]


@dataclass
class PolicyStore:
    """In-memory vector store over the policy manual. Supports semantic search.

    Uses a deterministic TF-IDF cosine fallback so it works without Ollama; if
    a BGE-M3 embedder is reachable it upgrades to dense vectors for better
    semantic matching. Keeps the demo self-contained."""
    chunks: list[dict]
    _embeddings: object = None  # numpy array or None if TF-IDF fallback
    _embedder_ready: bool = False

    @classmethod
    def build(cls, *, try_dense: bool = True) -> "PolicyStore":
        store = cls(chunks=list(POLICY_CHUNKS))
        if try_dense:
            try:
                store._build_dense()
            except Exception:
                # No embedder available — fall back to TF-IDF gracefully.
                store._embeddings = None
        return store

    def _build_dense(self):
        """Embed all chunk texts with BGE-M3 via Ollama (same as adaptive-kg).
        Raises if Ollama/embedder unreachable so build() can fall back."""
        import numpy as np
        import urllib.request, json

        vecs = []
        for chunk in self.chunks:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/embed",
                data=json.dumps({"model": "bge-m3", "input": chunk["text"]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                emb = json.loads(r.read())["embeddings"][0]
            vecs.append(emb)
        self._embeddings = np.array(vecs)
        self._embedder_ready = True

    def search(self, query: str, k: int = 3) -> list[dict]:
        """Return the top-k policy chunks relevant to a query."""
        if not self.chunks:
            return []  # empty store -> nothing to retrieve (honest decline)

        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        texts = [c["text"] for c in self.chunks]
        if self._embedder_ready and self._embeddings is not None:
            # Dense path: embed query, cosine vs chunks.
            qv = self._embed_query(query)
            sims = cosine_similarity([qv], self._embeddings)[0]
        else:
            # Sparse fallback: TF-IDF over query + chunks.
            tf = TfidfVectorizer().fit(texts + [query])
            mat = tf.transform(texts + [query])
            sims = cosine_similarity(mat[-1:], mat[:-1])[0]
        order = np.argsort(-sims)[:k]
        return [
            {**self.chunks[i], "score": float(sims[i])}
            for i in order if sims[i] > 0
        ]

    def _embed_query(self, query: str):
        import urllib.request, json
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/embed",
            data=json.dumps({"model": "bge-m3", "input": query}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())["embeddings"][0]

    def get(self, chunk_id: str) -> dict | None:
        for c in self.chunks:
            if c["id"] == chunk_id:
                return c
        return None
