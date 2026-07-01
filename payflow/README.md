# PayFlow v2 — powered by ARGUS

> **PayFlow is powered by ARGUS, our Neuro-Symbolic Fund Flow Intelligence Engine.**
> ARGUS combines graph analytics, GraphRAG, knowledge graphs, vector retrieval,
> and LLM reasoning to investigate fund movement, while PayFlow provides the
> operational interface for fraud analysts, branch officers, and compliance teams.

PayFlow v2 is built as a **layer on top** of the existing `adaptive-kg` ingestion
pipeline + `kgbot` Q&A bot. Those packages remain untouched. Everything
PayFlow-specific lives in this `payflow/` package.

## Architecture — the Neuro-Symbolic fusion

```
                       ┌──────────────── NEURO (semantic) ────────────────┐
                       │  KYC documents  →  vector store  →  RAG retrieval │
                       │  AML policy manual  →  vector store               │
                       └───────────────────────────────────────────────────┘
                                          │
    data ──► adaptive-kg ──► knowledge graph (Neo4j) ──► GraphSAGE (risk)
            (GLM-5.2 designs           │                    │
             the ontology)             │                    │
                       ┌───────────────┴──────── SYMBOLIC (logic) ──────────┐
                       │  fund-flow graph = mathematical ground truth        │
                       │  mismatch detector: declared KYC vs observed flow   │
                       └────────────────────────────────────────────────────┘
                                          │
                            ARGUS fuses both ──► SAR / FIU Evidence Package
```

The **graph forces the truth** of where money moved (A→B→C). The **LLM only
writes the story**. The mismatch between what a customer *claims* (KYC) and
what their account *does* (graph) is fraud signal no purely-tabular or
purely-LLM system can produce.

## Layers

| Package | What it does |
|---|---|
| `payflow/synthetic/` | Schema-driven fund-flow generator v2 — 4 fraud patterns (mule ring, layering, cycle, smurfing), declarative config (the "v2 of hardcoded"). Plus IBM AML + PaySim loaders. |
| `payflow/sync/` | Neo4j sync — materialized KG → graph store (mirrors `age_sync.py`). |
| `payflow/features/` | Node + edge feature engineering → inductive PyG graph. |
| `payflow/gnn/` | **Inductive GraphSAGE** — test PR-AUC 0.955, recall 94%. |
| `payflow/scoring/` | Risk scoring + similarity search from trained embeddings. |
| `payflow/ingest.py` | Orchestrates adaptive-kg (discover→propose→materialize) via GLM-5.2. |
| `payflow/argus/documents/` | KYC generator (declared) + behavior summary (observed) + AML policy store. |
| `payflow/argus/retrieval/` | k-hop subgraph extractor (graph-to-text) + GraphRAG intent router + synthesis. |
| `payflow/argus/reasoning/` | **Mismatch detector** (deterministic) + **SAR report** generator (GLM-5.2 grounded). |

## CLI

```bash
# The full pipeline, one command:
payflow build --scale small              # generate → [ingest via GLM-5.2] → train GraphSAGE

# Individual steps:
payflow generate --scale medium          # synthetic data (100k accounts, ~1M txns, 3% fraud)
payflow load-ibm <csv>                   # IBM AML dataset → our schema
payflow load-paysim <csv>                # PaySim dataset → our schema
payflow train                            # train GraphSAGE
payflow score --top 20                   # rank riskiest accounts
payflow neo4j-sync                       # materialized KG → Neo4j

# ARGUS intelligence:
payflow investigate 402 --no-llm         # mismatch + subgraph + suspicion (offline)
payflow investigate 402                  # + GLM-5.2 narrative
payflow sar 402 --out report.md          # full FIU Evidence Package
payflow ask "trace funds from account 402"
payflow ask "what is our policy on structuring?"
```

## Anti-hallucination design (the strongest judge answer)

Every **factual claim** in a SAR or GraphRAG answer comes from **deterministic**
layers (the graph, the mismatch rules, the KYC data). GLM-5.2 only writes prose
that *connects* those facts — and is instructed to say "Insufficient data" if a
fact isn't in context. This is exactly the ARGUS defensive Q&A: *"The Knowledge
Graph forces the mathematical truth of the path; we only use the LLM to
translate that strict graph path into natural language."*

## Tests

83 unit tests cover the deterministic core (patterns, features, GraphSAGE,
mismatch detection, subgraph, intent routing, loaders, ingest orchestration).

```bash
uv pip install -e . --group dev,gnn     # torch + pytest
pytest                                  # 83 passed
```

## Status

- ✅ Synthetic generator + loaders (IBM AML, PaySim)
- ✅ Neo4j sync module
- ✅ Feature engineering + inductive GraphSAGE (PR-AUC 0.955)
- ✅ Risk scoring + similarity
- ✅ ARGUS: KYC mismatch detector + k-hop subgraph + GraphRAG router + synthesis
- ✅ ARGUS: SAR/FIU Evidence Package generator
- ✅ Full `payflow build` orchestration
- ⏳ Live ingest via GLM-5.2 (needs Postgres + GLM endpoint running)
- ⏳ GDS structural features (clean stub in `features/gds_features.py`)
- ⏳ UI (the operational interface — next phase)
