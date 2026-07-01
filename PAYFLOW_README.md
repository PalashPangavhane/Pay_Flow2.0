# PayFlow — powered by ARGUS

> **A Neuro-Symbolic Fund-Flow Intelligence platform for tracking the end-to-end movement of money inside a bank, detecting laundering typologies, and generating FIU-grade Suspicious Transaction Reports (STRs) — grounded on a knowledge graph so the machine can't hallucinate the evidence.**

PayFlow is the operational console for fraud analysts, AML officers, and the Principal Officer (MLRO). **ARGUS** is the engine underneath it — it turns raw transactional databases into a queryable knowledge graph, learns fraud topology with a GNN, and reasons over the graph with an LLM to produce auditable evidence packages.

---

## 1. What kind of solution is this?

An **end-to-end fund-flow tracking + AML/CFT investigation system**. You give it a database of transactions; it gives you:

```
   any transactional DB  ─►  knowledge graph  ─►  GNN risk scores
                                    │
                                    ▼
        fraud typology detection  +  KYC-vs-behaviour mismatch
                                    │
                                    ▼
     FIU / STR evidence package (narrative + charts)  ─►  chat with the report
                                    │
                                    ▼
        role-based console for analysts → officer → MLRO
```

It covers the full journey the problem demands: **map fund movement across accounts/products/branches/channels → spot suspicious patterns (layering, round-tripping, structuring, dormant activation, profile mismatch) → let investigators trace the complete path → generate an evidence package for reporting to the Financial Intelligence Unit (FIU-IND).**

---

## 2. The core idea — why "Neuro-Symbolic"

The single most important design decision is the **division of labour between the graph and the LLM**:

| Layer | Role | Guarantee |
|---|---|---|
| **Symbolic** (graph + rules) | The knowledge graph is the *mathematical ground truth* of where money moved (A→B→C). Deterministic rules detect mismatch, structuring, velocity, typologies. | Facts are computed, never guessed. |
| **Neuro** (LLM + vectors) | The LLM only **writes the story** that connects the graph's facts, and retrieves relevant AML policy via vector search. | Prose, not evidence. |

> **The graph forces the truth of the path; the LLM only translates that strict path into natural language.**

This is the anti-hallucination contract: **every factual claim in a report comes from a deterministic layer; if a fact isn't in the graph/metrics/KYC, the model must write "Insufficient data" instead of inventing it.**

---

## 3. End-to-end workflow & logic (the heart of the system)

### Stage 1 — Connect & Ingest: *any DB → a knowledge graph* (`adaptive-kg`)

You point the engine at a Postgres/MySQL database. It runs a deterministic-then-LLM pipeline:

1. **discover** — profiles every table: row/column stats, distinct counts, value samples, PII detection, foreign-key + heuristic join discovery → `profile.json`.
2. **propose** — an **LLM designs the ontology** from the profile: which tables become *entities*, which columns become *attributes*, and what the *relationships* are. Driven by a "mission" (for fund flow: *Account* + *Transaction* entities, `SENT_TO` edges, and the `is_fraud` label must survive).
3. **validate** — deterministic acceptance gates *before* anything is built: every entity has a primary key, orphan-edge ratio under threshold, PII reviewed. Nothing materializes unless it passes.
4. **materialize** — renders the ontology to SQL and executes it, building `entity_*` / `edge_*` / `card_*` tables in a **per-database schema `akg_<name>`**. The fraud label is preserved as an Account attribute so downstream layers can learn/report it.
5. *(optional)* **sync** to Neo4j (for GDS structural features) and Apache AGE (for Cypher traversal); **embed** cards into pgvector for semantic search.

**Logic that matters here:** the ontology is *generated per database*, not hardcoded. Each connected DB gets **its own KG** in its own schema, so multiple sources coexist. The LLM proposes; deterministic gates dispose.

### Stage 2 — The Knowledge Graph: fund flow as typed nodes + edges

The materialized KG is the substrate everything else reads:

- **Nodes**: `Account`, `Transaction` (and `Merchant`/`Card`/`Beneficiary` when the source has them).
- **Edges**: `SENT_TO` (Account → Account via a Transaction) — the fund-flow edge.
- Each fraud transaction can carry its **laundering typology** (e.g. `fan_out`, `cycle`, `stack`, `gather_scatter`) as ground truth.

This graph is the "authoritative record of how money moved" that every claim is later attributed to.

### Stage 3 — Learn the topology: **inductive GraphSAGE**

A GNN reads the fund-flow graph (node features + edge features) and learns a **risk score `P(fraud)` per account** plus an embedding for similarity search. Key logic:

- **Inductive split** — test accounts are held out so no train↔test edge is seen during training; this mirrors deployment (score accounts you've never met), not a leaky transductive setup.
- **Class-weighted loss** — fraud is rare (often <2%), so the loss up-weights the fraud class or the model degenerates to "always legit."
- **Honest per-dataset quality** — the same pipeline runs on every dataset and reports real test PR-AUC; strong signal (injected synthetic patterns) and weak signal (diffuse real labels) are both shown truthfully rather than cherry-picked.

### Stage 4 — ARGUS reasoning: from graph → evidence

When an account is investigated, ARGUS assembles the deterministic evidence **before the LLM is ever called**:

1. **k-hop fund-flow subgraph** (GRAPH) — where the money came from / went, traced strictly from edges.
2. **Aggregate metrics** (METRICS) — inflow/outflow totals, counts, velocity, distinct counterparties, retention, time window.
3. **KYC profile** (KYC) — the declared customer identity/occupation/income/source-of-funds (when the source has it).
4. **AML policy passages** (POLICY) — retrieved from the policy vector store.
5. **Deterministic mismatch detector** — compares *declared* profile vs *observed* behaviour and fires typed findings (income mismatch, structuring, velocity/pass-through, cross-border, counterparty sprawl…) with a suspicion score.

Only then does **GLM-5.2 write the narrative**, under an operator-authored **FIU/STR system prompt** that enforces: inline source attribution `(GRAPH)`/`(METRICS)`/`(KYC)`/`(POLICY)`, calibrated language ("appears", "gives rise to a reasonable ground of suspicion" — never asserting guilt), and "Insufficient data" for anything missing. Output is a **9-section STR**: Subject → Summary → Fund-flow narrative → Metrics → Profile-vs-behaviour → Typologies matched → **Grounds of suspicion** → Data gaps → Recommendation to the Principal Officer.

### Stage 5 — Visual evidence (grounded, LLM-chosen)

For each case the system pre-computes **grounded candidate datasets** (top counterparties in/out, inflow-vs-outflow, per-day timeline) straight from the KG. The LLM then acts as a **visualization planner**: it *chooses* which 1–3 charts best explain *that specific* account, the chart type, a title, and an insight — **but it can only select from the pre-computed data, never fabricate numbers.** Result: typology-agnostic, clean, labelled charts that are as trustworthy as the graph itself.

### Stage 6 — Conversational layers (three of them)

1. **GraphRAG "Ask"** — a router classifies each question as *semantic* (→ AML policy vector store) or *topological* (→ graph subgraph), then the LLM synthesizes a grounded, cited answer.
2. **Chat-with-the-report** — after a SAR is generated, the Principal Officer can ask follow-ups ("why is this suspicious?", "what should we do?"); answers stay grounded on that account's STR + evidence.
3. **kgbot (per-DB Q&A)** — a guardrailed **text-to-SQL** bot over each materialized KG: natural-language questions → validated SQL → answer, with signed per-DB guardrail manifests (PII tiering, row limits, k-anonymity) enforcing what each role may see.

### Stage 7 — Access control & onboarding (RBAC)

The whole console is **role-gated**. Each role (Fraud Analyst → AML Analyst → Compliance/Principal Officer → Fraud Committee, plus Superadmin) has a fixed set of **tabs** and **permissions** (e.g. only senior roles can `sar:authorize`/`sar:file`). A **User Onboarding** form creates users with a role and **per-database access rules** — which DBs they may touch, table/column restrictions, and row-level filters — mirroring the KG-side guardrails. The frontend gates the UI; the backend re-checks every request (defence in depth).

---

## 4. Features (by capability)

- **Connect any DB → its own KG** — schema-agnostic ingestion; the LLM designs a per-database ontology, validated deterministically.
- **Multi-dataset** — real datasets (IBM AML, PaySim) and a schema-driven synthetic generator, all normalized into the same fund-flow model.
- **Typed fraud detection** — GNN risk scores **+** deterministic typologies (fan-in/out, cycle/round-tripping, layering stacks, gather/scatter, structuring, profile mismatch).
- **FIU / STR evidence packages** — 9-section, regulator-shaped, fully source-attributed, with a recommendation to the MLRO.
- **Grounded visual evidence** — LLM-chosen, data-locked charts per case.
- **Three chat surfaces** — GraphRAG Ask, chat-on-report, and per-DB text-to-SQL kgbot.
- **RBAC + onboarding** — role-based tabs/actions, per-DB access control, signed guardrail manifests.
- **Console** — Overview control tower (live KG stats + per-dataset model quality + typology breakdown), Investigations (case files + report + charts + chat), Knowledge Graph (ontology view), GraphRAG Ask, Model, User Onboarding, and an activity History tab.

---

## 5. The anti-hallucination guarantee (restated, because it's the point)

1. Facts come from **GRAPH / METRICS / KYC / POLICY** — all deterministic.
2. The LLM **connects** facts into prose; it never sources them.
3. Missing fact → **"Insufficient data"**, never a guess.
4. Charts plot **pre-computed grounded data only**; the LLM picks *which*, not *what*.
5. Every material claim is **attributed inline** to its source.

This is what makes the output defensible — *"a report that may one day be read in court."*

---

## 6. Tech stack (the tools we built it with)

*(Kept brief on purpose — the value is in the workflow above, not the toolbox.)*

**Backend & pipeline**
- Python 3.12+, [`uv`](https://github.com/astral-sh/uv) (deps), **FastAPI** + **uvicorn** (API), **Click** (CLIs)
- **PostgreSQL** (+ **pgvector**) as the KG store; **Neo4j** / **Apache AGE** optional graph backends
- **psycopg** (Postgres), **Polars** (data), **Pydantic** (config/validation), **sqlglot** (SQL guards)

**Machine learning**
- **PyTorch** + **PyTorch-Geometric** (inductive GraphSAGE), **scikit-learn** (metrics)

**LLM layer**
- **GLM-5.2** via an OpenAI-compatible endpoint (z.ai) using the **OpenAI SDK**. *The model is one config knob* — swap to Claude / GPT / a local vLLM/SGLang server by changing `base_url` + `api_key` + `model`.

**Frontend**
- **React 19** + **TypeScript** + **Vite**, **TailwindCSS v4**
- **TanStack Query** (data), **Zustand** (state, persisted), **react-markdown** + **remark-gfm** (reports), **Recharts** (visual evidence)

**Data & infra**
- **Docker** (Postgres/pgvector), **Kaggle API** (dataset fetch)
- Datasets: **IBM AML** (HI-Small, with real laundering-typology labels), **PaySim** (mobile-money), and a **synthetic fund-flow generator**

---

## 7. Architecture at a glance

```
                         ┌───────────────── NEURO (semantic) ─────────────────┐
                         │  AML policy manual → vector store → RAG retrieval   │
                         │  GLM-5.2 → narrative, viz-planner, text-to-SQL      │
                         └──────────────────────────────────────────────────── ┘
                                              │
  any DB ─► adaptive-kg ─► KG (Postgres akg_<name>) ─► GraphSAGE (risk)
           discover/propose/          │                     │
           validate/materialize       │                     │
                         ┌──────────── SYMBOLIC (logic) ─────┴───────────────┐
                         │  fund-flow graph = ground truth of movement        │
                         │  mismatch detector: declared KYC vs observed flow  │
                         │  typologies: fan-in/out, cycle, stack, structuring │
                         └──────────────────────────────────────────────────── ┘
                                              │
                          ARGUS fuses both ─► FIU / STR Evidence Package
                                              │
                    RBAC console (analyst → officer → MLRO) + kgbot Q&A
```

## 8. Repository layout

```
adaptive-kg  (src/adaptive_kg/)  — DB → knowledge-graph ingestion engine
kgbot        (kgbot/)            — guardrailed per-DB text-to-SQL Q&A bot
payflow      (payflow/)          — ARGUS engine + FastAPI server + React console
   ├─ synthetic/   fund-flow generator + IBM/PaySim loaders
   ├─ features/    node/edge feature engineering → PyG graph
   ├─ gnn/         inductive GraphSAGE (train / evaluate / model)
   ├─ scoring/     risk scoring + similarity from embeddings
   ├─ argus/       KYC + behaviour docs, mismatch detector, GraphRAG, SAR/STR generator
   ├─ server/      FastAPI: connected-KGs, FIU cases, viz planner, chat, RBAC
   └─ frontend/    React console (Overview, Investigations, KG, Ask, Onboarding, History)
```

---

*PayFlow / ARGUS — the knowledge graph proves where the money went; the language model only tells the story.*
