# README_pipeline.md — adaptive-kg ingestion pipeline (team reference)

This is the **single source of truth** for how the adaptive-kg ingestion pipeline
works end to end: every command, every pass, every file it writes, every model it
uses, and every safety mechanism. It's written so the testing team, chatbot-dev
team, and security/guardrails team can each pick up their piece without reverse-
engineering the code.

If you read nothing else, read §2 (the command pipeline) and §10 (file layout).

---

## 0. One-paragraph mental model

You register a source database (any Postgres or MySQL DSN). The pipeline copies it
into a **local Postgres mirror** (`<name>_local`), profiles its schema, asks a local
LLM to design a **knowledge-graph ontology** (entities + edges + NL cards) over it
in 7 deterministic passes, runs the design through automatic **bypass rules** that
patch common messy-DB problems, materializes the ontology into real Postgres tables
(`akg_<name>.entity_* / card_* / edge_*`), and exposes a **chatbot** that answers
questions over those tables (RAG for lookups, SQL agent for aggregations). The
pipeline is **Postgres-only on both ends by design**; the only component that knows
about other source DB types is the snapshot adapter.

---

## 1. The product goal (why this exists)

- A company has many databases (operational, finance, etc.).
- Goal: connect any of them, and let staff prompt across all ingested DBs to get
  business insights, reports, and documentation.
- Each new DB goes through the SAME pipeline → a KG is built → it's queryable with
  minimal latency.
- **The pipeline is the IP.** The model is a swappable config knob (Nemotron/SGLang today;
  Claude/GPT tomorrow). What's distinctive is the multi-pass design + the
  deterministic validation + the bypass cookbook + the gold-set-driven iteration.

---

## 2. The command pipeline (exact steps)

```
akg register <name> <dsn>     # 1. record the source DB (Postgres OR MySQL DSN)
akg snapshot <name>           # 2. copy source → local Postgres mirror <name>_local
akg discover <name>           # 3. profile schema (cols, types, null_frac, PII, joins)
akg propose  <name>           # 4. 7-pass LLM ontology design → ontology.yaml
akg validate <name>           # 5. deterministic gate (refuse bad ontologies)
akg bypass   <name>           # 6. apply L1 bypass rules (auto-run by materialize too)
akg materialize <name>        # 7. generate + apply SQL → akg_<name>.* tables
akg chat                      # 8. ask questions across ALL registered DBs
akg validate-reference <name> # (dev) compare output vs a hand-built reference KG
akg list                      # show all registered DBs
```

The pipeline is **Postgres-only**: `discover`, `propose`, `materialize`, `chat` all
assume the source is a local Postgres DB. `snapshot` is what makes that true for any
input — it converts MySQL (and later: any source) into the local Postgres mirror, so
nothing downstream needs to change per source type.

**Entry points:**
- Python module: `python -m adaptive_kg <subcommand>` (run via `uv run` inside `adaptive-kg/`)
- All subcommands live in [src/adaptive_kg/cli.py](src/adaptive_kg/cli.py)

---

## 3. Stage-by-stage: what each does, how it works, what it writes

### 3.1 `register` — record the source

- Appends an entry to `conf/registry.yaml`:
  ```yaml
  dbs:
    - name: mbtest
      description: "..."
      dsn: "mysql://user:pwd@host:3306/db"   # or postgresql://...
      source_schema: public
      target_db: magicbus_kg                  # which local DB the KG lands in
      target_schema_prefix: akg               # → schema akg_mbtest
  ```
- `name` is the foreign key for everything: schema names, ontology folder,
  chat-router DB selection. Changing it is destructive.
- Code: [src/adaptive_kg/registry/db_registry.py](src/adaptive_kg/registry/db_registry.py)
- **Writes:** `conf/registry.yaml` (gitignored — the `.example` is tracked)

### 3.2 `snapshot` — any source → local Postgres mirror

- Reads the registered DSN's scheme (`mysql://`, `postgresql://`) and dispatches to
  the matching adapter.
- Creates a fresh local DB `<name>_local`, copies all BASE TABLEs into it, runs
  `ANALYZE` (so `pg_stats.null_frac` populates for the profiler).
- **Rewrites the registry's `dsn` to point at the local mirror.** The original
  source DSN is saved to `ontologies/<name>/source_dsn.txt` (so you can re-snapshot
  to refresh).
- Adapters (one file per source type — add new types here, zero pipeline changes):
  - [src/adaptive_kg/snapshot/mysql.py](src/adaptive_kg/snapshot/mysql.py) — PyMySQL → psycopg COPY; maps MySQL types → Postgres; skips VIEWs
  - [src/adaptive_kg/snapshot/postgres.py](src/adaptive_kg/snapshot/postgres.py) — `pg_dump --format=custom | pg_restore -j 4`
- Code: [src/adaptive_kg/snapshot/__init__.py](src/adaptive_kg/snapshot/__init__.py) (the dispatcher)
- **Writes:** local DB `<name>_local` in Postgres + `ontologies/<name>/source_dsn.txt`
- **Why this exists:** removes the FDW-over-internet bottleneck AND lets the
  Postgres-only pipeline ingest MySQL/other sources. (MySQL 8 + pgloader had an auth
  incompatibility, so the MySQL adapter does a direct PyMySQL→psycopg row copy.)

### 3.3 `discover` — deterministic schema profiling

- Reads the local mirror and writes `ontologies/<name>/profile.json`:
  - tables, columns, data types, nullability
  - primary keys (from `pg_index`)
  - foreign keys (from `information_schema`) + **heuristic joins** (`_id` columns
    matched against PKs of similarly-named tables — catches FK-like relationships
    even when no constraint is declared)
  - **`null_frac` per column** (from `pg_stats`) — fraction of NULL rows; used by
    pass 3 to avoid picking 100%-NULL columns as join keys
  - **PII flags** by column name (`name`, `email`, `phone`, `dob`, `aadhaar`, `pan`,
    `address`) AND value pattern (regex). Over-eager on purpose — false positives are
    removable, false negatives leak PII.
  - sample values (a few distinct non-NULL per column, for pattern detection — raw
    rows are NEVER persisted)
  - approximate row counts (`pg_class.reltuples`)
- Code: [src/adaptive_kg/discover/profiler.py](src/adaptive_kg/discover/profiler.py),
  [join_graph.py](src/adaptive_kg/discover/join_graph.py),
  [pii.py](src/adaptive_kg/discover/pii.py)
- **Writes:** `ontologies/<name>/profile.json` (the ONLY thing the LLM sees about the
  source — keep it deterministic + inspectable)

### 3.4 `propose` — the 7-pass multipass ontology designer

This is the heart of the pipeline. Code: [src/adaptive_kg/ontology/multipass.py](src/adaptive_kg/ontology/multipass.py).

Single-pass LLM design (one "design an ontology" call) hit only ~24% entity coverage
on a 45-table DB because the model dives into one subsystem and stops. The 7-pass
design fixes that. **Execution order is 1 → 2 → 5 → 6 → 3 → 4 → 7** (coverage and
gold-set checks run BEFORE edge discovery, so edges see the full entity set).

| # | Pass name | What it does | Model profile | Writes checkpoint |
|---|---|---|---|---|
| 1 | `module_triage` | Reads compressed profile, groups tables into 3-8 business **modules** (by prefix, FK cluster, semantic purpose). No entity design yet. | Nemotron/SGLang | `passes/1_modules.json` |
| 2 | `module_entities` | For EACH module independently: design entities (name, source_table, primary_key, pii_columns, card_template). Per-module = bounded prompt size + per-module resume. | Nemotron/SGLang | `passes/2_module_NN_<slug>.json` + `passes/2_entities.json` |
| 5 | `coverage_critique` | Look at EVERY unused table (no row-count threshold). For each: skip / add-as-entity / add-as-via-table. Re-designs entities for the additions. Catches small-but-central tables (Center, Funder, Trainer). | Nemotron/SGLang + private planning | `passes/5_coverage.json` + `passes/5b_added_entities.json` |
| 6 | `gold_coverage` | Check the proposed ontology against the real gold-set questions (`eval/gold_set.yaml`). Flag which questions are answerable / partial / needs-SQL / out-of-scope + structural gaps. | Nemotron/SGLang | `passes/6_gold_coverage.json` |
| 3 | `edge_discovery` | Find relationship edges between entities. Gets entity list + FK/heuristic joins + per-via-table column lists annotated with `null_frac` (so it picks populated columns). | Nemotron/SGLang + private planning | `passes/3_edges.json` |
| 4 | `naming_normalize` | Consolidate synonym entity/edge names to canonical forms (Person not Candidate, etc.). Names only — never touches structural fields. | Nemotron/SGLang | `passes/4_rename_map.json` |
| 7 | `repair` | Run the deterministic validator; hand any errors back to the LLM to fix (<=2 attempts). | Nemotron/SGLang | `passes/7_repair_attempt_N.json` |

After every pass, a full snapshot of the ontology-so-far is written to
`ontologies/<name>/ontology_after_<pass>.yaml` (audit trail — you can see exactly
when an entity appeared or disappeared).

**Resumability:** Pass 1 and Pass 2 load from checkpoint if it exists (so a fix +
re-run skips the expensive completed work). Pass 2 resumes PER-MODULE — if 5 of 7
modules succeeded last run, only the 2 failures re-run. To force a fresh pass, delete
its checkpoint file.

**Per-pass stage selection:** Each pass calls
`LLMClient(cfg, stage=<pass_name>, fallback_stage="ingest")`. The model resolves as:
`[llm.<pass_name>].model` → `[llm.ingest].model` → `[llm].model`. So you can override
just one pass in `conf/adaptive.toml` (see §5). The workspace default keeps the
model fixed to Nemotron-3 Super NVFP4 on SGLang and tunes each stage with temperature, token budget, and
the private-planning flag.

**Writes:** `ontologies/<name>/ontology.yaml` (final), all `passes/*` checkpoints,
`passes/0_timings.json`, `passes/0_errors.json`, `passes/0_models_per_pass.json`.

### 3.5 `validate` — deterministic gate

Pure Python (no LLM). Code: [src/adaptive_kg/ontology/validate.py](src/adaptive_kg/ontology/validate.py). Checks:
- every `source_table` exists in the profile
- every `primary_key` / `natural_key` / `pii_column` exists in its table
- every edge `from_column` / `to_column` exists in its via_table
- **every edge `from_entity` / `to_entity` is a declared entity** (catches dangling edges)
- card-template `{{ placeholders }}` resolve to real columns (ERROR — materialize crashes otherwise)

Returns a structured report; `akg validate` exits non-zero if invalid.

**KNOWN GAP:** `materialize` does NOT currently auto-run `validate` (it runs only the
bypass engine). That's why a hybrid run with 2 dangling edges burned 14 min of
materialize before crashing. Fix on the roadmap (§9): call `validate` inside
`materialize` after bypasses, before SQL generation.

### 3.6 `bypass` — the L1 messy-DB cookbook

Code: [src/adaptive_kg/bypasses/](src/adaptive_kg/bypasses/). Config: [conf/bypasses.yaml](conf/bypasses.yaml).

Automatically patches common messy-DB problems so materialize survives. Each rule is
a `detect_<name>` + `apply_<name>` pair in `bypasses/rules.py`; the engine
(`bypasses/engine.py`) runs every enabled rule against every entity. **Runs
automatically inside `materialize`** (unless `--no-bypass`), and standalone via
`akg bypass <name>`.

| Rule | Enabled | Detects | Action |
|---|---|---|---|
| `pk_not_unique` | ✅ | `count(DISTINCT pk) < count(*)` | set `entity.uid_strategy = "synthetic"` (uid = sha256(label‖pk‖row_number) instead of sha256(label‖pk)) |
| `composite_primary_key` | ✅ | `primary_key` contains a comma | take first column + flip to synthetic uid |
| `empty_table` | ✅ | source table has 0 rows | drop the entity (+ prune edges to it) |
| `audit_log_table` | ✅ | table name matches `_(audit\|log\|history\|archive\|deleted\|tmp\|temp\|backup)s?$` AND mission doesn't whitelist audit | drop the entity |
| `wide_table_split` | ✅ | (config-only; logic in multipass pass 2) tables >50 cols get their own LLM call | per-table batching during pass 2 |
| `unknown_column_type` | ❌ (scaffolded) | exotic source types (PostGIS, hstore) | cast to text |
| `high_null_column` | ❌ (scaffolded) | column null_frac ≥ 0.95 | exclude from card |

- **Writes:** `ontologies/<name>/bypasses.json` (every action taken — audit trail)
- **Adding a rule:** add a block to `bypasses.yaml` + a `detect_`/`apply_` pair in
  `rules.py`. Engine auto-wires by name.

### 3.7 `materialize` — generate + apply SQL

Code: [src/adaptive_kg/generate/sql_generator.py](src/adaptive_kg/generate/sql_generator.py),
templates in [src/adaptive_kg/generate/templates/](src/adaptive_kg/generate/templates/),
runner [src/adaptive_kg/materialize/runner.py](src/adaptive_kg/materialize/runner.py).

Steps:
1. Run L1 bypasses (mutate ontology + write `bypasses.json`)
2. Render Jinja templates → `ontologies/<name>/gen.sql`
3. Execute `gen.sql` in ONE transaction against the target cluster

Produces, in schema `akg_<name>`:
- `akg_src_<name>` — `postgres_fdw` foreign tables mirroring source tables (with
  `fetch_size=50000` to avoid cursor-fetch storms)
- `entity_<Name>` — `uid` (sha256), `label`, `source_pk`, non-PII attribute columns
- `card_<Name>` — `uid`, `label`, `text` (server-side rendered NL card) + GIN index on
  `to_tsvector('english', text)`
- `edge_<NAME>` — `from_uid`, `to_uid`, `label`, indexed on both uids

**Decisions baked in:**
- Cards rendered server-side (CONCAT) — no row pulls into Python. PII columns → `'<redacted>'` literal.
- uid via `sha256` — synthetic mode mixes in `row_number()` for non-unique PKs.
- One transaction = any failure rolls back everything (this is why a single dangling
  edge can nuke a whole materialize — see §9 fix).

- **Writes:** `ontologies/<name>/gen.sql` + the `akg_<name>.*` tables in Postgres

### 3.8 `chat` — query across all registered DBs

Code: [src/adaptive_kg/chat/repl.py](src/adaptive_kg/chat/repl.py). Two answering tracks:

```
question → intent router (Nemotron route stage) → sql | rag | hybrid
  ├─ SQL track : text_to_sql (Nemotron SQL stage) → guard → execute(RO, 30s timeout, LIMIT) → format
  └─ RAG track : fanout_retrieve over card_* (ts_vector) → synthesize (Nemotron chat stage) with [#N] citations
```

- Fans out retrieval across EVERY registered DB and pools by rank (cross-DB chat).
- On any SQL-track failure, falls back to RAG so the user always gets an answer.
- Every turn appended to `logs/gold_log.jsonl` (question + retrieved + SQL + answer +
  timing) — this jsonl IS the gold set for evaluation.
- SQL agent modules: [src/adaptive_kg/sql_agent/](src/adaptive_kg/sql_agent/)
  (schema_doc, text_to_sql, guard, executor, formatter, router).

---

## 4. `validate-reference` (dev benchmark only)

Compares the materialized `akg_<name>.entity_*/edge_*` against a hand-built reference
KG (`mart.*` in `magicbus_kg`). Metrics: entity coverage, entity Jaccard, edge
coverage (strict + fuzzy), row-count 1-OOM match. Used during development to score
pipeline changes; not part of customer onboarding. Code:
[src/adaptive_kg/validate/reference.py](src/adaptive_kg/validate/reference.py).

---

## 5. Configuration — `conf/adaptive.toml`

Every model choice + tunable lives here. Model resolution per stage:
`[llm.<stage>].field → [llm.<parent>].field → [llm].field`.

```toml
[llm]                 # global default fallback
base_url = "http://127.0.0.1:8001/v1"
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"

[llm.ingest]          # default for ALL multipass passes
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"

[llm.edge_discovery]  # per-pass tuning: higher temperature + private planning
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
[llm.coverage_critique]
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"

[llm.chat]            # user-facing answer synthesis (RAG synth + SQL formatter)
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
[llm.sql]             # text-to-SQL
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
[llm.route]           # intent classifier (one-word output)
model = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4"
```

| Stage | Model today | Used by |
|---|---|---|
| `[llm.ingest]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | passes 1,2,4,6,7 (via fallback) |
| `[llm.edge_discovery]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | pass 3 |
| `[llm.coverage_critique]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | pass 5 |
| `[llm.chat]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | RAG synthesizer + SQL formatter |
| `[llm.sql]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | text-to-SQL |
| `[llm.route]` | nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | intent classifier |

Other config blocks: `[paths]`, `[kg_target]`, `[discover]`, `[ontology]`, `[chat]`.

**Model served by SGLang** (OpenAI-compat at `127.0.0.1:8001/v1`):
- `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` — workspace default NVFP4
  model with a configured 262144-token context window and FP8 KV cache.

Swapping to another OpenAI-compatible backend means changing `base_url`/`api_key`/`model`.

---

## 6. Model behavior cheat-sheet

- **Nemotron-3 Super NVFP4 has enough context for wide KG prompts** under the 262K SGLang
  profile, but structured-output passes still need generous completion budgets.
  Budget `max_tokens ≥ 16k` (24k for wide schemas). It truncates if
  starved. `LLMClient` raises `LLMTruncated` rather than returning empty content.
- Avoid prompt switches that suppress reasoning too aggressively. They can skip
  required YAML fields such as `primary_key: null` in structured-output passes.
- The router, chat synthesizer, SQL generator, and KG designer all use the same
  Nemotron model now; stage-specific behavior is controlled with temperature,
  `max_tokens`, and the private-planning flag.

---

## 7. File layout — where everything is stored

```
/workspace/
├── adaptive-kg/                         THE PIPELINE
│   ├── conf/
│   │   ├── adaptive.toml                models + paths + tunables  (TRACKED)
│   │   ├── bypasses.yaml                L1 rule config             (TRACKED)
│   │   ├── registry.yaml                live per-DB registration   (GITIGNORED)
│   │   └── registry.yaml.example        template                   (TRACKED)
│   ├── eval/
│   │   └── gold_set.yaml                human-authored test questions (TRACKED)
│   ├── scripts/
│   │   └── serve_nemotron_nvfp4_sglang.sh serve Nemotron NVFP4 through SGLang
│   ├── src/adaptive_kg/
│   │   ├── cli.py                        all subcommands
│   │   ├── config.py                     per-stage LLM config + fallback
│   │   ├── registry/db_registry.py
│   │   ├── snapshot/{__init__,mysql,postgres}.py
│   │   ├── discover/{profiler,join_graph,pii}.py
│   │   ├── ontology/{schema,validate,propose,multipass}.py
│   │   ├── bypasses/{__init__,config,rules,engine}.py
│   │   ├── generate/{sql_generator}.py + templates/*.sql.j2
│   │   ├── materialize/runner.py
│   │   ├── llm/{client,prompts}.py
│   │   ├── chat/{repl,router,retriever}.py
│   │   ├── sql_agent/{schema_doc,text_to_sql,guard,executor,formatter,router}.py
│   │   └── validate/reference.py
│   ├── tests/                            52 unit tests
│   ├── ontologies/<name>/                PER-DB OUTPUTS (gitignored)
│   │   ├── profile.json                  ← discover
│   │   ├── ontology.yaml                 ← propose (final)
│   │   ├── ontology_after_<pass>.yaml    ← per-pass snapshots (audit)
│   │   ├── gen.sql                       ← materialize SQL
│   │   ├── bypasses.json                 ← bypass actions (audit)
│   │   ├── source_dsn.txt                ← original DSN before snapshot
│   │   └── passes/
│   │       ├── 0_timings.json            per-pass wall-clock
│   │       ├── 0_errors.json             non-fatal pass errors
│   │       ├── 0_models_per_pass.json    which model ran each pass
│   │       ├── 1_modules.json
│   │       ├── 2_module_NN_<slug>.json
│   │       ├── 2_entities.json
│   │       ├── 3_edges.json
│   │       ├── 4_rename_map.json
│   │       ├── 5_coverage.json
│   │       ├── 5b_added_entities.json
│   │       ├── 6_gold_coverage.json
│   │       └── 7_repair_attempt_N.json
│   └── logs/
│       └── gold_log.jsonl                chat capture (gitignored)
└── chatbot/                             PRODUCTIZED CHATBOT (separate; team-owned)
    ├── repl/  sql_agent/  guardrails/  agent/  conf/  README.md
```

**Postgres side** (cluster on `127.0.0.1:5433`, DB `magicbus_kg` unless overridden):
- `<name>_local`           — local mirror of the source (from snapshot)
- `akg_<name>.entity_*`     — materialized entities
- `akg_<name>.card_*`       — materialized cards (GIN-indexed)
- `akg_<name>.edge_*`       — materialized edges
- `akg_src_<name>.*`        — transient FDW foreign tables (dropped/recreated each materialize)

---

## 8. For each team

### Testing team
- Unit tests: `cd adaptive-kg && uv run pytest tests/ -q` (52 tests). Cover PII
  detection, join-graph heuristics, ontology validator, SQL guard, schema_doc, SQL
  generator, and all bypass rules (incl. a real ephemeral fixture DB).
- To test the full pipeline on a DB: `register → snapshot → discover → propose →
  validate → materialize`, then inspect `ontologies/<name>/` artifacts + the
  `akg_<name>.*` tables.
- `eval/gold_set.yaml` is the question set the chatbot is judged against. Add
  questions there; pass 6 + the future eval harness consume it.
- The per-pass audit (`passes/0_*.json`, `ontology_after_*.yaml`) is your debugging
  surface — you can see exactly which pass produced/dropped what, and which model ran it.

### Chatbot-dev team
- Working REPL lives in [src/adaptive_kg/chat/](src/adaptive_kg/chat/) +
  [src/adaptive_kg/sql_agent/](src/adaptive_kg/sql_agent/). Launch: `uv run python -m adaptive_kg chat`.
- The productized chatbot is being built separately in [/workspace/chatbot/](../chatbot/)
  — it imports `adaptive_kg.{config,llm,registry,ontology}` as stable infra and adds a
  guardrails layer + agent layer (memory, planner, charts, dashboards). See
  [/workspace/chatbot/README.md](../chatbot/README.md).
- The contract: the chatbot reads `akg_<name>.entity_*/card_*/edge_*` tables. Nothing
  else. Same target Postgres, different responsibility.
- Two tracks: RAG (lexical ts_vector over cards) and SQL agent (text-to-SQL on the
  marts). Intent router picks. Latency is dominated by the LLM calls — retrieval is
  sub-100ms.

### Security / guardrails team
- **Pipeline-side PII boundaries** (already enforced):
  - profiler stores no raw rows; only pattern-detection samples
  - PII columns excluded from `entity_*` attribute columns AND replaced with
    `'<redacted>'` in card text at materialize time
  - SQL agent's schema_doc lists only `akg_<db>.*` tables + a "DO NOT SELECT" PII block
  - SQL guard ([sql_agent/guard.py](src/adaptive_kg/sql_agent/guard.py)) rejects
    non-SELECT, forbidden keywords, dangerous functions, cross-schema refs, PII columns,
    multi-statement; allows table aliases / CTEs
  - executor is read-only + `statement_timeout` + auto-`LIMIT`
- **Chatbot-side guardrails** (separate layer in `/workspace/chatbot/guardrails/`):
  16 guardrails incl. input-sanitization, scope, intent-cache, RBAC (5 tiers,
  per-tier PII visibility + k-anonymity), re-identification gate, grounding,
  fairness, hash-chain audit log, freshness watermark. Tunable in
  `chatbot/conf/guardrails.yaml`. See `chatbot/README.md`.
- Net: the ingestion pipeline guarantees PII never enters the KG cards; the chatbot
  layer adds authorization + answer-faithfulness + audit on top.

---

## 9. Human-in-the-loop (HITL) — why we chose it, and the design

### The decision

The product goal is: **connect any Magic Bus–related database, and prompt across all
ingested DBs together.** That goal is what forced HITL into the design. Reasoning:

1. **Every new DB is messy in a NEW way.** This session alone surfaced: non-unique
   PKs (mbtest BVA), composite PKs, 100%-NULL join columns (magicbus
   `candidate_id`), PostGIS types, wide tables that truncate the LLM, MySQL-vs-PG
   source format, cross-schema views, dangling edges, and wrong source-table picks
   (`Person ← users/leads` instead of `contacts`). You cannot pre-program every
   messy-DB pattern before you've seen it.

2. **Cross-DB prompting raises the quality bar.** When one chatbot answers from many
   DBs, a single bad ontology pollutes answers across the whole product. The cost of
   a wrong entity is higher than in a single-DB tool. That makes "fully autonomous,
   never look at it" too risky.

3. **The expensive failures were all human-obvious.** Every bad run this session
   (`Person ← users`, the 2 dangling edges that rolled back a 14-min materialize, the
   "only 1 entity survived" truncation) would have been caught by a human glancing at
   the proposed ontology for 30 seconds — but the pipeline charged ahead into
   materialize and wasted the time.

4. **But full HITL (approve every decision) is hostile UX.** A 45-table DB makes
   dozens of decisions per run. Babysitting all of them defeats the "drop a DB, walk
   away" promise.

**Conclusion: a three-layer model** — automate what's been seen before, gate what's
config-resolvable, and put a human only at a few high-leverage checkpoints.

### The three layers

| Layer | Fires when | Mechanism | Coverage |
|---|---|---|---|
| **L1 — automatic bypasses** | always, silently | `conf/bypasses.yaml` rules (§3.6) | ~70–80% of messy-DB issues |
| **L2 — config decision gates** | a known ambiguity the config can resolve | thresholds / flags in `bypasses.yaml` + `adaptive.toml` | most of the rest |
| **L3 — human review checkpoints** | a genuinely novel judgment call | the 3 checkpoints below | the ~5% that needs a person |

The dividing principle: **L1 is for failure modes you've seen; HITL is for the novel
judgment calls a rule can't pre-decide** (which module name is canonical, which table
is the "real" Person, is this edge meaningful). And the discipline that keeps L3
small: **any failure mode that hits twice gets promoted to an L1 bypass.** Over a few
customer DBs the bypass file becomes 80% of the institutional memory and HITL shrinks
to the truly-ambiguous decisions.

### Where the human sits (the 3 checkpoints)

1. **After `propose`, before `materialize` — the design review.**
   Show a diff: proposed entities/edges, which L1 bypasses fired, which LLM passes
   truncated, which edges are dangling. Human chooses: proceed / edit ontology / re-run.
   *This is the highest-leverage checkpoint* — it catches a bad ontology in 30 seconds
   BEFORE the expensive FDW materialize. Every wasted run this session would have been
   stopped here.

2. **After `materialize`, before opening `chat` — the smoke test.**
   Per-entity `COUNT(*)`, a few sample cards, edge row counts. Surfaces "got 24 entities
   but `edge_enrolled_in` has 0 rows" or "Person sourced from the wrong table." Human
   approves / re-proposes.

3. **After the first ~20 chat turns — the gold-set feedback loop.**
   Replay `logs/gold_log.jsonl`: which questions worked, which failed, why. Human marks
   failures as "should answer" → those become additions to `eval/gold_set.yaml`, which
   pass 6 (`gold_coverage`) consumes on the next propose. This is the loop that
   compounds quality over time and is the captive-data moat.

### Build status (honest)

HITL is **designed but mostly not yet built.** What exists vs. what's planned:

| Piece | Status |
|---|---|
| L1 bypass engine (the automatic layer) | ✅ built (§3.6) |
| L2 config gates (thresholds in yaml/toml) | ✅ partial — per-pass models, bypass toggles, wide-table threshold |
| Per-pass audit the human would read (`ontology_after_*.yaml`, `passes/0_*.json`, `bypasses.json`) | ✅ built — the review surface exists |
| `akg review <name>` — checkpoint 1 (post-propose diff + approve) | ⏳ planned (~2 hr) — **highest priority** |
| `akg verify <name>` — checkpoint 2 (post-materialize smoke) | ⏳ planned (~2 hr) |
| `akg eval-session <id>` — checkpoint 3 (gold-set feedback) | ⏳ planned (~3 hr) |
| `akg propose --interactive` — babysit mode (pause at each pass) | ⏳ planned (~4 hr) |

The audit artifacts already give a human everything needed to review a run manually;
the planned commands just wrap that into approve/reject prompts so it's not a manual
file hunt.

### How HITL relates to the guardrails layer

Don't confuse the two:
- **HITL (this section)** = humans reviewing the KG *generation* (ingestion-time,
  per-DB-onboarding). Catches ontology-design mistakes.
- **Guardrails (`/workspace/chatbot/guardrails/`)** = automatic checks on *chat
  answers* (query-time, per-question). Catches PII leaks, bad SQL, unfaithful answers.

HITL improves the KG once per DB; guardrails protect every user question forever.

---

## 10. Known gaps / roadmap (honest)

| Gap | Impact | Fix |
|---|---|---|
| `materialize` doesn't auto-run `validate` | dangling edges crash materialize AFTER a 14-min FDW pull | call `validate` inside `materialize` after bypasses; refuse SQL gen if invalid (~3 lines) |
| No `drop_dangling_edges` bypass | 35B-thinking edge_discovery sometimes invents entity names → edges reference non-existent entities | add an L1 rule that prunes edges whose endpoints aren't declared entities |
| Wrong source-table choice for "Person" | LLM picks `users`/`leads` (clean PK) over `contacts`/`profiles` (more rows) | add a `richer_source_available` heuristic OR HITL review checkpoint |
| Wide-table truncation | 50-69-col tables can still need large completion budgets | use the 262K Nemotron/SGLang profile and strip noise columns from prompt |
| Too-few inferred edges | conservative settings emit too few relationship edges | tune `edge_discovery` temperature/private-planning and validate deterministically |
| No HITL checkpoints | bad ontologies reach materialize unchecked | build `akg review` (post-propose diff + approve), `akg verify` (post-materialize smoke), session-replay eval |
| Single-transaction materialize | one failure rolls back everything | per-entity transactions + retry-on-disconnect |
| OLAP/wide schemas modeled as flat tables | dimension factoring is ad-hoc | explicit OLAP mode (detect star-schema shape, factor dimensions) |

---

## 11. Quick reference card

```bash
# one-time
make init                                  # dirs + .env + uv sync
make serve_nemotron_nvfp4                  # serve Nemotron NVFP4 262K through SGLang

# onboard any DB
akg register <name> <dsn>
akg snapshot <name>                        # MySQL/PG → local PG mirror
akg discover <name>                        # profile.json
akg propose  <name> --gold-set eval/gold_set.yaml --mission "..."
akg validate <name>                        # gate
akg materialize <name>                     # build akg_<name>.* (auto-runs bypasses)
akg chat                                   # ask across all DBs

# dev
akg validate-reference <name>              # vs hand-built KG
akg bypass <name>                          # apply L1 bypasses standalone
akg list
uv run pytest tests/ -q                    # 52 tests

# tuning (no code change)
edit conf/adaptive.toml      → models per stage/pass
edit conf/bypasses.yaml      → enable/disable/tune bypass rules
edit eval/gold_set.yaml      → the questions the KG is judged on
```

## 12. Real metrics from development (Magic Bus reports DB, 45 tables, 33.5M rows)

| Run | Model strategy | Entities | Edges | Coverage vs hand-built | Wall time |
|---|---|---|---|---|---|
| single-pass | legacy 35B | 7 | 0 | 23.5% | fast |
| multipass v5 | legacy 35B-thinking | 25 | 8 | 88.24% | ~40 min |
| legacy pure large instruct | legacy large instruct | 20 | 1 | 64.7% | ~14 min |
| **Nemotron/SGLang workspace profile** | Nemotron + stage tuning | 24 | 13 | pending* | ~30 min |

*hybrid materialize crashed on 2 dangling edges (see §9) — fix pending. The propose
output (24 entities / 13 edges) is the richest so far; it needs the dangling-edge
guard to materialize cleanly.

On mbtest (MySQL BVA, 8 wide tables): earlier large-instruct testing produced
11 entities (incl. star-schema dimension factoring); materialized 273K rows in 9.4s
with `pk_not_unique` + `composite_primary_key` bypasses firing.
