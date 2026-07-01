# adaptive-kg

**Point it at any Postgres (or MySQL) database and it auto-builds a queryable knowledge graph + chatbot over it.**

`adaptive-kg` profiles a source database, asks an LLM to propose an ontology
(entities, edges, measures), deterministically validates it, then materializes
the KG as plain SQL tables in a target Postgres schema (`akg_<name>`). On top of
that it serves a natural-language chat REPL that routes questions to text-to-SQL,
semantic card retrieval, or a graph traversal.

The whole pipeline is driven by a single **OpenAI-compatible LLM endpoint** —
point it at a local model (vLLM / SGLang / Ollama) or a hosted API (Claude, GPT)
by editing one config block.

---

## How it works

```
source DB ──► discover ──► propose ──► validate ──► materialize ──► embed ──► chat
            (profile      (LLM builds  (determin-   (generate +     (opt-in   (NL
             schema +      ontology     istic        run SQL into    vector    Q&A)
             sample        from the     gates)       akg_<name>)     search)
             values)       profile)
```

1. **discover** — samples every table (rows, distinct counts, value examples) and writes `profile.json`. Flags high-cardinality and PII-looking columns.
2. **propose** — an LLM turns the profile into an `ontology.yaml` via a multi-pass pipeline: module triage → per-module entities → edge discovery → name normalization → coverage critique → gold-set check → repair.
3. **validate** — deterministic checks (every entity has a PK, orphan-edge ratio under threshold, PII reviewed) *before* anything is materialized.
4. **materialize** — renders Jinja SQL templates and executes them, building entity/edge/card tables in `akg_<name>` in the target Postgres.
5. **embed** *(opt-in)* — vector embeddings for semantic card/column search.
6. **chat** — a REPL that routes each question (`sql` / `rag` / `hybrid`) and answers in natural language.

---

## Requirements

- **Python ≥ 3.12**
- **[uv](https://github.com/astral-sh/uv)** (dependency manager)
- A **Postgres** instance you can write to (the target cluster for the generated KG). The [`pgvector`](https://github.com/pgvector/pgvector) extension is needed only if you use `embed`; [Apache AGE](https://age.apache.org/) only if you use `age-sync`.
- An **OpenAI-compatible LLM endpoint** (local or hosted).
- *(optional)* MySQL access if your source DB is MySQL — handled via `pymysql`, no native build needed.

---

## Setup

```bash
git clone <this-repo>
cd <this-repo>

# creates ./ontologies and ./logs, copies the example .env and registry,
# then runs `uv sync` to install dependencies
make init
```

`make init` is equivalent to:

```bash
mkdir -p ontologies logs
cp .env.example .env
cp conf/registry.yaml.example conf/registry.yaml
uv sync
```

### 1. Configure the Postgres target — `.env`

```ini
AKG_PG_HOST=127.0.0.1
AKG_PG_PORT=5432
AKG_PG_USER=postgres
AKG_PG_DSN=postgresql://postgres@127.0.0.1:5432/postgres
AKG_ROOT=/absolute/path/to/this/repo
```

This is the cluster where the generated KG schemas (`akg_<name>`) land.

### 2. Configure the LLM — `conf/adaptive.toml`

The model is one config knob. The default points at a local OpenAI-compatible
server; swap in any provider by changing three fields:

```toml
[llm]
base_url = "http://127.0.0.1:8001/v1"   # your vLLM/SGLang/Ollama, or e.g. https://api.anthropic.com/v1
api_key  = "not-needed"                  # your API key for hosted providers
model    = "your-model-id"
```

Per-stage overrides (temperature, thinking mode, token budgets) live in the
same file under `[llm.<stage>]` and fall back to `[llm]`.

### 3. Register your source DB — `conf/registry.yaml`

Either edit the file directly or use the CLI:

```bash
make register NAME=mydb DSN="postgresql://user:pass@host:5432/mydb" DESC="my database"
```

---

## Quickstart

```bash
# 1. register a source DB
make register NAME=mydb DSN="postgresql://user:pass@host:5432/mydb"

# 2. profile it
make discover NAME=mydb

# 3. let the LLM propose an ontology
make propose NAME=mydb        # writes ontologies/mydb/ontology.yaml

# 4. (review ontologies/mydb/ontology.yaml — edit if you like)

# 5. validate + build the KG
make validate NAME=mydb
make materialize NAME=mydb     # builds schema akg_mydb in the target Postgres

# 6. ask it questions
make chat
```

Or run the full production sequence in one shot:

```bash
uv run python -m adaptive_kg build mydb
# validate → materialize → skills (domain brief) → age-sync graph
```

---

## Command reference

All commands run via `uv run python -m adaptive_kg <command>` (or the `make` shortcuts above).

| Command | What it does |
|---|---|
| `register <name> <dsn>` | Add a source DB to `conf/registry.yaml`. |
| `list` | List registered DBs. |
| `snapshot <name>` | Mirror a remote / MySQL source into the local cluster first (recommended before discover). |
| `discover <name>` | Profile the schema + sample values → `profile.json`. |
| `synthesize-dims <name>` | Infer shared dimensions across flat tables. |
| `propose <name>` | LLM builds `ontology.yaml` (use `--single-pass` for the fast path). |
| `review <name>` | Interactive ontology review REPL. |
| `validate <name>` | Deterministic acceptance gates before materialize. |
| `bypass <name>` | Apply the messy-DB anti-pattern handlers (see `conf/bypasses.yaml`). |
| `materialize <name>` | Generate + execute SQL → `akg_<name>` schema. |
| `embed <name>` | Vector-embed cards (opt-in; `--tables a,b` to scope). |
| `embed-columns <name>` | Embed column metadata for semantic schema search. |
| `skills <name>` | Generate a domain brief (`skills.md`) for chat framing. |
| `glossary <name>` | Build a code/abbreviation glossary. |
| `conform <name>` | Conform multi-grain dimensions to a canonical rollup. |
| `materialize-incr <name>` | Incrementally upsert new rows for an entity. |
| `age-sync <name>` | Sync entities/edges into Apache AGE for graph queries. |
| `build <name>` | Full production sequence end-to-end (validate → materialize → skills → age-sync). |
| `chat` | Natural-language REPL across all registered DBs. |

---

## Project layout

```
src/adaptive_kg/
├── cli.py             # all CLI commands
├── config.py          # loads .env + conf/adaptive.toml
├── llm/               # LLM client + system prompts (prompts.py)
├── discover/          # schema profiler, PII + dimension detection, join graph
├── ontology/          # multi-pass ontology proposer, schema, validator
├── generate/          # SQL generator + Jinja templates + embeddings
├── materialize/       # runs the generated SQL, conform, incremental
├── bypasses/          # messy-DB anti-pattern handlers (rules engine)
├── review/            # ontology review, enrichment, glossary, skills
├── sql_agent/         # text-to-SQL, router, guard, formatter
├── chat/              # chat REPL, retriever, intent router
├── snapshot/          # mirror remote Postgres / MySQL sources locally
├── sync/              # changelog + fingerprint for incremental rebuilds
└── validate/          # edge coverage + referential checks

conf/
├── adaptive.toml             # structural + LLM config
├── bypasses.yaml             # messy-DB rule cookbook
└── registry.yaml.example     # template — copy to registry.yaml

ontologies/<name>/    # generated per-DB artifacts (gitignored)
logs/                 # chat / gold logs (gitignored)
```

---

## Notes

- **No secrets in the repo.** Connection strings live in `.env` and
  `conf/registry.yaml` (both gitignored). Copy the `.example` files and fill in
  your own.
- `make test` runs the pytest suite.
- See **README_pipeline.md** for a deeper walk-through of each pipeline stage,
  and **KGBOT_CONTRACT.md** for the artifacts a full build produces.
