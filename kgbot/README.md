# kgbot

**A serve-time question-answering bot over a knowledge graph built by [adaptive-kg](../README.md).**

`kgbot` takes a natural-language question, routes it (small-talk / SQL / semantic
/ graph), grounds it against a KG schema, generates and runs guarded SQL, and
returns a cited natural-language answer. It enforces a **3-layer trust boundary**
— an input guard, a signed-manifest gateway (PII masking + row/timeout limits +
tier-based access), and an output guard — so answers never leak masked columns.

It runs in two modes:

- **`pseudo`** *(default, zero infra)* — answers against profile-shaped pseudo
  data. No GPU, no database, no remote endpoints needed. Great for trying the
  logic out.
- **`remote`** — connects to a real Postgres KG (the `akg_<db>` schemas produced
  by adaptive-kg) through a least-privilege reader role.

Like adaptive-kg, the LLM is a single config knob — point `[llm].base_url` at any
OpenAI-compatible endpoint (local vLLM/SGLang/Ollama or a hosted API).

---

## Architecture

```
question
   │
   ▼
input guard ──► router (smalltalk│sql│semantic│graph)
   │                │
   │                ▼
   │           context builder ──► text-to-SQL ──► SQL repair/verify
   │                                                   │
   │                                                   ▼
   │                                         ┌──── GATEWAY ────┐
   │                                         │ signed manifest │  ◄── PII mask, row limit,
   │                                         │  guarded query  │      timeout, k-anon, tier
   │                                         └────────┬────────┘
   ▼                                                  ▼
output guard ◄──────────────── answer synthesis ◄── result rows
   │
   ▼
cited natural-language answer
```

- **`kgbot/orchestrator/`** — the turn pipeline: `router`, `context_builder`, `sql_ground`, `tools`, `calc`, `classify`, the `agent_loop`, and `prompts.py` (the system prompts).
- **`kgbot/gateway/`** — the trust boundary: `manifest` (HMAC-signed per-DB policy), `guards`, `proxy` (the guarded query path).
- **`kgbot/orchestrator/fuzzy/`** — advisory `input_guard` / `output_guard` (fail-open).
- **`kgbot/endpoints/`** — backends: `pseudo`, `postgres`, `remote`.
- **`kgbot/guardrail_gen/`** — derive → review → approve a per-DB PII/guardrail policy.
- **`kgbot/serving/api.py`** — FastAPI HTTP API (`/chat`, `/chat/stream`, `/dbs`, `/health`).
- **`kgbot/cot/`** — optional chain-of-thought monitor over flagged turns.

---

## Requirements

- **Python ≥ 3.12**
- For **pseudo mode**: nothing else — just the deps in `requirements.txt`.
- For **remote mode**: a Postgres KG built by adaptive-kg, plus an OpenAI-compatible LLM endpoint.
- *(optional)* an embeddings endpoint (e.g. BGE-M3) for vector/hybrid card search.

```bash
# from a fresh venv (or the adaptive-kg uv env)
pip install -r requirements.txt
```

---

## Configure — `conf/kgbot.toml`

```toml
[llm]
base_url = "http://127.0.0.1:8001/v1"   # any OpenAI-compatible endpoint
api_key  = "not-needed"
model    = "your-model-id"

[kg]
mode = "pseudo"                          # pseudo | remote
# remote_url = "postgresql://kg_reader:<pw>@127.0.0.1:5432/<db>"
dbs  = ["mydb"]

[signing]
key_env = "KGBOT_SIGNING_KEY"            # HMAC key for signing per-DB manifests
```

Most knobs are overridable per-run via env vars (`KGBOT_KG_MODE`,
`KGBOT_LLM_BASE_URL`, `KGBOT_MODEL`, `KGBOT_CARD_SEARCH`, …).

---

## Quickstart (pseudo mode — no DB, no GPU)

```bash
export PYTHONPATH="$PWD"
KGBOT_KG_MODE=pseudo python3 -m kgbot.cli chat mydb
```

Or use the launcher (defaults to remote — override for pseudo):

```bash
KGBOT_KG_MODE=pseudo ./chat.sh mydb
```

Ask a stricter access tier with `CHATBOT_ROLE=low|med|high`.

### Serve the HTTP API

```bash
uvicorn kgbot.serving.api:app --port 8000
# POST /chat  {"db": "mydb", "question": "...", "tier": 1}
# GET  /chat/stream?db=mydb&question=...   (SSE)
# GET  /dbs   GET /health
```

---

## CLI

```bash
python3 -m kgbot.cli <command>
```

| Command | What it does |
|---|---|
| `chat <db>` | Interactive terminal chat against a KG. |
| `query <db> "<question>"` | One-shot question → answer. |
| `onboard <db>` | Print a per-DB feature-readiness report (tunnels, guardrails, k-anon). |
| `guardrails <derive\|review\|approve> <db>` | Build/sign the per-DB PII + access policy. |
| `troubleshoot <db>` | Run a diagnostic battery of prompts. |
| `features` | Show enabled add-on features (cache, memory, agent, context). |
| `doctor` | Environment / connectivity checks. |

---

## The trust boundary (remote mode)

Real-data safety is enforced in **Postgres**, not just app code:

- `sql/roles.sql` creates a least-privilege `kg_reader` role that can read the
  `akg_<db>` KG schemas but is **denied** the `kg_pii` vault — the DB rejects any
  attempt to read masked source values.
- Each DB carries an **HMAC-signed manifest** (`kgbot/guardrails/<db>.yaml`,
  generated via `kgbot guardrails derive/review/approve`) declaring banned
  columns, PII tiers, row limits, and k-anonymity. The gateway refuses to serve a
  DB whose manifest signature doesn't verify.

> **Note:** this repo ships the engine code and pseudo-mode only. No real signed
> manifests, no production data, and no environment secrets are included —
> generate your own guardrails and supply your own `KGBOT_SIGNING_KEY` + DSNs.

---

## Tests

```bash
python3 -m pytest tests/ -q
```

The suite uses synthetic fixtures and fake gateways/LLMs — no live DB or model
required.

---

## Notes

- `conf/kgbot.toml`, `.env`, and the signed manifests hold all environment
  specifics; nothing sensitive is committed.
- See **COMMANDS.md** for a command cheat-sheet and `serving/API.md` for the HTTP
  API contract.
