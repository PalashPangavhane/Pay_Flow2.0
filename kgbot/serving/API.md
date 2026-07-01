 # kgbot HTTP API

A thin HTTP wrapper around the kgbot chatbot. The web app POSTs a question and
gets the same answer the terminal bot would give — no model, DB, or repo needed
on the web side.

## Run the server (on the machine where the backends live)

The API needs three backends reachable: the shared Nemotron/SGLang LLM endpoint (:8001),
embeddings (:8080), and Postgres (:5433). Start it where those are up:

```bash
cd kgbot
KGBOT_KG_MODE=remote \
KGBOT_SIGNING_KEY=<the signing key> \
KGBOT_API_KEY=<choose-a-shared-secret> \
PYTHONPATH=$PWD python3 -m kgbot.serving.api
# → listening on http://0.0.0.0:8088  (interactive docs at /docs)
```

Interactive, self-documenting API explorer: **http://<host>:8088/docs**.

### Env knobs
| Var | Default | Meaning |
|-----|---------|---------|
| `KGBOT_API_KEY` | random (printed) | shared secret clients must send |
| `KGBOT_API_TIER` | `2` | server max access tier (2 = full; clients can't exceed it) |
| `KGBOT_API_PORT` | `8088` | listen port |
| `KGBOT_API_HOST` | `0.0.0.0` | listen host |
| `KGBOT_API_CORS` | `*` | comma-separated allowed browser origins |
| `KGBOT_API_MAX_SESSIONS` | `2000` | how many conversation memories to keep |
| `KGBOT_CARD_SEARCH` | `lexical` | card-search mode: `lexical` (ts_rank, zero storage — the default), `vector` (cosine/HNSW), or `hybrid` (RRF of both). vector/hybrid are **opt-in**: they need cards embedded via `akg embed --tables …` (row embeddings cost ~14KB/row, so embed only specific small high-value tables). Auto-falls-back to lexical when a KG isn't embedded or the embedder is down |
| `KGBOT_EMBEDDINGS_URL` | `http://127.0.0.1:11434` | embedder (Ollama) for query vectors (used by vector/hybrid card search AND semantic scoping) |
| `KGBOT_EMBEDDINGS_MODEL` | `bge-m3` | embedding model — MUST match the model `akg embed` used |
| `KGBOT_VECTOR_SCOPE` | `1` (on) | for KGs too large to convey in full, rank entities for the prompt by cosine over per-entity vectors (name+desc+dossier, ~38/KG, cached) instead of lexical token-overlap. Set `0` to force lexical. Auto-falls-back to lexical if the embedder is down |

## Endpoints

### `GET /health`  (no auth)
```json
{"ok": true, "model_online": true, "kg_mode": "remote",
 "dbs": ["finance","mydb","mydb","mydb"], "max_tier": 2}
```

### `GET /dbs`  (auth) → `{"dbs": [...]}`

### `POST /chat`  (auth)
Request:
```json
{
  "db": "mydb",        // which knowledge graph (see /dbs)
  "question": "placement rate", // natural-language question (messy is fine)
  "session_id": "user-42",     // optional: same id → follow-up context kept
  "tier": null                 // optional: a LOWER tier than the server max; never higher
}
```
Response:
```json
{
  "answer": "Placement rate ... is 79.4% ...",
  "refused": false,            // true if a guardrail blocked the question
  "reason": "",                // why, when refused
  "shape": "exploration",      // the question type the classifier picked
  "steps": 2,                  // tool calls made
  "db": "mydb",
  "session_id": "user-42"
}
```

## Auth
Send the shared secret either way:
```
X-API-Key: <key>
Authorization: Bearer <key>
```
Missing/wrong key → `401`. Unknown `db` → `404`. Internal failure → `500` (no
stack trace leaked). A guardrail block is **not** an error — it returns `200`
with `refused: true` and a `reason`.

## curl examples
```bash
KEY=your-shared-secret
curl -s localhost:8088/health

curl -s -X POST localhost:8088/chat \
  -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"db":"mydb","question":"how many learners got placed","session_id":"u1"}'

curl -s -X POST localhost:8088/chat \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"db":"finance","question":"infosys budget vs actual"}'
```

## Notes for the web side
- **Latency**: a turn runs an LLM tool loop — expect ~3–30s. Show a spinner; set
  a generous client timeout (≥60s).
- **Stateless or threaded**: pass a stable `session_id` per end-user to keep
  follow-up context ("what about last year?"); omit it for one-off questions.
- **Markdown**: `answer` is GitHub-flavored markdown (tables, bold). Render it
  with a markdown component.
- **Concurrency**: the server handles concurrent requests (sync turns run in a
  threadpool). For heavy load, run several instances behind a load balancer.

## Security
- The key gates everything except `/health`. At tier 2 the answers can include
  PII — **keep the key secret and don't expose the port to the open internet**
  (put it behind your web app's backend or a reverse proxy with TLS). To hand
  out a PII-safe endpoint instead, start the server with `KGBOT_API_TIER=0`.
- Every query still passes the gateway guards (read-only SELECT, per-tier PII
  banning, k-anonymity) — the API cannot bypass them, and a client cannot raise
  its tier above the server max.
