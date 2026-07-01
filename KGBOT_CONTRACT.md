# Adaptive-KG ⇄ kgbot contract

This document is the **handoff contract** between adaptive-kg (KG factory) and
kgbot (guarded storefront). The kgbot developer reads this; we promise not to
break it without a version bump.

The contract is **data only** — no Python imports cross the boundary. Both
sides depend on (a) on-disk artifacts adaptive-kg produces and (b) the
materialized Postgres schema with a stable naming convention.

---

## 1. One-shot command (the happy path)

For any registered DB `<name>`:

```bash
akg build <name>
```

Runs the full sequence:
```
validate → materialize → age-sync → (optional: validate-reference)
```

After `akg build` exits cleanly, every kgbot tunnel listed below is ready
to serve real data for that DB.

Per-phase commands remain available for debugging:
- `akg validate <name>` — deterministic gate
- `akg materialize <name>` — entity/edge/card tables + kg.build_runs row
- `akg age-sync <name>` — AGE graph + vertices + edges
- `akg validate-reference <name>` — vs hand-built reference (optional)

---

## 2. Artifacts adaptive-kg produces (the contract surface)

### 2.1 Per-DB ontology files
Location: `<AKG_ROOT>/ontologies/<name>/`

| File | Role | Stability |
|---|---|---|
| `profile.json` | Schema + PII flags + null_frac + value samples | **Schema is stable** — kgbot reads this for guardrails |
| `ontology.yaml` | Engineer-approved KG schema (entities + edges) | Read-only — humans edit via `akg review` |
| `ontology.original.yaml` | AI's pre-review draft | Audit trail; do not depend on |
| `review_overrides.yaml` | HITL decisions | Audit trail; do not depend on |
| `passes/*.json` + `passes/*.trace.md` | Per-pass artifacts + reasoning traces | Audit; do not depend on |

**Key contract: `profile.json` shape.** kgbot's `Profile.from_json()` reads:
```json
{
  "db_name":       "<string>",
  "source_schema": "<string>",
  "n_tables":      <int>,
  "tables": [
    { "name":      "<schema>.<table>",
      "schema":    "<schema>",
      "table":     "<table>",
      "row_count": <int>,
      "columns":   [
        { "name":          "<column>",
          "type":          "<sql_type>",
          "nullable":      <bool>,
          "null_frac":     <float | null>,
          "is_pk":         <bool>,
          "fk":            <object | null>,
          "sample_values": [<any>, ...],
          "pii":           <object | null>
        }, ...
      ]
    }, ...
  ]
}
```
Any field documented here is part of the contract. Extra fields may appear
freely — kgbot's loader ignores them.

### 2.2 Per-DB Postgres schema
Database: configurable via `kg_target.mode` in `conf/adaptive.toml`. Default: same cluster as source.

**Schema naming convention** (HARD CONTRACT):
```
akg_<name>         # the KG schema for DB `<name>`
akg_src_<name>     # postgres_fdw import area for the source tables (internal)
```

kgbot's `PostgresEndpoints` hardcodes this. Don't change it.

---

## 3. The five tunnels

Each row gives the exact query pattern kgbot uses (verified working against
`akg_magicbus_v72` post-`akg build`).

### T1 — SQL (entity_*/edge_* tables)
**Backed by**: `akg_<name>.entity_*` + `akg_<name>.edge_*`

```sql
SET search_path TO akg_<name>, public;
SET TRANSACTION READ ONLY;
-- arbitrary read-only SELECT against entity_*/edge_*
SELECT count(*) FROM entity_person;
SELECT * FROM edge_person_enrolled_in_batch LIMIT 10;
```

**Entity table columns** (guaranteed):
- `uid` (text) — globally unique vertex id, derived from `sha256(label || pk)`
- `label` (text) — entity name (e.g. "Person")
- `source_pk` (text) — original PK from the source table
- Plus any non-PII source columns (specifics in `profile.json`)

**Edge table columns** (guaranteed):
- `from_uid` (text) — uid of from-entity
- `to_uid` (text) — uid of to-entity
- `label` (text) — the UPPER_SNAKE edge name (e.g. "ENROLLED_IN")

**Edge table naming**:
- Format: `edge_<from_snake>_<verb_snake>_<to_snake>`
- Example: `Edge(name=ENROLLED_IN, from=Person, to=Batch)` → `edge_person_enrolled_in_batch`
- Collisions (same triple via different via_tables) suffixed `_2`, `_3`, ...
- Snake-case collapses double underscores so `ENROLLED_IN` → `enrolled_in`, not `enrolled__in`

### T2 — Semantic (lexical / vector over card_* tables)
**Backed by**: `akg_<name>.card_*`

```sql
SELECT uid, label, text,
       ts_rank(to_tsvector('english', text),
               plainto_tsquery('english', $query)) AS rank
  FROM akg_<name>.card_person
 WHERE to_tsvector('english', text) @@ plainto_tsquery('english', $query)
 ORDER BY rank DESC
 LIMIT $k;
```

**Card table columns** (guaranteed):
- `uid` (text) — matches the entity's uid
- `label` (text) — entity name
- `text` (text) — engineer-templated natural-language card with PII redacted

**PII redaction**: card text substitutes `<redacted>` for any PII column
declared in `ontology.yaml`'s `pii_columns`. kgbot can also re-apply its own
pattern-based redaction on the way out (defense in depth).

### T3 — Graph (Apache AGE Cypher)
**Backed by**: AGE graph named `<name>` in the same DB

```sql
LOAD 'age';
SET search_path = ag_catalog, "$user", public;

SELECT * FROM cypher('<name>', $$
  MATCH (p:Person)-[:ENROLLED_IN]->(b:Batch)
  WHERE p.uid = $1
  RETURN b.uid, b.label
$$) AS (uid agtype, label agtype);
```

**Graph naming**: graph name = registered DB name = `<name>`.

**Label conventions**:
- Vertex labels: PascalCase entity name (e.g. `Person`, `BatchAssessment`)
- Edge labels: UPPER_SNAKE edge name (e.g. `ENROLLED_IN`, `BELONGS_TO`)

**Vertex properties** (every vertex has):
- `uid` — string, matches `entity_<label>.uid`
- `label` — string, the entity name (redundant with label but explicit)

**Edge properties**:
- `via_table` — the source table the edge was joined through (e.g. `edge_person_enrolled_in_batch`)

**Cross-tunnel lookups**: a vertex's `uid` is the same value as the SQL
tunnel's `entity_*.uid` and the semantic tunnel's `card_*.uid` — so kgbot
can join across T1/T2/T3 on `uid` without translation.

### T4 — Metadata (no rows)
**Backed by**: `information_schema` queries against `akg_<name>`

```sql
-- entities
SELECT replace(table_name, 'entity_', '') AS entity
  FROM information_schema.tables
 WHERE table_schema = 'akg_<name>' AND table_name LIKE 'entity_%'
 ORDER BY 1;

-- edges
SELECT replace(table_name, 'edge_', '') AS edge
  FROM information_schema.tables
 WHERE table_schema = 'akg_<name>' AND table_name LIKE 'edge_%'
 ORDER BY 1;
```

### T5 — Freshness (build watermark)
**Backed by**: `kg.build_runs`

```sql
SELECT max(finished_at) AS as_of
  FROM kg.build_runs
 WHERE status = 'ok'
   AND loader = 'akg_materialize'
   AND (notes->>'db') = '<name>';
```

Or scoped to "any successful build of any DB":
```sql
SELECT max(finished_at) FROM kg.build_runs WHERE status = 'ok';
```

**`kg.build_runs` schema** (guaranteed columns kgbot may read):
- `id`           (bigint) — pkey
- `phase`        (text)   — `'build'` for materialize runs
- `loader`       (text)   — `'akg_materialize'` for our writes
- `rows_written` (bigint) — sum of materialized entity + edge rows
- `started_at`   (timestamptz)
- `finished_at`  (timestamptz)
- `status`       (text)   — `'ok'` or `'error'`
- `error`        (text | null)
- `notes`        (jsonb)  — `{db, target_schema, entity_count, edge_count, statements_run}`

The table is `CREATE TABLE IF NOT EXISTS` on first write, so a fresh
cluster doesn't need any setup.

---

## 4. RBAC / least-privilege (kgbot's responsibility)

adaptive-kg writes as the cluster owner. For production, kgbot should
connect as a dedicated read-only role per its [sql/roles.sql](../kgbot/sql/roles.sql):

```sql
GRANT USAGE ON SCHEMA akg_<name> TO kg_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA akg_<name> TO kg_reader;
ALTER DEFAULT PRIVILEGES IN SCHEMA akg_<name>
  GRANT SELECT ON TABLES TO kg_reader;
```

We do NOT provision this role automatically — kgbot owns the security
posture per its threat model.

---

## 5. Versioning policy

Breaking changes to anything in §2-§3 (the artifact shapes + query patterns)
require:
1. A note in this file's CHANGELOG section (below)
2. A `kgbot.config` `min_adaptive_kg_version` bump kgbot can check
3. A migration path from the previous shape

Adding new fields, new tables, or new tunnels is non-breaking.

---

## 6. What kgbot is NOT promised

- Specific entity counts, edge counts, or coverage metrics (varies per DB and per LLM-tuning iteration)
- Specific verb names for edges (engineer-controlled via `akg review`)
- Deterministic LLM output (we use temperature > 0 in some passes)
- Schema-level RBAC (kgbot owns this)
- Real-time updates — the KG is rebuilt per `akg build`, not streamed

---

## 7. Operating notes

### Re-running on the same DB
`akg build <name>` is idempotent at the SQL layer (DROP IF EXISTS / CREATE).
But the AGE graph must be dropped first before a re-sync (AGE has no unique
constraint on vertex uids, so re-runs would double the rows):

```sql
SELECT ag_catalog.drop_graph('<name>', true);
```

This will be wired into `akg age-sync --rebuild` in a future iteration.

### Adding a new DB
1. `akg register <name> <dsn>` — register source DB
2. `akg snapshot <name>` — if source is MySQL, copy to local PG mirror
3. `akg discover <name>` — produce `profile.json`
4. `akg propose <name> [--gold-set ...]` — multi-pass LLM ontology design
5. `akg review <name>` — engineer reviews + signs off
6. `akg build <name>` — validate + materialize + age-sync = all tunnels live
7. Update kgbot's `[kg].dbs` list to include `<name>` — kgbot now serves it

### When tunnels fail
- T1 SQL — check `akg validate <name>` output; usually a missing PK or orphan edge
- T2 Semantic — confirm `card_*` tables exist and have rows
- T3 Graph — confirm AGE graph exists: `SELECT name FROM ag_catalog.ag_graph`
- T4 Metadata — should never fail if T1 succeeds
- T5 Freshness — kg.build_runs is best-effort; `Watermark(built_at=None)` if missing

---

## CHANGELOG

- **2026-06-02** — kgbot now reads `ontology.yaml` (optional) and threads
  LLM-authored entity + edge descriptions into the text-to-SQL `schema_doc`.
  Closes the failure mode where the model wrote `SUM(attendance)` / `AVG(attendance)`
  on a text-categorical column despite `value-hints` showing
  `[Present, Absent]` — the ontology description now adds the explicit
  guidance "use `COUNT(*) FILTER (WHERE attendance = 'Present')`, not
  SUM/AVG". Non-breaking — when `ontology.yaml` is missing kgbot's behavior
  is unchanged (no version bump per §5). New optional reads:
    - `ontologies/<db>/ontology.yaml` — entities[].description, entities[].card_template,
      entities[].natural_keys, edges[].description, edges[].from_column,
      edges[].to_column. All fields gracefully default to empty.
  See `kgbot/kgbot/ontology_loader.py` for the parser (control-char strip,
  500-char length cap) and `kgbot/kgbot/endpoints/base.py` for the
  `Profile.entity_meta` / `Profile.edge_meta` extension.

- **2026-05-31** — Initial version. T1/T2/T4/T5 verified working with the legacy
  Magic Bus build (40 entities, 46 edges). T3 AGE sync wired with TEMP lookup
  table for O(N) edge inserts.
