"""PostgresEndpoints — the REAL backend.

Talks directly to a Postgres KG (your friend's whitelisted server, or a local
one). Implements every tunnel against live data:
  * query_sql      -> read-only execution in schema akg_<db>
  * search_semantic-> lexical ts_rank over <schema>.card_*  (pgvector if present)
  * get_metadata   -> entity_* tables in the schema
  * get_freshness  -> kg.build_runs watermark (best effort)
  * get_schema_profile -> from the adaptive-kg profile.json (rich PII flags),
                          which your friend's pipeline already produces.

Tomorrow's swap is one config line: [kg].mode="remote" + remote_url=<their DSN>.
psycopg is imported lazily so kgbot has no hard dependency in pseudo mode.
"""

from __future__ import annotations

import json
from pathlib import Path

from kgbot.endpoints.base import Card, Catalog, Profile, Result, Subgraph, Watermark


def _enrich_with_ontology(profile: Profile, ontology_path: Path) -> None:
    """Attach ontology.yaml entity + edge descriptions to a Profile in place.
    Best-effort — silent no-op if the file is missing or malformed."""
    try:
        from kgbot.ontology_loader import load as _ont_load, load_graph_paths as _ont_paths
        entity_meta, edge_meta = _ont_load(ontology_path)
        profile.entity_meta = entity_meta
        profile.edge_meta = edge_meta
        profile.graph_paths = _ont_paths(ontology_path)
    except Exception:
        # ontology enrichment is opt-in; never fail the endpoint over it
        pass


class PostgresEndpoints:
    def __init__(self, dsn: str, ontologies_root: str = "", schema_for=None,
                 statement_timeout_ms: int = 30000):
        self.dsn = dsn
        self.root = Path(ontologies_root) if ontologies_root else None
        self._schema_for = schema_for or (lambda db: f"akg_{db}")
        self.timeout_ms = statement_timeout_ms

    # --- connection ------------------------------------------------------
    def _conn(self):
        import psycopg
        return psycopg.connect(self.dsn, connect_timeout=8, autocommit=True)

    def schema(self, db: str) -> str:
        return self._schema_for(db)

    # --- profile (for guardrail generation) -----------------------------
    def get_schema_profile(self, db: str) -> Profile:
        """Prefer the adaptive-kg profile.json (rich PII flags). Fall back to a
        minimal live introspection if it isn't available. When ontology.yaml
        is alongside profile.json, enrich the Profile with entity + edge
        descriptions for the schema_doc renderer (prevents AVG/SUM-on-text
        failures by surfacing the LLM-authored semantic guidance)."""
        if self.root:
            p = self.root / db / "profile.json"
            if p.exists():
                prof = Profile.from_json(json.loads(p.read_text()))
                _enrich_with_ontology(prof, self.root / db / "ontology.yaml")
                return prof
        return self._introspect_profile(db)

    def _introspect_profile(self, db: str) -> Profile:
        sch = self.schema(db)
        with self._conn() as c:
            rows = c.execute(
                """SELECT table_name, column_name, data_type
                   FROM information_schema.columns WHERE table_schema=%s
                   ORDER BY table_name, ordinal_position""", (sch,)).fetchall()
        tables: dict[str, list] = {}
        for t, col, typ in rows:
            tables.setdefault(t, []).append({"name": col, "type": typ})
        return Profile.from_json({
            "db_name": db, "source_schema": sch, "n_tables": len(tables),
            "tables": [{"name": f"{sch}.{t}", "schema": sch, "table": t, "columns": cols}
                       for t, cols in tables.items()],
        })

    # --- capabilities ----------------------------------------------------
    def capabilities(self, db: str) -> dict:
        sch = self.schema(db)
        with self._conn() as c:
            exts = {r[0] for r in c.execute("SELECT extname FROM pg_extension").fetchall()}
            has_card = bool(c.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_schema=%s AND table_name LIKE 'card_%%' LIMIT 1",
                (sch,)).fetchone())
            has_entity = bool(c.execute(
                "SELECT 1 FROM information_schema.tables WHERE table_schema=%s AND table_name LIKE 'entity_%%' LIMIT 1",
                (sch,)).fetchone())
        return {"backend": "postgres", "schema": sch, "sql": has_entity,
                "lexical": has_card, "vector": "vector" in exts, "graph": "age" in exts}

    # --- T1 query --------------------------------------------------------
    def query_sql(self, db: str, sql: str) -> Result:
        sch = self.schema(db)
        try:
            with self._conn() as c:
                cur = c.cursor()
                cur.execute(f"SET search_path TO {sch}, public")
                cur.execute(f"SET statement_timeout = {self.timeout_ms}")
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(sql)
                cols = [d.name for d in cur.description] if cur.description else []
                rows = cur.fetchall() if cur.description else []
            return Result(columns=cols, rows=[tuple(r) for r in rows], elapsed_ms=0)
        except Exception as e:
            # bad LLM SQL / missing table -> graceful refusal, never crash the chat
            return Result(refused=True, refused_kind="execution",
                          reason=f"query could not run: {str(e).splitlines()[0][:120]}")

    # --- T2 card search: lexical / vector / hybrid ----------------------
    # The query-side mode is chosen by the gateway (KGBOT_CARD_SEARCH); this
    # endpoint provides all three and degrades gracefully — vector/hybrid fall
    # back to lexical whenever a KG has no `embedding` column (not yet embedded)
    # or no query vector was supplied (embedder down).

    def _card_tables(self, c, sch: str, max_rows: int | None = None) -> list[str]:
        names = [r[0] for r in c.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema=%s AND table_name LIKE 'card_%%'",
            (sch,)).fetchall()]
        if max_rows is None or not names:
            return names
        # Skip huge per-ROW fact-card tables (e.g. card_attendance ~12M) for lexical
        # ts_rank: a common-word match there scans millions of rows. Named-instance
        # lookups want DIMENSION cards (center, funder, course…), which are small.
        # reltuples is a fast planner estimate; keep tables with unknown stats (<=0).
        est = {r[0]: r[1] for r in c.execute(
            "SELECT relname, reltuples::bigint FROM pg_class k JOIN pg_namespace ns "
            "ON ns.oid=k.relnamespace WHERE ns.nspname=%s AND relname = ANY(%s)",
            (sch, names)).fetchall()}
        return [t for t in names if not (est.get(t, 0) > max_rows)]

    def _tier_cols(self, c, sch: str, sample: str, tier: int) -> tuple[str, str]:
        """Per-tier MASKED display columns (text_t{tier}/label_t{tier} from
        `akg remask`); fall back to base text/label. tier 0 = base (public)."""
        suffix = "" if tier <= 0 else f"_t{tier}"
        if suffix and c.execute(
                "SELECT 1 FROM information_schema.columns WHERE table_schema=%s "
                "AND table_name=%s AND column_name=%s LIMIT 1",
                (sch, sample, f"text{suffix}")).fetchone():
            return f"text{suffix}", f"label{suffix}"
        return "text", "label"

    def _has_embedding(self, c, sch: str, sample: str) -> bool:
        return bool(c.execute(
            "SELECT 1 FROM information_schema.columns WHERE table_schema=%s "
            "AND table_name=%s AND column_name='embedding' LIMIT 1",
            (sch, sample)).fetchone())

    def search_semantic(self, db: str, text: str, k: int = 8, *, tier: int = 1) -> list[Card]:
        """Lexical ts_rank over card_* (the original T2 path)."""
        sch = self.schema(db)
        with self._conn() as c:
            # Card search is a best-effort context lookup. On a fresh, throwaway
            # connection, cap it so a common-word query that matches millions of
            # rows in a huge per-row card table (e.g. card_attendance ~12M) can
            # never stall the turn — the caller treats a timeout as "no cards".
            c.execute("SET statement_timeout = '3s'")
            cards = self._card_tables(c, sch, max_rows=250_000)
            if not cards:
                return []
            tcol, lcol = self._tier_cols(c, sch, cards[0], tier)
            union = " UNION ALL ".join(
                f"""SELECT uid, "{lcol}" AS label, "{tcol}" AS text,
                        ts_rank(to_tsvector('english', "{tcol}"), plainto_tsquery('english', %s)) AS rank
                    FROM {sch}."{t}"
                    WHERE to_tsvector('english', "{tcol}") @@ plainto_tsquery('english', %s)"""
                for t in cards)
            params: list = []
            for _ in cards:
                params += [text, text]
            q = f"SELECT uid, label, text, rank FROM ({union}) _u ORDER BY rank DESC LIMIT %s"
            rows = c.execute(q, params + [k]).fetchall()
        return [Card(db=db, uid=r[0], label=r[1], text=r[2], rank=float(r[3])) for r in rows]

    def search_vector(self, db: str, query_vec: str, k: int = 8, *, tier: int = 1) -> list[Card]:
        """Cosine ANN over the per-row `embedding` column (HNSW index per card
        table). `query_vec` is a pgvector text literal. Ranking runs on the base
        `embedding` (built from the most-masked text = the public floor) so it
        never ranks on content above the caller's tier; DISPLAY still uses the
        per-tier text. Returns [] if no KG embeddings exist (caller falls back)."""
        sch = self.schema(db)
        with self._conn() as c:
            cards = self._card_tables(c, sch)
            if not cards or not self._has_embedding(c, sch, cards[0]):
                return []
            tcol, lcol = self._tier_cols(c, sch, cards[0], tier)
            # per-table ORDER BY ... LIMIT k lets each table's HNSW index serve it
            union = " UNION ALL ".join(
                f"""(SELECT uid, "{lcol}" AS label, "{tcol}" AS text,
                         (embedding <=> %s::vector) AS dist
                     FROM {sch}."{t}" WHERE embedding IS NOT NULL
                     ORDER BY embedding <=> %s::vector LIMIT %s)"""
                for t in cards)
            params: list = []
            for _ in cards:
                params += [query_vec, query_vec, k]
            q = f"SELECT uid, label, text, dist FROM ({union}) _u ORDER BY dist ASC LIMIT %s"
            rows = c.execute(q, params + [k]).fetchall()
        # cosine distance -> similarity, so "higher rank = better" holds for all modes
        return [Card(db=db, uid=r[0], label=r[1], text=r[2], rank=1.0 - float(r[3])) for r in rows]

    def search_cards(self, db: str, text: str, query_vec: str | None, k: int = 8,
                     *, tier: int = 1, mode: str = "hybrid") -> list[Card]:
        """Dispatch by mode with graceful fallback. hybrid fuses lexical + vector
        via Reciprocal Rank Fusion (RRF) — robust, parameter-light, and needs no
        score normalization between the two very different scoring scales."""
        if mode == "lexical" or not query_vec:
            return self.search_semantic(db, text, k, tier=tier)
        if mode == "vector":
            vec = self.search_vector(db, query_vec, k, tier=tier)
            return vec if vec else self.search_semantic(db, text, k, tier=tier)
        # hybrid: pull a wider candidate pool from each, then fuse
        cand = max(k * 4, 20)
        vec = self.search_vector(db, query_vec, cand, tier=tier)
        if not vec:                                   # KG not embedded → lexical
            return self.search_semantic(db, text, k, tier=tier)
        lex = self.search_semantic(db, text, cand, tier=tier)
        RRF_K = 60
        scored: dict[str, tuple[float, Card]] = {}
        for rank, card in enumerate(lex):
            s, c0 = scored.get(card.uid, (0.0, card))
            scored[card.uid] = (s + 1.0 / (RRF_K + rank), c0)
        for rank, card in enumerate(vec):
            s, c0 = scored.get(card.uid, (0.0, card))
            scored[card.uid] = (s + 1.0 / (RRF_K + rank), c0)
        ranked = sorted(scored.values(), key=lambda sc: sc[0], reverse=True)[:k]
        return [Card(db=db, uid=c0.uid, label=c0.label, text=c0.text, rank=s)
                for s, c0 in ranked]

    # --- T3 graph (AGE Cypher; graph name = db name per the contract) ---
    def traverse_graph(self, db: str, start_uid: str, pattern: str, max_hops: int = 2, k: int = 25) -> Subgraph:
        import re
        # uid is a sha256 hex; reject anything else so it can't break out of the literal
        if not re.fullmatch(r"[A-Za-z0-9_]+", start_uid or ""):
            return Subgraph()
        cy = (f"MATCH (a {{uid: '{start_uid}'}})-[r]->(b) "
              f"RETURN b.uid, b.label, type(r) LIMIT {int(k)}")
        try:
            with self._conn() as c:
                c.execute("LOAD 'age'")
                c.execute('SET search_path = ag_catalog, "$user", public')
                rows = c.execute(
                    f"SELECT * FROM cypher('{db}', $$ {cy} $$) AS (uid agtype, label agtype, rel agtype)"
                ).fetchall()
        except Exception:
            return Subgraph()

        def _clean(v):
            return str(v).strip('"') if v is not None else None

        nodes = [{"uid": _clean(r[0]), "label": _clean(r[1])} for r in rows]
        edges = [{"type": _clean(r[2]), "to": _clean(r[0])} for r in rows]
        return Subgraph(nodes=nodes, edges=edges)

    # --- T4 metadata / T5 freshness -------------------------------------
    def column_catalog(self, db: str) -> dict:
        sch = self.schema(db)
        out: dict = {}
        with self._conn() as c:
            rows = c.execute(
                """SELECT table_name, column_name FROM information_schema.columns
                   WHERE table_schema=%s AND (table_name LIKE 'entity_%%'
                         OR table_name LIKE 'edge_%%' OR table_name LIKE 'summary_%%')
                   ORDER BY table_name, ordinal_position""", (sch,)).fetchall()
        for t, col in rows:
            out.setdefault(t, []).append(col)
        return out

    def array_columns(self, db: str) -> dict:
        """{table_name: {column: 'int[]'}} for ARRAY-typed columns. Lets the schema
        doc flag denormalized array FKs (e.g. a trainer.center_id that is int[]) so
        the model matches with `= ANY(col)` instead of a scalar `=` that errors with
        'operator does not exist'. Purely structural — keyed off the column TYPE, no
        column-name or domain knowledge, so it generalizes to any DB."""
        sch = self.schema(db)
        _pretty = {"int4": "int", "int8": "bigint", "int2": "smallint",
                   "text": "text", "varchar": "text", "numeric": "numeric",
                   "float8": "float", "bool": "bool", "uuid": "uuid"}
        out: dict = {}
        try:
            with self._conn() as c:
                rows = c.execute(
                    """SELECT table_name, column_name, udt_name
                       FROM information_schema.columns
                       WHERE table_schema=%s AND data_type='ARRAY'
                         AND (table_name LIKE 'entity_%%' OR table_name LIKE 'edge_%%'
                              OR table_name LIKE 'summary_%%')""", (sch,)).fetchall()
            for t, col, udt in rows:
                elem = (udt or "").lstrip("_")     # int4[] -> udt_name '_int4'
                out.setdefault(t, {})[col] = f"{_pretty.get(elem, elem or 'elem')}[]"
        except Exception:
            pass     # array detection is best-effort; degrade to no annotation
        return out

    def column_samples(self, db: str) -> dict:
        """{table_name: {column: 'v1, v2, …'}} of sampled distinct values from
        the `column_vec` table (built by `akg embed-columns`). Lets the schema
        doc show real example values so the model writes correct filters. Empty
        when the KG hasn't been column-embedded — callers degrade gracefully."""
        sch = self.schema(db)
        out: dict = {}
        try:
            with self._conn() as c:
                rows = c.execute(
                    f'SELECT table_name, column_name, sample_values '
                    f'FROM "{sch}".column_vec WHERE sample_values <> %s', ("",)).fetchall()
            for t, col, sv in rows:
                out.setdefault(t, {})[col] = sv
        except Exception:
            pass     # no column_vec table → no samples (graceful)
        return out

    def search_columns_by_value(self, db: str, query_vec: str, k: int = 3,
                                max_dist: float = 0.62) -> list[str]:
        """VALUE-BASED scoping: distinct entity_* tables whose SAMPLED column
        VALUES are semantically nearest the query — i.e. WHERE a literal the user
        named (a place, a person, a code) actually lives. Searches the `column_vec`
        embeddings (built by `akg embed-columns`); `query_vec` is a pgvector text
        literal. Best-match tables first, capped at `k`, only within `max_dist`
        (cosine distance). Empty when the KG isn't column-embedded or the embedder
        is down — callers degrade to entity-only scoping."""
        sch = self.schema(db)
        out: list[str] = []
        try:
            with self._conn() as c:
                rows = c.execute(
                    f'SELECT table_name, (embedding <=> %s::vector) AS dist '
                    f'FROM "{sch}".column_vec WHERE sample_values <> %s '
                    f'ORDER BY embedding <=> %s::vector LIMIT %s',
                    (query_vec, "", query_vec, k * 4)).fetchall()
            seen: set = set()
            for t, dist in rows:
                if (dist is not None and dist <= max_dist
                        and t.startswith("entity_") and t not in seen):
                    seen.add(t)
                    out.append(t)
                if len(out) >= k:
                    break
        except Exception:
            pass     # no column_vec / pgvector → no value seeds (graceful)
        return out

    def get_skills(self, db: str) -> str:
        """The DATA-AGNOSTIC domain brief (skills.md) authored during KG making —
        tells the chatbot what kind of data this is + how to frame answers for
        its audience. Empty string if absent."""
        if self.root:
            f = self.root / db / "skills.md"
            if f.exists():
                try:
                    return f.read_text()
                except Exception:
                    return ""
        return ""

    def get_code_glossary(self, db: str) -> dict:
        """The APPROVED code glossary (code_glossary.yaml) — decodes coded column
        values to human labels (SR → South Region) so answers show meaning, not
        bare codes. Returns {"Entity.column": {code: {label, confidence, basis}}}.
        Only the reviewed/approved file is read (NOT the .draft) — an unreviewed
        decode must never reach users. Empty dict if absent."""
        if not self.root:
            return {}
        f = self.root / db / "code_glossary.yaml"
        if not f.exists():
            return {}
        try:
            import yaml
            doc = yaml.safe_load(f.read_text()) or {}
            return doc.get("glossary", {}) if isinstance(doc, dict) else {}
        except Exception:
            return {}

    def get_table_rows(self, db: str) -> dict:
        """{table_name: approx_row_count} for the db's KG schema — from
        pg_class.reltuples (planner estimate refreshed by the post-build
        ANALYZE), so it's one instant catalog query. Cached per db."""
        cache = getattr(self, "_rows_cache", None)
        if cache is None:
            cache = self._rows_cache = {}
        if db in cache:
            return cache[db]
        sch = self.schema(db)
        out: dict = {}
        try:
            with self._conn() as c:
                for name, n in c.execute(
                        "SELECT c.relname, GREATEST(c.reltuples, 0)::bigint "
                        "FROM pg_class c JOIN pg_namespace ns ON ns.oid = c.relnamespace "
                        "WHERE ns.nspname = %s AND c.relkind = 'r'", (sch,)).fetchall():
                    out[name] = int(n)
        except Exception:
            out = {}
        cache[db] = out
        return out

    def get_sparse_columns(self, db: str, threshold: float = 0.5) -> dict:
        """{table: {col: null_frac}} for columns that are mostly NULL (>=
        threshold), from pg_stats (refreshed by the post-build ANALYZE). The
        schema doc annotates these so the model avoids aggregating an almost-
        empty column (e.g. a sparse totalbudget vs a fully-populated one)."""
        cache = getattr(self, "_sparse_cache", None)
        if cache is None:
            cache = self._sparse_cache = {}
        if db in cache:
            return cache[db]
        sch = self.schema(db)
        out: dict = {}
        try:
            with self._conn() as c:
                for tbl, col, nf in c.execute(
                        "SELECT tablename, attname, null_frac FROM pg_stats "
                        "WHERE schemaname = %s AND null_frac >= %s", (sch, threshold)).fetchall():
                    out.setdefault(tbl, {})[col] = float(nf)
        except Exception:
            out = {}
        cache[db] = out
        return out

    def get_metadata(self, db: str) -> Catalog:
        sch = self.schema(db)
        with self._conn() as c:
            ents = [r[0].replace("entity_", "") for r in c.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=%s AND table_name LIKE 'entity_%%' ORDER BY table_name",
                (sch,)).fetchall()]
            edges = [r[0].replace("edge_", "") for r in c.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema=%s AND table_name LIKE 'edge_%%' ORDER BY table_name",
                (sch,)).fetchall()]
        return Catalog(db=db, entities=ents, edges=edges)

    def get_freshness(self, db: str) -> Watermark:
        try:
            with self._conn() as c:
                # Per-DB watermark: build_runs is cluster-wide, so without the
                # notes->>'db' filter a finance answer shows the the source DB build
                # time (whichever KG built last). Fall back to the cluster max
                # for runs recorded before notes carried the db name.
                r = c.execute(
                    "SELECT max(finished_at)::text FROM kg.build_runs "
                    "WHERE status='ok' AND notes->>'db' = %s", (db,)).fetchone()
                if not (r and r[0]):
                    r = c.execute("SELECT max(finished_at)::text FROM kg.build_runs "
                                  "WHERE status='ok'").fetchone()
            return Watermark(built_at=r[0] if r and r[0] else None)
        except Exception:
            return Watermark(built_at=None)
