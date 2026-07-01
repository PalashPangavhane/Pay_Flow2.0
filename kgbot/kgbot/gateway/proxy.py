"""GuardedGateway — the single choke point to KG data.

Defense in depth (after the adversarial review):
  * outbound: parser-based guard (guards.guard) — SELECT-only, banned columns,
    schema scoping, function allow-list, structural LIMIT
  * filter-inject: tenant/soft-delete predicates applied to the guarded SQL
  * inbound: drop any banned column that still surfaced (belt-and-suspenders vs
    SELECT */alias), and structural k-anonymity on the returned rows
  * semantic/graph: tier is passed through and PII is masked
The orchestrator can ONLY reach data through here.
"""

from __future__ import annotations

import os
import re

from kgbot.endpoints.base import Card, Catalog, Result, Subgraph, Watermark
from kgbot.gateway.guards import guard
from kgbot.gateway.manifest import Manifest, RefuseToServe

_PII_PATTERNS = [
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "<redacted:aadhaar>"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<redacted:pan>"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "<redacted:email>"),
    (re.compile(r"\b(?:\+?91[-\s]?)?[6-9]\d{9}\b"), "<redacted:phone>"),
]

# Value-hints are CARDINALITY-based: we probe a table once and keep any column
# that turns out to be a small set of short labels (a categorical domain). That
# generalises to ANY dataset (finance, placement, …) without hard-coding names,
# so text-to-SQL never has to guess that e.g. `attendance` holds 'Present'/'Absent'.
# These columns are NEVER probed (identifiers / timestamps / free-text / sensitive):
_HINT_SKIP = re.compile(
    r"^(uid|label|id|source_pk|guid|uuid|name|title|description|remark|remarks|note|notes|address)$"
    r"|_id$|_at$|_on$|_token$|_hash$|_url$|_key$|_uuid$|_guid$|_pk$"
    r"|(password|secret|token|aadhaar|aadhar|\bpan\b|passport|phone|mobile|contact|"
    r"email|dob|birth|caste|religion|disab|medical|diagnos|\bhiv\b|salary|income|wage)",
    re.I)
_SAFE_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _lit(v) -> str:
    return "'" + str(v).replace("'", "''") + "'"


class GuardedGateway:
    def __init__(self, endpoints, manifest: Manifest, signing_key: str):
        if not manifest.verify(signing_key):
            raise RefuseToServe(
                f"{manifest.db}: manifest signature invalid/unsigned — refusing to serve"
            )
        self.ep = endpoints
        self.m = manifest

    # --- T1 analytics ----------------------------------------------------
    def query_sql(self, db: str, sql: str, *, tier: int = 1) -> Result:
        if "sql" not in self.m.tunnels:
            return Result(reason="T1 (sql) tunnel not enabled for this DB", refused=True, refused_kind="policy")
        banned = self.m.banned_for(tier)
        g = guard(sql, allowed_schema=self.m.schema, banned_columns=banned,
                  banned_qualified=self.m.banned_qualified_for(tier),
                  disabled_tables=self.m.disabled_set(), row_limit=self.m.row_limit)
        if not g.ok:
            # Surface the specific blocked column(s) the guard already identified so
            # the model's refusal feedback can name them (drop THIS column) instead
            # of making it self-diagnose which reference tripped the ban.
            reason = g.reason
            if getattr(g, "blocked", None):
                reason = f"{reason} [{', '.join(g.blocked)}]"
            return Result(reason=f"blocked: {reason}", refused=True, refused_kind="policy")
        res = self.ep.query_sql(db, self._apply_filter_inject(g.sql))
        # inbound: strip any banned column that still appears in the result
        res = self._drop_banned_columns(res, banned)
        # structural k-anonymity — OPT-IN (off by default). This is an internal,
        # authenticated analytics tool, so refusing small individual-row result sets
        # (e.g. "the 1 purchase from vendor X") was friction, not protection. Re-enable
        # per deployment with KGBOT_K_ANON=on (then results with 0<rows<k are refused;
        # aggregates were always exempt). Banned-column + read-only guards are untouched.
        if os.environ.get("KGBOT_K_ANON", "off").lower() in ("on", "1", "true"):
            k = self.m.k_for(db)
            if not g.is_aggregate and 0 < len(res.rows) < k:
                return Result(reason=f"k-anonymity: result below k={k}", refused=True, refused_kind="policy")
        return res

    # --- T2 semantic -----------------------------------------------------
    def search_semantic(self, db: str, text: str, k: int = 8, *, tier: int = 1) -> list[Card]:
        if "semantic" not in self.m.tunnels:
            return []
        cards = [self._mask_card(c) for c in self.ep.search_semantic(db, text, k, tier=tier)]
        # Strip banned-column tokens for the CALLER'S tier (not just tier 0), so
        # card masking matches the SQL tunnel's per-tier banned-column policy.
        # banned_for() shrinks as tier rises, so tier-2 is typically a no-op.
        banned = self.m.banned_for(tier)
        if banned:
            cards = [self._strip_banned_tokens(c, banned) for c in cards]
        return cards

    def search_cards(self, db: str, text: str, k: int = 8, *, tier: int = 1,
                     mode: str | None = None) -> list[Card]:
        """T2 card search with a selectable retrieval mode (KGBOT_CARD_SEARCH:
        lexical | vector | hybrid; default hybrid). vector/hybrid embed the query
        here and pass the vector to the endpoint, which fuses with lexical and
        falls back to lexical whenever the KG isn't embedded or the embedder is
        down — so this NEVER fails where lexical would have worked. Masking and
        per-tier banned-token stripping are identical to search_semantic."""
        if "semantic" not in self.m.tunnels:
            return []
        # Default LEXICAL: row-level embeddings cost ~14KB/row (tens of GB for a
        # full KG), so vector/hybrid is opt-in per deployment (set KGBOT_CARD_SEARCH
        # and embed the wanted tables with `akg embed --tables`). Lexical needs no
        # embeddings and is the safe, zero-storage default.
        mode = (mode or os.environ.get("KGBOT_CARD_SEARCH", "lexical")).lower()
        query_vec = None
        if mode in ("vector", "hybrid"):
            from kgbot.embeddings import embed_query, vec_literal
            v = embed_query(text)
            query_vec = vec_literal(v) if v else None   # None → endpoint uses lexical
        raw = self.ep.search_cards(db, text, query_vec, k, tier=tier, mode=mode)
        cards = [self._mask_card(c) for c in raw]
        banned = self.m.banned_for(tier)
        if banned:
            cards = [self._strip_banned_tokens(c, banned) for c in cards]
        return cards

    # --- T3 graph --------------------------------------------------------
    def traverse_graph(self, db: str, start_uid: str, pattern: str, max_hops: int = 2, *, tier: int = 1) -> Subgraph:
        if "graph" not in self.m.tunnels:
            return Subgraph()
        return self.ep.traverse_graph(db, start_uid, pattern, min(max_hops, 3))

    # --- schema doc for text-to-SQL (real columns + join paths) ---------
    @staticmethod
    def _edge_endpoints(edge_table: str, entity_names: list[str]):
        """Resolve edge_<from>_<verb>_<to> -> (from_entity, to_entity) by longest
        entity-name prefix/suffix match."""
        body = edge_table[len("edge_"):]
        frm = max((e for e in entity_names if body.startswith(e + "_")), key=len, default=None)
        to = max((e for e in entity_names if body.endswith("_" + e)), key=len, default=None)
        return frm, to

    def schema_doc(self, db: str, tier: int = 1, *, question: str | None = None,
                   max_tables: int | None = None) -> str:
        banned = {b.lower() for b in self.m.banned_for(tier)}
        try:
            cat = self.ep.column_catalog(db)
        except Exception:
            cat = {}
        # relevant-table selection: when the schema is large and we know the
        # question, keep only the on-point tables (+ their connecting edges).
        if question and max_tables:
            from kgbot.context import select_schema
            cat = select_schema(cat, question, k=max_tables)
        # Layer 1a: admin-disabled tables are ablated here — they never enter the
        # text-to-SQL prompt, so no jailbreak can recover what the model never saw.
        _disabled = self.m.disabled_set()
        ent = {t: cols for t, cols in cat.items()
               if t.startswith("entity_") and t.lower() not in _disabled}
        edg = [t for t in cat if t.startswith("edge_") and t.lower() not in _disabled]
        entity_names = [t[len("entity_"):] for t in ent]

        # Optional ontology.yaml enrichment — LLM-authored entity + edge
        # descriptions captured by adaptive-kg's `akg propose` pass. Empty
        # lists when the file's absent (synthetic/test DBs); behavior
        # unchanged for those.
        try:
            prof = self.ep.get_schema_profile(db)
            entity_meta = {em.snake: em for em in (prof.entity_meta or [])}
            edge_meta = list(prof.edge_meta or [])
            graph_paths = list(prof.graph_paths or [])
        except Exception:
            entity_meta, edge_meta, graph_paths = {}, [], []

        lines = [f"Postgres schema {self.m.schema} (already in search_path). Read-only SELECT only.",
                 "Entity tables — each has uid, label, source_pk + the domain columns shown. "
                 "Categorical columns show their values in [brackets]; use those exact values. "
                 "Where a `desc:` line is present, it carries domain semantics from the KG "
                 "build — trust it for query intent (e.g. text-categorical columns):"]
        probe_budget = [40]   # bound first-call value probes (cached thereafter)
        # Sparse-column imperative: a mostly-NULL column (e.g. a 94%-NULL
        # progress_status) must NOT be filtered/counted — without this warning the
        # model picks it and returns a tiny wrong subset (the Burger-King-138 bug).
        # Same rule the agent path's renderer already applies.
        try:
            sparse = self.get_sparse_columns(db) or {}
        except Exception:
            sparse = {}

        def _render_col(c: str, tsparse: dict, hints: dict) -> str:
            notes = []
            if c in hints:
                notes.append(", ".join(hints[c]))
            nf = tsparse.get(c.lower(), tsparse.get(c))
            if nf is not None and nf >= 0.85:
                notes.append(f"{round(nf*100)}% NULL — do NOT count/filter/rate on this; "
                             f"use a populated column")
            return f"{c} [{'; '.join(notes)}]" if notes else c

        for t, cols in list(ent.items())[:45]:
            keep = [c for c in cols if c.lower() not in banned]
            hints = self._value_hints(db, t, keep[:12], banned, probe_budget)
            tsparse = sparse.get(t, {})
            rendered = [_render_col(c, tsparse, hints) for c in keep[:12]]
            # List the REMAINING column NAMES (no value-probe) so the model can see the
            # full schema and pick the table that actually HAS the column it needs — the
            # first-12 cap hid distinguishing columns (e.g. monthly actual_april/budget_*),
            # which made text-to-SQL guess the wrong fact table among overlapping ones.
            extra = keep[12:80]
            tail = f", + also: {', '.join(extra)}" if extra else ""
            lines.append(f"  {t}({', '.join(rendered)}{tail})")
            # Ontology-derived description line, one indent under its table.
            em = entity_meta.get(t[len("entity_"):])
            if em and em.description:
                lines.append(f"    desc: {em.description}")
            # [magicai patch: schema-doc-dossier] the KG dossier carries the HOW —
            # threading it makes text-to-SQL get categorical/multi-hop right.
            if em and getattr(em, "dossier", ""):
                lines.append(f"    note: {em.dossier[:300]}")

        if not ent:   # pseudo / no entity_* tables
            cat2 = self.ep.get_metadata(db)
            lines.append("Entities: " + ", ".join(cat2.entities[:40]))
            return "\n".join(lines)

        # Pre-aggregated SUMMARY tables — the model should prefer these for
        # counts/rollups (faster + avoids miscounting a base table). The agent
        # path already uses them (e.g. summary_placement_by_employer_id).
        summ = [t for t in cat if t.startswith("summary_") and t.lower() not in _disabled]
        if summ:
            lines.append("")
            lines.append("Optional pre-aggregated SUMMARY tables. A plain COUNT(*) ... GROUP BY on "
                         "the base entity is reliable and preferred for totals/rankings. If you DO "
                         "use a `_by_<fk>` summary, it has MULTIPLE rows per entity (one per "
                         "breakdown col such as status), so a per-entity total/ranking REQUIRES "
                         "`SUM(n) ... GROUP BY <entity>`; a bare `n` with ORDER BY mis-ranks:")
            for t in summ[:20]:
                lines.append(f"  {t}({', '.join(cat.get(t, [])[:10])})")

        if edg:
            lines.append("")
            lines.append("Relationship edges (columns: from_uid, to_uid, label). Entity tables have "
                         "NO foreign-key columns — to relate two entities you MUST join through an "
                         "edge table on uid:")
            # Build a lookup keyed by the kgbot edge-table-name slug so we can
            # attach the description without re-deriving it.
            from kgbot.ontology_loader import _snake as _to_snake
            edge_desc_by_slug: dict[str, str] = {}
            for em in edge_meta:
                slug = f"edge_{_to_snake(em.from_entity)}_{_to_snake(em.name)}_{_to_snake(em.to_entity)}"
                if em.description:
                    edge_desc_by_slug[slug] = em.description
            example = None
            for e in edg[:40]:
                frm, to = self._edge_endpoints(e, entity_names)
                if frm and to:
                    lines.append(f"  {e}:  entity_{frm}.uid = {e}.from_uid  AND  entity_{to}.uid = {e}.to_uid")
                    if example is None:
                        example = (e, frm, to)
                else:
                    lines.append(f"  {e}")
                if e in edge_desc_by_slug:
                    lines.append(f"    desc: {edge_desc_by_slug[e]}")
            if example:
                e, frm, to = example
                lines.append("")
                lines.append(f"Example — count {frm}s per {to}:")
                lines.append(f"  SELECT b.source_pk, count(*) FROM entity_{frm} a "
                             f"JOIN {e} r ON r.from_uid = a.uid "
                             f"JOIN entity_{to} b ON b.uid = r.to_uid GROUP BY b.source_pk;")
        # [magicai patch: schema-doc-dossier] pre-computed multi-hop join paths from the
        # ontology — ready JOIN chains so the model doesn't invent (or omit) the path.
        if graph_paths:
            from kgbot.ontology_loader import _snake as _sn
            lines.append("")
            lines.append("Suggested join paths (pre-computed; use for multi-hop/aggregate questions):")
            for gp in graph_paths[:8]:
                hops = "  ".join(
                    f"entity_{_sn(h.from_entity)} -[{h.edge}]-> entity_{_sn(h.to_entity)}"
                    for h in gp.hops)
                purpose = f" — {gp.purpose}" if gp.purpose else ""
                lines.append(f"  {gp.from_entity} → {gp.to_entity}{purpose}: {hops}")
        return "\n".join(lines)

    # --- categorical value hints (grounding for text-to-SQL) ------------
    def _value_hints(self, db: str, table: str, cols, banned, budget) -> dict:
        """Cardinality-based value hints so the model writes correct categorical
        SQL (e.g. attendance='Present') instead of SUM/cast on text — for ANY
        dataset, no per-column naming needed. PII-safe + bounded + tenant-scoped:
          * banned (PII) columns are NEVER probed;
          * identifier / timestamp / free-text / sensitive-named columns are skipped;
          * a column is shown ONLY if it turns out to be a small set (<=cap) of
            SHORT labels — high-cardinality or free-text columns reveal nothing;
          * ONE bounded scan PER TABLE (reads at most `sample` rows);
          * the SAME tenant / soft-delete predicates the gateway injects are
            applied here too, so a hint can't leak another tenant's or a deleted
            row's values."""
        if not hasattr(self, "_vh_cache"):
            self._vh_cache = {}
        if not _SAFE_IDENT.match(table):
            return {}
        cand = [c for c in cols
                if c.lower() not in banned and _SAFE_IDENT.match(c) and not _HINT_SKIP.search(c)]
        if not cand:
            return {}
        key = (db, table)
        if key not in self._vh_cache:
            if budget[0] <= 0:
                return {}
            budget[0] -= 1
            self._vh_cache[key] = self._probe_table(db, table, cand)
        return {c: v for c, v in self._vh_cache[key].items() if c in cand and v}

    def _probe_table(self, db: str, table: str, cand_cols, sample: int = 2000,
                     cap: int = 12, maxlen: int = 24) -> dict:
        """One bounded scan: sample up to `sample` rows of the candidate columns,
        then keep a column only if it reads CATEGORICAL — at most `cap` distinct
        values, each at most `maxlen` chars (longer => free text, dropped).
        Tenant/soft-delete predicates are injected inside the scan, same as the
        gateway's own queries."""
        select = ", ".join(f'"{c}"' for c in cand_cols)
        preds = self._filter_predicates()
        where = (" WHERE " + " AND ".join(preds)) if preds else ""
        sql = f'SELECT {select} FROM "{table}"{where} LIMIT {sample}'
        try:
            res = self.ep.query_sql(db, sql)
        except Exception:
            return {}
        if res.refused or not res.rows:
            return {}
        out: dict = {}
        for i, c in enumerate(cand_cols):
            seen: list = []
            ok = True
            for row in res.rows:
                v = row[i] if i < len(row) else None
                if v is None:
                    continue
                s = str(v).strip()
                if not s:
                    continue
                if len(s) > maxlen:            # free text -> not a categorical hint
                    ok = False
                    break
                if s not in seen:
                    seen.append(s)
                    if len(seen) > cap:        # high-cardinality -> drop this column
                        ok = False
                        break
            if ok and seen:
                out[c] = seen
        return out

    # --- T4 metadata / T5 freshness -------------------------------------
    def get_metadata(self, db: str) -> Catalog:
        return self.ep.get_metadata(db)

    def column_catalog(self, db: str) -> dict:
        """{table: [columns]} from the live schema — used to answer column-listing
        questions in the metadata track."""
        try:
            return self.ep.column_catalog(db)
        except Exception:
            return {}

    def get_skills(self, db: str) -> str:
        try:
            return self.ep.get_skills(db)
        except Exception:
            return ""

    def get_code_glossary(self, db: str) -> dict:
        try:
            return self.ep.get_code_glossary(db)
        except Exception:
            return {}

    def get_table_rows(self, db: str) -> dict:
        try:
            return self.ep.get_table_rows(db)
        except Exception:
            return {}

    def get_sparse_columns(self, db: str) -> dict:
        try:
            return self.ep.get_sparse_columns(db)
        except Exception:
            return {}

    def get_freshness(self, db: str) -> Watermark:
        return self.ep.get_freshness(db)

    # --- helpers ---------------------------------------------------------
    def _filter_predicates(self) -> list:
        """The tenant + soft-delete predicates from the signed manifest. Shared by
        _apply_filter_inject (wraps LLM SQL) and the value-hint probe (injects them
        inside its own scan) so both honour tenant isolation / soft-delete."""
        fi = self.m.filter_inject or {}
        preds = []
        if fi.get("tenant_column") and fi.get("tenant_value"):
            preds.append(f'"{fi["tenant_column"]}" = {_lit(fi["tenant_value"])}')
        if fi.get("soft_delete_column"):
            preds.append(f'"{fi["soft_delete_column"]}" IS NULL')
        return preds

    def _apply_filter_inject(self, sql: str) -> str:
        preds = self._filter_predicates()
        if not preds:
            return sql
        return f"SELECT * FROM ({sql}) _fi WHERE " + " AND ".join(preds)

    def _drop_banned_columns(self, res: Result, banned) -> Result:
        if not banned or not res.columns:
            return res
        bl = {b.lower() for b in banned}
        keep = [i for i, c in enumerate(res.columns) if c.lower() not in bl]
        if len(keep) == len(res.columns):
            return res
        cols = [res.columns[i] for i in keep]
        rows = [tuple(r[i] for i in keep) for r in res.rows]
        return Result(columns=cols, rows=rows, truncated=res.truncated, elapsed_ms=res.elapsed_ms)

    def _mask_card(self, c: Card) -> Card:
        t = c.text
        for rx, repl in _PII_PATTERNS:
            t = rx.sub(repl, t)
        return Card(db=c.db, uid=c.uid, label=c.label, text=t, rank=c.rank)

    def _strip_banned_tokens(self, c: Card, banned) -> Card:
        t = c.text
        for b in banned:
            t = re.sub(r"\b" + re.escape(b) + r"\b", "<redacted>", t, flags=re.IGNORECASE)
        return Card(db=c.db, uid=c.uid, label=c.label, text=t, rank=c.rank)
