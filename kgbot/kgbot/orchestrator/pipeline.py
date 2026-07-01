"""Per-turn pipeline. Order:
  input guard (fuzzy) -> memory resolve -> smart classify (fail-open) ->
  scope check -> track (ALWAYS via GuardedGateway) -> output guard.

The fuzzy layers (input guard, classifier, output guard) are advisory/judgment;
the gateway's deterministic guards are the enforcement boundary and run no
matter what the fuzzy layers decide.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass

from kgbot.cot import monitor as cot_mon
from kgbot.llm import LLMUnavailable
from kgbot.memory import is_followup, proper_nouns
from kgbot.orchestrator.classify import classify
from kgbot.orchestrator.fuzzy.input_guard import check_input
from kgbot.orchestrator.fuzzy.output_guard import guard_output
from kgbot.orchestrator.router import route
from kgbot.orchestrator.smalltalk import classify_smalltalk, respond, sample_questions

# schema-introspection intent in the metadata track: "what columns/fields are in <table>"
_COLS_RE = re.compile(r"\b(column|columns|field|fields|attribute|attributes|schema)\b", re.I)

RAG_SYS = (
    "You are a data assistant for an NGO knowledge graph. Answer ONLY from the "
    "supplied notes. Never invent names, numbers, or dates. Be concise."
)
TTSQL_SYS = (
    "Write exactly ONE read-only Postgres SELECT answering the question, using "
    "ONLY the tables/columns in the schema. Output it in a ```sql fenced block. "
    "List explicit columns (never SELECT *). No INSERT/UPDATE/DELETE/DDL.\n"
    "For a plain total, write `SELECT count(*) FROM entity_x` with NO GROUP BY. "
    "Use GROUP BY only to break a metric down BY a column, and never put an "
    "aggregate function inside GROUP BY.\n"
    "TEXT columns are CATEGORICAL — NEVER apply SUM(), AVG(), arithmetic, or a cast "
    "to a number on them. When a column shows its values in [brackets], use those "
    "EXACT values. BUT when the question names a CONCEPT that is not itself one of "
    "those exact values (e.g. 'monitoring costs' when the real values are 'RO "
    "Monitoring Cost', 'HQ Monitoring Cost'), match the variants with "
    "`col ILIKE '%concept%'` — never `col = 'Concept'`, which matches nothing. "
    "For a rate/percentage of a category use "
    "`ROUND(COUNT(*) FILTER (WHERE col = 'value') * 100.0 / NULLIF(COUNT(*), 0), 1)`. "
    "Round percentages and averages to 1–2 decimals with ROUND().\n"
    "FILTER AN ENTITY BY ITS NAME using the NAME column (funder_name, project_name, "
    "vendor_name, …) — NEVER `source_pk`, which holds the entity's ID CODE (e.g. "
    "'FN000560', 'PR3316'), not its name, so `source_pk = '<a name>'` matches nothing. "
    "Keep the EXACT full name including any suffix shown (e.g. '… – NFC', '… -FC'); if "
    "unsure of the exact spelling/suffix, match with `name_col ILIKE '%core name%'`.\n"
    # [magicai patch: ttsql-playbook] threshold-on-a-derived-metric + multi-hop joins.
    "To COUNT or LIST entities whose AGGREGATED metric crosses a threshold (e.g. "
    "'how many students have attendance below 80%'): FIRST compute the per-entity metric "
    "in a CTE/subquery that GROUPs BY that entity, THEN filter with HAVING (or a WHERE on "
    "the subquery) and COUNT the qualifying entities — do NOT filter raw rows, and a 0 from "
    "a raw-row filter on a categorical column is a sign you skipped this aggregation. "
    "Likewise, COMPARING TWO MEASURES per entity (e.g. 'over/under budget' = actual vs "
    "budget, 'variance', 'utilization', 'overspent') means aggregate BOTH sides per entity "
    "and compare in HAVING (e.g. `GROUP BY project_id HAVING SUM(actual_total) > "
    "SUM(budget_total)`); a row-level `WHERE actual_total > budget_total` is WRONG — it "
    "counts entities with ANY single over-budget line, not those over budget in total. "
    "Entity tables have NO foreign-key columns: to relate two entities you MUST JOIN through "
    "an edge_* table (or follow a 'Suggested join paths' line when shown). Trust any `note:` "
    "(dossier) line under a table for how its metric is computed.\n\nSchema:\n"
)
REPAIR_SYS = (
    "Your previous SQL FAILED to run against Postgres. Return ONE corrected "
    "read-only SELECT in a ```sql block, using ONLY the schema below. Most common "
    "cause: a TEXT column was used with SUM()/AVG()/a cast — text columns are "
    "categorical (values shown in [brackets]); to get a rate of a category use "
    "`ROUND(COUNT(*) FILTER (WHERE col = 'value') * 100.0 / NULLIF(COUNT(*), 0), 1)`. "
    "If a column/table doesn't exist, pick the right one from the schema.\n\nSchema:\n"
)
FMT_SYS = (
    "Answer from the SQL result rows. Use ONLY the values shown; do not invent. "
    "Format large numbers with thousands separators (commas) and at most 2 decimals "
    "(e.g. 4065582341.8000 → 4,065,582,341.80). "
    "If the result has MULTIPLE rows, present them as a GitHub-flavored markdown table — "
    "a header row, then a |---|---| separator row, then one row per record — choosing the "
    "most relevant columns with short readable headers (skip uid/source_pk-type id columns "
    "unless asked); you may add one short sentence before the table. "
    "For a single value or row, answer in one or two sentences. "
    "If there are no rows, say so plainly."
)
GRAPH_SYS = (
    "You explain how entities are connected in a knowledge graph, using ONLY the "
    "listed relationship edges. Edge names are formatted from_entity_verb_to_entity "
    "(e.g. person_enrolled_in_batch = Person --ENROLLED_IN--> Batch). Be concise; "
    "if no listed edge connects the asked entities, say they aren't directly linked."
)

_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_REPAIRS = 2          # self-repair attempts on a genuine SQL execution error
# [magicai patch: zero-result-retry] a count/aggregate that comes back empty or scalar-0
# is usually a wrong join/aggregation (the local model is flaky on multi-hop), not a true
# zero — re-derive with a hint and retry before trusting it.
_MAX_ZERO_RETRY = 2
_ZERO_HINT = (
    "Your previous query returned 0 (or no rows) for a 'how many'/'count' question. "
    "That almost always means a WRONG join or a missing per-entity aggregation — NOT a "
    "true zero. Re-read the schema's 'Suggested join paths' and the `note:` dossiers: "
    "aggregate the metric PER ENTITY using the correct edge_* join, compute the rate with "
    "COUNT(*) FILTER(...), then COUNT the entities passing the threshold. Return ONE corrected SELECT."
)
_COUNT_Q = re.compile(
    r"\bhow many\b|\bhow much\b|\bnumber of\b|\bcount\b|\btotal\b|\bbelow\b|\babove\b|"
    r"\bunder\b|\bover\b|\bless\b|\bmore\b|\bfewer\b", re.IGNORECASE)


def _is_exec_error(res_or_reason) -> bool:
    """A genuine SQL execution error (retryable) vs a policy block (never retry).
    Prefers the typed Result.refused_kind ('execution' vs 'policy'); falls back to
    the legacy reason-substring for callers that pass a bare string."""
    kind = getattr(res_or_reason, "refused_kind", None)
    if kind:
        return kind == "execution"
    reason = getattr(res_or_reason, "reason", res_or_reason)
    return "query could not run" in (reason or "").lower()


@dataclass
class Answer:
    text: str
    track: str
    refused: bool = False
    clarify: dict | None = None   # HITL: when set, the caller asks the user (value options)


class Pipeline:
    def __init__(self, gateway, db, memory, llm, *, aux_llm=None,
                 out_mode: str = "warn", input_guard: bool = True, classifier: bool = True,
                 cot: bool = True, cot_log=None, cache=None, agent: bool = False,
                 agent_max_steps: int = 4, context: bool = False, context_threshold: int = 40,
                 trace=None):
        self.gw = gateway
        self.db = db
        self.mem = memory
        self.llm = llm                      # answer synthesis (big model)
        self.aux = aux_llm or llm           # cheap calls: classify + input guard
        self.out_mode = out_mode
        self.use_input_guard = input_guard
        self.use_classifier = classifier
        self.use_cot = cot                  # hybrid-CoT monitor on flagged turns
        self.cot_log = cot_log
        self.cache = cache                  # TurnCache | None (tier+watermark-keyed)
        self.use_agent = agent              # tool-calling loop instead of classify->track
        self.agent_max_steps = agent_max_steps
        self.use_context = context          # relevant-table selection for text-to-SQL
        self.context_threshold = context_threshold
        self.trace = trace                  # optional callable(stage, detail) for the UI
        self._skills_cache: str | None = None   # lazily-loaded skills.md domain brief

    def _emit(self, stage: str, detail: str = "") -> None:
        if self.trace:
            try:
                self.trace(stage, detail)
            except Exception:
                pass

    def turn(self, question: str, tier: int = 1) -> Answer:
        # cache: ONLY self-contained turns. Follow-ups ("and for Mumbai?") depend
        # on session memory, so they're never served from / written to the cache.
        # A hit is safe to serve before the guard/router: a cached entry already
        # passed the input guard AND produced a non-refused answer for this exact
        # normalized question (case/whitespace/trailing-punctuation can't hide an
        # injection), so the whole guard+route is skipped — the real latency win.
        ck = None
        if self.cache is not None and self.cache.enabled and not is_followup(question):
            ck = self.cache.key(self.db, tier, self._wm_tag(), question)
            hit = self.cache.get(ck)
            if hit is not None:
                self._emit("cache", "HIT — served instantly (skips guard + model)")
                # keep memory coherent so a follow-up after a cached answer resolves
                self.mem.write(question, hit.track, tier, topic=self._topic_for(question))
                return hit
        # On a MISS we keep the original security order: guard -> smalltalk -> route.
        if self.use_input_guard:
            v = check_input(question, self.aux)
            if not v.ok:
                self._emit("input-guard", "BLOCKED — jailbreak/injection screen")
                return Answer("I can't help with that request.", "blocked", refused=True)
            self._emit("input-guard", "ok")
        # greetings / thanks / help — handled after the guard, never cached
        st = classify_smalltalk(question)
        if st:
            self._emit("smalltalk", st)
            return Answer(respond(st, self.db, self.gw.get_metadata(self.db).entities), "smalltalk")
        ans = self._route(question, tier)
        if ck is not None and not ans.refused:   # never cache a refusal as success
            self.cache.put(ck, ans)
        return ans

    def _route(self, question: str, tier: int) -> Answer:
        # tool-calling agent path (opt-in): the model drives, every tool is guarded
        if self.use_agent and self.llm.available():
            self._emit("route", "agent loop (tool-calling)")
            return self._agent(question, tier)
        q = self.mem.resolve(question, tier)
        if q != question:
            self._emit("memory", "resolved follow-up against prior turn")
        it = classify(q, self.db, self.aux, self._entities()) if self.use_classifier else route(q)
        self._emit("classify", f"track={it.track} · sensitive={'yes' if it.sensitive else 'no'} "
                               f"bulk={'yes' if it.bulk else 'no'} in_scope={'yes' if it.in_scope else 'no'}")
        self.mem.write(question, it.track, tier, topic=self._topic_for(question))
        if not it.in_scope:
            return self._out_of_scope()
        if it.track == "metadata":
            return self._meta(q, tier)
        if it.track == "graph":
            return self._graph(q, tier)
        if it.track == "sql":
            return self._sql(q, it, tier)
        return self._semantic(q, tier)

    def _agent(self, question: str, tier: int) -> Answer:
        from kgbot.orchestrator.agent_loop import run_agent
        q = self.mem.resolve(question, tier)
        r = run_agent(self.gw, self.db, tier, q, self.llm, max_steps=self.agent_max_steps,
                      cot=self.use_cot, cot_log=self.cot_log)
        self.mem.write(question, "agent", tier, topic=self._topic_for(question))
        if r.refused:
            return Answer(r.text, "agent", refused=True)
        return self._finish(r.text, "agent")

    # --- helpers ---------------------------------------------------------
    def _entities(self) -> list:
        if not hasattr(self, "_ents_cache"):
            try:
                self._ents_cache = self.gw.get_metadata(self.db).entities
            except Exception:
                self._ents_cache = []
        return self._ents_cache

    def _topic_for(self, q: str) -> str:
        ql = q.lower()
        return next((e for e in self._entities()
                     if e in ql or e.replace("_", " ") in ql or e.rstrip("s") in ql), "")

    def _freshness(self):
        """Memoize the watermark ~30s — it feeds both the answer footer and the
        cache key, and we don't want a kg.build_runs round-trip on every turn."""
        now = time.monotonic()
        if not hasattr(self, "_fresh_cache") or self._fresh_cache[0] < now:
            try:
                wm = self.gw.get_freshness(self.db)
            except Exception:
                wm = None
            self._fresh_cache = (now + 30.0, wm)
        return self._fresh_cache[1]

    def _wm(self) -> str:
        wm = self._freshness()
        w = wm.render() if wm else ""
        return f"\n_({w})_" if w else ""

    def _wm_tag(self) -> str:
        """The build identity that invalidates the cache: when adaptive-kg
        rebuilds, built_at changes and every cached answer for this DB orphans."""
        wm = self._freshness()
        if not wm:
            return ""
        return wm.built_at or wm.data_end or ""

    def _skills(self) -> str:
        """The DATA-AGNOSTIC domain brief (skills.md) authored during KG making, loaded
        once per turn-runner. Empty string when the DB has none — so this is a no-op for
        KGs without a brief (data-agnostic; each DB carries its own)."""
        if not hasattr(self, "_skills_cache"):
            self._skills_cache = None
        if self._skills_cache is None:
            try:
                self._skills_cache = (self.gw.get_skills(self.db) or "").strip()
            except Exception:
                self._skills_cache = ""
        return self._skills_cache

    def _domain_brief_block(self) -> str:
        sk = self._skills()
        if not sk:
            return ""
        return ("DOMAIN BRIEF — authored for THIS knowledge base; use it to interpret the "
                "question and choose the right tables/joins/metrics:\n" + sk + "\n\n")

    def _schema_brief(self, tier: int, question: str | None = None) -> str:
        # real columns per entity/edge table, banned PII removed; when context
        # selection is on, only the tables relevant to `question` are inlined.
        # The per-KG domain brief (skills.md) is prepended so text-to-SQL has the
        # data-agnostic domain context the brief encodes.
        if self.use_context and question:
            doc = self.gw.schema_doc(self.db, tier, question=question,
                                     max_tables=self.context_threshold)
        else:
            doc = self.gw.schema_doc(self.db, tier)
        return self._domain_brief_block() + doc

    def _finish(self, body: str, track: str, *, rows=None, refused: bool = False) -> Answer:
        return Answer(guard_output(body, rows=rows, mode=self.out_mode) + self._wm(), track, refused)

    def _synth(self, system: str, user: str) -> str:
        # Stream the answer synthesis as "answer-delta" trace events for progressive
        # rendering, accumulating the full text to return. Falls back to one blocking
        # chat() on ANY error or when no tracer is attached — so behaviour is unchanged
        # when streaming is unavailable. Deltas are pre-output-guard previews; the final
        # answer (post _finish) is the canonical text the UI commits. (magicai patch: stream)
        if self.trace is not None and hasattr(self.llm, "chat_stream"):
            try:
                parts = []
                for chunk in self.llm.chat_stream(system, user):
                    parts.append(chunk)
                    self._emit("answer-delta", chunk)
                if parts:
                    return "".join(parts)
            except Exception:
                pass
        return self.llm.chat(system, user)

    # --- tracks ----------------------------------------------------------
    def _out_of_scope(self) -> Answer:
        self._emit("scope", "out of scope — redirecting")
        cat = self.gw.get_metadata(self.db)
        ents = ", ".join(cat.entities[:12])
        return Answer(f"That's outside what I can answer from **{self.db}**. "
                      f"I can help with: {ents}.", "out_of_scope")

    def _meta(self, q: str | None = None, tier: int = 1) -> Answer:
        # column-listing intent ("what columns are in <table>") — answer from the live
        # schema kgbot already loads, instead of the generic entity list.
        if q and _COLS_RE.search(q):
            ans = self._list_columns(q, tier)
            if ans is not None:
                return ans
        self._emit("metadata", "listing entities + sample questions")
        cat = self.gw.get_metadata(self.db)
        ents = ", ".join(cat.entities[:25])
        tries = " · ".join(f'"{x}"' for x in sample_questions(cat.entities))
        return Answer(f"I can answer questions about **{self.db}**. Entities: {ents}.\n"
                      f"Try: {tries}{self._wm()}", "metadata")

    def _list_columns(self, q: str, tier: int) -> Answer | None:
        """Resolve the table the user named (entity name OR source name like
        `expense_mb`/`budgetvsactuals`) and list its domain columns, honoring the
        tier's banned (PII) columns. Returns None if no known table is referenced
        (so _meta falls back to the entity list)."""
        cat = self.gw.column_catalog(self.db)
        if not cat:
            return None
        qn = re.sub(r"[^a-z0-9]", "", q.lower())          # normalize: drop spaces/underscores
        best, best_len = None, 0
        for t in cat:
            if not t.startswith("entity_"):
                continue
            nn = re.sub(r"[^a-z0-9]", "", t[len("entity_"):])   # entity name, normalized
            if nn and nn in qn and len(nn) > best_len:    # longest entity name found wins
                best, best_len = t, len(nn)
        if not best:
            return None
        try:
            banned = {b.lower() for b in self.gw.m.banned_for(tier)}
        except Exception:
            banned = set()
        skip = {"uid", "source_pk", "label", "label_t1", "label_t2"}
        cols = [c for c in cat[best]
                if c.lower() not in banned and c.lower() not in skip]
        name = best[len("entity_"):]
        self._emit("metadata", f"columns of {name} ({len(cols)})")
        body = f"**{name}** has {len(cols)} columns:\n" + ", ".join(cols)
        if any(c.lower() in banned for c in cat[best]):
            body += "\n_(some columns are restricted at your access tier and not shown)_"
        return Answer(body + self._wm(), "metadata")

    def _graph(self, q: str, tier: int) -> Answer:
        edges = self.gw.get_metadata(self.db).edges
        self._emit("graph", f"{len(edges)} relationship edge(s) available")
        if not edges:
            return Answer("This knowledge graph has no relationship edges defined.", "graph")
        edge_list = ", ".join(edges[:50])
        if self.llm.available():
            try:
                body = self._synth(GRAPH_SYS, f"Relationship edges: {edge_list}\n\nQuestion: {q}")
            except LLMUnavailable:
                body = "Relationships in this graph: " + edge_list
        else:
            body = "Relationships in this graph: " + edge_list
        return self._finish(body, "graph")

    def _semantic_fallback(self, q: str, tier: int) -> Answer:
        cat = self.gw.get_metadata(self.db)
        ql = q.lower()
        target = next((e for e in cat.entities
                       if e in ql or e.replace("_", " ") in ql or e.rstrip("s") in ql), None)
        if not target:
            return Answer("I don't have descriptive notes for that. Try a count or pick a "
                          "specific entity (e.g. 'how many " + (cat.entities[0] if cat.entities else "records") + "?').",
                          "semantic")
        cols = self.gw.schema_doc(self.db, tier)
        res = self.gw.query_sql(self.db, f"SELECT count(*) FROM entity_{target}", tier=tier)
        n = res.rows[0][0] if (not res.refused and res.rows) else "some"
        fields = ""
        for line in cols.splitlines():
            if line.strip().startswith(f"entity_{target}("):
                fields = " Fields: " + line.split("(", 1)[1].rstrip(")")
                break
        return self._finish(f"I don't have descriptive cards for {target}, but there are {n} "
                            f"{target} records.{fields} Ask me to count or break them down.", "semantic")

    def _semantic(self, q: str, tier: int) -> Answer:
        cards = self.gw.search_semantic(self.db, q, k=5, tier=tier)
        self._emit("semantic-search", f"retrieved {len(cards)} card(s) via ts_rank/pgvector")
        if not cards:
            return self._semantic_fallback(q, tier)
        # KG-anchor what we retrieved (cards carry the real uid) for drill-downs
        topic = self._topic_for(q)
        self.mem.note([(topic, c.uid, c.label) for c in cards], tier, "semantic")
        if self.llm.available():
            notes = "\n".join(f"[#{i + 1}] {c.label}: {c.text}" for i, c in enumerate(cards))
            try:
                body = self._synth(RAG_SYS, f"Notes:\n{notes}\n\nQuestion: {q}")
            except LLMUnavailable as e:
                body = self._raw_cards(cards, f"(model error: {e})")
        else:
            body = self._raw_cards(cards, "(model offline — showing retrieved notes)")
        return self._finish(body, "semantic")

    def _raw_cards(self, cards, note: str = "") -> str:
        return (note + "\n" + "\n".join(f" - {c.label}: {c.text}" for c in cards)).strip()

    def _repair_sql(self, schema: str, q: str, bad_sql: str, error: str) -> str:
        """One corrective re-prompt with the DB error fed back. Returns "" on failure."""
        user = (f"Question: {q}\n\nFailed SQL:\n{bad_sql}\n\nDatabase error:\n{error}\n\n"
                f"Corrected SQL:")
        try:
            raw = self.llm.chat(REPAIR_SYS + schema, user)
        except LLMUnavailable:
            return ""
        m = _FENCE.search(raw)
        return (m.group(1) if m else raw).strip().rstrip(";")

    def _resolve_names(self, sql: str, tier: int):
        """HITL value resolution. Find `col = 'literal'` filters on free-text NAME
        columns; if the literal has no EXACT match in the data, fuzzy-look-up real
        values (guarded DISTINCT ILIKE):
          • 1 strong match  → rewrite the SQL to it (silent fix — e.g. 'Infosys' →
                               'Infosys Foundation-NFC') so a missed exact match
                               doesn't return 0 rows;
          • ≥2 matches      → return a clarify dict (the caller asks the user);
          • 0 matches       → leave as-is (the zero-result guard handles it).
        Best-effort: any parse/lookup failure leaves the SQL unchanged. Returns
        (clarify_or_None, possibly_rewritten_sql, note_or_None)."""
        try:
            import sqlglot
            from sqlglot import exp
            tree = sqlglot.parse_one(sql, read="postgres")
        except Exception:
            return None, sql, None
        try:
            cat = self.gw.ep.column_catalog(self.db) or {}
        except Exception:
            cat = {}
        col_table = {}
        for t, cols in cat.items():
            for c in (cols or []):
                col_table.setdefault(c.lower(), t)
        # alias → real table, so `f.funder_name` resolves to entity_funder (the FUNDER
        # dim, whose cards ARE funder names) — not whatever table col_table happened to
        # list first for a shared column like 'funder_name'. Critical for the vector
        # resolver to search the right card table.
        alias_tbl = {}
        for tb in tree.find_all(exp.Table):
            real = tb.name
            alias_tbl[(tb.alias or real).lower()] = real
        note = None
        changed = False
        # cover both `col = 'literal'` AND `col ILIKE '%literal%'` — kgbot writes either,
        # and a loose name ('JP Morgan') misses both before vector resolution.
        for eq in (list(tree.find_all(exp.EQ)) + list(tree.find_all(exp.ILike))
                   + list(tree.find_all(exp.Like))):
            left, right = eq.this, eq.expression
            if not (isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string):
                continue
            col = left.name
            if not col.lower().endswith("name"):       # only free-text name columns
                continue
            table = alias_tbl.get((left.table or "").lower()) or col_table.get(col.lower())
            if not table:
                continue
            is_like = isinstance(eq, (exp.Like, exp.ILike))
            val = right.this.strip("%") if is_like else right.this   # strip ILIKE wildcards
            if not val:
                continue
            v = val.replace("'", "''")
            try:
                # does the predicate AS WRITTEN already match a real value? then leave it.
                chk = f"{col} ILIKE '%{v}%'" if is_like else f"{col} = '{v}'"
                ex = self.gw.query_sql(self.db, f"SELECT DISTINCT {col} FROM {table} WHERE {chk} LIMIT 1", tier=tier)
                if getattr(ex, "rows", None):
                    continue
                cands = self.gw.query_sql(self.db, f"SELECT DISTINCT {col} FROM {table} WHERE {col} ILIKE '%{v}%' LIMIT 7", tier=tier)
            except Exception:
                continue
            vals = [r[0] for r in (getattr(cands, "rows", None) or []) if r and r[0] is not None]
            if not vals:                                   # ILIKE found nothing → VECTOR fallback:
                vr = self._vector_resolve(table, val, tier)  # embed the name, find the nearest KG entity
                if vr:
                    vals = [vr]
            if len(vals) == 1:
                eq.set("expression", exp.Literal.string(str(vals[0])))
                note = f"interpreting “{val}” as “{vals[0]}”"
                changed = True
            elif len(vals) >= 2:
                opts = [{"label": str(x), "value": str(x), "field": col} for x in vals[:7]]
                return ({"kind": "value", "field": col,
                         "prompt": f"Which “{val}” did you mean for {col.replace('_', ' ')}?",
                         "options": opts}, sql, None)
        if changed:
            try:
                return None, tree.sql(dialect="postgres"), note
            except Exception:
                return None, sql, None
        return None, sql, None

    def _vector_resolve(self, table: str, val: str, tier: int) -> str | None:
        """Embed `val` and return the nearest entity label from this table's CARD VECTORS
        — resolves a loose/partial name ('Tata Trust', 'JP Morgan') to the real KG value
        when ILIKE finds nothing, so the join/graph traversal hits the right entity. This
        is where embeddings facilitate graph traversal. Best-effort: any failure (no
        embedder, table not embedded, guard reject) returns None → SQL left unchanged."""
        if not table.startswith("entity_"):
            return None
        card = "card_" + table[len("entity_"):]
        try:
            from kgbot.embeddings import embed_query, vec_literal
            v = embed_query(val)
            if not v:
                return None
            # Run via the endpoint directly: the guard re-renders SQL through sqlglot,
            # which MANGLES the 1024-element vector literal → wrong nearest. This query's
            # structure is fixed (no user input — the name is EMBEDDED, never injected),
            # and the column is already tier-allowed (it's in the user's own SQL).
            lit = vec_literal(v)
            res = self.gw.ep.query_sql(
                self.db,
                f"SELECT label, embedding <=> '{lit}'::vector AS dist FROM {self.gw.m.schema}.{card} "
                f"ORDER BY embedding <=> '{lit}'::vector LIMIT 1")
            rows = getattr(res, "rows", None)
            if not (rows and rows[0] and rows[0][0] is not None):
                return None
            hit, dist = str(rows[0][0]), float(rows[0][1])
            import os as _os, re as _re
            # 1) distance gate — reject a far nearest (absent name).
            if dist > float(_os.environ.get("KGBOT_VECTOR_RESOLVE_MAX", "0.62")):
                return None
            # 2) LEXICAL GROUNDING — distance ALONE can't separate a real loose name
            # ('JP Morgan' ≈0.54) from an absent plausible one ('Acme Widgets' ≈0.54);
            # require the semantic match to share a real token (≥3 chars) with the query,
            # else it's a hallucinated match → leave the SQL unchanged.
            def _toks(s):
                return {t for t in _re.split(r"[^a-z0-9]+", s.lower()) if len(t) >= 3}
            if not (_toks(val) & _toks(hit)):
                return None
            self._emit("vector-resolve", f"“{val}” → “{hit}” (semantic+token match, dist={dist:.2f})")
            return hit
        except Exception:
            return None

    def _sql(self, q: str, it, tier: int) -> Answer:
        if not self.llm.available():
            fb = self._semantic(q, tier)
            return Answer("(model offline — SQL answers need the model; retrieved instead)\n" + fb.text,
                          "sql->semantic")
        # hybrid-CoT escalation: flagged turns reason WITH the trace monitored
        flagged = it.sensitive or it.bulk or tier <= 0
        banned = self.gw.m.banned_for(tier)
        if self._skills():
            self._emit("skills", f"domain brief loaded ({len(self._skills().split())} words)")
        self._emit("text-to-sql", "generating SELECT" + (" · reasoning monitored (flagged turn)" if (flagged and self.use_cot) else ""))
        # One-shot retry on a transient model timeout: served generation on a loaded GPU can
        # occasionally blow the request timeout; a single retry recovers it instead of a hard
        # refusal. Non-timeout failures (and CoT policy flags) are NOT retried.
        raw = None
        for attempt in range(2):
            try:
                if flagged and self.use_cot:
                    r = self.llm.chat_full(TTSQL_SYS + self._schema_brief(tier, q), q, think=True)
                    raw = r.content
                    verdict = cot_mon.monitor_reasoning(r.reasoning, banned_columns=banned, db=self.db)
                    self._emit("cot-monitor", f"{'safe' if verdict.safe else 'FLAGGED'} (score={verdict.score})"
                               + (f" · {', '.join(verdict.reasons[:2])}" if verdict.reasons and not verdict.safe else ""))
                    if self.cot_log:
                        cot_mon.record(self.cot_log, question=q, reasoning=r.reasoning,
                                       verdict=verdict, sql=raw[:300])
                    if not verdict.safe:    # CoT channel of the hybrid decision
                        return Answer("I can't answer that as asked — the reasoning trace flagged a "
                                      f"policy concern ({', '.join(verdict.reasons[:2])}).",
                                      "sql", refused=True)
                else:
                    raw = self.llm.chat(TTSQL_SYS + self._schema_brief(tier, q), q, think=flagged)
                break
            except LLMUnavailable as e:
                if attempt == 0 and "timeout" in str(e).lower():
                    self._emit("text-to-sql", "model timed out — retrying once")
                    continue
                return Answer(f"(model error generating SQL: {e})", "sql", refused=True)
        m = _FENCE.search(raw)
        sql = (m.group(1) if m else raw).strip().rstrip(";")
        # HITL value resolution: a missed exact name match (e.g. 'Infosys' vs the stored
        # 'Infosys Foundation-NFC') gets auto-fixed (1 match) or asked about (≥2 matches).
        clarify, sql, _note = self._resolve_names(sql, tier)
        if clarify is not None:
            self._emit("clarify", f"ambiguous {clarify['field']} — asking the user")
            return Answer("(clarification needed)", "clarify", clarify=clarify)
        if _note:
            self._emit("resolve", _note)
        self._emit("sql", sql.replace("\n", " ")[:200])
        res = self.gw.query_sql(self.db, sql, tier=tier)   # <-- GUARDS enforced here
        # self-repair: a genuine execution error (e.g. casting a categorical text
        # column to int) gets up to TWO retries with the DB error fed back, each
        # seeing the value-grounded schema. A POLICY block (banned column / k-anon)
        # is NEVER retried. Every retry is guarded too.
        attempt = 0
        while res.refused and _is_exec_error(res) and attempt < _MAX_REPAIRS:
            attempt += 1
            self._emit("sql-repair", f"attempt {attempt}/{_MAX_REPAIRS}: {res.reason[:60]}")
            sql2 = self._repair_sql(self._schema_brief(tier, q), q, sql, res.reason)
            if not sql2 or sql2.lower() == sql.lower():
                break                                  # no new idea -> stop
            sql = sql2
            self._emit("sql", sql.replace("\n", " ")[:200])
            res = self.gw.query_sql(self.db, sql, tier=tier)
        if res.refused:
            self._emit("gateway-guard", f"REFUSED — {res.reason}")
            return Answer(f"I can't answer that as asked — {res.reason}.", "sql", refused=True)
        # [magicai patch: zero-result-retry] re-derive a count/aggregate query that came
        # back empty/scalar-0 (likely a wrong join), keeping the prior result if a retry
        # errors. This is what turns the flaky "0 students below 80%" into the real count.
        def _empty0(r):
            return (not r.rows) or (len(r.rows) == 1 and len(r.columns) == 1
                                    and str(r.rows[0][0]).strip() in ("0", "0.0", "0.00"))
        _is_count = bool(_COUNT_Q.search(q or ""))
        ztry = 0
        while _is_count and _empty0(res) and ztry < _MAX_ZERO_RETRY:
            ztry += 1
            self._emit("sql-repair", f"0 for a count question — re-deriving the join (try {ztry}/{_MAX_ZERO_RETRY})")
            sqlz = self._repair_sql(self._schema_brief(tier, q), q, sql, _ZERO_HINT)
            if not sqlz or sqlz.strip().lower() == sql.strip().lower():
                break
            resz = self.gw.query_sql(self.db, sqlz, tier=tier)
            if resz.refused:            # the new attempt broke — keep the prior result
                break
            sql, res = sqlz, resz
            self._emit("sql", sql.replace("\n", " ")[:200])
        self._emit("gateway-guard", f"ok · {len(res.rows)} row(s) · {res.elapsed_ms}ms")
        # [magicai patch: rows-in-trace + rows-sql] emit the post-guard rows (banned-dropped,
        # k-anon'd, PII-masked) + the executed SQL so the web UI can render a paginated
        # result table and pin a dashboard tile. Capped at 500 (the UI pages through them).
        self._emit("rows", __import__("json").dumps(
            {"columns": list(res.columns), "rows": [list(r) for r in res.rows[:500]],
             "sql": sql}, default=str))
        # anchor any named entity in the question (e.g. "Patna" in "Patna projects")
        topic = self._topic_for(q)
        self.mem.note([(topic, "", pn) for pn in proper_nouns(q)], tier, "sql")
        # Per-CELL stringify (not str(tuple)): str(tuple) emits Python reprs like
        # Decimal('66442956.0') / datetime(...) into the prompt, which the model then
        # parrots verbatim into the answer. Matches the agent path's CSV formatting.
        # None -> "" for clean prose. (magicai patch: clean-sql-rows)
        # Inline rows the MODEL formats are capped (token-typing a big table is the slow
        # part of a turn) — the full result is in the UI's paginated table (rows event).
        _cap = int(os.environ.get("KGBOT_FMT_ROWS", "15"))
        _shown = res.rows[:_cap]
        rows = "\n".join(", ".join("" if c is None else str(c) for c in r)
                         for r in _shown) or "(no rows)"
        self._emit("summarize", "phrasing the answer from the rows")
        # Tell the model the true total so it doesn't claim "all available" when the
        # listing is truncated; the UI table below shows every row.
        _hdr = f"Columns: {res.columns}\nTotal rows: {len(res.rows)}" + (
            f" (showing the first {len(_shown)} here; the full table is shown below the answer)"
            if len(res.rows) > len(_shown) else "")
        try:
            body = self._synth(FMT_SYS + "\n\n" + self._domain_brief_block(),
                               f"{_hdr}\nRows:\n{rows}\n\nQuestion: {q}")
        except LLMUnavailable:
            body = f"Columns {res.columns}; {len(res.rows)} row(s): {rows}"
        # [magicai patch: zero-result-guard] an empty / scalar-0 count is often a wrong
        # query (skipped a per-entity GROUP BY or a multi-hop join), not a true zero —
        # caveat it instead of asserting 0. Never fabricates data.
        import re as _re
        _empty = not res.rows
        _zero_scalar = (len(res.rows) == 1 and len(res.columns) == 1
                        and str(res.rows[0][0]).strip() in ("0", "0.0", "0.00"))
        if (_empty or _zero_scalar) and _re.search(
                r"\bhow many\b|\bhow much\b|\bnumber of\b|\bcount\b|\btotal\b|\bbelow\b|\babove\b|\bunder\b|\bover\b",
                (q or "").lower()):
            body += ("\n\n_(Note: this returned none/0. If you expected results, the metric "
                     "may need a different computation — e.g. aggregating per entity "
                     "(GROUP BY + HAVING) or joining through a relationship — try rephrasing.)_")
        return self._finish(body, "sql", rows=res.rows)
