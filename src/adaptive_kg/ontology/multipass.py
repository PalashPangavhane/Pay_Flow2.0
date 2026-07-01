"""Multi-pass ontology designer.

The single-pass `propose()` (kept for fast iteration) lost 76% of entity
coverage on a real DB because it dove into one subsystem and stopped. This
module fixes that by structuring the design as a sequence of focused passes:

  1. module_triage    — identify business subsystems before designing anything
  2. module_entities  — design entities + cards for each module separately
  3. edge_discovery   — find edges, especially cross-module ones
  4. naming_normalize — consolidate synonyms (Candidate==Person, etc.)
  5. coverage_critique— explicitly check for missed >10k-row tables
  6. gold_coverage    — check the proposed ontology against real user questions
  7. repair           — auto-fix anything the deterministic validator rejects

Each pass writes a checkpoint to `ontologies/<name>/passes/N_<slug>.{json,yaml}`
so a long run is resumable and inspectable per stage.

A pass that fails returns `state.errors` rather than raising — the orchestrator
decides whether to skip, retry, or abort.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from adaptive_kg.config import TomlConfig
from adaptive_kg.llm.client import LLMClient, LLMError
from adaptive_kg.ontology.propose import _shrink_profile  # reuse profile shrinker
from adaptive_kg.ontology.schema import (
    Edge, Entity, GraphPath, Ontology, PathHop, save as save_ontology,
)
from adaptive_kg.ontology.validate import validate as validate_ontology


# ─── State ──────────────────────────────────────────────────────────────

@dataclass
class Module:
    name: str
    purpose: str
    tables: list[str]


@dataclass
class PassState:
    profile: dict[str, Any]
    mission: str
    gold_questions: list[str] = field(default_factory=list)
    modules: list[Module] = field(default_factory=list)
    entities: list[Entity] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    rename_map: dict[str, str] = field(default_factory=dict)
    additions: list[str] = field(default_factory=list)
    graph_paths: list[GraphPath] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def ontology(self) -> Ontology:
        return Ontology(mission=self.mission, entities=self.entities,
                        edges=self.edges, graph_paths=self.graph_paths)


# ─── Helpers ────────────────────────────────────────────────────────────

def _ckpt_dir(cfg: TomlConfig, name: str) -> Path:
    p = cfg.paths.ontologies / name / "passes"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_ckpt(cfg: TomlConfig, name: str, slug: str, payload: dict | list) -> None:
    path = _ckpt_dir(cfg, name) / f"{slug}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))


def _traced_chat(
    llm: LLMClient,
    cfg: TomlConfig,
    db_name: str,
    slug: str,
    *,
    system: str | None,
    user: str,
    max_tokens: int | None = None,
):
    """llm.chat() + dump prompts/content/reasoning to passes/<slug>.trace.md.

    Trace files are the diagnostic surface for why a pass produced what it
    did — including any provider-specific `reasoning` field the endpoint
    returns for internal diagnostics."""
    resp = llm.chat(system=system, user=user, max_tokens=max_tokens)
    path = _ckpt_dir(cfg, db_name) / f"{slug}.trace.md"
    body = (
        f"# {slug}\n\n"
        f"- model: `{llm.cfg.model}`\n"
        f"- temperature: {llm.cfg.temperature}\n"
        f"- thinking: {getattr(llm.cfg, 'thinking', False)}\n"
        f"- max_tokens: {max_tokens or llm.cfg.max_tokens}\n"
        f"- finish_reason: {resp.finish_reason}\n"
        f"- usage: {resp.usage}\n\n"
        f"## SYSTEM\n```\n{system or ''}\n```\n\n"
        f"## USER\n```\n{user}\n```\n\n"
        f"## CONTENT ({len(resp.content)} chars)\n```\n{resp.content}\n```\n\n"
        f"## REASONING ({len(resp.reasoning)} chars)\n```\n{resp.reasoning}\n```\n"
    )
    path.write_text(body)
    return resp


def _extract_yaml(text: str) -> str:
    import re
    m = re.search(r"```(?:yaml)?\s*(.*?)```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


def _extract_json(text: str) -> Any:
    import re
    m = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    candidate = (m.group(1) if m else text).strip()
    return json.loads(candidate)


# ─── Pass 1: module triage ──────────────────────────────────────────────

P1_SYSTEM = """\
You are reading a Postgres schema profile. Identify the major business
subsystems / modules in this schema. DO NOT design entities yet. Just group
tables into modules based on naming prefixes, FK clusters, and semantic
purpose. Aim for 3–8 modules. Tables that are pure lookups/audit may be left
out; everything else should appear in some module.

Output ONLY JSON, no prose, inside a ```json fenced block."""


P1_USER = """\
Mission: {mission}

Profile (compressed):
```json
{profile}
```

Return a JSON array of modules:
```json
[
  {{"name": "Course Management",
    "purpose": "training curriculum, batches, attendance, assessments, certificates",
    "tables": ["public.cm_batches", "public.cm_attendances", ...]}},
  ...
]
```
"""


def pass1_module_triage(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    ckpt = _ckpt_dir(cfg, db_name) / "1_modules.json"
    if ckpt.exists():
        modules_raw = json.loads(ckpt.read_text())
        state.modules = [Module(**m) for m in modules_raw]
        return
    profile = _shrink_profile(state.profile)
    resp = _traced_chat(
        llm, cfg, db_name, "1_module_triage",
        system=P1_SYSTEM,
        user=P1_USER.format(mission=state.mission, profile=json.dumps(profile, indent=2)),
        max_tokens=8000,
    )
    try:
        modules_raw = _extract_json(resp.content)
    except Exception as e:
        state.errors.append(f"pass1 parse: {e}; head={resp.content[:200]!r}")
        return
    state.modules = [Module(name=m["name"], purpose=m.get("purpose", ""),
                            tables=m.get("tables", [])) for m in modules_raw]
    _write_ckpt(cfg, db_name, "1_modules", [m.__dict__ for m in state.modules])


# ─── Pass 2: per-module entity design ───────────────────────────────────

P2_SYSTEM = """\
You are designing the entities + card-text templates for ONE business module.
Use ONLY the tables in the provided module list. Skip tables that are pure
audit/lookup unless they're central.

Output a YAML document inside a ```yaml fenced block, with this shape:

```yaml
entities:
  - name: Person          # PascalCase singular
    source_table: public.x
    primary_key: id
    natural_keys: []
    pii_columns: []       # any PII-like columns
    description: "..."
    card_template: |
      Multi-sentence NL summary using only {{ column }} placeholders
      that exist in source_table.
```

Hard rules:
- Use ONLY columns that exist in the profile. NEVER invent.
- Cards should mention business-meaningful columns (status, dates, scores,
  names). Skip noise columns (creator_id, updater_id, deleted flags).
- One entity per significant table. Merge tightly-coupled tables only if their
  PK relationship is 1:1.
- Prefer canonical names (Person not Candidate, Opening not JobOpening,
  Attendance not AttendanceRecord)."""


P2_USER = """\
Module name: {module_name}
Module purpose: {module_purpose}

Tables in this module (with their columns + row counts):
```json
{module_tables}
```

Design entities for this module.
"""


def _wide_split_config() -> tuple[bool, int]:
    """Read bypasses.yaml for wide_table_split.{enabled, width_threshold}.
    Returns sane defaults if missing so the pipeline still runs without the
    bypass file."""
    try:
        from adaptive_kg.bypasses.config import load as _bp_load
        bp = _bp_load()
        rule = bp.get("wide_table_split", {})
        return bool(rule.get("enabled", False)), int(rule.get("width_threshold", 50))
    except Exception:
        return False, 50


def _split_module_for_wide_tables(rows: list[dict], threshold: int) -> list[list[dict]]:
    """Bin a module's tables into batches the LLM can comfortably digest.

    Any table with > threshold columns gets its own batch (large-model thinking
    burn scales with the prompt's column count). Narrower tables share one
    batch. Returns a list of batches; each batch is a list of table dicts."""
    wide = [t for t in rows if len(t.get("columns", [])) > threshold]
    narrow = [t for t in rows if len(t.get("columns", [])) <= threshold]
    batches: list[list[dict]] = []
    for w in wide:
        batches.append([w])
    if narrow:
        batches.append(narrow)
    return batches or [rows]  # always at least one batch


def pass2_module_entities(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    """Per-module entity design with per-module resume + wide-table split.

    The 2_entities.json checkpoint marks the WHOLE pass as done. But individual
    2_module_NN_*.json checkpoints let us skip modules that already succeeded
    when we re-run after a fix. Delete 2_entities.json (and the failing
    module's per-module file) to retry only the missing pieces.

    Wide-table split (L1 bypass `wide_table_split`): when a module contains a
    table wider than the configured threshold, that table is sent as its OWN
    LLM call rather than batched with the rest of the module. Large-model
    thinking-token burn scales with the table-column count; isolating the
    wide tables prevents the per-module call from blowing the budget."""
    final_ckpt = _ckpt_dir(cfg, db_name) / "2_entities.json"
    if final_ckpt.exists():
        state.entities = [Entity.model_validate(e) for e in json.loads(final_ckpt.read_text())]
        return
    table_index = {t["name"]: t for t in _shrink_profile(state.profile)["tables"]}
    split_enabled, split_threshold = _wide_split_config()
    all_entities: list[Entity] = []
    for i, mod in enumerate(state.modules):
        slug = _slug(mod.name)
        per_mod_ckpt = _ckpt_dir(cfg, db_name) / f"2_module_{i:02d}_{slug}.json"
        rows = [table_index[t] for t in mod.tables if t in table_index]
        if not rows:
            continue
        if per_mod_ckpt.exists():
            data = json.loads(per_mod_ckpt.read_text())
        else:
            # L1 bypass `wide_table_split`: split this module into batches so
            # wide tables (50+ cols) get their own LLM call. Without this, a
            # single mega-prompt blows the thinking budget and the
            # whole module's design call truncates with empty content.
            batches = (
                _split_module_for_wide_tables(rows, split_threshold)
                if split_enabled else [rows]
            )
            data = {"entities": []}
            for b_idx, batch in enumerate(batches):
                tag = f"{slug}" if len(batches) == 1 else f"{slug}_batch{b_idx}"
                try:
                    resp = _traced_chat(
                        llm, cfg, db_name,
                        f"2_module_{i:02d}_{tag}",
                        system=P2_SYSTEM,
                        user=P2_USER.format(
                            module_name=f"{mod.name} (batch {b_idx + 1}/{len(batches)})" if len(batches) > 1 else mod.name,
                            module_purpose=mod.purpose,
                            module_tables=json.dumps(batch, indent=2),
                        ),
                        # 32k headroom: /no_think on the system prompt usually
                        # keeps the model well under 5k completion tokens, but on
                        # truly wide single-table batches it can still climb.
                        max_tokens=32000,
                    )
                    batch_data = yaml.safe_load(_extract_yaml(resp.content)) or {}
                    data["entities"].extend(batch_data.get("entities", []))
                except LLMError as e:
                    state.errors.append(f"pass2 module={mod.name} {tag}: {e}")
                    continue
            _write_ckpt(cfg, db_name, f"2_module_{i:02d}_{slug}", data)
        for ent_raw in data.get("entities", []):
            try:
                all_entities.append(Entity.model_validate(ent_raw))
            except Exception as ee:
                state.errors.append(f"pass2 module={mod.name} entity-parse: {ee}")
    state.entities = _dedupe_entities(all_entities)
    _write_ckpt(cfg, db_name, "2_entities", [e.model_dump() for e in state.entities])


def _dedupe_entities(entities: list[Entity]) -> list[Entity]:
    """If two passes proposed the same entity, keep the one with the longer card."""
    by_name: dict[str, Entity] = {}
    for e in entities:
        prior = by_name.get(e.name)
        if prior is None or len(e.card_template) > len(prior.card_template):
            by_name[e.name] = e
    return list(by_name.values())


# ─── Pass 3: edge discovery ─────────────────────────────────────────────

P3_SYSTEM = """\
You are finding relationship EDGES between entities. The entities have
already been designed; do NOT create new entities here.

Output a YAML document inside ```yaml with this shape:

```yaml
edges:
  - name: ENROLLED_IN          # UPPER_SNAKE
    from_entity: Person
    to_entity:   Batch
    via_table:   public.cm_enrollments
    from_column: candidate_id  # column in via_table — must be MOSTLY NON-NULL
    to_column:   batch_id
    description: "..."
```

Key concept — via_table:
- via_table is the source table that physically carries the join. It CAN BE
  any table in the candidate list below — INCLUDING tables already used as
  entity sources. Many real link tables (e.g. cm_enrollments) are BOTH an
  entity AND the link between two other entities. That is normal — USE THEM.
- Each candidate is annotated with `is_entity_source` and `entity_name` so
  you know which entity (if any) it also backs. Don't avoid such tables —
  they ARE the right via_table for cross-entity edges.

Common edge patterns (use these as templates):
1. Table with 2+ FK columns → an edge between the two entities those FKs
   point at, via this table.
     cm_enrollments(candidate_id, batch_id) → Candidate ENROLLED_IN Batch
     cm_batch_trainers(batch_id, trainer_id) → Trainer TRAINED Batch
     cm_attendances(enrollment_id, session_id) → Enrollment ATTENDED Session
2. Entity table with an FK to another entity → an edge from this entity to
   that one, via this same table.
     placements.employer_id → Candidate PLACED_WITH Employer via placements
     sanction_projects.funder_id → SanctionProject FUNDED_BY Funder via sanction_projects

Hard rules:
- Use ONLY entity names from the entity list.
- Use ONLY tables + columns from the candidate list below.
- NEVER invent column names. Quote them exactly from `fk_like_columns`.
- CRITICAL: choose join columns where `null_frac` is LOW (near 0.0). Columns
  with `null_frac >= 0.95` are essentially empty and CANNOT be used.
- Columns with declared `fk` metadata are confirmed joins — prefer them when
  available; the type+null_frac just disambiguates among heuristic candidates.
- Prioritize cross-module edges (Person ↔ Batch, Batch ↔ Funder, etc.) — these
  are the ones that unlock the most user questions.
- Prefer canonical verb names: ENROLLED_IN, FUNDED_BY, TRAINED_BY, ATTENDED,
  ASSESSED_IN, EARNED_CERTIFICATE, PLACED_WITH, LIVES_AT, BELONGS_TO, FOR.

Be thorough. A missing edge breaks user questions; a slightly-imperfect verb
name is a minor cleanup. Aim for one edge per real semantic relationship in
the schema. On a 30+ entity OLTP schema, 15-30 edges is a typical target.
"""


P3_USER = """\
Entities (each backed by `source_table`; PK is the join target on the entity side):
```json
{entities}
```

Profile join hints — declared FKs + heuristic joins (HIGHEST-confidence signal):
```json
{joins}
```

Candidate tables for via_table. Each is annotated with:
- `is_entity_source` + `entity_name`: whether this table also backs an entity
- `fk_count`: # of FK-shaped columns (2+ = link-table shape, prioritize these)
- `fk_like_columns`: each with type, null_frac (0.0 = full, 1.0 = empty), fk metadata
```json
{via_candidates}
```
"""


def _build_via_candidates(state: PassState, max_tables: int = 50) -> list[dict]:
    """List every table that could host an edge — INCLUDING tables that are
    already entity sources.

    The prior implementation excluded entity-source tables. That made the
    candidate list collapse to audit/postgis junk on real schemas (because
    every link-shaped table in this codebase is also an entity: cm_enrollments
    is Enrollment AND the link from Student to Batch; cm_batch_trainers is
    BatchTrainer AND the link from Batch to Trainer; etc.). The model — every
    model we tested — saw no usable link tables and emitted 0 edges. Thinking
    private-planning traces helped surface this during debugging.

    Each candidate carries:
      - table              : source table name
      - row_count
      - is_entity_source   : True if this table backs an entity
      - entity_name        : name of that entity (if any)
      - fk_count           : # of non-PK FK-shaped columns (2+ = link-table shape)
      - fk_like_columns    : PK + FK-shaped columns with type + null_frac + fk

    Ranking: link-shaped tables (fk_count desc) first, then row_count desc.
    Capped so the prompt stays bounded.
    """
    entity_by_source = {e.source_table: e.name for e in state.entities}
    out = []
    for t in state.profile.get("tables", []):
        if (t.get("row_count") or 0) < 10:
            continue
        join_cols = []
        for c in t["columns"]:
            is_pk = c.get("is_pk")
            is_id_col = c["name"].endswith("_id")
            has_fk = bool(c.get("fk"))
            if is_pk or is_id_col or has_fk:
                join_cols.append({
                    "name": c["name"],
                    "type": c.get("type"),
                    "is_pk": is_pk,
                    "null_frac": c.get("null_frac"),
                    "fk": c.get("fk"),
                })
        fk_count = sum(1 for c in join_cols if not c["is_pk"])
        if fk_count == 0:
            # PK-only tables can't host an edge; skip.
            continue
        out.append({
            "table": t["name"],
            "row_count": t["row_count"],
            "is_entity_source": t["name"] in entity_by_source,
            "entity_name": entity_by_source.get(t["name"]),
            "fk_count": fk_count,
            "fk_like_columns": join_cols,
        })
    out.sort(key=lambda x: (-x["fk_count"], -(x.get("row_count") or 0)))
    return out[:max_tables]


def pass3_edge_discovery(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    entities_brief = [{"name": e.name, "source_table": e.source_table,
                       "primary_key": e.primary_key} for e in state.entities]
    via_candidates = _build_via_candidates(state)
    resp = _traced_chat(
        llm, cfg, db_name, "3_edge_discovery",
        system=P3_SYSTEM,
        user=P3_USER.format(
            entities=json.dumps(entities_brief, indent=2),
            joins=json.dumps(state.profile["joins"], indent=2),
            via_candidates=json.dumps(via_candidates, indent=2),
        ),
        max_tokens=24000,
    )
    data = yaml.safe_load(_extract_yaml(resp.content)) or {}
    edges: list[Edge] = []
    for raw in data.get("edges", []):
        try:
            edges.append(Edge.model_validate(raw))
        except Exception as e:
            state.errors.append(f"pass3 edge-parse: {e}; raw={raw}")
    state.edges = edges
    _write_ckpt(cfg, db_name, "3_edges", [e.model_dump() for e in state.edges])


# ─── Pass 4: naming normalization ───────────────────────────────────────

P4_SYSTEM = """\
You are normalizing entity and edge names so the ontology uses one canonical
name per concept. DO NOT change source_table, primary_key, or any structural
field — only rename `name`, `from_entity`, `to_entity`.

Output JSON:
```json
{
  "entity_renames": {"OldName": "NewName", ...},
  "edge_renames":   {"OLD_NAME": "NEW_NAME", ...}
}
```

Prefer canonical names that a domain user would say:
- Person (not Candidate / Profile / Beneficiary)
- Opening (not JobOpening / Vacancy)
- Center (not TrainingCenter)
- Batch (not Cohort)
- Trainer (not Faculty / Instructor)
- Funder (not Sponsor / Donor)
- LIVES_AT, ENROLLED_IN, FUNDED_BY, TRAINED_BY, ATTENDED, PLACED_WITH

If an entity name is already canonical, omit it from the map. If two entities
collapse into one (e.g. Candidate and Profile both being Person), rename both
to Person — the materializer will warn about the duplicate and you can resolve
it manually (rare)."""


P4_USER = """\
Current entities: {entities}
Current edges: {edges}

Return the rename map.
"""


def pass4_naming_normalize(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    ent_names = [e.name for e in state.entities]
    edge_names = [e.name for e in state.edges]
    resp = _traced_chat(
        llm, cfg, db_name, "4_naming_normalize",
        system=P4_SYSTEM,
        user=P4_USER.format(entities=ent_names, edges=edge_names),
        max_tokens=16000,
    )
    try:
        payload = _extract_json(resp.content)
    except Exception as e:
        state.errors.append(f"pass4 parse: {e}")
        return
    ent_renames: dict[str, str] = payload.get("entity_renames", {}) or {}
    edge_renames: dict[str, str] = payload.get("edge_renames", {}) or {}
    state.rename_map = {**ent_renames, **edge_renames}

    # Apply.
    for e in state.entities:
        if e.name in ent_renames:
            e.name = ent_renames[e.name]
    for edge in state.edges:
        if edge.name in edge_renames:
            edge.name = edge_renames[edge.name]
        if edge.from_entity in ent_renames:
            edge.from_entity = ent_renames[edge.from_entity]
        if edge.to_entity in ent_renames:
            edge.to_entity = ent_renames[edge.to_entity]
    state.entities = _dedupe_entities(state.entities)
    _write_ckpt(cfg, db_name, "4_rename_map", payload)


# ─── Pass 5: coverage critique ──────────────────────────────────────────

P5_SYSTEM = """\
You are auditing an ontology for coverage. For EVERY unused table provided
below — regardless of row count — decide:

  - "skip"    : pure audit/log/lookup/archival data — leave out
  - "entity"  : add as an entity (queryable thing the user will ask about)
  - "via"     : add as a link-table for some edge (joins two existing entities)

CRITICAL: Small tables (10-5000 rows) are OFTEN semantically central.
Examples that look small but ARE entities:
  - centers (training centers, ~few hundred rows) → Center
  - funders / sponsors (~hundred rows) → Funder
  - trainers / instructors (~few thousand) → Trainer
  - sanction_projects (~few hundred) → SanctionProject
Do NOT skip these just because they're small. Skip only if the table is
truly an audit log, archival mirror, or system table.

Output JSON:
```json
{
  "missed": [
    {"table": "public.cm_centers", "verdict": "entity",
     "reason": "training center, central to every attendance/cohort question",
     "suggested_name": "Center"},
    ...
  ]
}
```

If the mission talks about funders/trainers/centers/projects, you MUST emit
an entity for the corresponding table even if it has <500 rows."""


P5_USER = """\
Mission: {mission}

Tables (row_count > 10000) not currently used:
```json
{candidates}
```

Currently proposed entities: {entity_names}
"""


def pass5_coverage_critique(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    """Surface EVERY unused table, regardless of size — small lookup tables
    (centers, funders, trainers) are often semantically central even though
    they have <1k rows. The LLM decides skip/entity/via per-table."""
    used = {e.source_table for e in state.entities} | {ed.via_table for ed in state.edges}
    candidates = []
    for t in state.profile["tables"]:
        if t["name"] not in used:
            candidates.append({
                "name": t["name"],
                "row_count": t["row_count"] or 0,
                "columns": [c["name"] for c in t["columns"][:30]],
            })
    if not candidates:
        return
    resp = _traced_chat(
        llm, cfg, db_name, "5_coverage_critique",
        system=P5_SYSTEM,
        user=P5_USER.format(
            mission=state.mission,
            candidates=json.dumps(candidates, indent=2),
            entity_names=[e.name for e in state.entities],
        ),
        max_tokens=16000,   # was 6000 — long-context thinking blew through it
    )
    try:
        payload = _extract_json(resp.content)
    except Exception as e:
        state.errors.append(f"pass5 parse: {e}")
        return
    state.additions = [m["table"] for m in payload.get("missed", []) if m.get("verdict") == "entity"]
    _write_ckpt(cfg, db_name, "5_coverage", payload)

    # Re-run pass2 design narrowly on the additions.
    if state.additions:
        table_index = {t["name"]: t for t in _shrink_profile(state.profile)["tables"]}
        rows = [table_index[t] for t in state.additions if t in table_index]
        try:
            resp = _traced_chat(
                llm, cfg, db_name, "5b_additions",
                system=P2_SYSTEM,
                user=P2_USER.format(
                    module_name="Missed-Coverage Additions",
                    module_purpose="Tables flagged by coverage critique as missing core entities",
                    module_tables=json.dumps(rows, indent=2),
                ),
                max_tokens=16000,
            )
            data = yaml.safe_load(_extract_yaml(resp.content)) or {}
            for ent_raw in data.get("entities", []):
                try:
                    state.entities.append(Entity.model_validate(ent_raw))
                except Exception as ee:
                    state.errors.append(f"pass5 add-parse: {ee}")
            state.entities = _dedupe_entities(state.entities)
            _write_ckpt(cfg, db_name, "5b_added_entities", data)
        except LLMError as e:
            state.errors.append(f"pass5 add: {e}")


# ─── Pass 6: gold-set coverage check ────────────────────────────────────

P6_SYSTEM = """\
You are checking whether a proposed KG ontology can answer the real questions
a user will ask. For each question, decide:

  - "answerable" : current entities + columns are enough
  - "partial"    : some pieces present but key entity/column missing — list them
  - "needs_sql"  : aggregation / time-window / cohort — needs entity_* tables
                   but the entity exists, so it's answerable via SQL agent
  - "out_of_scope": prediction/scoring/ML — not addressable by KG alone

Output JSON:
```json
{
  "per_question": [
    {"id": "g01", "verdict": "needs_sql", "missing": [],
     "needs_columns": ["center.zone", "attendance.date"]},
    ...
  ],
  "structural_gaps": [
    {"need": "entity", "name": "Attendance",
     "reason": "every attendance question needs row-level access"}
  ]
}
```
"""


P6_USER = """\
Entities: ```json
{entities}
```
Edges: ```json
{edges}
```

Gold-set questions: ```json
{questions}
```
"""


def pass6_gold_coverage(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    if not state.gold_questions:
        return
    ent_brief = [{"name": e.name, "source_table": e.source_table,
                  "columns_in_card": _placeholders(e.card_template)} for e in state.entities]
    edge_brief = [{"name": e.name, "from": e.from_entity, "to": e.to_entity} for e in state.edges]
    resp = _traced_chat(
        llm, cfg, db_name, "6_gold_coverage",
        system=P6_SYSTEM,
        user=P6_USER.format(
            entities=json.dumps(ent_brief, indent=2),
            edges=json.dumps(edge_brief, indent=2),
            questions=json.dumps(state.gold_questions, indent=2),
        ),
        max_tokens=16000,
    )
    try:
        payload = _extract_json(resp.content)
    except Exception as e:
        state.errors.append(f"pass6 parse: {e}")
        return
    _write_ckpt(cfg, db_name, "6_gold_coverage", payload)
    # Any structural gaps marked `entity` → feed back as additions and re-run pass2.
    new_targets = [g["name"] for g in payload.get("structural_gaps", []) if g.get("need") == "entity"]
    if new_targets:
        # Find candidate source tables by name match. Best-effort; user can edit.
        table_names = {t["name"]: t for t in state.profile["tables"]}
        hints = []
        for nm in new_targets:
            for tname in table_names:
                if nm.lower() in tname.lower():
                    hints.append(table_names[tname]["name"])
        if hints:
            state.additions.extend(hints)


def _placeholders(template: str) -> list[str]:
    import re
    return list(dict.fromkeys(re.findall(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", template)))


# ─── Pass 7: repair loop (validator-driven) ─────────────────────────────

P7_SYSTEM = """\
The deterministic validator found errors in the ontology. Fix ONLY those
errors. Return the FULL corrected ontology as YAML inside a ```yaml block.
Do not add new entities or edges; only repair the flagged ones (e.g. remove
a natural_key that doesn't exist, fix a wrong column name, remove an edge
whose via_table doesn't exist)."""


P7_USER = """\
Errors:
{errors}

Current ontology:
```yaml
{ontology_yaml}
```

Available profile (for reference — only use columns that exist):
```json
{profile}
```
"""


def pass7_repair(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str, max_attempts: int = 2) -> None:
    for attempt in range(max_attempts):
        ont = state.ontology()
        rpt = validate_ontology(ont, state.profile)
        if rpt.ok:
            return
        err_text = "\n".join(f"  - {i.location}: {i.message}" for i in rpt.errors)
        resp = _traced_chat(
            llm, cfg, db_name, f"7_repair_attempt_{attempt}",
            system=P7_SYSTEM,
            user=P7_USER.format(
                errors=err_text,
                ontology_yaml=yaml.safe_dump(ont.model_dump(mode="json"), sort_keys=False),
                profile=json.dumps(_shrink_profile(state.profile), indent=2),
            ),
            max_tokens=24000,
        )
        try:
            fixed = yaml.safe_load(_extract_yaml(resp.content))
            new_ont = Ontology.model_validate(fixed)
        except Exception as e:
            state.errors.append(f"pass7 attempt {attempt}: {e}")
            return
        state.entities = new_ont.entities
        state.edges = new_ont.edges
        _write_ckpt(cfg, db_name, f"7_repair_attempt_{attempt}", fixed)


# ─── Pass 8: per-entity dossier generation ──────────────────────────────

P8_SYSTEM = """\
You are writing a compact BRIEFING ("dossier") for each knowledge-graph entity,
to be read by a downstream chatbot that answers analytical questions over this
data. The dossier teaches the chatbot what the entity MEANS so it doesn't have
to re-derive it at query time.

For EACH entity you are given its columns, its one-line description, and the
relationships it participates in. Write a dossier with EXACTLY these labelled
lines (omit a line only if you genuinely have nothing for it):

  What it represents: <1-2 plain sentences — the real-world thing, not the table>
  Key columns: <the 3-6 columns that matter for analysis, each with a hint of
    kind: categorical / numeric / date / identifier / text. For a categorical
    column, state its REAL values from the sample_values given — e.g. if
    sample_values are admitted/active/deleted write "status (categorical:
    admitted/active/deleted)". NEVER invent value domains like "open/closed" when
    samples show otherwise.>
  Connected to: <each connected entity with the relationship verb and WHY you'd
    traverse it, e.g. "Batch (ENROLLED_IN) — which cohort a person trained in">
  Typical questions: <2-3 real questions an analyst would ask about this entity.
    Ground them in the real columns/values. Do NOT propose a metric that is
    tautological — e.g. a "lead → person conversion rate" when every lead already
    has a person profile is ~100% and useless; a real conversion rate uses the
    outcome status value (e.g. status='admitted').>
  Pitfalls: <query gotchas — especially text-categorical columns that must use
    COUNT(*) FILTER not SUM/AVG, or columns that look numeric but aren't. Omit
    if none.>

Be concrete and SHORT. No marketing language. Use only columns that exist, and
when sample_values are provided for a column, your value descriptions MUST match
them — do not guess.

Output ONLY a YAML map of entity-name to dossier text, inside a ```yaml block:

```yaml
Person: |
  What it represents: ...
  Key columns: ...
  Connected to: ...
  Typical questions: ...
  Pitfalls: ...
Batch: |
  What it represents: ...
```"""


P8_USER = """\
Mission: {mission}

Write dossiers for these entities:
```json
{entities}
```
"""


def _parse_dossier_yaml(content: str):
    """Parse the dossier batch response, salvaging the common truncation case.

    When a batch truncates at max_tokens there is no closing ``` fence, so
    _extract_yaml() returns the whole text INCLUDING the leading '```yaml'
    line — which isn't valid YAML and raises. We retry after stripping a stray
    leading fence and dropping a trailing partial block, so the complete
    earlier dossiers in the batch are still recovered instead of all lost."""
    import yaml as _yaml
    text = _extract_yaml(content)
    try:
        return _yaml.safe_load(text) or {}
    except Exception:
        pass
    # Salvage: drop a stray leading fence line, then progressively trim from the
    # end until it parses (discarding the truncated final block).
    lines = text.splitlines()
    if lines and lines[0].lstrip().startswith("```"):
        lines = lines[1:]
    while lines:
        try:
            parsed = _yaml.safe_load("\n".join(lines))
            if parsed:
                return parsed
        except Exception:
            pass
        lines = lines[:-1]
    return {}


def _entity_context_for_dossier(ent: Entity, table_index: dict, edges: list[Edge]) -> dict:
    """Assemble the compact context one entity needs for its dossier: its
    columns (from the profile), description, and the edges it participates in."""
    tbl = table_index.get(ent.source_table, {})
    cols = []
    for c in (tbl.get("columns", []) or [])[:30]:
        if isinstance(c, dict):
            col = {"name": c.get("name", ""), "type": c.get("type", "")}
            # Include OBSERVED sample values so the LLM grounds categorical
            # descriptions in real data instead of guessing. Without this the
            # dossier said `status (categorical: open, closed)` when the actual
            # values are admitted/active/deleted, and proposed a tautological
            # "lead conversion rate" — both then misled the chatbot at query time.
            sv = c.get("sample_values") or []
            if sv:
                col["sample_values"] = [str(s) for s in sv[:8]]
            cols.append(col)
        else:
            cols.append({"name": str(c), "type": ""})
    connected = []
    for e in edges:
        if e.from_entity == ent.name:
            connected.append({"entity": e.to_entity, "verb": e.name, "direction": "out"})
        elif e.to_entity == ent.name:
            connected.append({"entity": e.from_entity, "verb": e.name, "direction": "in"})
    return {
        "name": ent.name,
        "source_table": ent.source_table,
        "description": ent.description,
        "columns": cols,
        "relationships": connected[:10],
    }


def pass8_dossier_gen(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    """Author a per-entity dossier (richer briefing) for every entity.

    Runs LAST (after repair) so entities + edges are final — the dossier's
    "Connected to" section is derived from the finalized edge set. Entities are
    batched to keep prompts digestible. Resumable via 8_dossiers.json.

    On any per-batch failure the pass records an error and continues; entities
    in a failed batch simply keep an empty dossier (kgbot falls back to the
    one-line description). The dossier is enrichment, never required."""
    ckpt = _ckpt_dir(cfg, db_name) / "8_dossiers.json"
    if ckpt.exists():
        dossiers = json.loads(ckpt.read_text())
        names = {e.name for e in state.entities}
        for ent in state.entities:
            if ent.name in dossiers:
                ent.dossier = dossiers[ent.name]
        # Observability: a stale checkpoint (entity renamed by pass4/7 on a
        # re-run) leaves orphan keys that no longer match — flag them so the
        # silent quality regression is visible in 0_errors.json.
        orphans = set(dossiers) - names
        if orphans:
            state.errors.append(f"pass8 resume: stale dossier keys not matched "
                                f"(entities renamed since checkpoint?): {sorted(orphans)}")
        return
    if not state.entities:
        return
    table_index = {t["name"]: t for t in _shrink_profile(state.profile)["tables"]}
    dossiers: dict[str, str] = {}
    BATCH = 6
    batches = [state.entities[i:i + BATCH] for i in range(0, len(state.entities), BATCH)]
    for b_idx, batch in enumerate(batches):
        ctx = [_entity_context_for_dossier(e, table_index, state.edges) for e in batch]
        finish = "?"
        try:
            resp = _traced_chat(
                llm, cfg, db_name, f"8_dossier_batch{b_idx:02d}",
                system=P8_SYSTEM,
                user=P8_USER.format(mission=state.mission, entities=json.dumps(ctx, indent=2)),
                max_tokens=16000,
            )
            finish = getattr(resp, "finish_reason", "?")
            parsed = _parse_dossier_yaml(resp.content)
        except LLMError as e:
            state.errors.append(f"pass8 batch{b_idx}: {e}")
            continue
        except Exception as e:
            # Include finish_reason: 'length' means the batch truncated at
            # max_tokens, which is a different (and actionable) cause than
            # genuinely malformed YAML.
            state.errors.append(
                f"pass8 batch{b_idx} parse (finish={finish}): {type(e).__name__}: {e}")
            continue
        before = len(dossiers)
        if isinstance(parsed, dict):
            for name, text in parsed.items():
                if isinstance(text, str) and text.strip():
                    dossiers[str(name)] = text.strip()
        # Diagnose batches that parsed but yielded nothing usable (wrong shape:
        # a YAML list, a bare scalar, or all-nested-mapping values).
        if len(dossiers) == before:
            state.errors.append(
                f"pass8 batch{b_idx}: parsed {type(parsed).__name__} but 0 usable "
                f"dossiers (finish={finish})")
    for ent in state.entities:
        if ent.name in dossiers:
            ent.dossier = dossiers[ent.name]
    _write_ckpt(cfg, db_name, "8_dossiers", dossiers)


# ─── Pass 9: graph-path enumeration (deterministic) ─────────────────────

# Bounds — keep the path set compact + useful, not exhaustive.
_PATH_MAX_HOPS = 3        # longest path to enumerate (1-hop is just an edge)
_PATH_MAX_TOTAL = 50      # cap on emitted paths, after deterministic sort


def _colliding_slugs(edges: list[Edge]) -> set:
    """Triples (from_entity, verb, to_entity) that appear on MORE THAN ONE edge.
    The materializer appends _2/_3 suffixes to disambiguate these in the
    physical edge_* table names, but a GraphPath/PathHop carries only the
    canonical triple — it cannot say WHICH collision member it means. So a path
    traversing such an edge would render an ambiguous (wrong-half) JOIN. We
    exclude these edges from path-finding entirely: better to omit a path than
    emit one pointing at the wrong physical relationship."""
    counts: dict[tuple, int] = {}
    for e in edges:
        if e.from_entity == e.to_entity:
            continue
        key = (e.from_entity, e.name, e.to_entity)
        counts[key] = counts.get(key, 0) + 1
    return {k for k, n in counts.items() if n > 1}


def _build_adjacency(edges: list[Edge]) -> dict[str, list[dict]]:
    """Undirected traversal graph. Each entity maps to a list of moves, where
    a move carries the edge's CANONICAL endpoints + a `forward` flag (True when
    moving along the edge's own from->to). Self-loops are dropped, and edges
    whose canonical triple collides (ambiguous physical table) are skipped so
    no emitted path can reference the wrong materialized edge table."""
    collisions = _colliding_slugs(edges)
    adj: dict[str, list[dict]] = {}
    for e in edges:
        if e.from_entity == e.to_entity:
            continue
        if (e.from_entity, e.name, e.to_entity) in collisions:
            continue
        adj.setdefault(e.from_entity, []).append(
            {"to": e.to_entity, "edge": e.name, "from_entity": e.from_entity,
             "to_entity": e.to_entity, "forward": True})
        adj.setdefault(e.to_entity, []).append(
            {"to": e.from_entity, "edge": e.name, "from_entity": e.from_entity,
             "to_entity": e.to_entity, "forward": False})
    # Deterministic neighbour order (by edge verb then target) so output is stable
    for node in adj:
        adj[node].sort(key=lambda m: (m["edge"], m["to"]))
    return adj


def _direct_pairs(edges: list[Edge]) -> set:
    """Unordered entity pairs that already have a direct (1-hop) edge — we don't
    emit multi-hop paths for those (the edge itself is enough)."""
    return {frozenset((e.from_entity, e.to_entity)) for e in edges
            if e.from_entity != e.to_entity}


def _shortest_paths(adj: dict, direct: set, entities: list[str]) -> list[GraphPath]:
    """For every ordered entity pair, BFS the shortest 2..MAX_HOPS path (no
    repeated entity). One path per (from, to) pair. Deterministic throughout."""
    out: list[GraphPath] = []
    for start in entities:
        # BFS from `start`; record first (shortest) path to each reachable node
        seen_targets: set[str] = set()
        queue = [(start, [])]   # (current_node, hops_so_far)
        while queue:
            node, hops = queue.pop(0)
            if len(hops) >= _PATH_MAX_HOPS:
                continue
            for mv in adj.get(node, []):
                nxt = mv["to"]
                if nxt == start or any(h["arrive"] == nxt for h in hops):
                    continue   # no cycles / no revisiting
                new_hops = hops + [{
                    "edge": mv["edge"], "from_entity": mv["from_entity"],
                    "to_entity": mv["to_entity"], "forward": mv["forward"],
                    "arrive": nxt,
                }]
                # Emit only for non-direct pairs, length >= 2, once per target
                if len(new_hops) >= 2 and nxt not in seen_targets \
                        and frozenset((start, nxt)) not in direct:
                    seen_targets.add(nxt)
                    out.append(GraphPath(
                        from_entity=start, to_entity=nxt,
                        hops=[PathHop(edge=h["edge"], from_entity=h["from_entity"],
                                      to_entity=h["to_entity"], forward=h["forward"])
                              for h in new_hops],
                        purpose=_path_purpose(start, nxt, new_hops),
                    ))
                queue.append((nxt, new_hops))
    return out


def _path_purpose(start: str, end: str, hops: list[dict]) -> str:
    """A readable chain description — deterministic, no LLM. Good enough for the
    chatbot to pick the right path; richer prose is a possible future pass."""
    chain = start + "".join(f" → {h['arrive']}" for h in hops)
    return f"Reach {end} from {start} via {chain}"


def pass9_graph_paths(state: PassState, llm: LLMClient, cfg: TomlConfig, db_name: str) -> None:
    """Enumerate bounded multi-hop relationship paths from the FINALIZED edge
    graph — ready JOIN templates the chatbot picks instead of inventing join
    chains. Fully DETERMINISTIC (no LLM): correct-by-construction, resumable,
    and re-running adds zero model cost. Runs after edges are final.

    Bounds: paths of 2..3 hops, one shortest path per ordered entity pair,
    capped at 50 total (sorted by hop-count then endpoint degree then name)."""
    ckpt = _ckpt_dir(cfg, db_name) / "9_graph_paths.json"
    if ckpt.exists():
        raw = json.loads(ckpt.read_text())
        state.graph_paths = [GraphPath.model_validate(p) for p in raw]
        return
    if not state.edges:
        return
    entities = sorted({e.from_entity for e in state.edges}
                      | {e.to_entity for e in state.edges})
    adj = _build_adjacency(state.edges)
    direct = _direct_pairs(state.edges)
    paths = _shortest_paths(adj, direct, entities)

    # Rank: shorter paths first, then by combined endpoint degree (hubs are
    # queried more), then alphabetical — fully deterministic.
    degree: dict[str, int] = {}
    for e in state.edges:
        degree[e.from_entity] = degree.get(e.from_entity, 0) + 1
        degree[e.to_entity] = degree.get(e.to_entity, 0) + 1
    paths.sort(key=lambda p: (
        len(p.hops),
        -(degree.get(p.from_entity, 0) + degree.get(p.to_entity, 0)),
        p.from_entity, p.to_entity,
    ))
    state.graph_paths = paths[:_PATH_MAX_TOTAL]
    _write_ckpt(cfg, db_name, "9_graph_paths",
                [p.model_dump() for p in state.graph_paths])


# ─── Orchestrator ───────────────────────────────────────────────────────

def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def multipass_propose(
    profile: dict[str, Any],
    cfg: TomlConfig,
    *,
    db_name: str,
    mission: str,
    gold_questions: list[str] | None = None,
    llm: LLMClient | None = None,
) -> tuple[Ontology, PassState]:
    # Per-pass model selection. Each pass falls back to [llm.ingest] then to
    # the global [llm]. To override a single pass, add e.g.
    #   [llm.edge_discovery]
    #   temperature = 0.7
    # to conf/adaptive.toml.
    def _client_for(pass_name: str) -> LLMClient:
        # If caller passed an explicit `llm`, honor it for backward compat —
        # ALL passes use that one client, no per-pass overrides.
        if llm is not None:
            return llm
        return LLMClient(cfg, stage=pass_name, fallback_stage="ingest")

    state = PassState(profile=profile, mission=mission,
                      gold_questions=gold_questions or [])
    # Pass order matters: coverage_critique adds entities, so it must run
    # BEFORE edge_discovery (otherwise edges miss the late-arriving entities).
    passes = [
        ("module_triage",      pass1_module_triage),
        ("module_entities",    pass2_module_entities),
        ("coverage_critique",  pass5_coverage_critique),
        ("gold_coverage",      pass6_gold_coverage),
        ("edge_discovery",     pass3_edge_discovery),
        ("naming_normalize",   pass4_naming_normalize),
        ("repair",             pass7_repair),
        # Enrichment passes run LAST, after entities + edges are finalized.
        # graph_paths is deterministic (BFS over edges); dossier_gen reads the
        # edge set for each entity's "Connected to" section. Neither blocks the
        # ontology if it fails.
        ("graph_paths",        pass9_graph_paths),
        ("dossier_gen",        pass8_dossier_gen),
    ]
    timings = {}
    models_used: dict[str, str] = {}
    import time
    for name, fn in passes:
        t0 = time.time()
        pass_llm = _client_for(name)
        models_used[name] = pass_llm.cfg.model
        try:
            fn(state, pass_llm, cfg, db_name)
        except LLMError as e:
            state.errors.append(f"pass {name} fatal: {e}")
        except Exception as e:
            state.errors.append(f"pass {name} unhandled: {type(e).__name__}: {e}")
        timings[name] = round(time.time() - t0, 1)
        try:
            save_ontology(state.ontology(), cfg.paths.ontologies / db_name / f"ontology_after_{name}.yaml")
        except Exception as e:
            state.errors.append(f"snapshot after {name}: {e}")

    save_ontology(state.ontology(), cfg.paths.ontologies / db_name / "ontology.yaml")
    _write_ckpt(cfg, db_name, "0_timings", timings)
    _write_ckpt(cfg, db_name, "0_errors", state.errors)
    _write_ckpt(cfg, db_name, "0_models_per_pass", models_used)
    return state.ontology(), state
