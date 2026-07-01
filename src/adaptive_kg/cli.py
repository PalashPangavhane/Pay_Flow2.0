"""adaptive-kg CLI: `akg <subcommand>`.

Subcommand layout mirrors the pipeline phases. Each command is small —
real logic lives in the per-module functions so commands are easy to test.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from adaptive_kg import __version__
from adaptive_kg.config import load as load_config
from adaptive_kg.registry import db_registry


@click.group()
@click.version_option(__version__, prog_name="akg")
def cli() -> None:
    """adaptive-kg: drop-a-new-DB -> KG + chatbot."""


# ─── register ────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
@click.argument("dsn")
@click.option("--description", default="", help="One-line human description.")
@click.option("--source-schema", default="public")
@click.option("--target-db", default="magicbus_kg", show_default=True,
              help="Local PG database where the KG schema lands.")
def register(name: str, dsn: str, description: str, source_schema: str, target_db: str) -> None:
    """Register a new source DB."""
    reg = db_registry.load()
    reg.add(db_registry.RegisteredDB(
        name=name, dsn=dsn, description=description,
        source_schema=source_schema, target_db=target_db,
    ))
    db_registry.save(reg)
    click.echo(f"registered {name!r}. target schema will be: akg_{name}")


@cli.command(name="list")
def list_cmd() -> None:
    """List registered DBs."""
    reg = db_registry.load()
    if not reg.dbs:
        click.echo("(no registered DBs)")
        return
    for db in reg:
        click.echo(f"- {db.name:15} {db.dsn}  → {db.target_db}.{db.target_schema}")


# ─── snapshot ────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
def snapshot(name: str) -> None:
    """Snapshot any source DB into a local Postgres mirror named `<name>_local`.

    Auto-detects source type from the registered DSN scheme (mysql://,
    postgresql://, …). After this completes, the registry's `dsn` is rewritten
    to point at the local mirror — every subsequent pipeline step (discover,
    propose, materialize, chat) then reads from the mirror.

    The original source DSN is preserved alongside (saved under
    `ontologies/<name>/source_dsn.txt`) so you can re-snapshot to refresh.
    """
    import urllib.parse
    from pathlib import Path
    from adaptive_kg.snapshot import snapshot as _do_snapshot

    settings, cfg = load_config()
    reg = db_registry.load()
    db = reg.get(name)
    source_dsn = db.dsn
    scheme = urllib.parse.urlparse(source_dsn).scheme.lower()

    # The local mirror lives at <name>_local in the local cluster pointed to
    # by AKG_PG_DSN.
    base = urllib.parse.urlparse(settings.akg_pg_dsn)
    local_db = f"{name}_local"
    local_dsn = base._replace(path=f"/{local_db}").geturl()

    if local_dsn == source_dsn:
        click.echo(f"source already points at local mirror; nothing to do")
        return

    click.echo(f"snapshot {name!r}:")
    click.echo(f"  source ({scheme}): {source_dsn}")
    click.echo(f"  target (postgres): {local_dsn}")

    # Drop + recreate the local mirror so the snapshot is idempotent.
    import psycopg
    admin_dsn = base._replace(path="/postgres").geturl()
    with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f'DROP DATABASE IF EXISTS "{local_db}"')
        cur.execute(f'CREATE DATABASE "{local_db}"')

    # Dispatch to the right adapter (mysql.py, postgres.py, …).
    click.echo(f"  copying data …")
    try:
        result = _do_snapshot(source_dsn=source_dsn, target_pg_dsn=local_dsn)
    except Exception as e:
        click.echo(f"snapshot FAILED: {type(e).__name__}: {e}", err=True)
        raise SystemExit(1)

    # Stash the original DSN so we can re-snapshot later.
    out_dir = cfg.paths.ontologies / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "source_dsn.txt").write_text(source_dsn + "\n")

    # Rewrite registry: dsn now points at the local mirror; rest of pipeline
    # reads it transparently.
    db.dsn = local_dsn
    db_registry.save(reg)
    click.echo(f"  registry.yaml dsn → {local_dsn}")
    click.echo(f"  source dsn saved → ontologies/{name}/source_dsn.txt")

    # Summarize.
    if isinstance(result, dict) and result and all(isinstance(v, int) for v in result.values()):
        # MySQL adapter: dict[table -> row_count]
        total_rows = sum(result.values())
        click.echo(f"  copied {len(result)} tables, {total_rows:,} rows")
    else:
        click.echo(f"  {result}")
    click.echo("done. next: akg discover " + name)


# ─── discover ────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
def discover(name: str) -> None:
    """Profile schema + value patterns + joins + PII. Writes profile.json."""
    from adaptive_kg.discover.profiler import profile, write

    _, cfg = load_config()
    db = db_registry.load().get(name)
    click.echo(f"profiling {db.name} …")
    doc = profile(db, cfg)
    path = write(doc, cfg, name)
    click.echo(
        f"wrote {path}  ({doc['n_tables']} tables, "
        f"{sum(len(t['columns']) for t in doc['tables'])} columns, "
        f"{len(doc['joins']['fk'])} declared FKs, "
        f"{len(doc['joins']['heuristic'])} heuristic joins)"
    )


# ─── synthesize-dims ──────────────────────────────────────────────────────

@cli.command(name="synthesize-dims")
@click.argument("name")
@click.option("--min-tables", default=3, show_default=True,
              help="A dimension key must appear in at least this many tables.")
@click.option("--min-overlap", default=0.3, show_default=True,
              help="Min distinct-value overlap between source tables to confirm a shared dimension.")
def synthesize_dims(name: str, min_tables: int, min_overlap: float) -> None:
    """Reconstruct conformed-dimension tables for a denormalized (BI) source.

    Detects key-shaped columns repeated across tables (the flat-export case: no
    FKs, no dimension tables) and creates real dimension tables in the staging
    DB — turning a flat schema into a star schema. Run AFTER `discover`, then
    re-run `discover` so the join detector picks up the new fact->dimension
    links. No-op on relational DBs that already have their dimension tables.
    """
    from adaptive_kg.discover.dimensions import detect_conformed_dimensions, synthesize

    _, cfg = load_config()
    db = db_registry.load().get(name)
    profile_path: Path = cfg.paths.ontologies / name / "profile.json"
    if not profile_path.exists():
        raise click.ClickException(f"{profile_path} not found. run `akg discover {name}` first.")
    profile_doc = json.loads(profile_path.read_text())
    dims = detect_conformed_dimensions(profile_doc, min_tables=min_tables)
    if not dims:
        click.echo("no conformed dimensions detected (already relational, or no repeated keys).")
        return
    click.echo(f"detected {len(dims)} candidate dimension(s):")
    for d in dims:
        click.echo(f"  {d.base:16s} key={d.key_col} label={d.label_col} "
                   f"in {len(d.source_tables)} tables, ~{d.n_distinct} distinct")
    results = synthesize(db.dsn, dims, min_overlap=min_overlap)
    click.echo("synthesis:")
    for r in results:
        if r.get("status") == "created":
            click.echo(f"  + {r['dim']:16s} {r['rows']:,} rows (overlap {r['overlap']}) "
                       f"from {', '.join(r['from'])}")
        else:
            click.echo(f"  - {r['dim']:16s} {r['status']}")
    click.echo(f"done. next: re-run `akg discover {name}` so joins pick up the new dimensions.")


# ─── propose ─────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
@click.option("--mission", default=None, help="Override the default mission statement.")
@click.option("--single-pass", is_flag=True, help="Use the fast single-pass proposer instead of multi-pass.")
@click.option("--gold-set", default=None, type=click.Path(exists=True, dir_okay=False),
              help="Path to gold_set.yaml; used by the gold-coverage pass.")
def propose(name: str, mission: str | None, single_pass: bool, gold_set: str | None) -> None:
    """Configured Nemotron LLM proposes an ontology.yaml from profile.json.

    Default: multi-pass (triage → per-module entities → edges → normalize →
    coverage critique → gold-set check → repair). Slow but thorough."""
    import yaml as _yaml
    from adaptive_kg.ontology.propose import DEFAULT_MISSION
    from adaptive_kg.ontology.schema import save as save_ont

    _, cfg = load_config()
    profile_path: Path = cfg.paths.ontologies / name / "profile.json"
    if not profile_path.exists():
        raise click.ClickException(f"{profile_path} not found. run `akg discover {name}` first.")
    profile_doc = json.loads(profile_path.read_text())
    mission = mission or DEFAULT_MISSION

    if single_pass:
        from adaptive_kg.ontology.propose import propose as _propose
        click.echo("single-pass propose (fast, lower coverage) …")
        ont, raw = _propose(profile_doc, cfg, mission=mission)
        out_dir = cfg.paths.ontologies / name
        save_ont(ont, out_dir / "ontology.yaml")
        (out_dir / "ontology.raw.yaml").write_text(raw)
        click.echo(f"wrote {out_dir / 'ontology.yaml'} — {len(ont.entities)} entities, {len(ont.edges)} edges")
        return

    # Multi-pass
    from adaptive_kg.ontology.multipass import multipass_propose
    gold_questions: list[str] = []
    if gold_set:
        gs = _yaml.safe_load(Path(gold_set).read_text()) or {}
        gold_questions = [q["text"] for q in gs.get("questions", []) if "text" in q]
        click.echo(f"loaded {len(gold_questions)} gold-set questions from {gold_set}")
    click.echo("multi-pass propose: 7 passes on the configured Nemotron/SGLang model ...")
    ont, state = multipass_propose(
        profile_doc, cfg, db_name=name, mission=mission, gold_questions=gold_questions,
    )
    click.echo(f"\nresult: {len(ont.entities)} entities, {len(ont.edges)} edges")
    if state.errors:
        click.echo(f"\n{len(state.errors)} non-fatal errors during build (saved to passes/0_errors.json):")
        for e in state.errors[:5]:
            click.echo(f"  - {e[:150]}")


# ─── review ──────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
@click.option("--no-llm", is_flag=True, default=False,
              help="Skip LLM enrichment of question context. Faster (~1s vs "
                   "2-3 min) but each prompt gets only boilerplate guidance.")
def review(name: str, no_llm: bool) -> None:
    """HITL: surface the AI's uncertain decisions for engineer sign-off.

    Two-state flow:
      First call  → writes review_questions.yaml with all flagged questions,
                    each enriched with a 1-sentence LLM note (unless --no-llm).
      Second call → reads engineer's `answer:` edits, applies → ontology.yaml.

    ontology.original.yaml is the immutable baseline; overrides apply
    against it deterministically so the engineer can change their mind by
    editing review_overrides.yaml and re-running.
    """
    from adaptive_kg.llm.client import LLMClient
    from adaptive_kg.review.repl import run as review_run

    _, cfg = load_config()
    ontology_dir = cfg.paths.ontologies / name
    if not (ontology_dir / "ontology.yaml").exists():
        raise click.ClickException(f"{ontology_dir/'ontology.yaml'} not found. run `akg propose` first.")
    llm = None if no_llm else LLMClient(cfg, stage="ingest")
    review_run(ontology_dir, llm=llm)


# ─── validate ────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
def validate(name: str) -> None:
    """Deterministic gate before materialization."""
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.ontology.validate import validate as _validate

    _, cfg = load_config()
    profile_path = cfg.paths.ontologies / name / "profile.json"
    ont_path = cfg.paths.ontologies / name / "ontology.yaml"
    if not (profile_path.exists() and ont_path.exists()):
        raise click.ClickException("missing profile.json or ontology.yaml. run discover + propose first.")
    profile_doc = json.loads(profile_path.read_text())
    ont = load_ont(ont_path)
    rpt = _validate(ont, profile_doc)
    click.echo(rpt.render())
    if not rpt.ok:
        raise SystemExit(1)


# ─── bypass ──────────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
@click.option("--save", is_flag=True, default=True, help="Write the mutated ontology back. Default true.")
def bypass(name: str, save: bool) -> None:
    """Apply L1 bypass rules (conf/bypasses.yaml) to <name>'s ontology.yaml.

    Detects common messy-DB anti-patterns (non-unique PKs, empty tables,
    audit/log shapes) and mutates the ontology so materialize will succeed.
    Writes ontologies/<name>/bypasses.json with the action report."""
    from adaptive_kg.bypasses import apply_all
    from adaptive_kg.ontology.schema import load as load_ont, save as save_ont

    settings, cfg = load_config()
    db = db_registry.load().get(name)
    ont_path = cfg.paths.ontologies / name / "ontology.yaml"
    profile_path = cfg.paths.ontologies / name / "profile.json"
    if not (ont_path.exists() and profile_path.exists()):
        raise click.ClickException("missing ontology.yaml or profile.json")

    ont = load_ont(ont_path)
    profile = json.loads(profile_path.read_text())
    click.echo(f"applying L1 bypasses to {name}'s {len(ont.entities)} entities …")

    new_ont, report = apply_all(ont, profile, db.dsn)
    click.echo(report.render())

    report.write(cfg.paths.ontologies / name / "bypasses.json")
    if save:
        save_ont(new_ont, ont_path)
        click.echo(f"saved mutated ontology → {ont_path}  ({len(new_ont.entities)} entities, {len(new_ont.edges)} edges)")


# ─── materialize ─────────────────────────────────────────────────────────

@cli.command()
@click.argument("name")
@click.option("--dry-run", is_flag=True, help="Generate SQL only; do not apply.")
@click.option("--no-bypass", is_flag=True, help="Skip the L1 bypass step (debug only).")
def materialize(name: str, dry_run: bool, no_bypass: bool) -> None:
    """Generate SQL from ontology + apply it to the target cluster.

    Runs `akg bypass` automatically first (idempotent) unless --no-bypass.
    That way materialize always sees the bypass-cleaned ontology."""
    from adaptive_kg.bypasses import apply_all
    from adaptive_kg.generate.sql_generator import generate, write as write_sql
    from adaptive_kg.materialize.runner import apply_sql
    from adaptive_kg.ontology.schema import load as load_ont, save as save_ont

    settings, cfg = load_config()
    db = db_registry.load().get(name)
    ont_path = cfg.paths.ontologies / name / "ontology.yaml"
    profile_path = cfg.paths.ontologies / name / "profile.json"
    if not ont_path.exists():
        raise click.ClickException(f"{ont_path} not found.")
    ont = load_ont(ont_path)

    # Load the discover snapshot once — drives analytical column selection in
    # generate() (keep dates/FKs/categoricals, not just card-referenced columns).
    profile_doc = json.loads(profile_path.read_text()) if profile_path.exists() else None

    if not no_bypass and profile_doc is not None:
        click.echo("applying L1 bypasses …")
        ont, report = apply_all(ont, profile_doc, db.dsn)
        click.echo(report.render())
        report.write(cfg.paths.ontologies / name / "bypasses.json")
        save_ont(ont, ont_path)  # persist so chat sees the same shape

    # Deterministically graft FK + polymorphic edges the LLM propose missed
    # (the join detector now finds ~4x more relationships). Idempotent.
    if profile_doc is not None:
        # Referential closure FIRST: re-include any table a value-confirmed FK
        # references but entity selection dropped (e.g. pm_candidates), so the new
        # entity exists when edges are derived. In-memory only (re-derived each
        # build, not persisted) — the same discipline as augment below.
        from adaptive_kg.ontology.referential_closure import close_referenced_tables
        for inc in close_referenced_tables(ont, profile_doc, db.dsn):
            click.echo(f"  referential closure: +entity {inc['name']} "
                       f"({inc['table'].split('.')[-1]}, {inc['rows']} rows, via {inc['via']})")
        from adaptive_kg.ontology.augment_edges import augment_edges
        # pass the source DSN so heuristic FKs are VALUE-VALIDATED against the rows
        # (name-match is only a prior; the data decides the target) before grafting
        added = augment_edges(ont, profile_doc, dsn=db.dsn)
        if added:
            click.echo(f"augmented {len(added)} FK/polymorphic edge(s) "
                       f"({sum(1 for e in added if e.type_filter_column)} polymorphic)")
            save_ont(ont, ont_path)

    # Data-agnostic edge-TARGET correction: the propose pass guesses an edge's target by
    # NAME when there's no FK (center.location_id → 'Location' by the word), which can be
    # wrong (location_id is really an ADDRESS id). Re-point edges whose NAMED FK matches a
    # different entity's key far better, by VALUE overlap. IN-MEMORY only — never writes
    # ontology.yaml (which is itself pipeline-generated). Conservative: named FK, unique
    # winner, clear margin.
    try:
        from adaptive_kg.materialize.edge_target import correct_edge_targets
        for f in correct_edge_targets(ont, db.dsn):
            click.echo(f"  edge re-targeted: {f['edge']} {f['from']}→{f['was']} "
                       f"({f['was_rate']:.0%} match) → {f['now']} ({f['now_rate']:.0%}) via {f['ref']}")
    except Exception as e:
        click.echo(f"  (edge-target correction skipped: {e})")

    sql = generate(ont=ont, db=db, cfg=cfg, profile=profile_doc)
    path = write_sql(sql, cfg, name)
    click.echo(f"wrote {path}")
    if dry_run:
        return
    click.echo(f"applying to {db.target_db}.{db.target_schema} …")

    # T5: record this build in kg.build_runs so kgbot's freshness tunnel
    # can answer "as of when". Watermark write is best-effort — never fails
    # the materialize itself.
    from adaptive_kg import freshness
    with freshness.record(settings.akg_pg_dsn, db.target_db,
                          phase="build", loader="akg_materialize") as rec:
        rec.notes.update({
            "db": name, "target_schema": db.target_schema,
            "entity_count": len(ont.entities), "edge_count": len(ont.edges),
        })
        result = apply_sql(path, db, settings)
        if not result.ok:
            click.echo(f"FAILED after {result.statements_run} statements")
            click.echo(f"error: {result.error}")
            click.echo(f"failing statement:\n{result.failing_statement[:1500]}")
            # Raise so freshness records status='error'.
            raise SystemExit(1)
        rec.rows_written = sum(result.counts.values())
        rec.notes["statements_run"] = result.statements_run

    click.echo(f"OK — {result.statements_run} statements")
    for rel, n in sorted(result.counts.items()):
        click.echo(f"  {rel:40s} {n:>12,}")
    click.echo(f"  wrote watermark to kg.build_runs ({db.target_db})")

    # Edge-coverage audit — data-agnostic, observe-only. A named edge the data left
    # EMPTY makes every graph traversal over it silently return nothing; surface that
    # gap HERE at build time instead of letting graph answers fail silently downstream.
    # This does NOT alter/drop/invent edges — the pipeline stays the source of truth.
    try:
        from adaptive_kg.validate.edge_coverage import audit_edge_rows, report as edge_report
        audit = audit_edge_rows(settings.akg_pg_dsn, db.target_schema, dbname=db.target_db)
        if any(a["empty"] for a in audit):
            click.echo(edge_report(audit))
        elif audit:
            click.echo(f"edge coverage: all {len(audit)} edges populated")
    except Exception as e:                       # never fail the build on an audit error
        click.echo(f"(edge-coverage audit skipped: {e})")


@cli.command(name="remask")
@click.argument("name")
@click.option("--policy", "policy_path", default=None,
              help="Path to the official's signed guardrail manifest (its "
                   "pii_policy). Defaults to the kgbot guardrails dir.")
def remask(name: str, policy_path: str | None) -> None:
    """Rebuild per-tier masked cards + labels from the official's PII policy.

    Decoupled from materialize (which is PII-blind): re-run this any time the
    official changes the policy — no re-materialize needed."""
    import json
    from pathlib import Path
    import yaml
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.generate.remask import generate_remask
    from adaptive_kg.materialize.runner import apply_sql

    settings, cfg = load_config()
    db = db_registry.load().get(name)
    ont = load_ont(cfg.paths.ontologies / name / "ontology.yaml")
    pj = cfg.paths.ontologies / name / "profile.json"
    profile = json.loads(pj.read_text()) if pj.exists() else None

    candidates = ([Path(policy_path)] if policy_path else
                  [Path("/workspace/kgbot/kgbot/guardrails") / f"{name}.yaml"])
    mpath = next((p for p in candidates if p and p.exists()), None)
    if not mpath:
        raise click.ClickException(
            f"no policy manifest found ({[str(c) for c in candidates]}). Run "
            f"`kgbot guardrails derive {name}` + approve first, or pass --policy.")
    policy = (yaml.safe_load(mpath.read_text()) or {}).get("pii_policy", {})

    sql = generate_remask(ont, db.target_schema, policy, profile)
    out = cfg.paths.ontologies / name / "remask.sql"
    out.write_text(sql)
    click.echo(f"policy: {mpath} ({len(policy)} columns)")
    # re-mask only ALTERs/UPDATEs — it creates no tables, so orphan-pruning would
    # drop the entire schema. Must be disabled.
    result = apply_sql(out, db, settings, prune_orphans=False)
    if not result.ok:
        click.echo(f"FAILED: {result.error}")
        raise SystemExit(1)
    click.echo(f"re-masked {len(ont.entities)} entities at {db.target_schema} "
               f"({result.statements_run} statements)")


@cli.command(name="embed")
@click.argument("name")
@click.option("--batch", type=int, default=128, help="Embedding batch size.")
@click.option("--tables", default=None,
              help="Comma-separated card table names to POPULATE (e.g. "
                   "card_opening,card_employer). The embedding column is still "
                   "added to all card tables. Default: populate all.")
@click.option("--sample-cap", type=int, default=None,
              help="Embed at most this many RANDOM rows per card table (bounded "
                   "storage; representative coverage of every table regardless of "
                   "size). Omit to embed all rows.")
def embed(name: str, batch: int, tables: str | None, sample_cap: int | None) -> None:
    """Embed card_* text into a pgvector `embedding` column (+ HNSW index) so
    kgbot can do vector/hybrid T2 search (KGBOT_CARD_SEARCH=vector|hybrid).

    Idempotent + resumable — only embeds rows still missing an embedding, so it
    is safe to re-run after adding rows. Embeds the BASE (most-masked) text, so
    ranking never sees content above a caller's tier. Use --sample-cap for a
    bounded sample (e.g. --sample-cap 2000 ≈ a few MB/table)."""
    from adaptive_kg.generate.embed import embed_card_tables
    from adaptive_kg.materialize.runner import _target_dsn

    settings, cfg = load_config()
    db = db_registry.load().get(name)
    target_dsn = _target_dsn(settings.akg_pg_dsn, db.target_db)
    only = {t.strip() for t in tables.split(",")} if tables else None
    click.echo(f"embedding card_* in {db.target_schema} (db={db.target_db})"
               + (f" — only {sorted(only)}" if only else "")
               + (f" — sample-cap {sample_cap}/table" if sample_cap else "") + "…")
    try:
        embedded, skipped = embed_card_tables(target_dsn, db.target_schema,
                                              batch=batch, only=only,
                                              cap=sample_cap, log=click.echo)
    except Exception as e:
        raise click.ClickException(
            f"embedding failed ({type(e).__name__}: {e}). Is the embedder up? "
            f"(AKG_EMBEDDINGS_URL, default Ollama :11434 with bge-m3)")
    click.secho(f"✓ embedded {embedded} cards"
                + (f" ({skipped} skipped — model NaN rows)" if skipped else ""),
                fg="green")


@cli.command(name="embed-columns")
@click.argument("name")
def embed_columns(name: str) -> None:
    """Embed each entity COLUMN (name + sampled distinct values) into a tiny
    `column_vec` table (~hundreds of vectors, a few MB). Lets kgbot match a
    concept to the right column ('pay'→salary) on cryptic schemas and show real
    example values per column. Cheap enough to run on every build."""
    from adaptive_kg.generate.embed import embed_column_vectors
    from adaptive_kg.materialize.runner import _target_dsn

    settings, cfg = load_config()
    db = db_registry.load().get(name)
    target_dsn = _target_dsn(settings.akg_pg_dsn, db.target_db)
    click.echo(f"embedding columns in {db.target_schema} (db={db.target_db})…")
    try:
        n = embed_column_vectors(target_dsn, db.target_schema, log=click.echo)
    except Exception as e:
        raise click.ClickException(
            f"column embedding failed ({type(e).__name__}: {e}). Is the embedder up?")
    click.secho(f"✓ {n} column vectors", fg="green")


@cli.command(name="skills")
@click.argument("name")
@click.option("--mission", default="", help="Optional mission/context hint for the domain brief.")
def skills(name: str, mission: str) -> None:
    """Generate skills.md — a DATA-AGNOSTIC domain brief the chatbot loads to
    frame answers for whoever uses this data (finance officer, programme
    manager, …). The domain is INFERRED from the schema + samples, not hardcoded.
    Runs as part of KG making; re-runnable any time."""
    import json
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.llm.client import LLMClient
    from adaptive_kg.registry import db_registry
    from adaptive_kg.review.skills import (generate_skills, _materialized_cols,
                                            validate_brief)

    settings, cfg = load_config()
    ont = load_ont(cfg.paths.ontologies / name / "ontology.yaml")
    pj = cfg.paths.ontologies / name / "profile.json"
    profile = json.loads(pj.read_text()) if pj.exists() else {}
    # Ground the brief in the MATERIALIZED entity columns the chatbot queries (not
    # profile.json's source columns — some don't survive materialization). Best-effort:
    # empty dict if the KG isn't materialized yet, so the brief still generates.
    materialized = {}
    db = db_registry.load().get(name)
    if db is not None:
        materialized = _materialized_cols(settings.akg_pg_dsn, db.target_schema, ont,
                                          dbname=db.target_db)
    if not materialized:
        click.echo("⚠ could not read materialized columns (KG not materialized / DB "
                   "unreachable) — brief will be grounded in SOURCE columns and may "
                   "cite names the chatbot cannot query. Re-run after materialization.")
    # reuse a registered mission if none passed (best-effort)
    md = generate_skills(ont, profile, mission, LLMClient(cfg), materialized=materialized)
    out = cfg.paths.ontologies / name / "skills.md"
    out.write_text(md)
    click.echo(f"wrote {out} ({len(md)} chars)")
    # Post-gen guard: a brief must only cite columns/tables the chatbot can query.
    phantom = validate_brief(md, materialized, ont)
    if phantom:
        click.echo(f"⚠ brief cites {len(phantom)} name(s) NOT in the served schema "
                   f"(chatbot can't query these): {phantom[:12]} — consider re-running.")
    else:
        click.echo("✓ validated: every backticked name resolves to the served schema.")
    click.echo("─" * 60)
    click.echo(md[:1200])


@cli.command(name="glossary")
@click.argument("name")
def glossary(name: str) -> None:
    """Draft a CODE GLOSSARY — decode coded column values (SR → South Region) so
    the chatbot shows meaning, not bare codes.

    AI-drafts each code WITH a confidence and the data evidence it used (the values
    each code co-occurs with in the real rows), and DECLINES when it has no basis —
    so it never invents meaning. Writes a DRAFT for an official to review/edit; rename
    code_glossary.draft.yaml → code_glossary.yaml to APPROVE. Same "AI drafts, human
    owns the truth" split as the PII policy — but NO signing, because a glossary is
    display wording, not an access-control boundary."""
    import json
    import yaml
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.llm.client import LLMClient
    from adaptive_kg.registry import db_registry
    from adaptive_kg.review.code_glossary import build_glossary_draft

    settings, cfg = load_config()
    ont = load_ont(cfg.paths.ontologies / name / "ontology.yaml")
    pj = cfg.paths.ontologies / name / "profile.json"
    profile = json.loads(pj.read_text()) if pj.exists() else {}
    db = db_registry.load().get(name)
    schema = db.target_schema

    draft = build_glossary_draft(ont, profile, settings.akg_pg_dsn, schema,
                                 LLMClient(cfg), dbname=db.target_db)
    out = cfg.paths.ontologies / name / "code_glossary.draft.yaml"
    out.write_text(yaml.safe_dump(draft, sort_keys=False, allow_unicode=True))
    g = draft.get("glossary", {})
    n_codes = sum(len(v) for v in g.values() if isinstance(v, dict) and not str(v).startswith("_"))
    click.echo(f"wrote {out}")
    click.echo(f"  coded columns detected: {len(draft.get('coded_columns', []))}")
    click.echo(f"  columns decoded: {len(g)} | codes decoded: {n_codes}")
    click.echo("  REVIEW, then `cp code_glossary.draft.yaml code_glossary.yaml` to approve.")
    for col, codes in list(g.items())[:4]:
        if isinstance(codes, dict):
            click.echo(f"  {col}: " + ", ".join(
                f"{k}→{v.get('label')}" for k, v in list(codes.items())[:6] if isinstance(v, dict)))


@cli.command(name="conform")
@click.argument("name")
def conform(name: str) -> None:
    """Add canonical rollup keys to MULTI-GRAIN dimension entities (Tier 2).

    Some dimensions hold many rows per real-world thing — the same employer under
    many ids and spelling variants ('Quess Corp Limited', 'Quess Corp Ltd', '… (IKEA)').
    This ADDS a `<name>_canonical` column (never removes the fine grain) so a chatbot
    can GROUP BY it for a true company-level rollup. Idempotent; re-run after
    materialize. Data-agnostic: detected from cardinality, normalized generically."""
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.registry import db_registry
    from adaptive_kg.materialize.conform import conform_db

    settings, cfg = load_config()
    ont = load_ont(cfg.paths.ontologies / name / "ontology.yaml")
    db = db_registry.load().get(name)
    if db is None:
        raise click.ClickException(f"{name} is not registered")
    report = conform_db(settings.akg_pg_dsn, db.target_schema, ont, dbname=db.target_db)
    if not report:
        click.echo("no multi-grain dimensions detected — nothing to conform.")
        return
    for r in report:
        if r.get("skipped"):
            click.echo(f"  {r['table']}: skipped ({r.get('reason')})")
        else:
            click.echo(f"  {r['table']}: +{r['canonical_col']} — {r['distinct_names']:,} "
                       f"names → {r['distinct_canonical']:,} canonical (merged {r['merged']:,})")


@cli.command(name="materialize-incr")
@click.argument("name")
@click.option("--entity", required=True, help="Entity whose source rows changed.")
@click.option("--ids", required=True, help="Comma-separated source PKs to upsert.")
def materialize_incr(name: str, entity: str, ids: str) -> None:
    """Incrementally UPSERT changed source rows into the KG (entity + card + edges)
    WITHOUT a full rebuild, and bump the freshness watermark so kgbot's cache
    invalidates. Ontology-driven; reuses gen.sql transforms. The path for streaming
    one new row in — the default materialize is otherwise a full DROP+CREATE."""
    from adaptive_kg.ontology.schema import load as load_ont
    from adaptive_kg.registry import db_registry
    from adaptive_kg.materialize.incremental import incr_upsert

    settings, cfg = load_config()
    ont = load_ont(cfg.paths.ontologies / name / "ontology.yaml")
    gen_sql = (cfg.paths.ontologies / name / "gen.sql").read_text()
    db = db_registry.load().get(name)
    if db is None:
        raise click.ClickException(f"{name} is not registered")
    changed = {entity: [i.strip() for i in ids.split(",") if i.strip()]}
    for r in incr_upsert(settings.akg_pg_dsn, db.target_schema, ont, gen_sql, changed,
                         dbname=db.target_db, target_db=db.target_db):
        click.echo(f"  {r}")


# ─── build (the kgbot-facing happy path) ─────────────────────────────────

@cli.command()
@click.argument("name")
@click.option("--skip-age", is_flag=True, default=False,
              help="Skip the AGE T3 sync. Useful for fast iteration when you "
                   "only need T1/T2/T4/T5 (chat-mode answers without graph).")
@click.option("--age-labels-only", is_flag=True, default=False,
              help="Run age-sync in scaffold-only mode (graph + vlabels + "
                   "elabels, no row copy). Fast (~10 s), unblocks kgbot's "
                   "'graph exists' check; multi-hop graph queries return empty.")
@click.option("--skip-validate-reference", is_flag=True, default=True,
              help="Skip the validate-reference step (only meaningful when a "
                   "hand-built reference exists for the DB; defaults off).")
def build(name: str, skip_age: bool, age_labels_only: bool,
          skip_validate_reference: bool) -> None:
    """Full KG build for kgbot consumption — one command, all tunnels ready.

    Runs the production sequence end-to-end:
        validate → materialize → skills → age-sync → (optional validate-reference)

    After this completes, all 5 kgbot tunnels (T1 SQL, T2 Semantic, T3 Graph,
    T4 Metadata, T5 Freshness) are functional for the given DB. See
    KGBOT_CONTRACT.md for the exact artifacts produced.

    Individual phases remain available as standalone commands for debugging
    or partial reruns; `build` is the contract entry point.
    """
    import subprocess, sys

    def _phase(title: str, args: list[str]) -> None:
        click.secho(f"\n━━━ {title} ━━━", bold=True, fg="cyan")
        result = subprocess.run(
            [sys.executable, "-m", "adaptive_kg", *args],
            cwd="/workspace/adaptive-kg",
        )
        if result.returncode != 0:
            click.secho(f"  phase failed (exit {result.returncode}); aborting build.",
                        fg="red")
            raise SystemExit(result.returncode)

    _phase(f"1/5  validate {name}", ["validate", name])

    _phase(f"2/5  materialize {name}", ["materialize", name])

    # skills.md is part of KG MAKING: the LLM infers the domain (finance / M&E /
    # HR / …) + audience from the freshly materialized schema, and kgbot loads it
    # as the DOMAIN BRIEF so answers are framed for that audience. Best-effort —
    # a brief is a quality enhancer, never worth failing the build over.
    click.secho(f"\n━━━ 3/5  skills {name} ━━━", bold=True, fg="cyan")
    import subprocess as _sp
    _r = _sp.run([sys.executable, "-m", "adaptive_kg", "skills", name],
                 cwd="/workspace/adaptive-kg")
    if _r.returncode != 0:
        click.secho("  skills generation failed — continuing without a domain "
                    "brief (re-run `akg skills` later).", fg="yellow")

    # NOTE: card embedding is intentionally NOT part of build. Row-level
    # embeddings cost ~14KB/row — tens of GB for a full KG — so it is opt-in:
    # run `akg embed <name> --tables card_x,card_y` for the specific small,
    # high-value tables you want searchable by instance. kgbot defaults to
    # lexical card search and only uses vectors when KGBOT_CARD_SEARCH is set.

    if skip_age:
        click.secho("\n━━━ 4/5  age-sync — SKIPPED (--skip-age) ━━━",
                    bold=True, fg="yellow")
    else:
        age_args = ["age-sync", name]
        if age_labels_only:
            age_args.append("--labels-only")
        _phase(f"4/5  age-sync {name}", age_args)

    if skip_validate_reference:
        click.secho("\n━━━ 5/5  validate-reference — SKIPPED (default) ━━━",
                    bold=True, fg="yellow")
    else:
        _phase(f"5/5  validate-reference {name}", ["validate-reference", name])

    click.secho(f"\n✓ build complete — '{name}' is ready for kgbot.", bold=True, fg="green")
    click.echo(f"  See KGBOT_CONTRACT.md for the per-tunnel verification recipes.")


# ─── age-sync ────────────────────────────────────────────────────────────

@cli.command(name="age-sync")
@click.argument("name")
@click.option("--labels-only", is_flag=True, default=False,
              help="Create graph + vlabels + elabels but skip bulk vertex/edge "
                   "copy. Useful to unblock kgbot's graph-exists check on a "
                   "large DB before committing to a 30+ min full sync.")
@click.option("--max-rows", type=int, default=None,
              help="Cap rows copied per label (for smoke testing). Default: no cap.")
def age_sync(name: str, labels_only: bool, max_rows: int | None) -> None:
    """Wire entity_*/edge_* tables into an Apache AGE graph for T3 graph queries.

    kgbot's T3 graph tunnel returns empty Subgraph until an AGE graph named
    `<name>` exists with vertices and edges. This command creates it.

    Run AFTER `akg materialize <name>` — that step is the source of the
    entity_*/edge_* tables this command copies from.
    """
    from adaptive_kg.age_sync import sync

    settings, _ = load_config()
    db = db_registry.load().get(name)

    click.echo(f"AGE sync — graph '{name}' in {db.target_db}")
    if labels_only:
        click.echo("  (labels-only mode: graph + vlabels + elabels, no row copy)")
    elif max_rows:
        click.echo(f"  (capped at {max_rows:,} rows per label)")
    else:
        click.echo("  (FULL sync — may take 30+ min on a large KG; "
                   "Ctrl-C aborts cleanly after current label)")

    rep = sync(
        settings.akg_pg_dsn,
        target_db=db.target_db,
        target_schema=db.target_schema,
        graph_name=name,
        labels_only=labels_only,
        max_rows_per_label=max_rows,
    )
    click.echo()
    click.echo(rep.render())


# ─── chat ────────────────────────────────────────────────────────────────

@cli.command()
def chat() -> None:
    """Start the chatbot REPL. Every question is logged to gold_log.jsonl."""
    from adaptive_kg.chat.repl import run

    settings, cfg = load_config()
    reg = db_registry.load()
    raise SystemExit(run(settings, cfg, reg))


# ─── validate-reference ──────────────────────────────────────────────────

@cli.command(name="validate-reference")
@click.argument("name")
def validate_reference(name: str) -> None:
    """Compare adaptive-kg output for NAME against the hand-built magicbus-kg."""
    from adaptive_kg.validate.reference import compare

    settings, _ = load_config()
    db = db_registry.load().get(name)
    rpt = compare(db, settings)
    click.echo(rpt.render())
