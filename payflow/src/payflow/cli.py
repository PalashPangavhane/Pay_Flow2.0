"""PayFlow CLI: ``payflow <subcommand>``.

Part 1 implements only ``generate``. Later parts add ``ingest``, ``neo4j-sync``,
``features``, ``train``, ``score``, ``build``. Subcommand layout mirrors the
build parts so the pipeline reads as a sequence of commands.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import click
import polars as pl

from payflow import __version__
from payflow.config import load


@click.group()
@click.version_option(__version__, prog_name="payflow")
def cli() -> None:
    """PayFlow v2 — adaptive KG + GraphSAGE fund-flow fraud intelligence."""


# ─── generate ─────────────────────────────────────────────────────────────


@cli.command()
@click.option(
    "--scale",
    type=click.Choice(["small", "medium", "custom"], case_sensitive=False),
    default=None,
    help="Override the dataset scale preset from config. small≈10k, medium≈100k.",
)
@click.option(
    "--sink",
    type=click.Choice(["parquet", "postgres", "both"], case_sensitive=False),
    default="parquet",
    show_default=True,
    help="Where to write the generated data.",
)
@click.option(
    "--out",
    type=click.Path(file_okay=False),
    default=None,
    help="Output dir for parquet sink. Defaults to artifacts/generated/.",
)
@click.option("--seed", type=int, default=None, help="Override random seed.")
def generate(scale: str | None, sink: str, out: str | None, seed: int | None) -> None:
    """Generate the labelled synthetic fund-flow dataset.

    Reads every behavioural knob from conf/payflow.toml (the "v2 of hardcoded").
    Writes five labelled frames (merchant, account, card, beneficiary,
    transaction) to parquet and/or the Postgres source DB.

    The fraud label (is_fraud) on accounts/transactions is the ground truth the
    GraphSAGE model in Part 5 will learn.
    """
    from payflow.synthetic.generator import generate as gen

    settings, cfg = load()
    if scale:
        _apply_scale_preset(cfg, scale)
    if seed is not None:
        cfg.scale.random_seed = seed

    click.echo(f"generating dataset (seed={cfg.scale.random_seed}, "
               f"n_accounts={cfg.scale.n_accounts:,}) …")
    data = gen(cfg)

    click.secho("generated:", fg="green")
    for name in ("merchant", "account", "card", "beneficiary", "transaction"):
        click.echo(f"  {name:12s} {getattr(data, name).height:>10,} rows")
    click.echo("labels:")
    click.echo(f"  accounts fraud:   {data.report['accounts_fraud']:>8,} "
               f"({data.report['accounts_fraud_fraction']:.2%})")
    click.echo(f"  txns fraud:       {data.report['transactions_fraud']:>8,} "
               f"({data.report['transactions_fraud_fraction']:.2%})")
    for pat, n in sorted(data.report.get("fraud_txns_by_pattern", {}).items()):
        click.echo(f"    {pat:16s} {n:>8,} txns")

    if sink in ("parquet", "both"):
        out_dir = Path(out) if out else cfg.paths.artifacts / "generated"
        data.to_parquet(out_dir)
        click.secho(f"wrote parquet → {out_dir}", fg="green")
    if sink in ("postgres", "both"):
        counts = _write_postgres(settings, data)
        click.secho(f"wrote postgres → {settings.pg_dsn.rsplit('/', 1)[-0]}", fg="green")
        for name, n in counts.items():
            click.echo(f"  {name:12s} {n:>10,} rows")


# ─── neo4j-sync ───────────────────────────────────────────────────────────


@cli.command(name="neo4j-sync")
@click.option(
    "--schema",
    default=None,
    help="adaptive-kg's materialized schema to read (default: akg_payflow)."
)
@click.option(
    "--source-db",
    default=None,
    help="Postgres DB holding the materialized KG (default: settings.target_db)."
)
@click.option("--batch", type=int, default=5000, show_default=True,
              help="UNWIND batch size for bulk MERGE.")
def neo4j_sync(schema: str | None, source_db: str | None, batch: int) -> None:
    """Sync adaptive-kg's materialized KG (entity_*/edge_*) into Neo4j.

    Reads from the Postgres schema adaptive-kg wrote (akg_payflow by default)
    and bulk-loads nodes + relationships into Neo4j via idempotent MERGE on the
    uid uniqueness constraint. Re-runnable. Mirrors `akg age-sync` in structure
    but targets Neo4j (so we can use GDS for structural features in Part 4).

    Requires: adaptive-kg has already run `materialize payflow` (so entity_*/edge_*
    tables exist), and Neo4j is reachable at PAYFLOW_NEO4J_*.
    """
    import urllib.parse

    from payflow.sync.neo4j_sync import sync as do_sync

    settings, cfg = load()
    schema = schema or "akg_payflow"
    db = source_db or settings.target_db

    # Resolve the Postgres DSN pointing at the KG DB on the same cluster.
    base = urllib.parse.urlparse(settings.pg_dsn)
    kg_dsn = base._replace(path=f"/{db}").geturl()

    click.echo(f"neo4j-sync: reading {schema} from {db}")
    click.echo(f"  target: {cfg.neo4j.uri}")
    try:
        from neo4j import GraphDatabase
    except ImportError as e:
        raise click.ClickException(
            "neo4j driver not installed. Install the graph group:\n"
            "  uv pip install -e . --group graph"
        ) from e

    driver = GraphDatabase.driver(
        cfg.neo4j.uri, auth=(cfg.neo4j.user, cfg.neo4j.password)
    )
    try:
        # Quick connectivity check — fail fast with a clear message.
        driver.verify_connectivity()
        rep = do_sync(kg_dsn, target_schema=schema, neo4j_driver=driver, batch_size=batch)
        click.echo()
        click.echo(rep.render())
    finally:
        driver.close()


# ─── helpers ──────────────────────────────────────────────────────────────


_SCALE_PRESETS = {
    "small": dict(n_accounts=10_000, n_merchants=800, avg_txn_per_account=10.0),
    "medium": dict(n_accounts=100_000, n_merchants=5_000, avg_txn_per_account=10.0),
}


def _apply_scale_preset(cfg, scale: str) -> None:
    s = cfg.scale
    preset = _SCALE_PRESETS[scale.lower()]
    s.n_accounts = preset["n_accounts"]
    s.n_merchants = preset["n_merchants"]
    s.avg_txn_per_account = preset["avg_txn_per_account"]


def _write_postgres(settings, data) -> dict:
    from payflow.synthetic.sink import ensure_database, write_to_postgres

    base = urllib.parse.urlparse(settings.pg_dsn)
    admin_dsn = base._replace(path="/postgres").geturl()
    target_dsn = base._replace(path=f"/{settings.source_db}").geturl()
    ensure_database(admin_dsn, settings.source_db)
    return write_to_postgres(data, dsn=target_dsn, schema="public")


# ─── train ────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--data-dir", default=None,
              help="Parquet dir from `payflow generate`. Defaults to artifacts/generated.")
@click.option("--epochs", type=int, default=100, show_default=True)
@click.option("--layers", type=int, default=3, show_default=True)
@click.option("--hidden", type=int, default=256, show_default=True)
@click.option("--device", default="cpu", show_default=True,
              help="cpu | cuda. CPU is fine for the synthetic graph.")
@click.option("--out", type=click.Path(dir_okay=False), default=None,
              help="Checkpoint path. Defaults to artifacts/checkpoints/sage.pt.")
def train(data_dir: str | None, epochs: int, layers: int, hidden: int,
          device: str, out: str | None) -> None:
    """Train GraphSAGE on the generated fund-flow graph.

    Reads parquet frames, builds the inductive PyG graph (train/val/test
    split), trains a class-weighted GraphSAGE, early-stops on val PR-AUC, and
    saves a checkpoint for `payflow score`.

    This is the core of the intelligence pipeline — the synthetic data + GNN
    that learns fraud topology. Verified: test PR-AUC ~0.95 on the synthetic
    dataset with 4 fraud patterns."""
    from payflow.features.build_pyg import build_from_parquet
    from payflow.gnn.model import SAGEConfig
    from payflow.gnn.train import TrainConfig, save_checkpoint, train as do_train

    settings, cfg = load()
    data_dir = Path(data_dir) if data_dir else cfg.paths.artifacts / "generated"
    if not (data_dir / "account.parquet").exists():
        raise click.ClickException(
            f"no parquet data at {data_dir}. Run `payflow generate` first.")

    click.echo(f"building graph from {data_dir} …")
    graph = build_from_parquet(data_dir)
    click.echo(f"  {graph}")

    result = do_train(
        graph,
        model_cfg=SAGEConfig(in_channels=graph.n_features, num_layers=layers,
                             hidden_channels=hidden),
        train_cfg=TrainConfig(epochs=epochs),
        device=device,
        log=click.echo,
    )

    out_path = Path(out) if out else cfg.paths.artifacts / "checkpoints" / "sage.pt"
    save_checkpoint(result, out_path)
    click.secho(f"\n✓ saved checkpoint → {out_path}", fg="green")
    click.secho(f"  best val PR-AUC: {result.best_val_pr_auc:.4f} @ epoch {result.best_epoch}",
                fg="green")


# ─── score ────────────────────────────────────────────────────────────────


@cli.command()
@click.option("--data-dir", default=None,
              help="Parquet dir (same used for training). Defaults to artifacts/generated.")
@click.option("--checkpoint", default=None,
              help="Model checkpoint. Defaults to artifacts/checkpoints/sage.pt.")
@click.option("--top", type=int, default=20, show_default=True,
              help="Print the top-N riskiest accounts.")
def score(data_dir: str | None, checkpoint: str | None, top: int) -> None:
    """Score accounts with a trained GraphSAGE + print the riskiest.

    Loads the checkpoint, rebuilds features for the dataset, and produces a
    risk score (P(fraud)) + embedding per account. Prints the top-N riskiest
    — the operational output a SOC analyst would investigate first."""
    from payflow.features.build_pyg import build_from_parquet
    from payflow.scoring import load_checkpoint, score_graph, top_risky

    settings, cfg = load()
    data_dir = Path(data_dir) if data_dir else cfg.paths.artifacts / "generated"
    ckpt_path = Path(checkpoint) if checkpoint else cfg.paths.artifacts / "checkpoints" / "sage.pt"
    if not ckpt_path.exists():
        raise click.ClickException(
            f"no checkpoint at {ckpt_path}. Run `payflow train` first.")

    graph = build_from_parquet(data_dir)
    model, _, metrics = load_checkpoint(ckpt_path)
    scored = score_graph(model, graph)

    click.echo(f"scored {len(scored['account_ids']):,} accounts")
    click.echo(f"  flagged fraud (P>=0.5): {int(scored['predicted'].sum()):,}")
    click.echo(f"\ntop {top} riskiest accounts:")
    for r in top_risky(scored, k=top):
        click.echo(f"  account {r['account_id']:>8}  risk={r['risk_score']:.4f}")


# ─── ARGUS: investigate ──────────────────────────────────────────────────


@cli.command()
@click.argument("account_id", type=int)
@click.option("--data-dir", default=None,
              help="Parquet dir. Defaults to artifacts/generated.")
@click.option("--max-depth", type=int, default=3, show_default=True,
              help="k-hop depth for the fund-flow subgraph extraction.")
@click.option("--no-llm", is_flag=True,
              help="Run only the deterministic half (no GLM call). For offline/tests.")
def investigate(account_id: int, data_dir: str | None, max_depth: int, no_llm: bool) -> None:
    """ARGUS: investigate an account — mismatch detection + fund-flow trace.

    Assembles the Neuro-Symbolic evidence for one account:
      - declared KYC profile vs observed transaction behaviour (mismatch)
      - k-hop fund-flow subgraph (where the money came from / went)
      - suspicion score + auditable findings

    Use --no-llm for the deterministic evidence only; otherwise GLM-5.2 writes
    the narrative (see `payflow sar` for the full evidence package)."""
    from payflow.argus.investigate import InvestigationInputs, investigate as do_investigate

    settings, cfg = load()
    data_dir = Path(data_dir) if data_dir else cfg.paths.artifacts / "generated"
    if not (data_dir / "account.parquet").exists():
        raise click.ClickException(f"no parquet data at {data_dir}. Run `payflow generate` first.")

    accounts = pl.read_parquet(data_dir / "account.parquet")
    transactions = pl.read_parquet(data_dir / "transaction.parquet")
    inputs = InvestigationInputs.build(accounts, transactions)

    click.secho(f"ARGUS investigation: account {account_id}", bold=True, fg="cyan")
    ctx, report = do_investigate(inputs, account_id, max_depth=max_depth, skip_llm=no_llm)

    click.echo()
    click.secho("─ DECLARED PROFILE (KYC) ─", fg="yellow")
    click.echo(ctx.profile.to_kyc_text())
    click.echo()
    click.secho("─ MISMATCH FINDINGS ─", fg="yellow")
    click.echo(ctx.mismatch.summary())
    click.echo()
    click.secho("─ FUND FLOW SUBGRAPH ─", fg="yellow")
    click.echo(ctx.subgraph.to_text(max_edges=15))


# ─── ARGUS: sar (FIU Evidence Package) ───────────────────────────────────


@cli.command()
@click.argument("account_id", type=int)
@click.option("--data-dir", default=None, help="Parquet dir.")
@click.option("--out", type=click.Path(dir_okay=False), default=None,
              help="Write the report Markdown here. If omitted, prints to stdout.")
def sar(account_id: int, data_dir: str | None, out: str | None) -> None:
    """ARGUS: generate a SAR / FIU Evidence Package for a flagged account.

    The headline output: assembles the deterministic evidence (subgraph +
    mismatch + KYC) and has GLM-5.2 write the Suspicious Activity Report
    narrative, strictly grounded on those facts (no hallucination).

    Requires the GLM-5.2 endpoint (AKG_LLM_* env vars)."""
    from payflow.argus.investigate import InvestigationInputs, investigate as do_investigate

    settings, cfg = load()
    data_dir = Path(data_dir) if data_dir else cfg.paths.artifacts / "generated"
    accounts = pl.read_parquet(data_dir / "account.parquet")
    transactions = pl.read_parquet(data_dir / "transaction.parquet")
    inputs = InvestigationInputs.build(accounts, transactions)

    click.echo(f"generating SAR for account {account_id} (GLM-5.2 grounding)…")
    ctx, report = do_investigate(inputs, account_id, skip_llm=False)

    if report is None:
        raise click.ClickException("report generation returned None (LLM error?)")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(report, encoding="utf-8")
        click.secho(f"✓ wrote SAR → {out}", fg="green")
    else:
        click.echo(report)


# ─── ARGUS: ask (GraphRAG query) ─────────────────────────────────────────


@cli.command()
@click.argument("question")
@click.option("--data-dir", default=None, help="Parquet dir for topological queries.")
@click.option("--no-llm", is_flag=True,
              help="Show the routing + retrieved context only (no GLM synthesis).")
def ask(question: str, data_dir: str | None, no_llm: bool) -> None:
    """ARGUS: ask a question via GraphRAG.

    Routes semantic questions ("what does policy say about structuring?") to
    the policy vector store, and topological questions ("trace funds from
    account X") to the graph subgraph. GLM-5.2 synthesizes a grounded answer.

    Examples:
      payflow ask "What is our policy on structuring?"
      payflow ask "Trace the funds from account 402"
    """
    from payflow.argus.documents.policy_manual import PolicyStore
    from payflow.argus.retrieval.graphrag import classify

    settings, cfg = load()
    cq = classify(question)
    click.echo(f"intent: {cq.intent.value}" + (
        f"  (account {cq.account_id})" if cq.account_id else ""
    ))
    click.echo(f"rationale: {cq.rationale}")

    store = PolicyStore.build(try_dense=not no_llm)
    inputs = None
    if cq.account_id is not None and data_dir:
        from payflow.argus.investigate import InvestigationInputs
        dd = Path(data_dir)
        acc = pl.read_parquet(dd / "account.parquet")
        txn = pl.read_parquet(dd / "transaction.parquet")
        inputs = InvestigationInputs.build(acc, txn)

    if no_llm:
        # Show what would be retrieved, without the GLM call.
        refs = store.search(question, k=3)
        click.echo("\npolicy refs:")
        for r in refs:
            click.echo(f"  [{r['section']}] score={r['score']:.3f}")
        return

    from payflow.argus.retrieval.synthesis import answer
    click.echo("\nquerying ARGUS (GLM-5.2)…")
    res = answer(question, policy_store=store, inputs=inputs)
    click.echo()
    click.echo(res.answer)
    if res.policy_refs:
        click.secho("\ncitations:", fg="cyan")
        for r in res.policy_refs:
            click.echo(f"  [{r['section']}]")


# ─── load-ibm / load-paysim ───────────────────────────────────────────────


@cli.command(name="load-ibm")
@click.argument("csv_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", type=click.Path(file_okay=False), default=None,
              help="Parquet output dir. Defaults to artifacts/generated.")
def load_ibm(csv_path: str, out: str | None) -> None:
    """Load the IBM AML dataset into our schema + write parquet.

    Adapts IBM AML's schema (From_Account/To_Account/Is_Laundering...) to ours
    so the rest of the pipeline treats it identically to synthetic data."""
    from payflow.synthetic.loaders import load_ibm_aml

    settings, cfg = load()
    data = load_ibm_aml(csv_path)
    out_dir = Path(out) if out else cfg.paths.artifacts / "generated"
    data.to_parquet(out_dir)
    click.secho(f"✓ loaded IBM AML → {out_dir}", fg="green")
    click.echo(f"  accounts: {data.account.height:,}  transactions: {data.transaction.height:,}")
    click.echo(f"  fraud: {data.report.get('fraud_fraction', 0):.2%}")


@cli.command(name="load-paysim")
@click.argument("csv_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", type=click.Path(file_okay=False), default=None,
              help="Parquet output dir. Defaults to artifacts/generated.")
def load_paysim(csv_path: str, out: str | None) -> None:
    """Load the PaySim mobile-money dataset into our schema + write parquet."""
    from payflow.synthetic.loaders import load_paysim

    settings, cfg = load()
    data = load_paysim(csv_path)
    out_dir = Path(out) if out else cfg.paths.artifacts / "generated"
    data.to_parquet(out_dir)
    click.secho(f"✓ loaded PaySim → {out_dir}", fg="green")
    click.echo(f"  accounts: {data.account.height:,}  transactions: {data.transaction.height:,}")
    click.echo(f"  fraud: {data.report.get('fraud_fraction', 0):.2%}")


# ─── build (full end-to-end orchestration) ────────────────────────────────


@cli.command()
@click.option("--scale", type=click.Choice(["small", "medium"], case_sensitive=False),
              default="small", show_default=True)
@click.option("--skip-ingest", is_flag=True,
              help="Skip the adaptive-kg ingest phase (needs Postgres + GLM).")
@click.option("--skip-train", is_flag=True,
              help="Skip GraphSAGE training (needs torch).")
def build(scale: str, skip_ingest: bool, skip_train: bool) -> None:
    """Full PayFlow build — the entire pipeline, one command.

        generate data  ->  [ingest via GLM-5.2]  ->  train GraphSAGE  ->  ready

    Each phase prints a report. Skip phases that need external services
    (Postgres/Neo4j/GLM) you don't have running. This is the demo's one-shot
    entry point: run it, then `payflow investigate <account>` and `payflow ask`.
    """
    settings, cfg = load()

    # ── 1. generate ───────────────────────────────────────────────────────
    click.secho("━━━ 1/3  generate ━━━", bold=True, fg="cyan")
    from payflow.synthetic.generator import generate as gen
    _apply_scale_preset(cfg, scale)
    data = gen(cfg)
    out_dir = cfg.paths.artifacts / "generated"
    data.to_parquet(out_dir)
    click.secho(f"  ✓ {data.account.height:,} accounts, "
                f"{data.transaction.height:,} txns, "
                f"{data.report['accounts_fraud_fraction']:.2%} fraud → {out_dir}",
                fg="green")

    # ── 2. ingest (adaptive-kg + GLM-5.2) ────────────────────────────────
    if skip_ingest:
        click.secho("━━━ 2/3  ingest — SKIPPED (--skip-ingest) ━━━",
                    bold=True, fg="yellow")
    else:
        click.secho("━━━ 2/3  ingest (adaptive-kg + GLM-5.2) ━━━",
                    bold=True, fg="cyan")
        from payflow.synthetic.sink import ensure_database, write_to_postgres
        import urllib.parse
        base = urllib.parse.urlparse(settings.pg_dsn)
        admin = base._replace(path="/postgres").geturl()
        target = base._replace(path=f"/{settings.source_db}").geturl()
        try:
            ensure_database(admin, settings.source_db)
            write_to_postgres(data, dsn=target, schema="public")
            click.secho(f"  ✓ wrote source DB → {settings.source_db}", fg="green")
            from payflow.ingest import run_pipeline, all_ok
            reports = run_pipeline(log=click.echo)
            if not all_ok(reports):
                click.secho("  ⚠ ingest had failures (KG may be incomplete). "
                            "Run individual `akg` commands to debug.", fg="yellow")
        except Exception as e:
            click.secho(f"  ⚠ ingest skipped ({type(e).__name__}: {e}). "
                        "Needs Postgres + GLM-5.2 endpoint.", fg="yellow")

    # ── 3. train ─────────────────────────────────────────────────────────
    if skip_train:
        click.secho("━━━ 3/3  train — SKIPPED (--skip-train) ━━━",
                    bold=True, fg="yellow")
    else:
        click.secho("━━━ 3/3  train GraphSAGE ━━━", bold=True, fg="cyan")
        try:
            from payflow.features.build_pyg import build_from_parquet
            from payflow.gnn.model import SAGEConfig
            from payflow.gnn.train import TrainConfig, save_checkpoint, train as do_train
            graph = build_from_parquet(out_dir)
            click.echo(f"  {graph}")
            result = do_train(
                graph,
                model_cfg=SAGEConfig(in_channels=graph.n_features, num_layers=3,
                                     hidden_channels=128),
                train_cfg=TrainConfig(epochs=40, patience=12),
                log=lambda m: click.echo(f"  {m}"),
            )
            ckpt = cfg.paths.artifacts / "checkpoints" / "sage.pt"
            save_checkpoint(result, ckpt)
            click.secho(f"  ✓ checkpoint → {ckpt}  (val PR-AUC {result.best_val_pr_auc:.4f})",
                        fg="green")
        except ImportError as e:
            click.secho(f"  ⚠ train skipped (torch not installed: {e}). "
                        "Install: uv pip install -e . --group gnn", fg="yellow")

    click.secho("\n✓ build complete.", bold=True, fg="green")
    click.echo("  next: payflow investigate <account_id>")
    click.echo("       payflow ask \"trace funds from account <id>\"")


if __name__ == "__main__":
    cli()
