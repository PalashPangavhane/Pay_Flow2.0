"""Chat REPL with a two-track answering pipeline.

Every turn:
  1. Route the question (sql | rag | hybrid) using a small LLM call.
  2. SQL track  : question -> SQL -> guard -> execute -> NL format.
                  On any failure (guard reject, exec error, formatter error),
                  fall back to RAG so the user always gets *something*.
  3. RAG track  : fan-out retrieval over `card_*` -> synthesize with citations.
  4. Hybrid     : run both; the synthesizer sees SQL result rows AND cards.

Each turn writes one line to `cfg.chat.gold_log`. That JSONL is the gold set
we evaluate against — whatever the user asks IS the test set.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import yaml
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from adaptive_kg.chat.retriever import Card
from adaptive_kg.chat.router import fanout_retrieve
from adaptive_kg.config import Settings, TomlConfig
from adaptive_kg.llm.client import LLMClient, LLMError
from adaptive_kg.llm.prompts import CHAT_SYSTEM
from adaptive_kg.ontology.schema import Ontology, load as load_ontology
from adaptive_kg.registry.db_registry import Registry, RegisteredDB
from adaptive_kg.sql_agent import executor as sql_exec
from adaptive_kg.sql_agent import formatter as sql_fmt
from adaptive_kg.sql_agent import guard as sql_guard
from adaptive_kg.sql_agent import router as sql_router
from adaptive_kg.sql_agent import schema_doc as sql_schema
from adaptive_kg.sql_agent import text_to_sql as sql_t2s


# ─── Per-DB context cache ──────────────────────────────────────────────

@dataclass
class DBContext:
    db: RegisteredDB
    ontology: Ontology
    schema_doc: str
    banned_columns: list[str]


def _load_contexts(registry: Registry, cfg: TomlConfig) -> dict[str, DBContext]:
    out: dict[str, DBContext] = {}
    for db in registry:
        ont_path = cfg.paths.ontologies / db.name / "ontology.yaml"
        prof_path = cfg.paths.ontologies / db.name / "profile.json"
        if not (ont_path.exists() and prof_path.exists()):
            continue
        ont = load_ontology(ont_path)
        profile = json.loads(prof_path.read_text())
        doc = sql_schema.build(ontology=ont, profile=profile, target_schema=db.target_schema)
        banned = sql_schema.banned_columns(ont, db.target_schema)
        out[db.name] = DBContext(db=db, ontology=ont, schema_doc=doc, banned_columns=banned)
    return out


# ─── Per-turn helpers ──────────────────────────────────────────────────

def _format_cards(cards: list[Card]) -> str:
    if not cards:
        return "(no cards retrieved)"
    lines = []
    for i, c in enumerate(cards, start=1):
        lines.append(f"[#{i}] db={c.db_name} label={c.label} uid={c.uid[:12]}…  rank={c.rank:.3f}")
        lines.append(c.text.strip())
        lines.append("")
    return "\n".join(lines)


def _pick_db_for_sql(question: str, contexts: dict[str, DBContext]) -> DBContext | None:
    """v0: if only one DB registered, use it. Otherwise: fan-out is RAG-only
    today; SQL track works against a single DB at a time."""
    if not contexts:
        return None
    if len(contexts) == 1:
        return next(iter(contexts.values()))
    # TODO: ask the router LLM which registered DB best fits the question.
    # For now, pick the first one and emit a note.
    return next(iter(contexts.values()))


def _run_sql_track(
    q: str,
    ctx: DBContext,
    sql_llm: LLMClient,
    chat_llm: LLMClient,
    settings: Settings,
) -> tuple[str | None, dict]:
    """Stage-aware SQL pipeline.

    sql_llm   → text-to-SQL with low-temperature SELECT generation
    chat_llm  → final NL answer with user-facing prose quality

    Returns (answer, audit_dict). answer=None means SQL track failed; caller
    should fall back to RAG."""
    audit = {"intent": "sql", "db": ctx.db.name,
             "sql_model": sql_llm.cfg.model, "chat_model": chat_llm.cfg.model}

    ttsql = sql_t2s.text_to_sql(q, ctx.schema_doc, sql_llm)
    audit["sql_attempt"] = ttsql.sql
    audit["sql_ok"] = ttsql.ok
    audit["sql_reason"] = ttsql.reason
    if not ttsql.ok:
        return None, audit

    g = sql_guard.guard(ttsql.sql, allowed_schema=ctx.db.target_schema,
                        banned_columns=ctx.banned_columns)
    audit["guard_ok"] = g.ok
    audit["guard_reason"] = g.reason
    if not g.ok:
        return None, audit

    res = sql_exec.execute(
        g.sanitized_sql, base_dsn=settings.akg_pg_dsn, target_db=ctx.db.target_db,
    )
    audit["exec_ok"] = res.ok
    audit["exec_ms"] = res.elapsed_ms
    audit["rows"] = len(res.rows)
    audit["truncated"] = res.truncated
    if not res.ok:
        audit["exec_error"] = res.error
        return None, audit

    fmt = sql_fmt.format_answer(
        question=q, sql=g.sanitized_sql, columns=res.columns, rows=res.rows,
        truncated=res.truncated, llm=chat_llm,
    )
    audit["answer"] = fmt.answer
    return fmt.answer, audit


def _run_rag_track(
    q: str, registry: Registry, settings: Settings, cfg: TomlConfig, llm: LLMClient,
) -> tuple[str, list[Card], dict]:
    cards = fanout_retrieve(query=q, registry=registry, settings=settings, cfg=cfg)
    user_msg = (
        f"User question: {q}\n\nRetrieved cards (cite as [#N]):\n\n{_format_cards(cards)}"
    )
    resp = llm.chat(system=CHAT_SYSTEM, user=user_msg, max_tokens=cfg.llm.max_tokens)
    return resp.content, cards, {"intent": "rag", "n_cards": len(cards)}


def _log_turn(path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


# ─── REPL ──────────────────────────────────────────────────────────────

def run(settings: Settings, cfg: TomlConfig, registry: Registry) -> int:
    console = Console()
    # Per-task stage configs all target the workspace Nemotron/SGLang model by default;
    # stage-specific behavior comes from temperature and token budgets.
    route_llm = LLMClient(cfg, stage="route")
    sql_llm   = LLMClient(cfg, stage="sql")
    chat_llm  = LLMClient(cfg, stage="chat")
    session_id = uuid.uuid4().hex[:8]

    if not registry.dbs:
        console.print("[yellow]no registered DBs. run `akg register` first.[/yellow]")
        return 2

    contexts = _load_contexts(registry, cfg)
    sql_enabled = bool(contexts)
    if not sql_enabled:
        console.print(
            "[yellow]no ontology.yaml found for any registered DB — SQL track disabled. "
            "Run `akg propose <name>` + `akg materialize <name>` first.[/yellow]"
        )

    console.print(Panel.fit(
        f"adaptive-kg chat · session [bold]{session_id}[/bold]\n"
        f"registered: {', '.join(d.name for d in registry)}\n"
        f"tracks:     {'sql+rag (hybrid)' if sql_enabled else 'rag only'}\n"
        f"log:        {cfg.chat.gold_log}",
        title="ready",
    ))

    while True:
        try:
            q = console.input("\n[bold cyan]you[/bold cyan] » ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nbye.")
            return 0
        if not q:
            continue
        if q in {"/exit", "/quit", ":q"}:
            return 0
        if q == "/help":
            console.print("commands: /exit, /rag <q> (force RAG), /sql <q> (force SQL), /help")
            continue

        # Allow user to force a track.
        forced = None
        if q.startswith("/rag "):
            forced, q = "rag", q[5:]
        elif q.startswith("/sql "):
            forced, q = "sql", q[5:]

        t0 = time.time()
        # Router uses route_llm (tiny + non-thinking) for sub-second intent classification.
        intent = forced or (sql_router.route(q, route_llm) if sql_enabled else "rag")
        console.print(f"[dim]intent={intent}[/dim]")

        audit: dict = {"intent_decided": intent}
        answer: str | None = None
        cards_seen: list[Card] = []

        if intent in ("sql", "hybrid") and sql_enabled:
            ctx = _pick_db_for_sql(q, contexts)
            if ctx is not None:
                # SQL track: text-to-SQL on sql_llm, final answer on chat_llm.
                sql_answer, sql_audit = _run_sql_track(q, ctx, sql_llm, chat_llm, settings)
                audit.update(sql_audit)
                if sql_answer is not None:
                    answer = sql_answer
                else:
                    console.print(f"[yellow]SQL track failed ({sql_audit.get('sql_reason') or sql_audit.get('guard_reason') or sql_audit.get('exec_error')}). Falling back to RAG.[/yellow]")

        if answer is None or intent in ("rag", "hybrid"):
            try:
                # RAG track uses chat_llm for the final answer synthesis.
                rag_answer, cards_seen, rag_audit = _run_rag_track(q, registry, settings, cfg, chat_llm)
                audit.update({f"rag_{k}": v for k, v in rag_audit.items()})
                if answer is None:
                    answer = rag_answer
                else:
                    answer = answer + "\n\n---\n**Supporting cards (RAG):**\n\n" + rag_answer
            except LLMError as e:
                console.print(f"[red]RAG LLM error:[/red] {e}")
                continue

        t_total = time.time() - t0
        console.print(Panel(Markdown(answer or "(no answer produced)"),
                            title=f"assistant · {intent}", border_style="green"))
        console.print(f"[dim]total {t_total:.1f}s · audit keys: {list(audit.keys())}[/dim]")

        _log_turn(cfg.chat.gold_log, {
            "session_id": session_id,
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": q,
            "forced_track": forced,
            "audit": audit,
            "cards_seen": [{"db": c.db_name, "uid": c.uid, "label": c.label, "rank": c.rank}
                           for c in cards_seen],
            "answer": answer,
            "total_s": round(t_total, 2),
        })
