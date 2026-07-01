"""Eval battery for the new-architecture turn() — `kgbot eval2 <db>`.

Generates probe questions from the LIVE catalog (DB-agnostic, no
hardcoded names), runs each through turn(), and reports a pass/fail
table with latency and shape distribution.

Use AFTER the new architecture is wired (Week 4) to verify it works
end-to-end against a real DB before retiring the old pipeline.

This is the FUNCTIONAL gate: turn() must answer the common-question
distribution with reasonable latency. The friend's selftest.py had the
right idea — generate questions from the catalog so it works on any DB
— but tangled it with the slot-fill report shape. This is the leaner
take.

Output shape (printed to stdout):
  question                           | shape         | steps |   t_ms |  ok
  ──────────────────────────────────────────────────────────────────────────
  how many trainers?                  | quick_count   |     2 |   8421 | ✓
  list available entities             | metadata      |     2 |   3204 | ✓
  ...
  ──────────────────────────────────────────────────────────────────────────
  pass: 8/10  | avg latency: 6.2s  | shape distribution: {...}
"""
from __future__ import annotations

import os
import time
from collections import Counter
from dataclasses import dataclass

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.manifest import RefuseToServe, load_verified
from kgbot.gateway.proxy import GuardedGateway
from kgbot.llm import LLM
from kgbot.memory import Memory
from kgbot.orchestrator.turn import turn as run_turn


@dataclass
class EvalCase:
    question: str
    expected_shape: str | None = None
    expect_refused: bool = False


def _probe_questions_from_catalog(catalog: dict) -> list[EvalCase]:
    """Generate a small mix of probe questions from the live catalog. No
    entity / column names hardcoded; everything pulled from the schema."""
    cases: list[EvalCase] = []

    # Smalltalk — should short-circuit (no LLM, no gateway hits)
    cases.append(EvalCase("hi", expected_shape="smalltalk"))
    cases.append(EvalCase("thanks", expected_shape="smalltalk"))

    # Metadata — always meaningful
    cases.append(EvalCase("what data do you have?", expected_shape="metadata"))

    # Entity-named quick_count questions — pick the first 2-3 entities
    ent_tables = [t for t in catalog if t.startswith("entity_")][:3]
    for tbl in ent_tables:
        ent = tbl.removeprefix("entity_").replace("_", " ")
        cases.append(EvalCase(f"how many {ent}?", expected_shape="quick_count"))

    # Comparison — only emit if we have temporally-shaped data
    has_temporal_col = any(
        any(c.endswith("_at") or c.endswith("_on") or "date" in c.lower()
            for c in catalog.get(t, []))
        for t in ent_tables
    )
    if has_temporal_col:
        cases.append(EvalCase("compare this year vs last year",
                                expected_shape="comparison"))

    # Exploration — open-ended
    if ent_tables:
        ent = ent_tables[0].removeprefix("entity_").replace("_", " ")
        cases.append(EvalCase(f"what's interesting about {ent}?",
                                expected_shape="exploration"))

    return cases


def run_eval(db: str | None = None, max_questions: int | None = None) -> int:
    """Run the eval battery. Returns shell exit code (0 on full pass)."""
    cfg = cfgmod.load()
    db = db or (cfg.dbs[0] if cfg.dbs else None)
    if not db:
        print("no db configured")
        return 1
    try:
        manifest = load_verified(cfg.guardrails_dir / f"{db}.yaml", cfg.signing_key)
        gw = GuardedGateway(build_endpoints(cfg), manifest, cfg.signing_key)
    except (FileNotFoundError, RefuseToServe) as e:
        print(f"cannot serve {db}: {e}")
        return 1

    llm = LLM(cfg.llm_base_url, cfg.llm_model, num_ctx=cfg.llm_num_ctx,
              api_key=cfg.llm_api_key)
    memory = Memory(max_items=12)
    role = os.environ.get("CHATBOT_ROLE", "med")
    tier = {"low": 0, "med": 1, "high": 2}.get(role, 1)

    # Build cases from the live catalog
    catalog = gw.ep.column_catalog(db)
    cases = _probe_questions_from_catalog(catalog)
    if max_questions:
        cases = cases[:max_questions]

    online = llm.available()
    print(f"db={db} · backend={cfg.kg_mode} · model={cfg.llm_model} ({'online' if online else 'OFFLINE'}) · tier={tier}")
    print(f"running {len(cases)} probe question(s)...\n")

    header = f"{'question':50s} | {'shape':12s} | {'steps':>5s} | {'t_ms':>7s} | ok"
    print(header)
    print("─" * len(header))

    pass_count = 0
    total_ms = 0
    shape_counter: Counter = Counter()

    for case in cases:
        t0 = time.monotonic()
        ans = run_turn(case.question, db=db, tier=tier, gateway=gw, llm=llm,
                        memory=memory, max_steps=4)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        total_ms += elapsed_ms
        shape_counter[ans.shape or "?"] += 1

        ok = True
        reasons = []
        if case.expected_shape and ans.shape != case.expected_shape:
            ok = False
            reasons.append(f"shape={ans.shape} expected={case.expected_shape}")
        if case.expect_refused != ans.refused:
            ok = False
            reasons.append(f"refused={ans.refused} expected={case.expect_refused}")

        if ok:
            pass_count += 1
        ok_mark = "✓" if ok else "✗"
        q_display = case.question[:48] + ".." if len(case.question) > 50 else case.question
        print(f"{q_display:50s} | {ans.shape:12s} | {ans.steps:>5d} | {elapsed_ms:>7d} | {ok_mark}"
              + (f"    ({'; '.join(reasons)})" if reasons else ""))

    print("─" * len(header))
    avg_ms = total_ms // max(len(cases), 1)
    print(f"pass: {pass_count}/{len(cases)}  ·  avg latency: {avg_ms / 1000:.1f}s  ·  shapes: {dict(shape_counter)}")
    return 0 if pass_count == len(cases) else 1
