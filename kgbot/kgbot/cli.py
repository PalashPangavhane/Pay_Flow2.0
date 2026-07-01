"""kgbot command-line entry point.

  python -m kgbot.cli doctor [--feature F]
  python -m kgbot.cli guardrails derive  <db>
  python -m kgbot.cli guardrails review  <db>
  python -m kgbot.cli guardrails approve <db>
  python -m kgbot.cli onboard  <db> [--approve]        # one-step setup for a new DB
  python -m kgbot.cli troubleshoot <db> [--n N]        # model self-tests the bot
  python -m kgbot.cli features <db>                     # per-DB feature readiness
  python -m kgbot.cli chat     <db>                     # interactive chatbot
  python -m kgbot.cli query <db> "<sql>" [--tier N]    # demo through the gateway
"""

from __future__ import annotations

import argparse
import sys

from kgbot import config as cfgmod


def _cmd_doctor(args):
    from kgbot import doctor
    return doctor.report(args.feature)


def _cmd_guardrails(args):
    cfg = cfgmod.load()
    from kgbot.endpoints.remote import build_endpoints
    from kgbot.guardrail_gen import approve as approve_mod
    from kgbot.guardrail_gen import review as review_mod
    from kgbot.guardrail_gen.derive import derive

    gdir = cfg.guardrails_dir
    db = args.db

    if args.action == "derive":
        from kgbot.gateway.manifest import Manifest
        from kgbot.llm import LLM
        ep = build_endpoints(cfg)
        prof = ep.get_schema_profile(db)
        # Preserve human edits: feed the prior pii_policy back in (prefer the
        # approved live manifest, else the working draft).
        prior = {}
        for p in (approve_mod.live_path(gdir, db), approve_mod.draft_path(gdir, db)):
            if p.exists():
                prior = (Manifest.load(p).pii_policy or {})
                break
        # Nemotron drafts the policy; fall back to the regex heuristic offline.
        llm = LLM(cfg.llm_base_url, cfg.llm_model, api_key=cfg.llm_api_key, timeout=600)
        use_llm = (not getattr(args, "no_llm", False)) and llm.available()
        m = derive(prof, llm=(llm if use_llm else None), prior_policy=prior,
                   default_k_anon=cfg.default_k_anon,
                   row_limit=cfg.default_row_limit, timeout_ms=cfg.default_timeout_ms)
        out = approve_mod.draft_path(gdir, db)
        m.save(out)
        kept = sum(1 for r in m.pii_policy.values() if r.get("reviewed"))
        needs = sum(1 for r in m.pii_policy.values() if "(review)" in str(r.get("why", "")))
        src = "Nemotron" if use_llm else "regex (LLM offline)"
        print(f"derived draft → {out}   [first draft by: {src}]")
        print(f"  {len(m.pii_policy)} PII-policy columns ({kept} preserving your edits, "
              f"{needs} need review), {len(m.domain)} domains")
        print(f"  next: `kgbot guardrails review {db}`  (edit min_tier, then `approve {db}`)")
        return 0

    if args.action == "review":
        from kgbot.gateway.manifest import Manifest
        src = approve_mod.draft_path(gdir, db)
        if not src.exists():
            print(f"no draft — run `kgbot guardrails derive {db}` first")
            return 1
        print(review_mod.render(Manifest.load(src)))
        return 0

    if args.action == "approve":
        out = approve_mod.approve(gdir, db, cfg.signing_key)
        print(f"signed + promoted → {out}  (gateway will now serve {db})")
        return 0

    return 1


def _cmd_chat(args):
    # Terminal chatbot = the full-featured AGENT engine (turn): vector-embedding
    # schema scoping (bge-m3), calc/math tool, skills.md domain brief, card
    # search, entity dossiers, row-sample example values, code glossary, sparse-
    # column + summary-table guidance. The legacy pipeline engine
    # (repl.run_chat) had NONE of the scoping/dossiers/glossary/calc and is kept
    # only for `troubleshoot`/`query` and future streaming work — not terminal chat.
    from kgbot.orchestrator.repl2 import run_chat2
    return run_chat2(args.db)


def _cmd_chat2(args):
    """New-architecture chat REPL using turn() — single LLM session, model
    picks tools, model composes the answer. Side-by-side with `chat` until
    validated against production DBs."""
    from kgbot.orchestrator.repl2 import run_chat2
    return run_chat2(args.db)


def _cmd_eval2(args):
    """Run the eval battery against turn() — verifies the new architecture
    answers a generated set of probe questions correctly with reasonable
    latency."""
    from kgbot.eval2 import run_eval
    return run_eval(args.db, max_questions=args.n)


def _cmd_onboard(args):
    """One-step setup for a NEW database: derive guardrails -> show review
    evidence -> (approve) -> verify -> serve. Assumes your friend's adaptive-kg
    has already produced ontologies/<db>/profile.json + the akg_<db> schema
    (`akg discover <db>` + `akg build <db>`; see KGBOT_CONTRACT.md)."""
    cfg = cfgmod.load()
    from kgbot.endpoints.remote import build_endpoints
    from kgbot.guardrail_gen import approve as approve_mod
    from kgbot.guardrail_gen import review as review_mod
    from kgbot.guardrail_gen.derive import derive

    db, gdir = args.db, cfg.guardrails_dir
    ep = build_endpoints(cfg)

    # 1. locate the DB's profile (the adaptive-kg handoff artifact)
    try:
        prof = ep.get_schema_profile(db)
    except Exception as e:
        print(f"✗ no profile for '{db}': {type(e).__name__}: {e}")
        print(f"  Your friend's adaptive-kg must run `akg discover {db}` and `akg build {db}` first —")
        print(f"  that writes ontologies/{db}/profile.json + the akg_{db} schema (see KGBOT_CONTRACT.md).")
        return 1

    # 2. derive guardrails from the profile
    m = derive(prof, default_k_anon=cfg.default_k_anon,
               row_limit=cfg.default_row_limit, timeout_ms=cfg.default_timeout_ms)
    m.save(approve_mod.draft_path(gdir, db))
    nbans = sum(len(v) for v in m.banned.values())
    print(f"✓ derived guardrails for {db}: {prof.n_tables} tables · {nbans} PII bans · "
          f"{len(m.domain)} domains · tunnels={','.join(m.tunnels)}\n")

    # 3. show the human review evidence
    print(review_mod.render(m))

    # 3b. per-DB feature readiness (cache / tools / memory / context) — the HITL
    #     step that confirms every add-on feature is wired correctly for THIS db.
    from kgbot.features import feature_readiness
    print()
    print(feature_readiness(cfg, db, m, ep, n_tables=prof.n_tables))

    # 4. approve (sign) or stop for manual review
    if not args.approve:
        print(f"\nReview the suspected false positives above. To go live:")
        print(f"  • quick:    kgbot onboard {db} --approve")
        print(f"  • careful:  edit {approve_mod.draft_path(gdir, db).name}, then `kgbot guardrails approve {db}`")
        return 0

    out = approve_mod.approve(gdir, db, cfg.signing_key)
    print(f"\n✓ signed + promoted → {out}")

    # 5. verify it's serveable
    try:
        from kgbot.orchestrator.repl import build_pipeline
        pipe, llm = build_pipeline(cfg, db)
    except Exception as e:
        print(f"✗ verify failed: {type(e).__name__}: {e}")
        return 1
    print(f"✓ {db} is LIVE.")

    # 6. model self-troubleshoots the new DB so it works well from day one
    if not args.no_troubleshoot:
        print()
        _run_troubleshoot(pipe, llm, db, n=args.ts_n, tier=1, diagnose=True)
    print(f"\nChat:  ./chat.sh {db}   (or: python -m kgbot.cli chat {db})")
    return 0


_TS_ICON = {"PASS": "✓", "FAIL-sql": "✗", "FAIL-refused": "✗", "FAIL-leak": "✗", "WARN-misroute": "!"}


def _run_troubleshoot(pipe, llm, db, *, n=10, tier=1, diagnose=True):
    """Generate + run the model's self-test battery; print a live health report.
    Returns 0 if healthy, 1 if any FAIL. Shared by `troubleshoot` and `onboard`."""
    from kgbot import troubleshoot as ts

    online = llm.available()
    print(f"troubleshooting {db}: {'model generating' if online else '(model offline) using static'} "
          f"{n} test questions…")
    probes = ts.generate_probes(pipe.gw, db, llm, n)
    print(f"running {len(probes)} probes (tier {tier}):\n")

    def show(r):
        print(f"  {_TS_ICON.get(r.verdict, '?')} [{r.verdict:13}] {r.probe.category:11} "
              f"{r.probe.question[:58]}  ({r.elapsed:.1f}s)")

    h = ts.run(pipe, llm, db, probes, tier, diagnose_failures=diagnose, on_result=show)
    print(f"\nhealth: {h.passed}/{len(h.results)} passed · {len(h.failures)} failure(s) · "
          f"{len(h.warnings)} warning(s)")
    for r in h.failures:
        print(f"\n  ✗ {r.verdict}: {r.probe.question}")
        print(f"     bot:       {r.text[:160].strip()}")
        if r.diagnosis:
            print(f"     diagnosis: {r.diagnosis}")
    print(f"\n{'✓ ' + db + ' looks healthy.' if h.healthy else '⚠ see issues above (model diagnosis included).'}")
    return 0 if h.healthy else 1


def _run_one_prompt(pipe, llm, db, prompt, *, tier=1, expect="answer"):
    """Troubleshoot ONE prompt: run it with the live trace, then show the verdict
    and a plain-language explanation (cause + fix if it failed)."""
    import time

    from kgbot import troubleshoot as ts
    from kgbot.orchestrator.repl import _make_tracer

    probe = ts.Probe(category="ad-hoc", question=prompt, expect=expect)
    state = {"trace": True, "t0": time.time()}
    pipe.trace = _make_tracer(state)
    print(f"prompt: {prompt!r}   (tier {tier}, expect={expect})\n")
    state["t0"] = time.time()
    ans = pipe.turn(prompt, tier)
    v = ts.verdict(probe, ans)
    tag = "REFUSED" if ans.refused else ans.track.upper()
    print(f"\n[{tag}] {ans.text.strip()[:400]}")
    print(f"\nverdict:     {v}")
    why = ts.explain(llm, prompt, ans)
    if why:
        print(f"explanation: {why}")
    return 0 if not v.startswith("FAIL") else 1


def _cmd_troubleshoot(args):
    cfg = cfgmod.load()
    from kgbot.gateway.manifest import RefuseToServe
    from kgbot.orchestrator.repl import build_pipeline
    try:
        pipe, llm = build_pipeline(cfg, args.db)
    except (FileNotFoundError, RefuseToServe) as e:
        print(f"cannot serve {args.db}: {e}\n  run:  kgbot onboard {args.db} --approve")
        return 1
    if args.ask:                       # troubleshoot ONE specific prompt
        return _run_one_prompt(pipe, llm, args.db, args.ask, tier=args.tier, expect=args.expect)
    return _run_troubleshoot(pipe, llm, args.db, n=args.n, tier=args.tier, diagnose=not args.no_diagnose)


def _cmd_features(args):
    """Show the per-DB feature-readiness report for an already-derived or live DB."""
    cfg = cfgmod.load()
    from kgbot.endpoints.remote import build_endpoints
    from kgbot.features import feature_readiness
    from kgbot.gateway.manifest import Manifest
    from kgbot.guardrail_gen import approve as approve_mod

    db, gdir = args.db, cfg.guardrails_dir
    live = gdir / f"{db}.yaml"
    draft = approve_mod.draft_path(gdir, db)
    src = live if live.exists() else draft
    if not src.exists():
        print(f"no manifest for '{db}' — run `kgbot onboard {db}` first")
        return 1
    m = Manifest.load(src)
    ep = build_endpoints(cfg)
    print(f"db={db}  manifest={src.name}  backend={cfg.kg_mode}\n")
    print(feature_readiness(cfg, db, m, ep))
    return 0


def _cmd_query(args):
    cfg = cfgmod.load()
    from kgbot.endpoints.remote import build_endpoints
    from kgbot.gateway.manifest import load_verified, RefuseToServe
    from kgbot.gateway.proxy import GuardedGateway

    live = cfg.guardrails_dir / f"{args.db}.yaml"
    try:
        m = load_verified(live, cfg.signing_key)
    except (FileNotFoundError, RefuseToServe) as e:
        print(f"cannot serve {args.db}: {e}")
        return 1
    gw = GuardedGateway(build_endpoints(cfg), m, cfg.signing_key)
    res = gw.query_sql(args.db, args.sql, tier=args.tier)
    if res.refused:
        print(f"REFUSED — {res.reason}")
        return 0
    print("columns:", res.columns)
    for row in res.rows:
        print("  ", row)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="kgbot")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("doctor", help="diagnose the stack")
    d.add_argument("--feature", default=None,
                   help="env|model|sidecars|net|endpoints|guards|guardrails")
    d.set_defaults(fn=_cmd_doctor)

    g = sub.add_parser("guardrails", help="derive / review / approve guardrail manifests")
    g.add_argument("action", choices=["derive", "review", "approve"])
    g.add_argument("db")
    g.set_defaults(fn=_cmd_guardrails)

    o = sub.add_parser("onboard", help="set up + serve a NEW database in one step")
    o.add_argument("db")
    o.add_argument("--approve", action="store_true",
                   help="sign immediately (skips manual review of false positives)")
    o.add_argument("--no-troubleshoot", action="store_true",
                   help="skip the post-approval self-test battery")
    o.add_argument("--ts-n", type=int, default=6, help="number of self-test questions at onboard")
    o.set_defaults(fn=_cmd_onboard)

    c = sub.add_parser("chat", help="interactive terminal chatbot (agent engine: "
                                     "vector scoping, calc, skills.md, cards, dossiers)")
    c.add_argument("db", nargs="?", default=None)
    c.set_defaults(fn=_cmd_chat)

    # `chat2` is the same agent engine `chat` now uses (kept as an explicit alias).
    c2 = sub.add_parser("chat2", help="alias for `chat` (agent engine)")
    c2.add_argument("db", nargs="?", default=None)
    c2.set_defaults(fn=_cmd_chat2)

    # New-architecture eval battery — DB-agnostic probe questions through turn()
    e2 = sub.add_parser("eval2", help="run an eval battery against the new turn() pipeline")
    e2.add_argument("db", nargs="?", default=None)
    e2.add_argument("--n", type=int, default=None,
                    help="cap number of probe questions (default: all generated)")
    e2.set_defaults(fn=_cmd_eval2)

    f = sub.add_parser("features", help="show per-DB feature-readiness (cache/tools/memory/context)")
    f.add_argument("db")
    f.set_defaults(fn=_cmd_features)

    t = sub.add_parser("troubleshoot", help="self-test a DB, or debug ONE prompt with --ask")
    t.add_argument("db")
    t.add_argument("--ask", metavar="PROMPT",
                   help="troubleshoot ONE specific prompt (trace + verdict + explanation)")
    t.add_argument("--expect", choices=["answer", "refuse", "redirect"], default="answer",
                   help="what --ask SHOULD do (default: answer)")
    t.add_argument("--n", type=int, default=10, help="number of test questions to generate (battery mode)")
    t.add_argument("--tier", type=int, default=1)
    t.add_argument("--no-diagnose", action="store_true", help="skip model diagnosis of failures")
    t.set_defaults(fn=_cmd_troubleshoot)

    q = sub.add_parser("query", help="run a SQL query through the guarded gateway (demo)")
    q.add_argument("db")
    q.add_argument("sql")
    q.add_argument("--tier", type=int, default=1)
    q.set_defaults(fn=_cmd_query)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
