"""Interactive terminal chatbot: `python -m kgbot.cli chat [db]`.

Loads the SIGNED guardrail manifest, builds the GuardedGateway over the
configured backend (pseudo now, remote later), and runs a turn loop. Works with
no model (metadata/semantic still answer); produces NL answers when the Nemotron/
vLLM endpoint is up.
"""

from __future__ import annotations

import os
import sys
import time

from kgbot import config as cfgmod
from kgbot.cache import TurnCache
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.manifest import RefuseToServe, load_verified
from kgbot.gateway.proxy import GuardedGateway
from kgbot.llm import LLM
from kgbot.memory import Memory
from kgbot.orchestrator.pipeline import Pipeline

ROLE_TIER = {"low": 0, "anon": 0, "med": 1, "analyst": 1, "coordinator": 1,
             "high": 2, "dev": 2, "admin": 2}
HELP = "commands:  /help  /whoami  /why  /trace  /cache  /doctor  /reset  /exit"

_DIM, _RST = ("\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "")


def _make_tracer(state):
    """Print each pipeline stage live (dimmed) so you can watch it work:
    input-guard -> classify -> text-to-sql -> sql -> gateway-guard -> summarize."""
    def tr(stage: str, detail: str = "") -> None:
        if not state.get("trace"):
            return
        t = time.time() - state.get("t0", 0)
        line = f"   · {t:5.1f}s  {stage:<14}{(' ' + detail) if detail else ''}"
        print(f"{_DIM}{line}{_RST}", flush=True)
    return tr


def build_pipeline(cfg, db: str):
    """Construct a guarded pipeline for an APPROVED db (raises if not signed)."""
    live = cfg.guardrails_dir / f"{db}.yaml"
    manifest = load_verified(live, cfg.signing_key)
    gw = GuardedGateway(build_endpoints(cfg), manifest, cfg.signing_key)
    llm = LLM(cfg.llm_base_url, cfg.llm_model, api_key=cfg.llm_api_key, timeout=cfg.llm_timeout)
    aux = LLM(cfg.llm_base_url, cfg.classifier_model, api_key=cfg.llm_api_key, timeout=cfg.llm_timeout)
    cache = TurnCache(enabled=cfg.cache_enabled, max_entries=cfg.cache_max_entries,
                      ttl=cfg.cache_ttl)
    pipe = Pipeline(gw, db, Memory(max_items=cfg.memory_max_items), llm, aux_llm=aux,
                    out_mode=cfg.out_mode, input_guard=cfg.input_guard_enabled,
                    classifier=cfg.classifier_enabled, cot=cfg.cot_enabled,
                    cot_log=(cfg.cot_log_path if cfg.cot_enabled else None), cache=cache,
                    agent=cfg.agent_enabled, agent_max_steps=cfg.agent_max_steps,
                    context=cfg.context_enabled, context_threshold=cfg.context_table_threshold)
    return pipe, llm


def run_chat(db: str | None = None) -> int:
    cfg = cfgmod.load()
    db = db or (cfg.dbs[0] if cfg.dbs else None)
    if not db:
        print("no db configured in [kg].dbs")
        return 1
    try:
        pipe, llm = build_pipeline(cfg, db)
    except (FileNotFoundError, RefuseToServe) as e:
        print(f"cannot serve {db}: {e}")
        print(f"  run:  python -m kgbot.cli guardrails derive {db} && "
              f"python -m kgbot.cli guardrails approve {db}")
        return 1

    role = os.environ.get("CHATBOT_ROLE", "med")
    tier = ROLE_TIER.get(role, 1)
    online = llm.available()
    status = f"{cfg.llm_model} online" if online else "model OFFLINE (metadata/semantic still work)"

    # live process trace (default ON so you can watch it work; toggle with /trace)
    state = {"trace": True, "t0": 0.0}
    pipe.trace = _make_tracer(state)

    print(f"kgbot · db={db} · backend={cfg.kg_mode} · {status} · role={role} (tier {tier})")
    print(HELP)

    last = {"q": None, "ans": None}            # last turn, for /why
    while True:
        try:
            q = input("\nkgbot> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            break
        if q == "/help":
            print(HELP)
            continue
        if q == "/whoami":
            print(f"role={role}  tier={tier}  db={db}  model={cfg.llm_model}")
            continue
        if q == "/doctor":
            from kgbot import doctor
            doctor.report()
            continue
        if q == "/cache":
            print(pipe.cache.stats() if pipe.cache else "cache disabled")
            continue
        if q == "/trace":
            state["trace"] = not state["trace"]
            print(f"process trace {'ON' if state['trace'] else 'off'}")
            continue
        if q == "/reset":
            pipe.mem.clear()
            if pipe.cache:
                pipe.cache.clear()
            print("session memory + cache cleared")
            continue
        if q == "/why":
            if not last["ans"]:
                print("no previous turn to explain — ask something first")
                continue
            from kgbot import troubleshoot as ts
            print(ts.explain(llm, last["q"], last["ans"]) or "(can't explain right now)")
            continue
        state["t0"] = time.time()
        ans = pipe.turn(q, tier)
        dt = time.time() - state["t0"]
        last["q"], last["ans"] = q, ans
        tag = "REFUSED" if ans.refused else ans.track.upper()
        print(f"[{tag} · {dt:.1f}s] {ans.text}")
    return 0
