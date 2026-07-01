"""Minimal REPL that uses the new turn() function (Weeks 1-3).

Separate from repl.py so the existing pipeline keeps working while the
new architecture is validated. Once turn.py is proven against production
DBs, this becomes the default REPL and repl.py is retired.

What's intentionally NOT here (compared to repl.py):
  - the multi-stage trace stream (turn.Answer.trace replaces it)
  - the /why command (will come back once trace formatting is sorted)
  - the /cache command (caching is a future concern)
  - input_guard / classifier_enabled toggles (no longer needed —
    turn() classifies deterministically up front)

What IS here:
  - /help, /whoami, /trace toggle, /reset, /exit
  - The actual chat loop calling turn()
"""
from __future__ import annotations

import json
import os
import time

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.manifest import RefuseToServe, load_verified
from kgbot.gateway.proxy import GuardedGateway
from kgbot.llm import LLM
from kgbot.memory import Memory
from kgbot.cache import MmapDiskCache, TieredCache, TurnCache
from kgbot.orchestrator.turn import Answer
from kgbot.orchestrator.turn import turn as run_turn

ROLE_TIER = {"low": 0, "med": 1, "high": 2}


def _ser_answer(a) -> str:
    """Slim, durable serialization of a cached Answer for the L2 (disk) tier — the
    trace is debug-only and dropped (a cache hit rebuilds its own one-step trace)."""
    return json.dumps({"text": a.text, "shape": a.shape, "steps": a.steps,
                       "refused": a.refused, "reason": getattr(a, "reason", "")})


def _deser_answer(s: str):
    d = json.loads(s)
    return Answer(text=d["text"], shape=d.get("shape", ""), steps=d.get("steps", 0),
                  refused=d.get("refused", False), reason=d.get("reason", ""))


def _build_cache(cfg):
    """L1-only (memory) or L1+L2 (tiered: hot in-memory + persistent memory-mapped
    disk) per [features.cache].backend. Falls back to L1 if the disk tier can't open."""
    l1 = TurnCache(enabled=cfg.cache_enabled, max_entries=cfg.cache_max_entries,
                   ttl=cfg.cache_ttl)
    if cfg.cache_backend != "tiered":
        return l1
    try:
        l2 = MmapDiskCache(cfg.cache_path, max_entries=cfg.cache_l2_max_entries,
                           ttl=cfg.cache_l2_ttl, serialize=_ser_answer,
                           deserialize=_deser_answer)
        return TieredCache(enabled=cfg.cache_enabled, l1=l1, l2=l2)
    except Exception as e:
        print(f"(tiered cache unavailable: {e}; using in-memory L1 only)")
        return l1


def _live_line(step) -> str:
    """Render one TraceStep as a human progress line for the live stream."""
    k, name, detail = step.kind, step.name or "", (step.detail or "")
    if k == "classify":
        return f"  · understanding the question … ({name})"
    if k == "think":
        return "  · reasoning mode on (complex query)"
    if k == "report":
        return "  · report mode — grounding figures in full aggregates"
    if k == "prefetch":
        return f"  · prefetching {name} …"
    if k == "list_all":
        return f"  · enumerating {name} …"
    if k == "tool_call" and name == "query_sql":
        return f"  · running SQL → {' '.join(detail.split())[:100]}"
    if k == "sql_result":
        return f"      ↳ {detail[:100]}"
    if k == "tool_call":
        return f"  · {name} → {detail[:80]}"
    if k == "repair":
        return f"  · query failed, fixing and retrying …"
    if k == "refused":
        return f"  · refused: {detail[:70]}"
    if k == "final":
        return "  · composing the answer …"
    return f"  · {k}: {detail[:70]}"

_HELP = """\
Commands:
  /help     — this help
  /whoami   — role + tier + db + model
  /trace    — toggle process trace
  /cache    — show cache stats (add 'clear' to empty it)
  /reset    — clear session memory
  /exit     — quit
Type anything else as a question.
"""


def run_chat2(db: str | None = None) -> int:
    """Run the new-architecture chat REPL. Returns shell exit code."""
    cfg = cfgmod.load()
    # Apply the configured card-search default (lexical|vector|hybrid) so the
    # gateway's per-search default honors conf/kgbot.toml; an explicit env wins.
    os.environ.setdefault("KGBOT_CARD_SEARCH", cfg.card_search)
    db = db or (cfg.dbs[0] if cfg.dbs else None)
    if not db:
        print("no db configured in [kg].dbs")
        return 1
    live = cfg.guardrails_dir / f"{db}.yaml"
    try:
        manifest = load_verified(live, cfg.signing_key)
        gw = GuardedGateway(build_endpoints(cfg), manifest, cfg.signing_key)
    except (FileNotFoundError, RefuseToServe) as e:
        print(f"cannot serve {db}: {e}")
        return 1

    llm = LLM(cfg.llm_base_url, cfg.llm_model, num_ctx=cfg.llm_num_ctx,
              api_key=cfg.llm_api_key)
    memory = Memory(max_items=cfg.memory_max_items)
    # Result cache: memoizes self-contained turns for this process (db+tier+
    # watermark+question keyed). Persists across turns of the session; follow-ups
    # are never cached. Configured by [features.cache]; auto-invalidates on rebuild.
    cache = _build_cache(cfg)
    role = os.environ.get("CHATBOT_ROLE", "med")
    tier = ROLE_TIER.get(role, 1)

    online = llm.available()
    status = f"{cfg.llm_model} online" if online else "model OFFLINE"
    print(f"kgbot · db={db} · backend={cfg.kg_mode} · {status} · role={role} (tier {tier})")
    print(_HELP)

    # Trace ON by default so users see WHY a turn took N steps. Toggle with /trace.
    show_trace = True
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
            print(_HELP)
            continue
        if q == "/whoami":
            print(f"role={role}  tier={tier}  db={db}  model={cfg.llm_model}")
            continue
        if q == "/trace":
            show_trace = not show_trace
            print(f"trace {'ON' if show_trace else 'off'}")
            continue
        if q == "/reset":
            memory.clear()
            print("memory cleared")
            continue
        if q.split() and q.split()[0] == "/cache":
            if q.endswith("clear"):
                cache.clear()
                print("cache cleared")
            else:
                s = cache.stats()
                line = (f"cache: {s['size']}/{s['max']} hot · {s['hits']} hits/"
                        f"{s['misses']} misses · hit-rate {s['hit_rate']:.0%}")
                if "l2_size" in s:        # tiered backend
                    line += f" · L2(disk) {s['l2_size']} entries / {s['l2_hits']} hits"
                line += f" · {'on' if s['enabled'] else 'OFF'}"
                print(line)
            continue

        # Stream progress live as the turn runs (instead of dumping the trace
        # at the end) when trace is ON — so the user sees the SQL being run and
        # what it returned in real time, not a sudden block of output.
        live = (lambda step: print(_live_line(step), flush=True)) if show_trace else None

        t0 = time.monotonic()
        ans = run_turn(q, db=db, tier=tier, gateway=gw, llm=llm, memory=memory,
                       trace_cb=live, cache=cache)
        elapsed = time.monotonic() - t0

        head = f"[{ans.shape}, {ans.steps} step{'s' if ans.steps != 1 else ''}, {elapsed:.1f}s]"
        if ans.refused:
            print(f"{head} REFUSED: {ans.reason}")
            print(ans.text)
        else:
            print(head)
            print(ans.text)

        # Record the turn in memory for follow-up resolution
        try:
            memory.write(q, track=ans.shape, tier=tier, topic="")
        except Exception:
            pass

    return 0
