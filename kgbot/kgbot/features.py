"""Per-DB feature-readiness report — the human-in-the-loop step shown at
onboarding so a person confirms how each add-on feature (cache / tools / memory /
context) will behave for a NEWLY added database before it goes live.

Design note: there is nothing to hand-tune per DB. Every feature's per-DB
behaviour is DERIVED — tools from the signed manifest's tunnels, memory's
tier-gating from its banned columns, cache invalidation from the live freshness
watermark, context selection from the table count. This report simply surfaces
those automatic decisions so onboarding stays a review, not a configuration
chore. Any genuinely per-DB knob (e.g. 'enable context for this large schema')
is flagged here with a concrete recommendation for the human to accept.
"""

from __future__ import annotations

from kgbot.orchestrator.agent_loop import build_tools


def _count_tables(endpoints, db: str) -> int:
    try:
        return len(endpoints.column_catalog(db))
    except Exception:
        return 0


def feature_readiness(cfg, db: str, manifest, endpoints, *, n_tables: int | None = None) -> str:
    lines = ["Feature readiness for this database (review before signing):"]

    # 1. caching — needs a freshness watermark to invalidate instantly on rebuild
    wm = None
    try:
        wm = endpoints.get_freshness(db)
    except Exception:
        wm = None
    has_wm = bool(wm and (wm.built_at or wm.data_end))
    if not cfg.cache_enabled:
        lines.append("  cache    : OFF (disabled globally in [features.cache])")
    elif has_wm:
        lines.append(f"  cache    : ON · tier+watermark-keyed; auto-invalidates on rebuild "
                     f"({wm.render()})")
    else:
        lines.append(f"  cache    : ON · no freshness watermark — falls back to TTL={cfg.cache_ttl:.0f}s. "
                     f"Ask adaptive-kg to populate kg.build_runs for instant invalidation.")

    # 2. tool calling — the tools offered ARE this DB's signed tunnels
    tools = [t["function"]["name"] for t in build_tools(manifest.tunnels)]
    state = "ON" if cfg.agent_enabled else "off (classify->track is the default router)"
    lines.append(f"  tools    : {state} · exposes {len(tools)}: {', '.join(tools)}")
    missing = [x for x in ("semantic", "graph") if x not in (manifest.tunnels or [])]
    if missing:
        lines.append(f"             (no {', '.join(missing)} tunnel for this DB -> those tools are withheld)")

    # 3. memory — drill-downs are tier-gated by the manifest's banned columns
    b0, b1, b2 = (len(manifest.banned_for(t)) for t in (0, 1, 2))
    mstate = "ON" if cfg.memory_enabled else "off"
    lines.append(f"  memory   : {mstate} · KG-anchored; tier-gated columns  tier0={b0} tier1={b1} tier2={b2} "
                 f"(a remembered entity never crosses down to a lower tier)")

    # 4. context — relevant-table selection kicks in for large schemas
    nt = n_tables if n_tables is not None else _count_tables(endpoints, db)
    thr = cfg.context_table_threshold
    if cfg.context_enabled and nt > thr:
        lines.append(f"  context  : ON · {nt} tables > {thr} -> selects relevant tables per question")
    elif nt > thr:
        lines.append(f"  context  : off · {nt} tables > {thr} — RECOMMEND enabling "
                     f"[features.context].enabled (schema too large to inline whole)")
    else:
        lines.append(f"  context  : off · {nt} tables <= {thr} -> whole schema inlined (selection not needed)")

    return "\n".join(lines)
