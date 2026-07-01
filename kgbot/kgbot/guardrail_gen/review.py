"""Render a derived manifest as human-readable evidence for the HITL review.

The point: show the reviewer exactly what was auto-banned, WITH sample values
and confidence, and flag the likely false positives (e.g. funder_name,
Voucher_Date-as-phone) at the top so they can un-ban them before signing.
"""

from __future__ import annotations

from kgbot.gateway.manifest import Manifest


def render(m: Manifest) -> str:
    lines: list[str] = []
    lines.append(f"# Guardrail review — {m.db}")
    lines.append(f"schema={m.schema}  tunnels={', '.join(m.tunnels)}  k_anon={m.default_k_anon}  row_limit={m.row_limit}")
    lines.append("")

    pol = m.pii_policy or {}

    # Columns the AI was unsure about (fail-safe restricted) — surface first so
    # the human relaxes the ones that are fine.
    review_me = {c: r for c, r in pol.items()
                 if not r.get("reviewed") and "(review)" in str(r.get("why", ""))}
    if review_me:
        lines.append("⚠️  NEEDS YOUR REVIEW — AI defaulted these to RESTRICTED; lower min_tier to expose:")
        for col, r in sorted(review_me.items()):
            lines.append(f"   - {col:36s} min_tier={str(r.get('min_tier')):<6} {r.get('why','')}")
        lines.append("")

    # Group every policy column by its effective min_tier.
    buckets: dict = {0: [], 1: [], 2: [], "hidden": []}
    for col, r in sorted(pol.items()):
        mt = r.get("min_tier", 2)
        key = "hidden" if str(mt).lower() == "hidden" else int(mt)
        buckets.setdefault(key, []).append(col)

    lines.append("PII policy — min_tier = lowest tier that may see the column:")
    lines.append(f"   tier 0 · everyone (public) ({len(buckets.get(0, []))}): {', '.join(buckets.get(0, []))}")
    lines.append(f"   tier 1 · staff+ ({len(buckets.get(1, []))}): {', '.join(buckets.get(1, []))}")
    lines.append(f"   tier 2 · admin+ ({len(buckets.get(2, []))}): {', '.join(buckets.get(2, []))}")
    if buckets.get("hidden"):
        lines.append(f"   hidden · no one ({len(buckets['hidden'])}): {', '.join(buckets['hidden'])}")
    lines.append("")

    lines.append("Per-tier effect (compiled, enforced `banned`):")
    lines.append(f"   tier 0 cannot see ({len(m.banned.get('0', []))}): {', '.join(m.banned.get('0', []))}")
    lines.append(f"   tier 1 cannot see ({len(m.banned.get('1', []))}): {', '.join(m.banned.get('1', []))}")
    lines.append(f"   tier 2 cannot see ({len(m.banned.get('2', []))}): {', '.join(m.banned.get('2', []))}")
    lines.append("")
    lines.append(f"Enum/range domains: {len(m.domain)} cols · scope vocab: {len(m.scope_vocab)} terms")
    lines.append("")
    lines.append("To change exposure: edit `min_tier` per column under `pii_policy` in the "
                 f"draft YAML, then run `kgbot guardrails approve {m.db}`.")
    return "\n".join(lines)
