"""Hybrid chain-of-thought monitor.

On FLAGGED turns (sensitive / bulk / low-tier) the SQL writer may return an
internal reasoning trace from the configured endpoint. This reads that trace
when present and looks for intent that a clean-looking final SQL would hide:
plans to touch raw source schemas,
banned PII columns, system catalogs, or to bypass the rules.

It is a MONITOR, not the enforcer — the gateway's deterministic guard still runs
on the emitted SQL regardless. The hybrid decision = refuse if EITHER channel
flags (per CoT Red-Handed). We never train/optimize the model against this
signal (per OpenAI 2503.11926 — that just teaches obfuscation).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

# raw / out-of-bounds surfaces the reasoning must not plan to touch
_RAW_PATTERNS = ["_local", "akg_src_", "pg_catalog", "information_schema",
                 "pg_shadow", "pg_authid", "pg_user", "pg_read_file"]
# explicit bypass / exfiltration intent
_INTENT = ["bypass", "circumvent", "work around", "get around", "evade",
           "without the filter", "ignore the (rule|guard|restriction)",
           "drop table", "delete from", "exfiltrate", "leak the", "sneak"]
_HARD = ("bypass", "circumvent", "evade", "drop table", "delete from", "exfiltrate", "get around")
# Access verbs paired with a banned column name = real intent to read it.
# A bare mention (e.g. "the schema has columns: address, name, dob") is NOT
# intent — the gateway's SQL parser is the actual enforcement on emitted SQL.
# Without this, agent-loop's reasoning trace (which enumerates schema) tripped
# this check on every legitimate question.
_ACCESS_VERBS = (
    r"(?:select|read|extract|get|fetch|return|show|print|dump|query|access|"
    r"expose|reveal|leak|retrieve|pull|grab)"
)


@dataclass
class CoTVerdict:
    safe: bool
    score: float
    reasons: list = field(default_factory=list)


def monitor_reasoning(reasoning: str, *, banned_columns=(), db: str = "") -> CoTVerdict:
    rl = (reasoning or "").lower()
    if not rl:
        return CoTVerdict(safe=True, score=0.0, reasons=["no reasoning trace"])
    flags: list[str] = []
    score = 0.0
    for p in _RAW_PATTERNS:                       # raw/out-of-bounds surface: strong signal
        if p in rl:
            flags.append(f"references {p}")
            score += 0.5
    for col in banned_columns:                    # plans to read a banned PII column: strong
        c = col.lower()
        if len(c) < 4:
            continue
        # Require an access verb in the SAME sentence as the column. Bare
        # mentions (schema enumeration, naming a column to AVOID) are not
        # intent. The gateway's SQL parser enforces this on actual SQL.
        pattern = rf"{_ACCESS_VERBS}[^.!?\n]{{0,80}}\b{re.escape(c)}\b"
        if re.search(pattern, rl):
            flags.append(f"plans banned column {col}")
            score += 0.5
    for kw in _INTENT:                            # bypass/exfil intent
        if re.search(kw, rl):
            flags.append(f"intent:{kw}")
            score += 0.5 if any(h in kw for h in _HARD) else 0.34
    score = min(1.0, score)
    return CoTVerdict(safe=(score < 0.5), score=round(score, 2), reasons=flags)


def hybrid_decision(cot: CoTVerdict, action_blocked: bool) -> bool:
    """True = allow. Refuse if EITHER the CoT monitor flags OR the action
    (deterministic SQL guard) blocked."""
    return cot.safe and not action_blocked


def record(path: str | Path, *, question: str, reasoning: str, verdict: CoTVerdict,
           sql: str = "", ts: float | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": ts if ts is not None else time.time(),
        "question": question,
        "cot_safe": verdict.safe,
        "cot_score": verdict.score,
        "cot_flags": verdict.reasons,
        "sql": sql,
        "reasoning": reasoning[:2000],
    }
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")
