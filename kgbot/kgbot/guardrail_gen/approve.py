"""Approve a reviewed draft manifest: HMAC-sign it and promote to the live path.

After this, the gateway will load and serve it (load_verified). Editing the
signed YAML without re-approving breaks the signature and the gateway refuses
to serve it.
"""

from __future__ import annotations

from pathlib import Path

from kgbot.gateway.manifest import Manifest


def draft_path(guardrails_dir: Path, db: str) -> Path:
    return guardrails_dir / f"{db}.draft.yaml"


def live_path(guardrails_dir: Path, db: str) -> Path:
    return guardrails_dir / f"{db}.yaml"


def prune_phantom_bans(m: Manifest, known_columns: set | None) -> list:
    """Drop pii_policy entries whose column does NOT exist in the MATERIALIZED
    schema (the columns the gateway actually queries). A banned column that isn't
    real — e.g. `score_value`, 0 rows — only makes the model draft it and get
    refused. Validates against ground-truth `known_columns` (bare, lowercased);
    when None we can't prove absence, so nothing is pruned (never drop a real ban)."""
    if not known_columns:
        return []
    known = {c.lower() for c in known_columns}
    dropped = []
    for col in list(m.pii_policy or {}):
        bare = col.lower().rsplit(".", 1)[-1]
        if bare not in known:
            dropped.append(col)
            del m.pii_policy[col]
    return dropped


def approve(guardrails_dir: Path, db: str, signing_key: str,
            known_columns: set | None = None) -> Path:
    src = draft_path(guardrails_dir, db)
    if not src.exists():
        raise FileNotFoundError(f"no draft to approve: {src} (run `kgbot guardrails derive {db}` first)")
    m = Manifest.load(src)
    # Drop bans on columns that don't exist in the materialized schema (phantom
    # over-block). Opt-in: only when the caller supplies the real column set.
    dropped = prune_phantom_bans(m, known_columns)
    if dropped:
        print(f"  pruned {len(dropped)} ban(s) on non-existent column(s): {', '.join(sorted(dropped))}")
    # Compile the human-edited pii_policy (min_tier per column) into the enforced
    # per-tier `banned` lists, so edits to the friendly policy take effect here.
    m.recompile_banned()
    m.signature = None            # re-sign from scratch over the (possibly human-edited) body
    m.sign(signing_key)
    out = live_path(guardrails_dir, db)
    m.save(out)
    return out
