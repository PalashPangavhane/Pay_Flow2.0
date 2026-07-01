"""Load + validate conf/bypasses.yaml.

Schema is intentionally loose — extra keys per rule are passed through to
the rule's implementation as kwargs. That way adding a new bypass means
adding ONE block here + ONE function in rules.py, no schema work.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def _default_path() -> Path:
    return Path(os.environ.get("AKG_ROOT", "/workspace/adaptive-kg")) / "conf" / "bypasses.yaml"


def load(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Returns {rule_name: rule_config_dict}. Missing file → empty dict
    (so the bypass engine becomes a no-op rather than crashing)."""
    p = path or _default_path()
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    rules = data.get("bypasses", {}) or {}
    if not isinstance(rules, dict):
        raise ValueError(f"{p}: expected `bypasses:` to be a mapping; got {type(rules).__name__}")
    return rules


def enabled_rules(cfg: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """List of (rule_name, params) for every rule with enabled=true.
    Order is YAML order (insertion-preserving in Py 3.7+)."""
    out = []
    for name, params in cfg.items():
        if not isinstance(params, dict):
            continue
        if params.get("enabled", False):
            out.append((name, params))
    return out
