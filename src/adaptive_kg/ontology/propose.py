"""Single-pass LLM ontology proposal.

This is intentionally minimal. The tournament / hypothesis-driven loop is
left as a TODO: when the user is ready for the long-run agent, the entry
point is `propose_many()` (a list of candidates) plus a tournament harness
that compares them by reference-validation score and chat-eval gold-set
recall.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from adaptive_kg.config import TomlConfig
from adaptive_kg.llm.client import LLMClient
from adaptive_kg.llm.prompts import ONTOLOGY_DESIGNER_SYSTEM, ONTOLOGY_DESIGNER_USER
from adaptive_kg.ontology.schema import Ontology

DEFAULT_MISSION = (
    "Build a knowledge graph the user can ask cross-entity questions of via a "
    "chatbot. Cover the dominant business workflows the data describes."
)

DEFAULT_CATEGORIES = [
    "entity lookup ('show me X')",
    "relationship questions ('which Xs are connected to Y')",
    "cohort summaries ('how many As of type B in 2024')",
]


def _shrink_profile(profile: dict[str, Any], max_sample_chars: int = 60) -> dict[str, Any]:
    """Drop verbose fields the designer doesn't need, cap sample strings.

    Keeps the LLM prompt compact even with the workspace Nemotron 262K context.
    """
    shrunk = {
        "db_name": profile["db_name"],
        "source_schema": profile["source_schema"],
        "n_tables": profile["n_tables"],
        "joins": profile["joins"],
        "tables": [],
    }
    for t in profile["tables"]:
        tt = {
            "name": t["name"],
            "row_count": t["row_count"],
            "pk": t["pk"],
            "columns": [],
        }
        for c in t["columns"]:
            cc = {"name": c["name"], "type": c["type"], "is_pk": c["is_pk"]}
            if c.get("fk"):
                cc["fk"] = c["fk"]
            if c.get("pii"):
                cc["pii_kind"] = c["pii"]["kind"]
            samples = c.get("sample_values") or []
            if samples:
                trimmed: list[str] = []
                for s in samples[:5]:
                    s = str(s)
                    if len(s) > max_sample_chars:
                        s = s[:max_sample_chars] + "…"
                    trimmed.append(s)
                cc["samples"] = trimmed
            tt["columns"].append(cc)
        # A few COMPLETE rows so the designer sees how columns combine — richer
        # context than per-column samples for naming entities + writing cards.
        rows = t.get("sample_rows") or []
        if rows:
            tt["sample_rows"] = [
                {k: (str(v)[:max_sample_chars] + "…" if len(str(v)) > max_sample_chars else v)
                 for k, v in row.items()}
                for row in rows[:3]
            ]
        shrunk["tables"].append(tt)
    return shrunk


def propose(
    profile: dict[str, Any],
    cfg: TomlConfig,
    *,
    mission: str = DEFAULT_MISSION,
    question_categories: list[str] | None = None,
    llm: LLMClient | None = None,
) -> tuple[Ontology, str]:
    """Returns (Ontology, raw_yaml_text). raw_yaml is preserved for debugging."""
    llm = llm or LLMClient(cfg)
    categories = question_categories or DEFAULT_CATEGORIES

    shrunk = _shrink_profile(profile)
    user_msg = ONTOLOGY_DESIGNER_USER.format(
        mission=mission,
        question_categories="\n".join(f"- {c}" for c in categories),
        profile_json=json.dumps(shrunk, indent=2),
    )
    resp = llm.chat(
        system=ONTOLOGY_DESIGNER_SYSTEM,
        user=user_msg,
        # Complex schema design needs a large completion budget even with the
        # Nemotron/SGLang long-context runtime profile.
        max_tokens=24000,
    )
    yaml_text = _extract_yaml(resp.content)
    parsed = yaml.safe_load(yaml_text)
    ont = Ontology.model_validate(parsed)
    return ont, yaml_text


def _extract_yaml(text: str) -> str:
    """Pull YAML out of a ```yaml fenced block; fall back to raw text."""
    import re
    m = re.search(r"```(?:yaml)?\s*(.*?)```", text, flags=re.DOTALL)
    return (m.group(1) if m else text).strip()


# ─── TODO: tournament-mode entry points ──────────────────────────────────
# def propose_many(profile, cfg, *, n_candidates=3, missions=None) -> list[Ontology]:
#     ...
# def revise(prior: Ontology, validation_report, eval_failures, cfg) -> Ontology:
#     ...
