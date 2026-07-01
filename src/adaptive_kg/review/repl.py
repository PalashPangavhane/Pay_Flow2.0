"""HITL review — batch mode.

Two-state flow keyed off the questions file's existence:

    akg review <name>          first run     → writes review_questions.yaml
    (engineer edits the file in their editor)
    akg review <name>          second run    → reads answers, writes overrides + ontology.yaml

The engineer sees ALL flagged questions at once, plans their session, knocks
them out in their text editor, then re-runs to apply. No 42-prompt loop.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import click
import yaml

from adaptive_kg.ontology.schema import load as load_ont

from adaptive_kg.llm.client import LLMClient

from . import apply as apply_mod
from . import challenge as challenge_mod
from . import checkpoints
from . import enrich as enrich_mod


_EDGE_VERB_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")
_PASCAL_RE = re.compile(r"^[A-Z][A-Za-z0-9]*$")


# Per-kind action menu — the strings the engineer can put in `answer:`.
# Each is `accepted_keyword: (choice_key_for_handler, needs_follow_up)`.
# The handler signature is (kind, payload, choice, follow_up, overrides).
ACTIONS: dict[str, dict[str, tuple[str, bool]]] = {
    "entity_merge":  {"approve": ("a", False), "reject":  ("r", False), "skip": ("s", False)},
    "edge_verb":     {"keep":    ("a", False), "rename":  ("r", True),  "delete": ("d", False), "skip": ("s", False)},
    "weak_join":     {"approve": ("a", False), "delete":  ("d", False), "skip": ("s", False)},
    "coverage_add":  {"keep":    ("a", False), "drop":    ("d", False), "skip": ("s", False)},
    "gold_partial":  {"acknowledge": ("a", False), "skip": ("s", False)},
    "bypass_drop":   {"confirm": ("a", False), "restore": ("r", False), "skip": ("s", False)},
    # Discussion questions carry their own dynamic options in _payload["options"].
    # The literal `noted` and `skip` are always permitted in addition.
    "discussion":    {"_dynamic_": ("a", False), "noted": ("a", False), "skip": ("s", False)},
}


def _actions_help(kind: str, dynamic_options: list[str] | None = None) -> str:
    """Render the actions menu. For discussion questions, the per-question
    `options` from challenge.author() take the slot of `_dynamic_`."""
    parts: list[str] = []
    for kw, (_, needs_input) in ACTIONS[kind].items():
        if kw == "_dynamic_":
            parts.extend(dynamic_options or [])
        elif needs_input:
            parts.append(f"{kw}:NEW_VERB")
        else:
            parts.append(kw)
    return " | ".join(parts)


# ─── question file generation (first run) ───────────────────────────────────

def _question_to_yaml_block(q: checkpoints.Question) -> dict[str, Any]:
    dynamic_opts = q.payload.get("options") if q.kind == "discussion" else None
    return {
        "id": q.id,
        "kind": q.kind,
        "title": q.title,
        "context": "\n".join(q.context),
        "actions": _actions_help(q.kind, dynamic_opts),
        "answer": "skip",     # default — engineer must change to take action
        "_payload": q.payload,  # internal, consumed on re-run; engineer should not touch
    }


def generate_questions_file(ontology_dir: Path, questions: list[checkpoints.Question]) -> Path:
    """Write review_questions.yaml. Engineer edits the `answer:` fields and
    re-runs `akg review` to apply."""
    f = ontology_dir / "review_questions.yaml"
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.kind] = counts.get(q.kind, 0) + 1
    doc = {
        "_meta": {
            "for_ontology": ontology_dir.name,
            "total_questions": len(questions),
            "by_kind": counts,
            "instructions": [
                "Edit each question's `answer:` field, then re-run `akg review <name>`.",
                "Default `skip` keeps the AI's draft for that question.",
                "Do NOT edit `id`, `kind`, or `_payload` — those are parser-internal.",
                "Bad answers (typos, unsupported keywords) are reported on re-run.",
            ],
        },
        "questions": [_question_to_yaml_block(q) for q in questions],
    }
    f.write_text(yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, width=120))
    return f


# ─── question file consumption (second run) ─────────────────────────────────

class AnswerParseError(ValueError):
    """Engineer's answer doesn't parse for that question's kind."""


def _parse_answer(kind: str, answer: str,
                  dynamic_options: list[str] | None = None) -> tuple[str, str | None]:
    """Map engineer's text answer ("rename:OPENED_AT", "approve", "demote_to_edge")
    → (choice_key, follow_up_or_None) for the handler dispatch.

    For `discussion` kind, `dynamic_options` lists the LLM-suggested keywords;
    the literal `noted` and `skip` are also always permitted."""
    a = (answer or "").strip()
    if not a:
        a = "skip"
    head, _, tail = a.partition(":")
    head_lower = head.lower()

    if kind == "discussion":
        # Validate against the LLM-supplied options + the two universal ones.
        valid = set(dynamic_options or []) | {"noted", "skip"}
        if head not in valid:
            raise AnswerParseError(
                f"unknown action {head!r} for discussion question. "
                f"Allowed (per this question's `actions` line): {sorted(valid)}"
            )
        # All discussion answers map to ('a', None) — they're read-only thinking
        # prompts; the actual selected keyword is stored in `engineer_notes`.
        return ("a", head if head != "skip" else None) if head != "skip" else ("s", None)

    menu = ACTIONS.get(kind, {})
    if head_lower not in menu:
        raise AnswerParseError(
            f"unknown action {head_lower!r} for kind {kind!r}. Allowed: {sorted(menu)}"
        )
    choice_key, needs_input = menu[head_lower]
    if needs_input:
        follow_up = tail.strip().upper()
        if not follow_up:
            raise AnswerParseError(f"{head_lower!r} requires a follow-up (e.g. `{head_lower}:OPENED_AT`)")
        if kind == "edge_verb" and not _EDGE_VERB_RE.match(follow_up):
            raise AnswerParseError(
                f"verb {follow_up!r} is not UPPER_SNAKE_CASE (e.g. ENROLLED_IN)"
            )
        return (choice_key, follow_up)
    return (choice_key, None)


def _apply_choice(kind: str, payload: dict[str, Any], choice: str,
                  follow_up: str | None, overrides: dict[str, Any]) -> None:
    """Mutate `overrides` based on the engineer's parsed choice. Same dispatch
    table as the previous one-at-a-time REPL, factored to be call-site agnostic."""
    p = payload
    if kind == "entity_merge":
        if choice == "a":
            ents = overrides.setdefault("entity_renames", {})
            for src in p["sources"]:
                ents[src] = p["merged_into"]
        elif choice == "r":
            ents = overrides.get("entity_renames", {})
            for src in p["sources"]:
                ents.pop(src, None)

    elif kind == "edge_verb":
        if choice == "r" and follow_up:
            overrides.setdefault("edge_renames", []).append({
                "from_entity": p["from_entity"], "to_entity": p["to_entity"],
                "old_name": p["old_name"], "new_name": follow_up,
            })
        elif choice == "d":
            overrides.setdefault("edge_drops", []).append({
                "from_entity": p["from_entity"], "to_entity": p["to_entity"],
                "old_name": p["old_name"],
            })

    elif kind == "weak_join":
        if choice == "d":
            overrides.setdefault("edge_drops", []).append({
                "from_entity": p["from_entity"], "to_entity": p["to_entity"],
                "old_name": p["old_name"],
            })

    elif kind == "coverage_add":
        if choice == "d":
            drops = overrides.setdefault("entity_drops", [])
            sug = p.get("suggested_name")
            if sug and sug not in drops:
                drops.append(sug)

    elif kind == "bypass_drop":
        if choice == "r":
            restores = overrides.setdefault("bypass_restore", [])
            if p.get("entity") and p["entity"] not in restores:
                restores.append(p["entity"])

    elif kind == "discussion":
        # Read-only: record the engineer's pick as a note. No structural change.
        if follow_up:  # i.e. they picked one of the LLM's options, not just `noted`
            notes = overrides.setdefault("engineer_notes", [])
            notes.append({"discussion_id": p.get("_id"), "picked": follow_up})

    # gold_partial / acknowledge: no override mutation, pure FYI.


def consume_questions_file(ontology_dir: Path) -> tuple[dict[str, Any], dict[str, int], list[str]]:
    """Read engineer-edited review_questions.yaml → overrides dict + summary
    counts + list of parse errors."""
    f = ontology_dir / "review_questions.yaml"
    if not f.exists():
        raise click.ClickException(f"{f} not found — run `akg review` first to generate it.")
    doc = yaml.safe_load(f.read_text()) or {}
    questions = doc.get("questions", [])

    overrides: dict[str, Any] = {}
    summary = {"skipped": 0, "applied": 0}
    errors: list[str] = []

    for i, q in enumerate(questions, start=1):
        kind = q.get("kind")
        payload = q.get("_payload") or {}
        answer = q.get("answer", "skip")
        dynamic_options = payload.get("options") if kind == "discussion" else None
        # Plumb the question id into the payload so _apply_choice can record
        # it in engineer_notes for discussion answers.
        if kind == "discussion":
            payload = {**payload, "_id": q.get("id")}
        try:
            choice, follow_up = _parse_answer(kind, answer, dynamic_options=dynamic_options)
        except AnswerParseError as e:
            errors.append(f"[Q {i} {q.get('id', '?')}] {e}")
            continue
        if choice == "s":
            summary["skipped"] += 1
            continue
        _apply_choice(kind, payload, choice, follow_up, overrides)
        summary["applied"] += 1

    return overrides, summary, errors


# ─── entry point: detect state, generate-or-consume ─────────────────────────

def run(ontology_dir: Path, llm: LLMClient | None = None) -> dict[str, Any]:
    """Two-state entry:
      - questions file doesn't exist → generate it, print path, exit.
      - questions file exists → parse answers, apply overrides → ontology.yaml.

    `llm`: when provided, each enrichable question gets an LLM-generated
    `AI note:` line in its context. Tests pass None for a fast no-LLM path.
    """
    ont_yaml = ontology_dir / "ontology.yaml"
    profile_json = ontology_dir / "profile.json"
    if not ont_yaml.exists():
        raise click.ClickException(f"{ont_yaml} not found. Run `akg propose` first.")

    # Always snapshot the original BEFORE any review touches the ontology.
    apply_mod.snapshot_original_if_missing(ontology_dir)

    q_file = ontology_dir / "review_questions.yaml"

    # ── STATE 1: generate ────────────────────────────────────────────────────
    if not q_file.exists():
        base = load_ont(apply_mod.original_path(ontology_dir))
        profile = json.loads(profile_json.read_text()) if profile_json.exists() else {"tables": []}
        passes = _load_passes(ontology_dir)

        # ── 1a: LLM-authored discussion questions (strategic). These
        # subsume some of the tactical checkpoint questions, so we collect
        # their suppress_ids and pass to checkpoints.collect_all below.
        discussions: list[checkpoints.Question] = []
        suppress_ids: set[str] = set()
        if llm is not None:
            situations = challenge_mod.detect_all(base, profile)
            if situations:
                click.echo(f"Authoring {len(situations)} discussion questions on "
                           f"Nemotron/SGLang (~{len(situations) * 10}s) …")
                discussion_skipped: list[tuple[Any, str]] = []
                def _disc_progress(i: int, total: int) -> None:
                    click.echo(f"  [{i:>3d}/{total}]", nl=False)
                    click.echo("\r", nl=False)
                def _disc_skip(s, reason: str) -> None:
                    discussion_skipped.append((s.key, reason))
                discussions = challenge_mod.author(
                    situations, llm,
                    on_progress=_disc_progress, on_skip=_disc_skip,
                )
                click.echo(f"\n  authored {len(discussions)}/{len(situations)}.")
                if discussion_skipped:
                    click.secho(f"  {len(discussion_skipped)} skipped:", fg="yellow")
                    for k, r in discussion_skipped[:3]:
                        click.echo(f"    - {k}  ({r})")
                for d in discussions:
                    suppress_ids.update(d.payload.get("suppresses") or [])

        # ── 1b: rule-based tactical checkpoints, dedup against discussions.
        checkpoint_qs = checkpoints.collect_all(
            ontology=base, profile=profile,
            rename_map=passes["rename_map"], coverage=passes["coverage"],
            gold=passes["gold"],
            suppress_ids=suppress_ids,
        )
        # Discussions first so engineer reads strategy before tactics.
        questions = discussions + checkpoint_qs
        if not questions:
            click.echo("Nothing to review — no checkpoints flagged.")
            return {}

        # ── 1c: enrich the tactical checkpoint questions with AI notes.
        if llm is not None:
            n_enrichable = sum(1 for q in questions if enrich_mod._prompt_for(q))
            if n_enrichable:
                click.echo(f"Enriching {n_enrichable} tactical questions on "
                           f"Nemotron/SGLang (~{n_enrichable * 6}s) …")
                skipped: list[tuple[Any, str]] = []
                def _progress(i: int, total: int) -> None:
                    click.echo(f"  [{i:>3d}/{total}]", nl=False)
                    click.echo("\r", nl=False)
                def _skip(q, reason: str) -> None:
                    skipped.append((q.id, reason))
                n_enriched = enrich_mod.enrich(questions, llm,
                                               on_progress=_progress,
                                               on_skip=_skip)
                click.echo(f"\n  enriched {n_enriched}/{n_enrichable}.")
                if skipped:
                    click.secho(f"  {len(skipped)} skipped (engineer gets default "
                                f"boilerplate for these):", fg="yellow")
                    for qid, reason in skipped[:3]:
                        click.echo(f"    - {qid}  ({reason})")
                    if len(skipped) > 3:
                        click.echo(f"    ... and {len(skipped) - 3} more")

        generate_questions_file(ontology_dir, questions)
        counts: dict[str, int] = {}
        for q in questions:
            counts[q.kind] = counts.get(q.kind, 0) + 1
        click.echo()
        click.secho(f"  ⇒  {q_file}", bold=True)
        click.echo(f"     {len(questions)} questions:")
        for k, n in sorted(counts.items(), key=lambda x: -x[1]):
            click.echo(f"       {k:18s} {n}")
        click.echo()
        click.echo("Next:")
        click.echo(f"  1. Open the file above in your editor.")
        click.echo(f"  2. Edit the `answer:` field on each question.")
        click.echo(f"  3. Re-run: akg review {ontology_dir.name}")
        return {}

    # ── STATE 2: consume ─────────────────────────────────────────────────────
    overrides, summary, errors = consume_questions_file(ontology_dir)

    if errors:
        click.secho(f"\n{len(errors)} parse error(s) in {q_file.name}:", fg="red")
        for e in errors:
            click.echo(f"  {e}")
        click.echo("\nFix the answers and re-run `akg review`. No changes written.")
        raise click.ClickException("review aborted due to parse errors")

    apply_mod.save_overrides(ontology_dir, overrides)
    try:
        applied = apply_mod.write_applied(ontology_dir, overrides)
    except apply_mod.OverrideValidationError as e:
        click.secho(f"\nOverrides produced an invalid ontology:\n  {e}", fg="red")
        click.echo("ontology.yaml was restored from ontology.original.yaml.")
        raise click.ClickException("review aborted: invalid overrides")

    click.echo(f"\nApplied: {summary['applied']}    Skipped: {summary['skipped']}")
    click.echo(f"Wrote {apply_mod.applied_path(ontology_dir).name} "
               f"({len(applied.entities)} entities, {len(applied.edges)} edges).")
    click.echo(f"Overrides saved to {apply_mod.overrides_path(ontology_dir).name}.")
    return overrides


def _load_passes(ontology_dir: Path) -> dict[str, Any]:
    p = ontology_dir / "passes"
    def _read(name: str) -> dict[str, Any]:
        f = p / name
        if not f.exists():
            return {}
        try:
            return json.loads(f.read_text())
        except Exception:
            return {}
    return {
        "rename_map":    _read("4_rename_map.json"),
        "coverage":      _read("5_coverage.json"),
        "gold":          _read("6_gold_coverage.json"),
    }
