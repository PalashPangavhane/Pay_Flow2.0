"""Auto-derive a guardrail manifest FROM the connected database's profile.

Reads the schema/profile (sample values, PII flags, types) and produces a DRAFT
manifest: banned PII columns (per tier, with evidence + false-positive
suspicion), enum/range domains for literal validation, k-anon defaults,
tenant/soft-delete filter spec, and a scope vocabulary.

The draft is NOT trusted until a human reviews + signs it (review.py / approve.py).
"""

from __future__ import annotations

import re

from kgbot.endpoints.base import Profile
from kgbot.gateway.manifest import Manifest

# PII "kinds" that are contacts/regulated (tier 2) vs names/labels (tier 1).
_TIER2_KINDS = {
    "email", "phone", "dob", "gov_id", "aadhaar", "pan", "address",
    "pincode", "bank", "card", "ssn", "medical", "contact",
}
# Direct PERSONAL identifiers -> always tier 2 (banned for tier-1/med users too),
# regardless of the PII detector's 'kind'. Deliberately NOT generic '*_name'
# (funder_name / project_name / category_name are business dimensions).
_DIRECT_IDENTIFIER_RE = re.compile(
    r"^(father|mother|spouse|guardian|full|first|last|middle|beneficiary|student|"
    r"candidate|person|trainee|youth|applicant|member)_?name$"
    r"|^(dob|date_of_birth|birth_date|aadhaar|aadhar|pan|passport|voter_id|"
    r"national_id|ssn|phone|mobile|contact_no|contact_number|email|emailid)$",
    re.IGNORECASE,
)
# FAIL-SAFE net: columns that LOOK sensitive even if the classifier didn't flag
# them. A match the AI didn't flag defaults to restricted (min_tier 2) until a
# human reviews — so a missed person-field can't silently go public.
_SENSITIVE_HINT_RE = re.compile(
    r"(name|email|e_mail|phone|mobile|contact|dob|date_of_birth|\bbirth|\bage\b"
    r"|gender|aadhaar|aadhar|\bpan\b|passport|voter|ssn|account.*(no|number|num)"
    r"|\bacct|ifsc|\bbank|\bcard\b|salary|\bctc\b|compensation|address|pincode|zip"
    r"|father|mother|guardian|spouse|nominee|caste|religion|blood|marital|disab"
    r"|photo)", re.I)
_TENANT_COLS = {"tenant_id", "org_id", "organization_id", "customer_id", "client_id"}
_SOFTDELETE_COLS = {"deleted_at", "archived_at", "removed_at", "is_deleted"}
_NUMERIC_TYPES = {"integer", "bigint", "smallint", "numeric", "double precision", "real", "float", "decimal"}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]+")


def _tier_of(kind: str | None) -> int:
    return 2 if (kind or "").lower() in _TIER2_KINDS else 1


def _record(policy: dict, col: str, ai_tier: int, why: str, conf: float) -> None:
    """Set/raise a column's AI-suggested min_tier (most-restrictive wins across
    tables). min_tier starts equal to the AI's call; a human edit overrides it."""
    cur = policy.get(col)
    if cur is None or ai_tier > cur.get("ai", -1):
        policy[col] = {"min_tier": ai_tier, "ai": ai_tier, "why": why, "conf": round(conf, 2)}


def _suspect_false_positive(col, kind: str | None, conf: float) -> bool:
    """Flag likely over-eager PII detection for the human to un-ban:
    low confidence, OR a date-typed column flagged as phone/dob, OR a clear
    business-dimension *_name column flagged as a personal 'name'."""
    if conf < 0.75:
        return True
    if (kind in ("phone", "dob")) and "date" in (col.type or "").lower():
        return True
    if kind == "name" and col.name.lower().endswith("_name") and \
            any(col.name.lower().startswith(p) for p in
                ("funder", "project", "category", "vendor", "account", "main", "b_")):
        return True
    return False


_DRAFT_SYS = (
    "You are a data-privacy officer drafting a column-masking policy for a "
    "knowledge graph. For EACH column choose `min_tier` — the lowest role tier "
    "allowed to see it:\n"
    "  0 = public: non-personal data — organisation/project/category/vendor "
    "names, codes, IDs of THINGS, amounts, dates, statuses, counts.\n"
    "  1 = staff only: the name/label of an INDIVIDUAL person (employee, "
    "candidate, beneficiary, student).\n"
    "  2 = admin only: direct/contact/regulated personal data — phone, email, "
    "address, DOB, government IDs (aadhaar/pan/passport), bank/card, salary.\n"
    "  \"hidden\" = no one should ever see it.\n"
    "Judge from the column NAME, its TYPE, and the SAMPLE VALUES. When unsure, "
    "pick the MORE restrictive tier (privacy first). Note: funder_name / "
    "project_name / category_name are ORG names → 0; employee_name is a person → 1.\n"
    "Return ONLY a JSON object mapping each column name to "
    "{\"min_tier\": 0|1|2|\"hidden\", \"kind\": \"<short>\", \"why\": \"<short reason>\"}. "
    "Include ONLY columns that are NOT plainly public (skip obvious amounts/dates/"
    "codes). No prose, no code fences."
)


def _parse_json(text: str):
    """Pull the outermost JSON object out of an LLM reply (tolerates fences /
    <think> / surrounding prose)."""
    import json
    s = (text or "").strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(s[i:j + 1])
    except Exception:
        return None


def _regex_draft_policy(profile: Profile) -> tuple[dict, dict]:
    """Heuristic first-draft — the offline fallback when no LLM is available."""
    policy: dict = {}
    evidence: dict = {}
    for t in profile.tables:
        for c in t.columns:
            cname = c.name
            is_direct_id = bool(_DIRECT_IDENTIFIER_RE.match(cname))
            if c.pii or is_direct_id:
                kind = (c.pii or {}).get("kind", "identifier")
                conf = float((c.pii or {}).get("confidence", 0.9 if is_direct_id else 0.0))
                fp = _suspect_false_positive(c, kind, conf)
                if fp:
                    ai_tier, why = 0, f"{kind}? likely an org/dimension name — exposed (review)"
                elif is_direct_id or (kind or "").lower() in _TIER2_KINDS:
                    ai_tier, why = 2, f"{kind} — direct/contact personal identifier"
                else:
                    ai_tier, why = 1, f"{kind} — personal name/label"
                _record(policy, cname, ai_tier, why, conf)
                evidence[f"{t.table or t.name}.{cname}"] = {
                    "kind": kind, "confidence": conf, "type": c.type,
                    "ai_min_tier": ai_tier,
                    "sample_values": list(c.sample_values or [])[:4],
                    "suspected_false_positive": fp,
                }
            elif _SENSITIVE_HINT_RE.search(cname):
                _record(policy, cname, 2,
                        "looks sensitive — AI did not flag (review)", 0.0)
    return policy, evidence


def _llm_draft_policy(profile: Profile, llm, batch: int = 40) -> tuple[dict, dict]:
    """Nemotron first-draft: the LLM reads each column (name + type + samples)
    and classifies its min_tier with a reason. Starts from the regex fail-safe
    baseline, then refines/extends it in SMALL batches — one call over hundreds
    of columns times out / truncates."""
    policy, evidence = _regex_draft_policy(profile)        # fail-safe baseline
    uniq: dict = {}
    for t in profile.tables:
        for c in t.columns:
            if c.name.lower() not in uniq:
                uniq[c.name.lower()] = (c, t.table or t.name)
    items = list(uniq.values())
    got = False
    for i in range(0, len(items), batch):
        lines = []
        for c, tbl in items[i:i + batch]:
            sv = ", ".join(str(s) for s in (c.sample_values or [])[:5])
            lines.append(f"- {c.name} (type={c.type}; table={tbl}; e.g. [{sv}])")
        data = _parse_json(llm.chat(_DRAFT_SYS, "Columns:\n" + "\n".join(lines), think=False))
        if not isinstance(data, dict):
            continue                                       # bad batch → regex baseline holds
        for col, rec in data.items():
            if not isinstance(rec, dict) or "min_tier" not in rec:
                continue
            got = True
            mt = rec["min_tier"]
            mt = "hidden" if str(mt).lower() == "hidden" else int(mt)
            cl = str(col).lower()
            policy[cl] = {"min_tier": mt, "ai": mt, "why": str(rec.get("why", ""))[:120], "conf": 0.0}
            evidence[col] = {"kind": rec.get("kind", "?"), "ai_min_tier": mt, "source": "nemotron"}
    if not got:
        raise ValueError("LLM produced no usable policy")
    return policy, evidence


def derive(profile: Profile, *, llm=None, prior_policy: dict | None = None,
           default_k_anon: int = 5, row_limit: int = 1000,
           timeout_ms: int = 30000) -> Manifest:
    domain: dict = {}
    vocab: set[str] = {profile.db_name}
    filter_inject: dict = {}

    for t in profile.tables:
        vocab.update(_WORD_RE.findall(t.table or t.name))
        for c in t.columns:
            cname = c.name
            vocab.add(cname.lower())
            if cname.lower() in _TENANT_COLS:
                filter_inject.setdefault("tenant_column", cname)
            if cname.lower() in _SOFTDELETE_COLS:
                filter_inject.setdefault("soft_delete_column", cname)
            distinct = {str(v) for v in (c.sample_values or [])}
            if distinct and (c.type or "").lower() in ("text", "varchar", "char") and len(distinct) <= 20:
                domain[cname] = {"kind": "enum", "values": sorted(distinct)[:20]}
            elif (c.type or "").lower() in _NUMERIC_TYPES:
                nums = [v for v in (c.sample_values or []) if isinstance(v, (int, float))]
                if nums:
                    domain[cname] = {"kind": "numeric", "min": min(nums), "max": max(nums)}

    # First-draft PII policy: Nemotron when available, regex heuristic otherwise.
    if llm is not None:
        try:
            pii_policy, evidence = _llm_draft_policy(profile, llm)
        except Exception as exc:
            pii_policy, evidence = _regex_draft_policy(profile)
            evidence["_note"] = {"llm_draft_failed": str(exc)[:160]}
    else:
        pii_policy, evidence = _regex_draft_policy(profile)

    # Safety net over the draft: a column matching a DIRECT personal identifier
    # never stays public, even if the draft said tier 0.
    for col, rec in pii_policy.items():
        if _DIRECT_IDENTIFIER_RE.match(col) and str(rec.get("min_tier")) == "0":
            rec["min_tier"], rec["ai"] = 2, 2
            rec["why"] = (str(rec.get("why", "")) + " [safety: direct identifier]").strip()

    # Preserve official edits across re-derive: where a prior policy's min_tier
    # differs from its AI suggestion, the human changed it — keep their choice.
    for col, rec in pii_policy.items():
        pr = (prior_policy or {}).get(col)
        if pr and pr.get("min_tier") != pr.get("ai"):
            rec["min_tier"], rec["reviewed"] = pr["min_tier"], True

    # tunnels available; graph degrades to empty where no AGE graph exists.
    tunnels = ["sql", "semantic", "graph", "metadata", "freshness"]

    m = Manifest(
        db=profile.db_name,
        schema=f"akg_{profile.db_name}",
        tunnels=tunnels,
        banned={},
        domain=domain,
        default_k_anon=default_k_anon,
        k_anon={},
        row_limit=row_limit,
        timeout_ms=timeout_ms,
        filter_inject=filter_inject,
        scope_vocab=sorted(v.lower() for v in vocab if len(v) > 2),
        evidence=evidence,
        pii_policy=pii_policy,
        signature=None,   # unsigned draft
    )
    return m.recompile_banned()   # compile min_tier → per-tier banned
