"""Dirty-measure normalization — turn a free-text 'numeric' column (salary,
amount, fees) into a clean numeric value, deterministically.

Columns that SHOULD be numbers are often stored as messy text: '14K + PF',
'12500/-', '11,100-15,000', '1. 5500  2. 8000', even a stray 'Technician'. A
strict ::numeric cast fails; a naive strip-non-digits concatenates digits into
absurd values (the ₹29-lakh salary). This module classifies each value's FORM
(for build-time profiling + the policy a human approves) and normalizes it to a
base amount with the right unit scaling, robust to benefits suffixes, ranges,
enumerations, and garbage.

LOCALE-AGNOSTIC: the number-scale words ('k','m','lakh','crore'…), benefit terms
('pf','esi'…) and currency markers come from `lexicons` (multi-locale defaults,
per-KG overridable) — NOT hardcoded to any one locale. The chatbot never parses
these: the materializer writes a clean `<col>_value` via clean_measure_sql().
"""
from __future__ import annotations

import re
from statistics import median

from adaptive_kg.generate.lexicons import DEFAULT_LEXICONS

_NUM_RE = re.compile(r"\d[\d,]*\.?\d*")


def _units_re(lex: dict) -> re.Pattern:
    """A regex matching any number-scale word adjacent to a digit, longest first."""
    words = sorted(lex["unit_scales"], key=len, reverse=True)
    return re.compile(r"\d\s*(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)


def _benefit_re(lex: dict) -> re.Pattern:
    terms = lex.get("benefit_terms") or []
    pat = "|".join(rf"\b{re.escape(t)}\b" for t in terms) or r"(?!x)x"
    return re.compile(pat, re.I)


def _is_numeric(s: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", s.strip()))


def classify_form(raw, lex: dict = DEFAULT_LEXICONS) -> str:
    s = str(raw or "").strip()
    if not s:
        return "empty"
    if not re.search(r"\d", s):
        return "non_numeric"          # e.g. 'Technician' — invalid in a salary col
    if _benefit_re(lex).search(s):
        return "with_benefits"        # '11000 + PF + ESI' / '+ super'
    if _units_re(lex).search(s):
        return "unit_suffixed"        # '14K', '1.5L', '2 crore'
    if re.search(r"\d\s*[-–]\s*\d", s):
        return "range"                # '11,100-15,000'
    if len(_NUM_RE.findall(s)) > 2:
        return "multi_value"          # '1. 5500  2. 5500  3. 8000'
    if re.fullmatch(r"[0-9,]+\.?[0-9]*\s*/?-?", s):
        return "clean_number"         # '12500', '12500/-', '13,325'
    return "other_numeric"


def _scale_for(s: str, lex: dict) -> float:
    """Largest unit multiplier whose word appears next to a digit in s."""
    best = 1.0
    for word, mult in lex["unit_scales"].items():
        if re.search(rf"\d\s*{re.escape(word)}\b", s, re.I):
            best = max(best, float(mult))
    return best


def normalize_amount(raw, lex: dict = DEFAULT_LEXICONS, lo: float = 1000,
                     hi: float = 500_000):
    """Return (value|None, form, note). Robust: extract all numbers, apply the unit
    scale, take the MEDIAN of the plausibly-ranged ones — so an enumeration ('1.'),
    a benefits tail, or one garbage number can't blow up the result."""
    s = str(raw or "").strip()
    form = classify_form(raw, lex)
    if form in ("empty", "non_numeric"):
        return None, form, ("no digits" if form == "non_numeric" else "")
    scale = _scale_for(s, lex)
    nums = []
    for m in _NUM_RE.findall(s):
        try:
            nums.append(float(m.replace(",", "")) * scale)
        except ValueError:
            pass
    if not nums:
        return None, form, "unparseable"
    plausible = [n for n in nums if lo <= n <= hi]
    if plausible:
        val = round(median(plausible), 2)
        note = "" if len(plausible) == len(nums) else f"ignored {len(nums) - len(plausible)} out-of-range value(s)"
        return val, form, note
    return round(median(nums), 2), form, "OUT OF PLAUSIBLE RANGE — likely invalid"


def profile_forms(values, lex: dict = DEFAULT_LEXICONS) -> dict:
    """Bucket a column's distinct values by form (the build-time DQ profile)."""
    out: dict[str, int] = {}
    for v in values:
        f = classify_form(v, lex)
        out[f] = out.get(f, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def clean_measure_sql(col: str, lex: dict = DEFAULT_LEXICONS,
                      bound: tuple | None = None) -> str:
    """SQL that materializes a clean numeric value from a dirty text measure column.

    LOCALE-AGNOSTIC: the unit-scale CASE is built from `lex["unit_scales"]` (so a
    US KG scales 'M'/'B', a South-Asian KG 'lakh'/'crore' — no hardcode). We take
    the LARGEST number × its unit scale: 'largest' structurally skips enumeration
    markers ('1. 5500 2. 8000' → 8000) and benefits add-ons ('15000 + 2000 PF' →
    15000) without assuming any currency range; NULL when there is no number.

    `bound` = (lo, hi) plausibility range, sourced from the KG's skills.md
    metric_config.measure_bounds (official-owned, NOT hardcoded). When given,
    values outside it become NULL — so data-entry outliers (a stray 26,000,000)
    don't poison averages. None → no bound (pure structural extraction)."""
    c = '"' + col.replace('"', '""') + '"'
    # longest unit words first so 'cr' doesn't pre-empt 'crore' (\y = word boundary)
    units = sorted(lex["unit_scales"].items(), key=lambda kv: -len(kv[0]))
    whens = " ".join(
        f"WHEN {c} ~* '[0-9]\\s*{re.escape(w)}\\y' THEN {int(m)}" for w, m in units)
    scale = f"CASE {whens} ELSE 1 END"
    # regexp_matches(..,'g') yields SETOF text[] (one array per match), so index [1]
    largest = (f"(SELECT max(replace(t[1], ',', '')::numeric) "
               f"FROM regexp_matches({c}, '[0-9][0-9,]*\\.?[0-9]*', 'g') AS r(t))")
    val = f"CASE WHEN {c} ~ '[0-9]' THEN {largest} * {scale} ELSE NULL END"
    if bound and bound[0] is not None and bound[1] is not None:
        lo, hi = bound
        return f"(SELECT v FROM (SELECT ({val}) v) s WHERE v BETWEEN {lo} AND {hi})"
    return val


def bound_for(col: str, measure_bounds: dict | None) -> tuple | None:
    """Find a column's plausibility bound in config measure_bounds, matching by
    name overlap (column 'salary' ↔ bound key 'salary'/'monthly_salary')."""
    if not measure_bounds:
        return None
    cl = col.lower()
    for key, rng in measure_bounds.items():
        kl = str(key).lower()
        if (kl in cl or cl in kl) and isinstance(rng, (list, tuple)) and len(rng) == 2:
            try:
                return (float(rng[0]), float(rng[1]))
            except (TypeError, ValueError):
                return None
    return None
