"""Deterministic metric engine — the chatbot's 'math agent'.

LLMs are unreliable at arithmetic AND at picking the right denominator. In stress
testing we saw: burn rate divided by 12 instead of the 2 active months, a 45-year
runway reported deadpan, ₹29-lakh "average salaries" from concatenated digits, and
placement *rate* answered as a *count*. So the model must NOT do math in its head:
it extracts the operands, names the metric, and THIS module computes it with the
correct formula and SANITY bounds. Pure + deterministic; no LLM, no I/O.
"""
from __future__ import annotations

import re


# Generic fallback — domain values come from skills.md's metric_config, NOT here.
_DEFAULT_CONFIG = {"currency": None, "currency_symbol": None,
                   "measure_bounds": {}, "runway_implausible_months": 60}


def parse_metric_config(skills_text: str) -> dict:
    """Pull the machine-readable ```metric_config YAML block out of skills.md.
    This is how the calc tool gets DOMAIN values (currency, plausible bounds,
    runway threshold) per-KG instead of hardcoding them. Falls back to a generic
    config when the block is absent/unparseable."""
    cfg = dict(_DEFAULT_CONFIG)
    if not skills_text:
        return cfg
    m = re.search(r"```metric_config\s*\n(.*?)```", skills_text, re.S)
    if not m:
        return cfg
    try:
        import yaml
        loaded = yaml.safe_load(m.group(1)) or {}
        if isinstance(loaded, dict):
            cfg.update({k: v for k, v in loaded.items() if v is not None})
    except Exception:
        pass
    return cfg


def _num(x) -> float:
    if isinstance(x, bool):
        raise ValueError("boolean is not a number")
    if isinstance(x, (int, float)):
        return float(x)
    # strip grouping + common currency symbols (multi-locale, not just ₹)
    s = re.sub(r"[,%₹$€£¥]", "", str(x)).strip()
    return float(s)


def _nums(xs) -> list[float]:
    out = []
    for x in (xs or []):
        try:
            out.append(_num(x))
        except Exception:
            pass
    return out


def rate(numerator, denominator, as_percent: bool = True) -> dict:
    """A rate = numerator ÷ denominator. Flags >100% (numerator not a subset) and
    near-zero (likely a sparse/wrong numerator column — the placement-rate trap)."""
    n, d = _num(numerator), _num(denominator)
    if d == 0:
        return {"value": None, "warnings": ["denominator is 0 — rate undefined"]}
    r = n / d * (100 if as_percent else 1)
    w = []
    if as_percent and r > 100:
        w.append(f"rate {r:.1f}% exceeds 100% — check the numerator is a subset of the denominator")
    if as_percent and 0 < r < 0.5:
        w.append(f"rate {r:.3f}% is near zero — likely counted a sparse/wrong column; re-check the numerator")
    return {"value": round(r, 2), "unit": "%" if as_percent else "", "warnings": w}


def burn_rate(monthly) -> dict:
    """Spend per month from a list of monthly figures. Computed over ACTIVE
    (non-zero) months — dividing total by ALL months understates burn when
    spending only started recently (the SIB ÷12 vs ÷2 bug)."""
    vals = _nums(monthly)
    active = [v for v in vals if v != 0]
    total = sum(vals)
    over_active = (total / len(active)) if active else None
    over_all = (total / len(vals)) if vals else None
    w = []
    if active and len(active) < len(vals):
        w.append(f"spend occurred in only {len(active)} of {len(vals)} months — burn is over ACTIVE "
                 f"months; dividing by all {len(vals)} months understates it")
    return {"value": round(over_active, 2) if over_active is not None else None,
            "over_active_months": round(over_active, 2) if over_active is not None else None,
            "over_all_months": round(over_all, 2) if over_all is not None else None,
            "active_months": len(active), "total_months": len(vals),
            "total_spend": round(total, 2), "warnings": w}


def runway(remaining, burn_per_month, horizon_months=None, implausible_months=60) -> dict:
    """Months of funding left = remaining ÷ burn. Sanity-checks against the program
    horizon — a 45-year runway on an 11-month program is the real signal that
    spending just started, not a literal runway. `implausible_months` (the
    domain's 'too long' threshold) comes from skills.md's metric_config, not code."""
    rem, burn = _num(remaining), _num(burn_per_month)
    if burn <= 0:
        return {"value": None, "warnings": ["burn rate is 0 — runway undefined (no spending yet)"]}
    months = rem / burn
    w = []
    if horizon_months is not None:
        h = _num(horizon_months)
        if h > 0 and months > h * 1.5:
            w.append(f"runway {months:.0f} mo far exceeds the program horizon ({h:.0f} mo) — spending "
                     f"likely just started; report % of budget used, not a literal {months/12:.0f}-year runway")
    elif implausible_months and months > _num(implausible_months):
        w.append(f"runway {months:.0f} mo (~{months/12:.0f} yrs) is implausibly long for this domain — "
                 f"likely early-stage spend; sanity-check against the program duration before reporting")
    return {"value": round(months, 1), "unit": "months", "warnings": w}


def average_per(total, count) -> dict:
    """Per-unit average = total ÷ COUNT(DISTINCT unit). Use this for 'average X per
    project/centre/role' — NOT the mean of raw line-item rows."""
    t, c = _num(total), _num(count)
    if c == 0:
        return {"value": None, "warnings": ["count is 0 — average undefined"]}
    return {"value": round(t / c, 2), "warnings": []}


def percent_change(old, new) -> dict:
    o, n = _num(old), _num(new)
    if o == 0:
        return {"value": None, "warnings": ["base is 0 — percent change undefined"]}
    return {"value": round((n - o) / abs(o) * 100, 2), "unit": "%", "warnings": []}


def divide(a, b) -> dict:
    a, b = _num(a), _num(b)
    if b == 0:
        return {"value": None, "warnings": ["division by zero"]}
    return {"value": round(a / b, 4), "warnings": []}


OPS = {
    "rate": rate, "burn_rate": burn_rate, "runway": runway,
    "average_per": average_per, "percent_change": percent_change, "divide": divide,
}


def compute(op: str, **kw) -> dict:
    fn = OPS.get((op or "").lower())
    if not fn:
        return {"value": None, "warnings": [f"unknown op {op!r}; supported: {', '.join(OPS)}"]}
    try:
        return fn(**kw)
    except (TypeError, ValueError) as e:
        return {"value": None, "warnings": [f"bad operands for {op!r}: {e}"]}
    except Exception as e:  # never raise into the agent loop
        return {"value": None, "warnings": [f"calc error: {e}"]}


def format_result(op: str, res: dict) -> str:
    """Render a compute() result as the string the agent sees."""
    val = res.get("value")
    unit = res.get("unit", "")
    head = f"{op} = {val}{(' ' + unit) if unit and val is not None else ''}"
    extras = [f"{k}={res[k]}" for k in
              ("over_active_months", "over_all_months", "active_months", "total_months", "total_spend")
              if res.get(k) is not None]
    parts = [head] + extras + [f"⚠ {w}" for w in res.get("warnings", [])]
    return "; ".join(parts)
