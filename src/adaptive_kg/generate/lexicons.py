"""Locale lexicons — the words detection heuristics key off: number-scale units,
currency symbols, benefit/add-on terms, and total-row words.

WHY: these were scattered as India/English hardcodes ('lakh', 'crore', 'pf',
'esi', 'grand total', '₹') across the materializer + calc tool, which would
silently under-perform on non-Indian / non-English data. Here the DEFAULTS are
MULTI-LOCALE (Western + South-Asian), and a KG's skills.md `metric_config` can
OVERRIDE/EXTEND them per locale (LLM-inferred at build). Engines read from here
instead of hardcoding vocab — so the same code works on any locale's data.
"""
from __future__ import annotations

DEFAULT_LEXICONS: dict = {
    # number-scale word -> multiplier (covers k/m/b AND South-Asian lakh/crore)
    "unit_scales": {
        "k": 1e3, "thousand": 1e3,
        "m": 1e6, "mn": 1e6, "mln": 1e6, "million": 1e6,
        "b": 1e9, "bn": 1e9, "billion": 1e9,
        "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
        "cr": 1e7, "crore": 1e7, "crores": 1e7,
    },
    # currency markers to strip before parsing a number
    "currency_symbols": ["₹", "$", "€", "£", "¥", "rs.", "rs", "inr", "usd", "eur", "gbp"],
    # add-ons that are NOT the base measure (payroll/benefits, any locale)
    "benefit_terms": ["pf", "esi", "super", "401k", "benefits", "allowance",
                      "incl", "including", "gross", "net"],
    # embedded total/subtotal row labels (BI exports)
    "total_words": ["grand total", "grandtotal", "subtotal", "sub total",
                    "sub-total", "total", "totals"],
}


def config_from_skills(skills_text: str) -> dict:
    """Extract a KG's metric_config (incl. its `lexicons`) from skills.md, so the
    build-time engines use the KG's locale vocab. {} if absent/unparseable."""
    import re
    m = re.search(r"```metric_config\s*\n(.*?)```", skills_text or "", re.S)
    if not m:
        return {}
    try:
        import yaml
        return yaml.safe_load(m.group(1)) or {}
    except Exception:
        return {}


def merged(config: dict | None) -> dict:
    """Overlay a KG's `metric_config.lexicons` on the multi-locale defaults. The
    config ADDS locale words (it never has to restate the defaults)."""
    out = {"unit_scales": dict(DEFAULT_LEXICONS["unit_scales"])}
    for k in ("currency_symbols", "benefit_terms", "total_words"):
        out[k] = list(DEFAULT_LEXICONS[k])
    lex = ((config or {}).get("lexicons") or {})
    if isinstance(lex.get("unit_scales"), dict):
        for word, mult in lex["unit_scales"].items():
            try:
                out["unit_scales"][str(word).lower()] = float(mult)
            except (TypeError, ValueError):
                pass
    for k in ("currency_symbols", "benefit_terms", "total_words"):
        extra = lex.get(k)
        if isinstance(extra, list):
            out[k] = sorted(set(out[k]) | {str(x).lower() for x in extra}, key=len, reverse=True)
    return out
