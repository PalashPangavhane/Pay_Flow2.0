"""Output guard — deterministic, cheap, runs on every answer (no extra LLM call).

  * PII redaction: last-line defense — redact any PII pattern that slipped into
    the synthesized answer (the model could echo something from cards/rows).
  * Grounding: significant numbers in the answer should trace to the result
    rows; if not, in 'warn' mode we append a caution caveat (fail-open — we do
    not refuse a possibly-fine answer). 'redact' mode also masks PII; 'off'
    disables.
"""

from __future__ import annotations

import re
from decimal import Decimal

_PII_PATTERNS = [
    (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "<redacted:aadhaar>"),
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "<redacted:pan>"),
    (re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "<redacted:email>"),
    (re.compile(r"\b(?:\+?91[-\s]?)?[6-9]\d{9}\b"), "<redacted:phone>"),
]
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def redact_pii(text: str) -> str:
    for rx, repl in _PII_PATTERNS:
        text = rx.sub(repl, text)
    return text


def _num_universe(rows) -> set[str]:
    uni: set[str] = set()
    for r in rows or []:
        for v in r:
            if isinstance(v, bool):
                continue
            # Decimal is what Postgres returns for SUM()/numeric columns — handle it
            # (and float) with BOTH the exact string and a 2-decimal form, so an answer
            # citing 4065582341.8000 OR a reformatted 4,065,582,341.80 both ground.
            if isinstance(v, (int, float, Decimal)):
                uni.add(str(v))
                try:
                    uni.add(f"{float(v):.2f}")
                except Exception:
                    pass
            elif isinstance(v, str):
                for m in _NUM.finditer(v):
                    uni.add(m.group(0).replace(",", ""))
    uni.add(str(len(rows or [])))      # COUNT(*) of returned rows is derivable
    return uni


def _significant(num: str) -> bool:
    n = num.replace(",", "")
    return len(n.replace(".", "")) >= 2     # ignore tiny incidental numbers


def is_grounded(answer: str, rows) -> bool:
    if rows is None:
        return True
    uni = _num_universe(rows)
    for m in _NUM.finditer(answer):
        tok = m.group(0).replace(",", "")
        if _significant(tok) and tok not in uni:
            return False
    return True


def guard_output(answer: str, *, rows=None, mode: str = "warn") -> str:
    if mode == "off":
        return answer
    text = redact_pii(answer)
    if rows is not None and not is_grounded(text, rows):
        text += "\n_(note: some figures could not be verified against the data — treat with caution.)_"
    return text
