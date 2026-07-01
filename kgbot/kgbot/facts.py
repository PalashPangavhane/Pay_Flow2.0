"""Deterministic facts engine — pure stdlib statistics.

The LLM reads STRUCTURED FACTS computed here, then DECIDES which to mention.
That's the inversion of the friend's pre-baked-insights approach: code
computes verified numbers, the LLM does the judgment about what to say.

Design rules:
  - Pure stdlib (statistics, math, datetime). No numpy/pandas/scipy.
  - Input is generic — rows as list[dict] (column→value), no Result type leak.
  - Output is generic dict — JSON-serializable, model-friendly.
  - DB-agnostic — no entity/column names hardcoded.
  - Microsecond cost on small results, milliseconds on thousands of rows.
  - Defensive: bad input returns {"error": "..."} instead of raising.

Five primitives, each independently useful:

  descriptives(rows, col)        — mean / median / std / min / max / count
  outliers(rows, col, sigma)     — rows more than N σ from the mean
  period_over_period(rows, ...)  — YoY / QoQ / MoM deltas (per group if given)
  concentration(rows, group, value) — top-N share + Gini coefficient
  rank_table(rows, value, by, n) — top-N rows by a numeric column

Each function returns a small dict the LLM ingests like ground truth.
"""
from __future__ import annotations

import math
import re
import statistics
from collections import defaultdict
from datetime import date, datetime
from typing import Any


# ─── helpers ─────────────────────────────────────────────────────────────


def _numeric(values) -> list[float]:
    """Coerce a list to floats, dropping non-numeric. Strings like '1,234'
    or '95.5%' are handled."""
    out: list[float] = []
    for v in values or []:
        if v is None:
            continue
        if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
            out.append(float(v))
            continue
        s = str(v).strip().rstrip("%").replace(",", "")
        try:
            out.append(float(s))
        except (ValueError, TypeError):
            continue
    return out


_DATE_FORMATS = [
    "%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
    "%d-%m-%Y", "%d/%m/%Y", "%Y%m%d",
]


def _parse_date(v) -> date | None:
    """Best-effort date parse. Returns None if unparseable."""
    if v is None:
        return None
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    s = str(v).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    # Year only?
    if re.fullmatch(r"\d{4}", s):
        return date(int(s), 1, 1)
    return None


def _column(rows: list[dict], col: str) -> list:
    """Pull a column out of dict-rows; tolerant of missing keys."""
    if not rows:
        return []
    return [r.get(col) for r in rows]


# ─── descriptives ────────────────────────────────────────────────────────


def descriptives(rows: list[dict], col: str) -> dict:
    """Basic stats on one numeric column.

    Returns: count, mean, median, std, min, max, sum (rounded to 4 decimals
    for floats; ints stay ints). Returns {"error": ...} on bad input.
    """
    if not rows or not col:
        return {"error": "empty rows or column"}
    vals = _numeric(_column(rows, col))
    if not vals:
        return {"error": f"column {col!r} has no numeric values"}
    out = {
        "column": col,
        "count": len(vals),
        "min": _round(min(vals)),
        "max": _round(max(vals)),
        "mean": _round(statistics.fmean(vals)),
        "median": _round(statistics.median(vals)),
        "sum": _round(sum(vals)),
    }
    out["std"] = _round(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    return out


def _round(x: float, places: int = 4) -> float:
    """Round a number, keeping ints as ints."""
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer()):
        return int(x)
    return round(x, places)


# ─── outliers ────────────────────────────────────────────────────────────


def outliers(rows: list[dict], col: str, sigma: float = 2.0,
             label_cols: list[str] | None = None) -> dict:
    """Rows whose `col` value is more than `sigma` standard deviations from
    the mean. Returns the threshold, the rows that exceed it, and counts.

    `label_cols` (optional): columns to surface alongside the outlier value
    so the LLM knows WHICH entity is the outlier (e.g. ["name", "center_uid"]).

    Returns {"error": ...} when stats can't be computed (e.g. <3 rows).
    """
    if not rows or not col:
        return {"error": "empty rows or column"}
    vals = _numeric(_column(rows, col))
    if len(vals) < 3:
        return {"error": "need at least 3 rows for outlier detection"}
    mu = statistics.fmean(vals)
    sd = statistics.stdev(vals)
    if sd == 0:
        return {"column": col, "mean": _round(mu), "std": 0.0,
                "threshold_high": _round(mu), "threshold_low": _round(mu),
                "outliers": [], "note": "all values equal — no outliers"}
    high = mu + sigma * sd
    low = mu - sigma * sd
    flagged = []
    for r in rows:
        v_raw = r.get(col)
        v_list = _numeric([v_raw])
        if not v_list:
            continue
        v = v_list[0]
        if v > high or v < low:
            sigmas = (v - mu) / sd
            entry = {"value": _round(v), "sigmas": _round(sigmas)}
            for lc in (label_cols or []):
                if lc in r:
                    entry[lc] = r[lc]
            flagged.append(entry)
    flagged.sort(key=lambda x: -abs(x["sigmas"]))
    return {
        "column": col,
        "mean": _round(mu),
        "std": _round(sd),
        "threshold_high": _round(high),
        "threshold_low": _round(low),
        "outliers": flagged,
        "outlier_count": len(flagged),
        "total_rows": len(vals),
    }


# ─── period-over-period ──────────────────────────────────────────────────


def period_over_period(rows: list[dict], *, time_col: str, value_col: str,
                       group_col: str | None = None,
                       period: str = "year") -> dict:
    """Aggregate value_col by time-period (and optionally by group), then
    compute period-over-period change. Supports period='year' | 'quarter'
    | 'month'.

    Returns: a list of {period, [group], value, previous, change_pct} or
    {"error": ...} on bad input.
    """
    if period not in ("year", "quarter", "month"):
        return {"error": f"unknown period {period!r}"}
    if not rows or not time_col or not value_col:
        return {"error": "missing required column(s)"}

    # bucket rows by (period, group) and sum value_col
    buckets: dict[tuple, float] = defaultdict(float)
    for r in rows:
        d = _parse_date(r.get(time_col))
        if d is None:
            continue
        bucket_key = _period_key(d, period)
        g = r.get(group_col) if group_col else None
        v_list = _numeric([r.get(value_col)])
        if not v_list:
            continue
        buckets[(bucket_key, g)] += v_list[0]

    if not buckets:
        return {"error": "no parseable time values"}

    # Sort by (group, period) and compute change against the immediately-
    # preceding period in the same group.
    rows_out = []
    # Group → sorted list of (period, value)
    by_group: dict[Any, list[tuple]] = defaultdict(list)
    for (pk, g), v in buckets.items():
        by_group[g].append((pk, v))
    for g, pairs in by_group.items():
        pairs.sort()
        prev_value = None
        for pk, v in pairs:
            entry = {"period": pk, "value": _round(v)}
            if group_col is not None:
                entry["group"] = g
            if prev_value is not None and prev_value != 0:
                entry["previous"] = _round(prev_value)
                entry["change_pct"] = _round(100.0 * (v - prev_value) / prev_value, 2)
            else:
                entry["previous"] = None
                entry["change_pct"] = None
            rows_out.append(entry)
            prev_value = v
    return {
        "period": period,
        "rows": rows_out,
        "groups": sorted({r.get("group") for r in rows_out if "group" in r}),
    }


def _period_key(d: date, period: str) -> str:
    """Bucket key string for a date in the given period."""
    if period == "year":
        return f"{d.year}"
    if period == "month":
        return f"{d.year}-{d.month:02d}"
    # quarter
    q = (d.month - 1) // 3 + 1
    return f"{d.year}-Q{q}"


# ─── concentration ───────────────────────────────────────────────────────


def concentration(rows: list[dict], group_col: str, value_col: str,
                  top_n: int = 5) -> dict:
    """How concentrated is value_col among groups? Returns top-N share +
    Gini coefficient + the top-N rows.

    Concentration measures answer questions like 'is enrollment evenly
    spread or does one center dominate?'.
    """
    if not rows or not group_col or not value_col:
        return {"error": "missing required column(s)"}

    by_group: dict[Any, float] = defaultdict(float)
    for r in rows:
        v_list = _numeric([r.get(value_col)])
        if not v_list:
            continue
        by_group[r.get(group_col)] += v_list[0]

    if not by_group:
        return {"error": "no parseable numeric values"}

    total = sum(by_group.values())
    if total == 0:
        return {"error": "values sum to zero"}

    pairs = sorted(by_group.items(), key=lambda kv: -kv[1])
    top = pairs[:top_n]
    top_share = sum(v for _, v in top) / total

    # Gini coefficient — 0 = perfectly even, 1 = totally concentrated
    sorted_vals = sorted(by_group.values())
    n = len(sorted_vals)
    cumulative = 0.0
    for i, v in enumerate(sorted_vals, start=1):
        cumulative += i * v
    gini = (2 * cumulative) / (n * total) - (n + 1) / n if n > 0 else 0.0

    return {
        "group_count": len(by_group),
        "total": _round(total),
        "top_n": top_n,
        "top_share_pct": _round(100.0 * top_share, 2),
        "gini": _round(gini, 3),
        "top_groups": [{"group": k, "value": _round(v),
                        "share_pct": _round(100.0 * v / total, 2)}
                       for k, v in top],
    }


# ─── rank ────────────────────────────────────────────────────────────────


def rank_table(rows: list[dict], value_col: str, n: int = 5,
               by: str = "desc", label_cols: list[str] | None = None) -> dict:
    """Top (or bottom) N rows by a numeric column. Cheaper than concentration
    when the question is just 'top 5 X by Y' without the share math.

    `by`: 'desc' (default) for top N, 'asc' for bottom N.
    """
    if not rows or not value_col:
        return {"error": "missing rows or value column"}
    if by not in ("asc", "desc"):
        return {"error": "by must be 'asc' or 'desc'"}

    scored = []
    for r in rows:
        v_list = _numeric([r.get(value_col)])
        if not v_list:
            continue
        scored.append((v_list[0], r))

    if not scored:
        return {"error": "no rows have numeric values"}

    scored.sort(key=lambda t: t[0], reverse=(by == "desc"))
    top = scored[:n]
    out = []
    for v, r in top:
        entry = {value_col: _round(v)}
        for lc in (label_cols or []):
            if lc in r:
                entry[lc] = r[lc]
        out.append(entry)
    return {"value_col": value_col, "order": by, "n": n, "rows": out,
            "total_considered": len(scored)}
