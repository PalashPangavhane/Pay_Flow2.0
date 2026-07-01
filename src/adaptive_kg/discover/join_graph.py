"""Detect joins between tables: declared FKs first, then heuristic name-match
VALIDATED BY ROW VALUES.

The heuristic catches the common case where a foreign-key relationship exists
semantically but no FK constraint was declared (very common in legacy/Rails
DBs). It handles three patterns the naive version missed:

  1. DOMAIN PREFIXES — `enrollment_id` must reach `cm_enrollments` even though
     the column drops the `cm_` module prefix. Prefixes are detected adaptively
     (a leading `<seg>_` shared by several tables), so nothing is hardcoded.
  2. POLYMORPHIC associations — `addressable_id` + `addressable_type` point at
     MANY tables; the discriminator's sampled values (Profile, PM::Employer,
     CM::Batch, …) name them. We emit one edge per resolvable target.
  3. AUDIT columns — creator_id/updater_id/deleter_id reference no real entity
     table and are skipped.

ROOT-CAUSE FIX (value sampling): name-matching alone picks the WRONG target when
a column's name resembles a table it doesn't actually reference — `location_id`
name-matches `location_masters` but its VALUES are address ids (13% overlap),
so every center collapses to one state. With no declared FKs, the DATA is the
only ground truth. When a `dsn` is supplied we therefore SAMPLE the column's
values and rank candidate targets by actual overlap: the name-match is a PRIOR,
the value overlap is the DECISION. A strong name-match is trusted as-is (cheap);
a WEAK one triggers a full value scan that can re-target the edge (LOCATED_AT →
Address) or DISCOVER a target the name never suggested. Integer-id overlap is
ambiguous (many tables share a small-int id range), so a re-target requires a
clear, unique winner with a margin — otherwise the name-match stands and the
empty-edge auditor flags it. Without a dsn it degrades to pure name-match
(unchanged, backward compatible).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

# Value-validation thresholds. A name-match scoring >= _GOOD is trusted without a
# scan; a re-target/discovery requires >= _GOOD absolute AND a >= _MARGIN lead over
# both the name-match and the runner-up (so ambiguous integer-id overlap can't win).
_GOOD = 0.9
_LOW = 0.5
_MARGIN = 0.3
_SAMPLE = 3000


@dataclass
class JoinEdge:
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    kind: str          # "fk" | "heuristic" | "polymorphic"
    confidence: float  # 0..1
    via_type_column: str | None = None   # discriminator column (polymorphic only)
    type_value: str | None = None        # discriminator value selecting to_table


# A leading "<seg>_" shared by at least this many tables is treated as a domain
# module prefix (cm_/pm_/fm_/…) and stripped when name-matching FKs.
_PREFIX_MIN_TABLES = 3
# FK columns that reference no business entity — never real joins.
_AUDIT_COLS = frozenset({"creator_id", "updater_id", "deleter_id", "owner_id"})


def _singular(s: str) -> str:
    """Crude English singularizer good enough for table-name matching."""
    for suf in ("ches", "shes", "xes", "zes", "ses"):
        if s.endswith(suf) and len(s) > len(suf):
            return s[:-2]
    if s.endswith("ies") and len(s) > 3:
        return s[:-3] + "y"
    if s.endswith("s") and len(s) > 2 and not s.endswith("ss"):
        return s[:-1]
    return s


def _plural(s: str) -> str:
    if s.endswith(("s", "x", "z", "ch", "sh")):
        return s + "es"
    if s.endswith("y") and len(s) > 1 and s[-2] not in "aeiou":
        return s[:-1] + "ies"
    return s + "s"


def _domain_prefixes(tables: list[dict]) -> set[str]:
    """Adaptively find module prefixes (the `cm` in `cm_enrollments`) — any
    short alpha leading segment shared by >= _PREFIX_MIN_TABLES tables."""
    cnt: Counter = Counter()
    for t in tables:
        short = t["name"].split(".")[-1]
        if "_" in short:
            seg = short.split("_", 1)[0]
            if seg.isalpha() and len(seg) <= 4:
                cnt[seg] += 1
    return {seg for seg, n in cnt.items() if n >= _PREFIX_MIN_TABLES}


def _index_keys(short: str, prefixes: set[str]) -> set[str]:
    """All name forms a FK column might use to refer to this table: the name,
    its singular, and (if it carries a domain prefix) the prefix-stripped
    forms."""
    keys = {short, _singular(short)}
    for p in prefixes:
        if short.startswith(p + "_"):
            stripped = short[len(p) + 1:]
            keys.add(stripped)
            keys.add(_singular(stripped))
    return keys


def _class_to_table(class_name: str, prefixes: set[str]) -> set[str]:
    """Rails-style polymorphic class → candidate table short-names.
    'CM::Batch' → {cm_batches, cm_batch, batches, batch};
    'Profile'  → {profiles, profile}."""
    parts = class_name.split("::")
    model = parts[-1]
    msnake = re.sub(r"(?<!^)(?=[A-Z])", "_", model).lower()
    cands = {msnake, _plural(msnake)}
    if len(parts) > 1:
        pref = parts[0].lower()
        cands |= {f"{pref}_{msnake}", f"{pref}_{_plural(msnake)}"}
    return cands


def _match_rate(cur, from_short: str, fk_col: str, to_short: str, to_pk: str) -> float | None:
    """Fraction of (sampled, distinct, non-null) FK values present in the target's
    key. The pure-data signal that says whether `from_short.fk_col` REALLY
    references `to_short.to_pk`. None on any error (missing table/column)."""
    try:
        cur.execute(
            f'SELECT count(k."{to_pk}"), count(*) FROM '
            f'(SELECT DISTINCT "{fk_col}" AS v FROM "{from_short}" '
            f'  WHERE "{fk_col}" IS NOT NULL LIMIT {_SAMPLE}) r '
            f'LEFT JOIN "{to_short}" k ON k."{to_pk}"::text = r.v::text')
        matched, total = cur.fetchone()
        return (matched / total) if total else 0.0
    except Exception:
        return None


def _best_by_value(cur, from_short: str, fk_col: str, targets: list[tuple[str, str]],
                   exclude: set[str]) -> tuple[tuple | None, float, float]:
    """Scan candidate targets [(qualified, pk)] by VALUE overlap. Returns
    (best_target, best_rate, runner_up_rate). `exclude` = qualified names to skip
    (self, and the already-scored name-match). Only fires for a WEAK name-match,
    so the O(tables) cost is paid on the few suspect columns, not every FK."""
    best, best_rate, second = None, 0.0, 0.0
    for qualified, pk in targets:
        if qualified in exclude:
            continue
        r = _match_rate(cur, from_short, fk_col, qualified.split(".")[-1], pk)
        if r is None:
            continue
        if r > best_rate:
            second = best_rate            # prior best becomes runner-up
            best, best_rate = (qualified, pk), r
        elif r > second:
            second = r
    return best, best_rate, second


def detect_heuristic_joins(tables: list[dict], dsn: str | None = None) -> list[JoinEdge]:
    """Heuristic + polymorphic join detection, VALUE-VALIDATED when `dsn` is given.
    `tables` is a list of profiled dicts with
    {"name", "columns":[{"name","is_pk","sample_values",...}]}.

    With a dsn, every name-matched FK is checked against the rows: a strong match
    is kept; a weak one is re-targeted to the entity whose key its values actually
    match (or dropped to a discovered target the name missed). Without a dsn,
    pure name-match (unchanged)."""
    prefixes = _domain_prefixes(tables)

    # table short-name (in all its match forms) -> (qualified, pk column)
    pk_index: dict[str, tuple[str, str]] = {}
    all_targets: list[tuple[str, str]] = []        # (qualified, pk) for value scans
    for t in tables:
        pks = [c for c in t["columns"] if c.get("is_pk")]
        if len(pks) != 1:
            continue
        short = t["name"].split(".")[-1]
        all_targets.append((t["name"], pks[0]["name"]))
        for key in _index_keys(short, prefixes):
            pk_index.setdefault(key, (t["name"], pks[0]["name"]))

    cur = None
    pg = None
    if dsn:
        try:
            import psycopg
            pg = psycopg.connect(dsn)
            pg.execute("SET search_path TO public")
            cur = pg.cursor()
        except Exception:
            cur = None

    edges: list[JoinEdge] = []
    try:
        for t in tables:
            col_names = {c["name"] for c in t["columns"]}
            short_from = t["name"].split(".")[-1]
            for c in t["columns"]:
                name = c["name"]
                if c.get("is_pk") or not name.endswith("_id"):
                    continue
                base = name[:-3]   # drop "_id"

                # 1) POLYMORPHIC: a sibling "<base>_type" discriminator exists.
                # The discriminator NAMES the target per row, so it is already
                # value-grounded — trusted as-is.
                type_col = f"{base}_type"
                if type_col in col_names:
                    disc = next((x for x in t["columns"] if x["name"] == type_col), None)
                    emitted = False
                    for val in (disc.get("sample_values") if disc else []) or []:
                        target = None
                        for cand in _class_to_table(str(val), prefixes):
                            if cand in pk_index:
                                target = pk_index[cand]
                                break
                        if target and target[0] != t["name"]:
                            edges.append(JoinEdge(
                                from_table=t["name"], from_column=name,
                                to_table=target[0], to_column=target[1],
                                kind="polymorphic", confidence=0.8,
                                via_type_column=type_col, type_value=str(val)))
                            emitted = True
                    if emitted:
                        continue   # handled polymorphically; don't also name-match

                # 2) AUDIT columns reference no entity — skip
                if name in _AUDIT_COLS:
                    continue

                # 3) name-match: base (+ singular/plural, prefix-stripped)
                target = (pk_index.get(base) or pk_index.get(_singular(base))
                          or pk_index.get(_plural(base)))
                self_t = t["name"]

                # --- pure name-match (no dsn): original behavior ---
                if cur is None:
                    if target and target[0] != self_t:
                        edges.append(JoinEdge(
                            from_table=self_t, from_column=name,
                            to_table=target[0], to_column=target[1],
                            kind="heuristic", confidence=0.7))
                    continue

                # --- value-validated path ---
                # We VALIDATE a name-match against the rows; we do NOT fabricate an
                # edge from value overlap alone. Pure value-discovery (no name-match)
                # is unsafe here: small-integer FK values coincidentally fall inside a
                # dense lookup table's id range (site_id "matches" location_masters at
                # 95%), so overlap can't distinguish a real FK from range coincidence.
                # No name-match → emit nothing, exactly as the pure-name version did.
                if not target or target[0] == self_t:
                    continue
                nm_rate = _match_rate(cur, short_from, name,
                                      target[0].split(".")[-1], target[1])
                # (a) name + value agree strongly → trust (cheap, the common case)
                if nm_rate is not None and nm_rate >= _GOOD:
                    edges.append(JoinEdge(
                        from_table=self_t, from_column=name,
                        to_table=target[0], to_column=target[1],
                        kind="heuristic", confidence=round(min(0.99, 0.6 + nm_rate / 2), 2)))
                    continue
                # (b) name-match is WEAK → the name may be a false friend. Scan other
                # targets; RE-TARGET only on a clear, unique value winner with a margin
                # over both the name-match and the runner-up (kills integer-id ties).
                best, best_rate, second = _best_by_value(
                    cur, short_from, name, all_targets, {self_t, target[0]})
                if (best and best_rate >= _GOOD
                        and (best_rate - second) >= _MARGIN
                        and (best_rate - (nm_rate or 0.0)) >= _MARGIN):
                    edges.append(JoinEdge(
                        from_table=self_t, from_column=name,
                        to_table=best[0], to_column=best[1],
                        kind="value-retarget", confidence=round(min(0.95, best_rate), 2)))
                else:
                    # no clear winner: keep the name-match (a real but possibly
                    # orphaned-data relationship — empty-edge auditor flags it),
                    # confidence reflecting how well its values actually resolved
                    edges.append(JoinEdge(
                        from_table=self_t, from_column=name,
                        to_table=target[0], to_column=target[1],
                        kind="heuristic", confidence=round(0.3 + (nm_rate or 0.0) / 2, 2)))
    finally:
        if pg is not None:
            pg.close()
    return edges
