"""SQL safety guard. Rejects anything the LLM produces that isn't a safe
read-only SELECT/CTE referencing only the materialized KG schema.

Defense layers (this is layer 1):
  1. This regex/keyword guard (cheap, fast, catches 95%).
  2. The DB role grants only SELECT on akg_<name>.* (catches what guard misses).
  3. statement_timeout + RO transaction (catches runaway/expensive queries).

Returns a (ok, sanitized_sql, reason) triple. Callers should fall back to RAG
if ok=False — never execute on a fail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


# Top-level statements we accept. Everything else is blocked.
_ALLOWED_PREFIX_RE = re.compile(r"^\s*(?:WITH|SELECT)\b", re.IGNORECASE)

# Word-boundary forbidden tokens (case-insensitive).
_FORBIDDEN = [
    "INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER",
    "CREATE", "GRANT", "REVOKE", "COPY", "VACUUM", "REINDEX",
    "CLUSTER", "ANALYZE", "COMMENT", "MERGE", "CALL", "EXECUTE",
    "DO",  # blocks DO $$ ... $$ blocks
    "DECLARE", "FETCH", "MOVE", "CLOSE",
    "BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "LISTEN", "NOTIFY",
    "LOAD", "CHECKPOINT", "PREPARE", "DEALLOCATE", "LOCK",
    "INTO",  # blocks SELECT ... INTO target
]
_FORBIDDEN_RE = re.compile(r"\b(" + "|".join(_FORBIDDEN) + r")\b", re.IGNORECASE)

# Dangerous functions / catalog probes.
_DANGEROUS_FN = [
    "PG_SLEEP", "PG_TERMINATE_BACKEND", "PG_CANCEL_BACKEND",
    "DBLINK", "PG_READ_FILE", "PG_LS_DIR", "LO_IMPORT", "LO_EXPORT",
    "PG_LARGEOBJECT", "SET_CONFIG", "CURRENT_SETTING",
]
_DANGEROUS_FN_RE = re.compile(r"\b(" + "|".join(_DANGEROUS_FN) + r")\s*\(", re.IGNORECASE)

# Comment markers — strip before validation so commented-out forbidden words
# don't trigger false positives (and so commented-out safe words don't sneak
# forbidden ones past us inside `/* DROP TABLE */`).
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

# Multiple-statement separator.
_SEMI_AFTER_STMT_RE = re.compile(r";\s*\S")


@dataclass
class GuardResult:
    ok: bool
    sanitized_sql: str
    reason: str = ""


def guard(
    sql: str,
    *,
    allowed_schema: str,
    banned_columns: list[str] | None = None,
) -> GuardResult:
    if not sql or not sql.strip():
        return GuardResult(False, "", "empty SQL")

    # 1. Strip comments — both for safety and to prevent comment-hiding attacks.
    s = _BLOCK_COMMENT_RE.sub(" ", sql)
    s = _LINE_COMMENT_RE.sub("", s)
    s = s.strip().rstrip(";").strip()

    if not s:
        return GuardResult(False, sql, "SQL was empty after stripping comments")

    # 2. Top-level must be SELECT or WITH.
    if not _ALLOWED_PREFIX_RE.match(s):
        return GuardResult(False, sql, f"only SELECT/WITH allowed, got: {s[:60]!r}")

    # 3. Multiple statements rejected.
    if _SEMI_AFTER_STMT_RE.search(s):
        return GuardResult(False, sql, "multiple statements not allowed")

    # 4. Forbidden keywords (DDL/DML/transaction control).
    m = _FORBIDDEN_RE.search(s)
    if m:
        return GuardResult(False, sql, f"forbidden keyword: {m.group(1)}")

    # 5. Dangerous functions.
    m = _DANGEROUS_FN_RE.search(s)
    if m:
        return GuardResult(False, sql, f"dangerous function: {m.group(1)}()")

    # 6. Schema-qualified references — block known-dangerous schemas only.
    #
    # `word.word` patterns in SQL are ambiguous (`schema.table` vs
    # `alias.column` vs `cte.column` vs `function_namespace.fn`). Trying to
    # tell aliases apart from schema refs by parsing SQL grammar with regex
    # is a rabbit hole. Instead: block prefixes that we KNOW are dangerous
    # (real schemas in this cluster that would leak raw source data or PG
    # internals), and let everything else through. The DB-level read-only
    # role + the LIMIT cap make false-permissive here safe.
    BLOCKED_SCHEMA_PREFIXES = {
        "public", "pg_catalog", "pg_toast", "information_schema",
        "reports", "reports_local",  # source-data schemas
        "mart", "kg", "kg_pii", "stg", "raw",  # magicbus-kg internal schemas
    }
    refs = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\.[A-Za-z_]", s)
    for ref in refs:
        rl = ref.lower()
        if rl in BLOCKED_SCHEMA_PREFIXES and rl != allowed_schema.lower():
            return GuardResult(False, sql, f"reference to forbidden schema: {ref}")

    # 7. PII column names — bare or qualified.
    for col in banned_columns or []:
        # Match the column name as a whole identifier.
        if re.search(rf"\b{re.escape(col)}\b", s, re.IGNORECASE):
            return GuardResult(False, sql, f"references PII column: {col}")

    # 8. Sanity: must contain at least one reference to allowed_schema.
    if allowed_schema.lower() not in s.lower():
        return GuardResult(False, sql,
                           f"no reference to {allowed_schema} — refusing to run a context-free query")

    return GuardResult(True, s)
