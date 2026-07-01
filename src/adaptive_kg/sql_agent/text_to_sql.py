"""Question + schema_doc -> single SELECT.

Prompt strategy: the schema_doc handles all the "what's available." The user
prompt is just the question. We constrain output to a fenced ```sql block so
parsing is deterministic.

If the LLM ignores the constraint and emits prose, we still attempt to
extract a SQL-shaped string. If that fails, return None and let the caller
fall back to RAG.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from adaptive_kg.llm.client import LLMClient, LLMError


TTSQL_SYSTEM = """/no_think
You are a senior SQL writer for a Postgres analytics warehouse.

Hard rules:
- Output ONLY ONE SQL statement inside a ```sql fenced block. No prose outside.
- Use ONLY tables and columns shown in the schema below.
- NEVER invent column names. If you can't find what you need, return:
    ```sql
    -- INSUFFICIENT_SCHEMA: <one-line reason>
    ```
- READ-ONLY: only SELECT or WITH ... SELECT. No INSERT/UPDATE/DELETE/DDL.
- Add LIMIT 1000 if your query could return many rows. Single-row aggregates don't need LIMIT.
- For aggregations use GROUP BY explicitly. Always alias aggregate columns.
- Use ILIKE for case-insensitive name matching.
- For date ranges, use CURRENT_DATE - INTERVAL '<N> days' etc.
- JOIN through `edge_*` tables — they're pre-computed relationships.
- NEVER select PII columns (listed at the end of the schema).
"""


TTSQL_USER = """\
{schema_doc}

User question: {question}

Write the SQL.
"""


_SQL_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_INSUFFICIENT_RE = re.compile(r"INSUFFICIENT_SCHEMA\s*:?\s*(.*)", re.IGNORECASE)


@dataclass
class TTSQLResult:
    ok: bool
    sql: str
    reason: str = ""
    raw_response: str = ""


def text_to_sql(question: str, schema_doc: str, llm: LLMClient) -> TTSQLResult:
    try:
        resp = llm.chat(
            system=TTSQL_SYSTEM,
            user=TTSQL_USER.format(schema_doc=schema_doc, question=question),
            # Keep enough completion room for schema-grounded SQL generation.
            max_tokens=24000,
            temperature=0.1,
        )
    except LLMError as e:
        return TTSQLResult(ok=False, sql="", reason=f"LLM error: {e}", raw_response="")

    raw = resp.content
    m = _SQL_FENCE_RE.search(raw)
    sql = (m.group(1) if m else raw).strip().rstrip(";").strip()

    # Did the LLM punt with INSUFFICIENT_SCHEMA?
    ins = _INSUFFICIENT_RE.search(sql)
    if ins:
        return TTSQLResult(ok=False, sql="", reason=f"insufficient schema: {ins.group(1).strip()}", raw_response=raw)

    if not sql:
        return TTSQLResult(ok=False, sql="", reason="empty SQL from LLM", raw_response=raw)

    return TTSQLResult(ok=True, sql=sql, raw_response=raw)
