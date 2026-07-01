"""Turn SQL result rows into an NL answer the user actually reads.

We don't show raw rows. We hand them to the LLM along with the question and
the executed SQL, with a strict "use only the row values" instruction. The
LLM does the prose synthesis. We also cap the rows we hand it (don't drown
the model in 1000-row dumps).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from adaptive_kg.llm.client import LLMClient, LLMError


FORMATTER_SYSTEM = """\
You are translating a SQL query result into a clear, concise NL answer for
the user. The answer is the ONLY thing they will read.

Hard rules:
- Use ONLY the values in the rows shown. NEVER invent numbers, names, or dates.
- Be concise. One short paragraph by default.
- Use a Markdown table only if the user asked for a list, dashboard, or
  comparison; otherwise prose.
- If 0 rows: say so plainly ("No matching records.") and don't speculate.
- If results look truncated (a `truncated: true` flag), mention that some
  rows were cut off.
- Never reveal PII (full names, emails, phones, DOBs, gov IDs). If a row
  contains those, refer to the entity by its uid / source_pk instead.
- Round numbers reasonably (1 decimal for percentages, 0 decimal for counts).
"""


FORMATTER_USER = """\
User question: {question}

SQL executed:
```sql
{sql}
```

Result: {n_rows} rows returned (truncated={truncated}).
Columns: {cols}
Rows (showing first {n_shown}):
```json
{rows_json}
```

Answer the user."""


@dataclass
class FormatResult:
    answer: str
    raw_response: str = ""


def format_answer(
    *,
    question: str,
    sql: str,
    columns: list[str],
    rows: list[tuple],
    truncated: bool,
    llm: LLMClient,
    max_rows_to_show: int = 30,
) -> FormatResult:
    n_total = len(rows)
    sample = rows[:max_rows_to_show]
    sample_dicts = [dict(zip(columns, _row_to_jsonable(r))) for r in sample]
    try:
        resp = llm.chat(
            system=FORMATTER_SYSTEM,
            user=FORMATTER_USER.format(
                question=question,
                sql=sql,
                n_rows=n_total,
                truncated=truncated,
                cols=columns,
                n_shown=len(sample),
                rows_json=json.dumps(sample_dicts, indent=2, default=str),
            ),
            max_tokens=2000,
            temperature=0.2,
        )
    except LLMError as e:
        return FormatResult(answer=f"(formatter failed: {e})", raw_response="")
    return FormatResult(answer=resp.content, raw_response=resp.content)


def _row_to_jsonable(row: tuple) -> list:
    out = []
    for v in row:
        if isinstance(v, (bytes, bytearray, memoryview)):
            out.append(f"<bytes len={len(bytes(v))}>")
        else:
            out.append(v)
    return out
