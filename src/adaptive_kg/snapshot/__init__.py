"""`akg snapshot <name>` — bring any registered source DB into a local Postgres
mirror so the rest of the pipeline (discover/propose/materialize/chat) — which
is Postgres-only by design — can run against it.

Design:
  - Pipeline is intentionally Postgres-only on both ends.
  - This module is the ONLY thing that knows about non-Postgres source types.
  - Each supported source type is a small adapter file (mysql.py, postgres.py, ...).
  - The adapter copies all base tables into a local DB named `<name>_local` and
    runs ANALYZE so the profiler's `pg_stats.null_frac` path works.
  - After snapshot, the registry's `dsn` field is rewritten to point at the
    local mirror. The original source DSN is saved alongside so re-snapshotting
    is straightforward.

Adding a new source type:
  1. Drop a `snapshot/<scheme>.py` with a `snapshot(source_dsn, target_pg_dsn) -> dict` function
  2. Register it in `_ADAPTERS` below
  3. Done. CLI auto-routes based on DSN scheme.
"""

from __future__ import annotations

import urllib.parse
from typing import Callable, Any


def _scheme(dsn: str) -> str:
    return urllib.parse.urlparse(dsn).scheme.lower()


def _adapters() -> dict[str, Callable[..., dict[str, Any]]]:
    # Lazy imports so a missing client (e.g. pymysql) doesn't break the package.
    from adaptive_kg.snapshot import mysql, postgres
    return {
        "mysql":      mysql.snapshot,
        "mysql+pymysql": mysql.snapshot,
        "postgresql": postgres.snapshot,
        "postgres":   postgres.snapshot,
    }


def snapshot(source_dsn: str, target_pg_dsn: str) -> dict[str, Any]:
    """Run the appropriate adapter based on the source DSN scheme."""
    sch = _scheme(source_dsn)
    adapters = _adapters()
    if sch not in adapters:
        raise ValueError(
            f"Unsupported source DSN scheme {sch!r}. "
            f"Supported: {sorted(adapters)}. "
            f"Add an adapter at src/adaptive_kg/snapshot/<scheme>.py to extend."
        )
    return adapters[sch](source_dsn=source_dsn, target_pg_dsn=target_pg_dsn)
