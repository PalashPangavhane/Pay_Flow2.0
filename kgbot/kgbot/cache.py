"""Tier + watermark-keyed turn cache (in-process, stdlib only).

Memoizes the EXPENSIVE part of a turn — the LLM classify + text-to-SQL + the
guarded gateway round-trip — keyed by (db, tier, watermark, normalized question).
Two invariants make it sound, not just fast:

  * **tier is in the key** — a tier-0 user can NEVER be served a tier-2 user's
    cached rows (they have different banned columns / k-anon). Different tier =
    different key = different entry.
  * **watermark is in the key** — when adaptive-kg rebuilds the graph, the build
    timestamp changes, so every stale entry is orphaned automatically. The TTL is
    only a backstop for DBs that don't expose a freshness watermark.

We cache the *output of already-guarded calls*; the cache never bypasses the
gateway, and a refusal is never cached as a success. Follow-up turns (whose
answer depends on session memory) are not cached — that decision lives in the
pipeline, which only calls us for self-contained turns.

Single box, single process → an OrderedDict LRU is the right tool. Swap in Redis
only when you run multiple workers; the get/put interface stays identical.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass

_WS = re.compile(r"\s+")


def normalize(question: str) -> str:
    """Lowercase, collapse whitespace, drop trailing punctuation so trivially
    different phrasings of the same question share a cache entry."""
    q = _WS.sub(" ", (question or "").strip().lower())
    return q.rstrip(" ?.!।")  # । = Devanagari danda (Hindi full stop)


@dataclass
class _Entry:
    value: object
    expires: float


class TurnCache:
    """LRU + TTL cache of whole answers. `value` is opaque (the pipeline stores
    its Answer dataclass). Cacheability (no refusals, no follow-ups) is decided
    by the caller before put()."""

    def __init__(self, *, enabled: bool = True, max_entries: int = 512, ttl: float = 900.0):
        self.enabled = enabled
        self.max_entries = max(1, int(max_entries))
        self.ttl = float(ttl)
        self._d: "OrderedDict[str, _Entry]" = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(db: str, tier: int, watermark: str, question: str) -> str:
        raw = f"{db}\x00{int(tier)}\x00{watermark or ''}\x00{normalize(question)}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, key: str):
        if not self.enabled:
            return None
        e = self._d.get(key)
        if e is None:
            self.misses += 1
            return None
        if e.expires < time.monotonic():     # expired → evict + miss
            self._d.pop(key, None)
            self.misses += 1
            return None
        self._d.move_to_end(key)              # LRU: mark most-recently-used
        self.hits += 1
        return e.value

    def put(self, key: str, value) -> None:
        if not self.enabled:
            return
        self._d[key] = _Entry(value=value, expires=time.monotonic() + self.ttl)
        self._d.move_to_end(key)
        while len(self._d) > self.max_entries:
            self._d.popitem(last=False)       # evict least-recently-used

    def clear(self) -> None:
        self._d.clear()

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "size": len(self._d),
            "max": self.max_entries,
            "ttl_s": int(self.ttl),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
        }


# ── L2: persistent, memory-mapped warm tier (HelixDB/LMDB-inspired) ──────────
class MmapDiskCache:
    """Persistent warm tier: a single SQLite file opened with a memory-map
    (`PRAGMA mmap_size`) so reads come straight from mapped pages — the same
    spirit as LMDB (the store HelixDB v1 used): the OS keeps hot pages in RAM,
    the whole cache is durable on disk, and it is shared across processes/restarts.

    Survives restarts (so this is the 'overall' tier), bounded by TTL + an LRU
    cap (evict least-recently-accessed). Wall-clock TTL (not monotonic) because it
    must outlive the process. `serialize`/`deserialize` map the opaque value
    to/from a TEXT blob — the caller (which knows the Answer type) supplies them."""

    def __init__(self, path, *, max_entries: int = 20000, ttl: float = 86400.0,
                 mmap_mb: int = 256, serialize=None, deserialize=None):
        import json as _json
        import os
        import sqlite3
        self.path = str(path)
        self.max_entries = max(1, int(max_entries))
        self.ttl = float(ttl)
        self._ser = serialize or (lambda v: _json.dumps(v))
        self._deser = deserialize or (lambda s: _json.loads(s))
        self.hits = 0
        self.misses = 0
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._c = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._c.execute("PRAGMA journal_mode=WAL")          # concurrent readers + a writer
        self._c.execute("PRAGMA synchronous=NORMAL")
        self._c.execute(f"PRAGMA mmap_size={int(mmap_mb) * 1024 * 1024}")  # memory-map (LMDB-like)
        self._c.execute("PRAGMA busy_timeout=2000")
        self._c.execute("CREATE TABLE IF NOT EXISTS cache("
                        "key TEXT PRIMARY KEY, value TEXT, expires REAL, accessed REAL)")

    def get(self, key: str):
        import time as _t
        now = _t.time()
        row = self._c.execute("SELECT value, expires FROM cache WHERE key=?", (key,)).fetchone()
        if row is None or row[1] < now:
            if row is not None:
                self._c.execute("DELETE FROM cache WHERE key=?", (key,))   # expired → evict
            self.misses += 1
            return None
        self._c.execute("UPDATE cache SET accessed=? WHERE key=?", (now, key))  # LRU touch
        self.hits += 1
        try:
            return self._deser(row[0])
        except Exception:
            return None

    def put(self, key: str, value) -> None:
        import time as _t
        now = _t.time()
        try:
            blob = self._ser(value)
        except Exception:
            return       # unserializable → just skip the warm tier (L1 still has it)
        self._c.execute("INSERT OR REPLACE INTO cache(key,value,expires,accessed) "
                        "VALUES(?,?,?,?)", (key, blob, now + self.ttl, now))
        self._c.execute("DELETE FROM cache WHERE expires < ?", (now,))        # prune expired
        n = self._c.execute("SELECT count(*) FROM cache").fetchone()[0]
        if n > self.max_entries:                                              # LRU cap
            self._c.execute("DELETE FROM cache WHERE key IN "
                            "(SELECT key FROM cache ORDER BY accessed ASC LIMIT ?)",
                            (n - self.max_entries,))

    def size(self) -> int:
        return self._c.execute("SELECT count(*) FROM cache").fetchone()[0]

    def clear(self) -> None:
        self._c.execute("DELETE FROM cache")


class TieredCache:
    """Two-tier result cache (HelixDB/LMDB-inspired): a HOT in-memory LRU (L1,
    hits ~free) backed by a WARM persistent memory-mapped store (L2, durable +
    cross-process). get checks L1 → L2, PROMOTING an L2 hit back into L1; put
    writes both. Drop-in for TurnCache — same key/get/put/clear/stats — so the
    orchestrator is unchanged. L2 makes the cache 'overall' (survives restarts);
    L1 keeps the common case fast."""

    def __init__(self, *, enabled: bool, l1: "TurnCache", l2: "MmapDiskCache"):
        self.enabled = enabled
        self.l1 = l1
        self.l2 = l2

    key = staticmethod(TurnCache.key)        # identical (db, tier, watermark, question) key

    def get(self, key: str):
        if not self.enabled:
            return None
        v = self.l1.get(key)
        if v is not None:
            return v                          # L1 hot hit
        v = self.l2.get(key)
        if v is not None:
            self.l1.put(key, v)               # warm → hot promotion
        return v

    def put(self, key: str, value) -> None:
        if not self.enabled:
            return
        self.l1.put(key, value)
        self.l2.put(key, value)

    def clear(self) -> None:
        self.l1.clear()
        self.l2.clear()

    def stats(self) -> dict:
        s = self.l1.stats()
        s.update({
            "tier": "L1(mem)+L2(disk)",
            "l1_size": s["size"],
            "l2_size": self.l2.size(),
            "l1_hits": self.l1.hits,
            "l2_hits": self.l2.hits,
            "l2_misses": self.l2.misses,
        })
        return s
