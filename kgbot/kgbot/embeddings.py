"""Query-side embedding client for vector/hybrid card search.

Talks to a BGE-M3 embedder over Ollama's native /api/embed (the model the
adaptive-kg build uses to embed cards — same model both sides, so the vectors
live in one space). Everything here FAILS SOFT: any error returns None and the
caller falls back to lexical search, so card search never breaks because the
embedder is down or a KG hasn't been embedded yet.

Config (env overrides, sensible Ollama defaults):
  KGBOT_EMBEDDINGS_URL    default http://127.0.0.1:11434
  KGBOT_EMBEDDINGS_MODEL  default bge-m3
"""
from __future__ import annotations

import json
import os
import urllib.request

EMBED_DIM = 1024                      # bge-m3
_MAXCHARS = 4000

def _url() -> str:
    return os.environ.get("KGBOT_EMBEDDINGS_URL", "http://127.0.0.1:11434").rstrip("/")

def _model() -> str:
    return os.environ.get("KGBOT_EMBEDDINGS_MODEL", "bge-m3")


def prep(text: str) -> str:
    """Substitute the ••• PII mask for a real token. bge-m3 emits NaN embeddings
    on some masked-gap texts (which then 500 on the Ollama side); a word is also
    a better 'this is redacted' signal than an empty gap. Same rule the build
    side uses, so query and card text are normalized identically."""
    return ((text or " ").replace("•••", "[redacted]").replace("•", "") or " ")[:_MAXCHARS]


def embed_query(text: str) -> list[float] | None:
    """Embed a single query string. Returns the vector, or None on any failure
    (caller must fall back to lexical)."""
    try:
        req = urllib.request.Request(
            _url() + "/api/embed",
            data=json.dumps({"model": _model(), "input": prep(text)}).encode(),
            headers={"Content-Type": "application/json"})
        embs = json.loads(urllib.request.urlopen(req, timeout=30).read()).get("embeddings")
        if embs and isinstance(embs[0], list):
            return embs[0]
    except Exception:
        pass
    return None


def embed_texts(texts: list[str]) -> list[list[float] | None]:
    """Embed several texts (per-item, so one NaN row can't lose the batch).
    Used for the one-time entity-vector build (~38 dossiers). Aligned output;
    None for any text that failed."""
    return [embed_query(t) for t in texts]


def vec_literal(v: list[float]) -> str:
    """pgvector text literal: '[0.1,0.2,...]' for parameter binding + ::vector cast."""
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"
