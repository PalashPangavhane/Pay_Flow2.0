"""Per-entity vectors for SEMANTIC schema scoping.

One vector per entity (embedded from name + description + dossier) — ~38 per KG
= ~152 KB, vs the tens of GB row-level card embedding would cost. Used by
scope_schema_doc to rank entities by cosine instead of lexical token overlap.

Cached on disk keyed by a hash of the entity texts, so the embedding cost (a few
dozen calls, ~seconds) is paid ONCE per dossier-version, then loaded instantly
on every later turn / process restart. Returns {} if the embedder is unavailable
— the scoper then falls back to lexical, so this is never worse than before.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from kgbot.embeddings import embed_texts

_CACHE_DIR = Path(os.environ.get(
    "KGBOT_CACHE_DIR", str(Path.home() / ".cache" / "kgbot" / "entity_vec")))
_MEM: dict[str, dict] = {}


def _key(db: str, entity_texts: dict[str, str]) -> str:
    h = hashlib.sha1()
    h.update(db.encode())
    for name in sorted(entity_texts):
        h.update(b"\0"); h.update(name.encode()); h.update(b"="); h.update(entity_texts[name].encode())
    return h.hexdigest()[:16]


def entity_vectors_for(db: str, entity_texts: dict[str, str]) -> dict[str, list[float]]:
    """{entity_name: "name. description. dossier"} → {entity_name: vector}.
    Mem + disk cached by content hash. {} when the embedder is down."""
    if not entity_texts:
        return {}
    key = _key(db, entity_texts)
    if key in _MEM:
        return _MEM[key]
    cache_file = _CACHE_DIR / f"{db}-{key}.json"
    if cache_file.exists():
        try:
            v = json.loads(cache_file.read_text())
            _MEM[key] = v
            return v
        except Exception:
            pass

    names = list(entity_texts)
    vecs_raw = embed_texts([entity_texts[n] for n in names])
    vecs = {n: v for n, v in zip(names, vecs_raw) if v}
    if not vecs:                      # embedder unreachable → caller uses lexical
        return {}
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(vecs))
    except Exception:
        pass
    _MEM[key] = vecs
    return vecs
