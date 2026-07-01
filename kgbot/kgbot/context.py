"""Relevant-table selection for text-to-SQL context.

When a database has more tables than fit comfortably in the prompt, inlining the
whole schema (a) bloats the context window and (b) distracts the model into
joining irrelevant tables. select_schema() keeps only the handful of entity
tables relevant to the question — plus the edge tables that connect them, so
joins still work — and drops the rest.

v1 is a dependency-free LEXICAL scorer (token overlap between the question and
each table's name + columns). It's always available and is plenty for the modest
schemas we have today. For very large / sprawling schemas, swap in cosine over
table-card embeddings from a local /v1/embeddings endpoint: implement
score_fn(question, table, cols) -> float and pass it through; the select_schema()
interface does not change. (See EMBEDDING_HOOK below.)
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z][a-z0-9]+")
_STOP = {
    "the", "and", "for", "how", "many", "what", "which", "are", "is", "of", "in",
    "on", "by", "to", "a", "an", "me", "tell", "about", "show", "list", "count",
    "number", "total", "do", "you", "have", "with", "per", "each", "all", "give",
    "there", "their", "name", "names", "data",
}


def _tokens(s: str) -> set:
    return set(_TOKEN.findall((s or "").lower()))


def _base_name(table: str) -> str:
    for pre in ("entity_", "edge_"):
        if table.startswith(pre):
            return table[len(pre):]
    return table


def _table_tokens(table: str, cols) -> set:
    toks = _tokens(_base_name(table).replace("_", " "))
    for c in cols or []:
        toks |= _tokens(str(c).replace("_", " "))
    return toks


def score_table(qtokens: set, table: str, cols) -> int:
    """Lexical relevance. Column overlap + a strong bonus when the question names
    the table itself (e.g. 'how many CENTRES' -> entity_centre)."""
    overlap = len(qtokens & _table_tokens(table, cols))
    name_hit = 2 if (_tokens(_base_name(table).replace("_", " ")) & qtokens) else 0
    # singular/plural: 'centres' in question vs 'centre' table
    sing = {t.rstrip("s") for t in qtokens}
    name_hit = max(name_hit, 2 if (sing & {t.rstrip("s") for t in _tokens(_base_name(table).replace("_", " "))}) else 0)
    return overlap + name_hit


# EMBEDDING_HOOK: pass score_fn=lambda q, t, cols: cosine(embed(q), embed(card(t,cols)))
def select_schema(catalog: dict, question: str, k: int = 12, score_fn=None) -> dict:
    """Subset of {table: cols} keeping the k most relevant ENTITY tables plus the
    edges connecting two kept entities. Self-bypasses (returns the full catalog)
    when there are already <= k entity tables, so it's safe to call always."""
    ents = {t: c for t, c in catalog.items() if t.startswith("entity_")}
    edges = {t: c for t, c in catalog.items() if t.startswith("edge_")}
    other = {t: c for t, c in catalog.items()
             if not t.startswith("entity_") and not t.startswith("edge_")}

    if len(ents) <= k or not question:
        return catalog

    q = _tokens(question) - _STOP
    if not q:
        return catalog
    scorer = score_fn or (lambda question_, t, cols: score_table(q, t, cols))
    ranked = sorted(((scorer(question, t, c), t) for t, c in ents.items()), reverse=True)
    # SAFETY: only keep tables with POSITIVE signal. Never pad with zero-scored
    # tables — an arbitrary subset could hide the very table the query needs and
    # silently break text-to-SQL. If nothing matches (e.g. vocab divergence like
    # 'centre' vs 'center'), trim NOTHING and inline the whole schema. This is
    # also why the embeddings upgrade matters for sprawling, divergent schemas.
    keep_ent = {t for s, t in ranked if s > 0}
    if not keep_ent:
        return catalog
    keep_ent = {t for s, t in ranked[:k] if s > 0}
    keep_names = {_base_name(t) for t in keep_ent}

    kept_edges = {}
    for e, cols in edges.items():
        body = _base_name(e)
        frm = any(body.startswith(n + "_") for n in keep_names)
        to = any(body.endswith("_" + n) for n in keep_names)
        if frm and to:
            kept_edges[e] = cols

    out = {t: catalog[t] for t in keep_ent}
    out.update(kept_edges)
    out.update(other)        # non entity/edge helper tables are always kept
    return out
