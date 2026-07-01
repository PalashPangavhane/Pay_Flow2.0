"""Code-glossary enrichment — decode coded column values (SR → South Region) so
the chatbot shows meaning, not bare codes, AND learns which columns mean the same
thing across tables.

WHY: profiling captures coded values but nothing decoded them, noticed that a
sibling column rolls up to them, or that the SAME codes appear under different
column names in different tables. Closing that semantic gap is a build-time job.

THE KEY IDEA (column + value similarity, not isolated decoding):
  Two columns that draw from the SAME value vocabulary are the SAME concept — even
  with different names in different tables. e.g. budget_vs_actual.region and
  item.region_fd are both {SR,NR,WR,ER,HO}. So we:
    1. read the real distinct values of every coded column (materialized tables),
    2. CLUSTER columns by value-overlap (Jaccard) into CONCEPTS,
    3. for each concept, find decode EVIDENCE wherever it lives — a co-occurring
       column with a finer vocabulary (item.region=states ↔ region_fd=codes) —
       even if that table is not where the concept was first seen,
    4. let the LLM decode the concept's codes FROM that evidence, with a confidence
       and the basis it used, DECLINING when there is none.

DESIGN — mirrors the PII "AI drafts, human owns the truth" split: detection +
clustering + evidence (steps 1-3) are automatic and fully grounded; decoding
(step 4) is an AI DRAFT an official reviews before kgbot trusts it. No signing —
a glossary is display wording, not an access-control boundary.
"""
from __future__ import annotations

import json
import re

import psycopg

from adaptive_kg.generate.sql_generator import _snake
from adaptive_kg.llm.client import LLMClient

_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]{0,11}$")


def _is_numeric(s: str) -> bool:
    return bool(re.fullmatch(r"-?\d+(\.\d+)?", s.strip()))


def _looks_coded(values: list[str]) -> bool:
    vals = [v.strip() for v in values if v and v.strip()]
    if len(vals) < 2 or len(vals) > 60:
        return False
    coded = sum(1 for v in vals if _CODE_RE.match(v) and not _is_numeric(v))
    return coded >= max(2, int(0.7 * len(vals)))


def _q(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def _entity_tables(ont) -> dict:
    """{entity_table_name: (Entity.name, source_table)} for materialized entities."""
    return {f"entity_{_snake(e.name)}": (e.name, e.source_table) for e in ont.entities}


def read_coded_columns(conn, schema: str, ont) -> dict:
    """STEP 1 (grounded): the real distinct value-set of every low-cardinality coded
    column in the MATERIALIZED entity tables — exactly what the chatbot can query.
    Returns {"Entity.column": {"table": entity_table, "values": set(...)}}."""
    conn.execute(f"SET search_path TO {_q(schema)}")
    ent = _entity_tables(ont)
    cols = conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema=%s AND data_type IN ('text','character varying','character') "
        "AND table_name LIKE 'entity_%%' ORDER BY 1,2", (schema,)).fetchall()
    out: dict = {}
    for tbl, col in cols:
        if tbl not in ent or col in ("uid", "label", "label_t1", "label_t2", "source_pk"):
            continue
        try:
            n = conn.execute(f"SELECT count(DISTINCT {_q(col)}) FROM {_q(tbl)}").fetchone()[0]
        except Exception:
            continue
        if not (2 <= (n or 0) <= 60):
            continue
        vals = [str(r[0]) for r in conn.execute(
            f"SELECT DISTINCT {_q(col)}::text FROM {_q(tbl)} "
            f"WHERE {_q(col)} IS NOT NULL AND {_q(col)}::text<>'' LIMIT 60").fetchall()]
        if _looks_coded(vals):
            out[f"{ent[tbl][0]}.{col}"] = {"table": tbl, "column": col, "values": set(vals)}
    return out


def _needs_decoding(vocabulary: list) -> bool:
    """Only OPAQUE codes need decoding. Values that are already readable words
    ('Active', 'Closed', 'Management Cost') are skipped — decoding them is noise and
    wastes LLM calls. Opaque = short tokens (<=4 chars) with no spaces (SR, NR, AP,
    region codes)."""
    vals = [str(v).strip() for v in vocabulary if str(v).strip()]
    if not vals:
        return False
    opaque = sum(1 for v in vals if len(v) <= 4 and " " not in v)
    return opaque >= max(2, int(0.7 * len(vals)))


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0


def cluster_concepts(coded: dict, thresh: float = 0.6) -> list[dict]:
    """STEP 2 (grounded): union-find over coded columns; two columns join the same
    CONCEPT when their value-sets overlap (Jaccard >= thresh). This is what makes
    budget_vs_actual.region == item.region_fd == expense.region one thing."""
    keys = list(coded)
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if _jaccard(coded[keys[i]]["values"], coded[keys[j]]["values"]) >= thresh:
                parent[find(keys[i])] = find(keys[j])

    groups: dict = {}
    for k in keys:
        groups.setdefault(find(k), []).append(k)
    concepts = []
    for members in groups.values():
        vocab = set().union(*(coded[m]["values"] for m in members))
        # concept id = most common column-name token among members
        toks = [m.split(".", 1)[1] for m in members]
        cid = max(set(toks), key=toks.count)
        concepts.append({"concept": cid, "members": sorted(members), "vocabulary": sorted(vocab)})
    return concepts


def gather_concept_evidence(conn, schema: str, concept: dict, coded: dict,
                            max_ctx: int = 12) -> dict:
    """STEP 3 (grounded): find the decode signal for a concept WHEREVER it lives.
    For each member column, look at OTHER coded columns in the SAME table that are
    NOT in this concept; if such a column co-occurs with the concept's codes it is a
    finer mapping (item.region=states ↔ region_fd=codes). Returns {code: {ctx_label:
    [values]}} merged across members — the evidence the decoder must cite."""
    conn.execute(f"SET search_path TO {_q(schema)}")
    member_cols = {m.split(".", 1)[1] for m in concept["members"]}
    ev: dict = {c: {} for c in concept["vocabulary"]}
    for m in concept["members"]:
        tbl = coded[m]["table"]; col = coded[m]["column"]
        # sibling coded columns in this table, excluding same-concept ones
        sibs = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_schema=%s "
            "AND table_name=%s AND data_type IN ('text','character varying','character')",
            (schema, tbl)).fetchall()
        for (sib,) in sibs:
            if sib == col or sib in member_cols or sib in ("uid", "label", "source_pk", "label_t1", "label_t2"):
                continue
            try:
                rows = conn.execute(
                    f"SELECT {_q(col)}::text, string_agg(DISTINCT {_q(sib)}::text, ', ') "
                    f"FROM {_q(tbl)} WHERE {_q(col)} IS NOT NULL AND {_q(sib)} IS NOT NULL "
                    f"GROUP BY 1").fetchall()
            except Exception:
                continue
            for code, agg in rows:
                if code in ev and agg:
                    vals = [x.strip() for x in agg.split(",") if x.strip()]
                    # only keep a sibling that is FINER (more values) — real signal
                    if 1 <= len(vals) <= 40:
                        ev[code].setdefault(f"{tbl}.{sib}", [])
                        for v in vals[:max_ctx]:
                            if v not in ev[code][f"{tbl}.{sib}"]:
                                ev[code][f"{tbl}.{sib}"].append(v)
    return ev


_SYSTEM = (
    "You decode CODED column values into human-readable labels for a business "
    "chatbot. For each concept you get its codes and, per code, the real values it "
    "co-occurs with elsewhere in the data (the evidence). Expand each code using "
    "that evidence plus standard conventions. CRITICAL: if a code has no reasonable "
    "basis, set its label to null — never invent. Output strict JSON only."
)

_USER = """\
Decode the coded CONCEPTS below. Each concept is one real-world dimension that may
appear under several column names. For EACH concept return {{"<code>": {{"label":
<full form or null>, "confidence": 0.0-1.0, "basis": <short reason citing evidence>}}}}.

{payload}

Output ONLY JSON: {{"<concept>": {{"<code>": {{"label":...,"confidence":...,"basis":...}}}}}}.
"""


def _parse_json(text: str):
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\n?|```$", "", t).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return {}
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return {}


def draft_concept_glossary(concepts: list[dict], evidence: dict, llm: LLMClient,
                           batch: int = 4) -> dict:
    """STEP 4 (AI DRAFT): decode each concept's codes from its evidence. Returns
    {"concept": {"columns":[...], "codes": {code: {label, confidence, basis}}}}.
    Declines (null) with no basis; keeps only labelled codes."""
    out: dict = {}
    decodable = [c for c in concepts if c["concept"] in evidence]
    for start in range(0, len(decodable), batch):
        chunk = decodable[start:start + batch]
        lines = []
        for c in chunk:
            lines.append(f"\n## concept '{c['concept']}'  (columns: {', '.join(c['members'])})")
            for code in c["vocabulary"]:
                ctx = evidence.get(c["concept"], {}).get(code, {})
                ctx_s = "; ".join(f"{k}=[{', '.join(v)}]" for k, v in ctx.items()) or "(no co-occurrence evidence)"
                lines.append(f"  - {code}: {ctx_s}")
        try:
            resp = llm.chat(system=_SYSTEM, user=_USER.format(payload="\n".join(lines)),
                            max_tokens=12000, temperature=0.0)
            parsed = _parse_json(resp.content or "")
        except Exception as e:
            out.setdefault("_errors", []).append(str(e)[:140]); continue
        for c in chunk:
            codes = parsed.get(c["concept"])
            if isinstance(codes, dict):
                kept = {k: v for k, v in codes.items() if isinstance(v, dict) and v.get("label")}
                if kept:
                    out[c["concept"]] = {"columns": c["members"], "codes": kept}
    return out


def build_glossary_draft(ont, profile: dict, dsn: str, schema: str,
                         llm: LLMClient, dbname: str | None = None) -> dict:
    """End-to-end DRAFT: read coded values → cluster into concepts by value-overlap
    → gather cross-column evidence → AI decode. A DRAFT for an official to review."""
    kw = {"dbname": dbname} if dbname else {}
    with psycopg.connect(dsn, connect_timeout=10, autocommit=True, **kw) as conn:
        coded = read_coded_columns(conn, schema, ont)
        if not coded:
            return {"glossary": {}, "concepts": [], "_note": "no coded columns detected"}
        concepts = cluster_concepts(coded)
        # Decode only OPAQUE-code concepts; readable-word concepts are kept in the
        # similarity map but not sent to the LLM (saves calls + avoids noise).
        to_decode = [c for c in concepts if _needs_decoding(c["vocabulary"])]
        evidence = {c["concept"]: gather_concept_evidence(conn, schema, c, coded)
                    for c in to_decode}
    glossary = draft_concept_glossary(to_decode, evidence, llm)
    return {
        "glossary": glossary,
        # the full column-similarity map — which columns share a value vocabulary
        # (same concept) across tables — is itself the insight, decoded or not.
        "concepts": [{"concept": c["concept"], "columns": c["members"],
                      "values": c["vocabulary"], "decoded": c["concept"] in glossary}
                     for c in concepts],
        "_note": "DRAFT — review/edit before trusting. Only opaque codes are decoded; "
                 "'concepts' lists every value-overlap group (column similarity).",
    }
