"""KG gap audit — source (profile.json) vs materialized (entity_* tables).

Answers, per entity column: did materialization DROP a column the source had
(fixable — add it back to the ontology/materializer) or does the SOURCE simply
not have it (genuine data limit)?

  SOURCE columns      ← adaptive-kg's profile.json (the `akg discover` snapshot)
  MATERIALIZED columns← the live KG's entity_* tables (via the guarded gateway)

Run:  KGBOT_KG_MODE=remote python3 kg_gap_audit.py mydb
"""
import json
import re
import sys
from pathlib import Path

from kgbot import config as c
from kgbot.endpoints.remote import build_endpoints
from kgbot.ontology_loader import _snake

DB = sys.argv[1] if len(sys.argv) > 1 else "mydb"
AKG = Path("/workspace/adaptive-kg/ontologies") / DB

# KG-added columns that legitimately don't exist in the source — never "dropped".
_KG_ADDED = {"uid", "label", "source_pk"}

# Columns worth flagging when dropped — these are the ones queries need.
_DATE_RE = re.compile(r"(_at$|_on$|date|time|day|week|month|year|freeze|expires|admitted|certified)", re.I)
def _category(col: str, fk) -> str:
    cl = col.lower()
    if fk or cl.endswith("_id"):
        return "FK/link"
    if _DATE_RE.search(cl):
        return "DATE"
    if any(k in cl for k in ("state", "city", "district", "pin", "area", "location", "address", "region")):
        return "GEO"
    if any(k in cl for k in ("name", "code", "title", "label", "status")):
        return "NAME/LABEL"
    return "other"


def main():
    cfg = c.load()
    ep = build_endpoints(cfg)
    catalog = ep.column_catalog(DB)                          # materialized entity_* cols

    profile = json.loads((AKG / "profile.json").read_text())
    src_by_table = {t["name"]: t for t in profile["tables"]}  # qualified name -> table

    import yaml
    ont = yaml.safe_load((AKG / "ontology.yaml").read_text())
    entities = ont["entities"]

    print(f"=== KG gap audit: {DB} ===")
    print(f"{len(entities)} entities · source={AKG/'profile.json'} · materialized=live KG\n")

    punch = []   # (entity, col, category) high-value drops materialization can fix
    for e in entities:
        name, src_table = e["name"], e.get("source_table", "")
        mat_tbl = f"entity_{_snake(name)}"
        mat_cols = set(catalog.get(mat_tbl, []))
        if not mat_cols:
            print(f"⚠ {name}: materialized table {mat_tbl} MISSING entirely")
            continue
        src = src_by_table.get(src_table)
        if not src:
            print(f"· {name}: source table {src_table!r} not in profile.json (skip)")
            continue
        src_cols = {col["name"]: col.get("fk") for col in src["columns"]}
        # dropped = in source, not materialized, not a KG-added col
        dropped = [(col, _category(col, fk)) for col, fk in src_cols.items()
                   if col not in mat_cols and col not in _KG_ADDED]
        if not dropped:
            continue
        flagged = [(col, cat) for col, cat in dropped if cat != "other"]
        print(f"{name}  (src {src_table} → {mat_tbl})")
        print(f"   materialized: {sorted(mat_cols - _KG_ADDED)}")
        if flagged:
            print(f"   DROPPED (high-value):")
            for col, cat in sorted(flagged, key=lambda x: x[1]):
                print(f"       [{cat:9}] {col}   ← source has it, KG dropped it (FIXABLE)")
                punch.append((name, col, cat))
        other = [col for col, cat in dropped if cat == "other"]
        if other:
            print(f"   dropped (low-value): {other}")
        print()

    print("=" * 60)
    print(f"PUNCH-LIST — {len(punch)} high-value columns the source HAS but the KG dropped:")
    by_cat = {}
    for ent, col, cat in punch:
        by_cat.setdefault(cat, []).append(f"{ent}.{col}")
    for cat in ("DATE", "GEO", "FK/link", "NAME/LABEL"):
        if by_cat.get(cat):
            print(f"  {cat}: {', '.join(by_cat[cat])}")
    print()
    print("Each of these is FIXABLE: add the column to the entity's column list in")
    print("the ontology/materializer and re-materialize. Columns NOT listed here are")
    print("either already materialized or genuinely absent from the source.")


if __name__ == "__main__":
    main()
