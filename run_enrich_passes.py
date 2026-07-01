"""One-off: add dossiers (pass 8) + graph_paths (pass 9) to an EXISTING
ontology.yaml WITHOUT re-running passes 1-7.

Why not full `akg propose`: passes 4 (naming_normalize) and 7 (repair) have
no checkpoint guard and re-call the LLM nondeterministically — they could
rename entities, which would desync ontology.yaml from the ALREADY-materialized
KG tables (gen.sql / live Postgres). This loads the finalized ontology verbatim
and runs only the two new enrichment passes, so entities/edges stay identical
and only `dossier` + `graph_paths` are added.

Usage: python run_enrich_passes.py <db_name>
"""
import json
import shutil
import sys
from pathlib import Path

from adaptive_kg.config import load as load_config
from adaptive_kg.llm.client import LLMClient
from adaptive_kg.ontology.schema import load as load_ont, save as save_ont
from adaptive_kg.ontology.multipass import (
    PassState, pass8_dossier_gen, pass9_graph_paths,
)

name = sys.argv[1] if len(sys.argv) > 1 else "magicbus_v72"
_, cfg = load_config()
ont_dir = cfg.paths.ontologies / name
ont_path = ont_dir / "ontology.yaml"
profile_path = ont_dir / "profile.json"

print(f"[enrich] db={name}")
print(f"[enrich] ontology={ont_path}")

# Backup before touching anything
backup = ont_dir / "ontology.before_enrich.yaml"
shutil.copy2(ont_path, backup)
print(f"[enrich] backed up -> {backup}")

ont = load_ont(ont_path)
profile_doc = json.loads(profile_path.read_text())
print(f"[enrich] loaded {len(ont.entities)} entities, {len(ont.edges)} edges")

state = PassState(
    profile=profile_doc,
    mission=ont.mission,
    entities=list(ont.entities),
    edges=list(ont.edges),
)

# pass 9 first (deterministic, instant) then pass 8 (LLM, slow)
print("[enrich] pass9_graph_paths (deterministic BFS) ...")
pass9_graph_paths(state, None, cfg, name)
print(f"[enrich]   -> {len(state.graph_paths)} graph paths")

print("[enrich] pass8_dossier_gen (Nemotron/SGLang, batched) ...")
llm = LLMClient(cfg, stage="dossier_gen", fallback_stage="ingest")
pass8_dossier_gen(state, llm, cfg, name)
n_dossiers = sum(1 for e in state.entities if e.dossier)
print(f"[enrich]   -> {n_dossiers}/{len(state.entities)} entities got a dossier")

# Sanity: entity + edge counts MUST be unchanged
assert len(state.entities) == len(ont.entities), "entity count changed!"
assert len(state.edges) == len(ont.edges), "edge count changed!"

save_ont(state.ontology(), ont_path)
print(f"[enrich] wrote {ont_path}")

if state.errors:
    print(f"[enrich] {len(state.errors)} non-fatal errors:")
    for e in state.errors[:8]:
        print(f"   - {e[:160]}")
print("[enrich] DONE")
