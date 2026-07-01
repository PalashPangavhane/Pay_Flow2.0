"""Serialize payflow's dataclasses + numpy arrays to JSON-safe dicts.

The ARGUS/GNN functions return rich Python objects (dataclasses, numpy
arrays, defaultdicts). FastAPI's default JSON encoder can't handle numpy
dtypes or non-serializable nested types, so each endpoint passes its result
through a serializer here that yields plain dict/list/float/int/str/bool.

One design rule: serializers never ALTER data, only RESHAPE it for JSON. The
numbers the UI shows are exactly what the deterministic engine computed.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from ..argus.documents.behavior import ObservedBehavior
from ..argus.documents.kyc_generator import CustomerProfile
from ..argus.reasoning.mismatch import MismatchReport
from ..argus.reasoning.sar_report import EvidenceContext
from ..argus.retrieval.subgraph import Subgraph


def _clean(value: Any) -> Any:
    """Recursively coerce numpy / sets / tuples into JSON-native types."""
    if isinstance(value, np.generic):
        # numpy scalar -> Python scalar
        return value.item()
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, set):
        return sorted(_clean(v) for v in value)
    if isinstance(value, frozenset):
        return sorted(_clean(v) for v in value)
    return value


def profile_to_dict(p: CustomerProfile) -> dict:
    return _clean(asdict(p))


def behavior_to_dict(b: ObservedBehavior | None) -> dict | None:
    return _clean(asdict(b)) if b is not None else None


def mismatch_to_dict(m: MismatchReport) -> dict:
    m.finalize()
    return {
        "account_id": m.account_id,
        "suspicion_score": round(float(m.suspicion_score), 1),
        "risk_band": m.risk_band,
        "findings": [
            {
                "rule": f.rule,
                "severity": f.severity,
                "score": float(f.score),
                "reason": f.reason,
            }
            for f in sorted(m.findings, key=lambda x: -x.score)
        ],
    }


def subgraph_to_dict(s: Subgraph, max_edges: int = 200) -> dict:
    """Fund-flow subgraph shaped for the force-directed graph viz:

        nodes: [{id, inflow, outflow, is_focal}]
        links: [{source, target, amount, channel, is_fraud}]

    Edges are capped at max_edges to keep the graph renderable on hubs."""
    nodes = []
    for nid in s.nodes:
        nodes.append({
            "id": int(nid),
            "inflow": int(s.inflow.get(nid, 0)),
            "outflow": int(s.outflow.get(nid, 0)),
            "is_focal": int(nid) == s.focal_account_id,
        })
    links = []
    for (src, dst, amt, channel, is_fraud, _ts) in s.edges[:max_edges]:
        links.append({
            "source": int(src), "target": int(dst),
            "amount": int(amt), "channel": str(channel),
            "is_fraud": bool(is_fraud),
        })
    return {
        "focal_account_id": int(s.focal_account_id),
        "nodes": nodes,
        "links": links,
        "total_edges": len(s.edges),
        "truncated": len(s.edges) > max_edges,
    }


def evidence_to_dict(ctx: EvidenceContext, *, include_subgraph: bool = True) -> dict:
    """Full evidence package for the investigation page."""
    out = {
        "profile": profile_to_dict(ctx.profile),
        "behavior": behavior_to_dict(ctx.behavior),
        "mismatch": mismatch_to_dict(ctx.mismatch),
        "suspicion_score": round(float(ctx.mismatch.suspicion_score), 1),
        "risk_band": ctx.mismatch.risk_band,
    }
    if include_subgraph:
        out["subgraph"] = subgraph_to_dict(ctx.subgraph)
    return out


def metrics_to_dict(metrics) -> dict:
    """A gnn.evaluate.Metrics -> dict for the model card.

    Handles both a live Metrics dataclass AND an already-serialized dict
    (checkpoints store metrics via asdict(), so the overview endpoint may
    receive dicts when loading from a checkpoint)."""
    if isinstance(metrics, dict):
        # Already serialized (from a checkpoint) — just round floats + clean.
        return {
            "split": metrics.get("split"),
            "pr_auc": round(float(metrics.get("pr_auc", 0)), 4),
            "roc_auc": round(float(metrics.get("roc_auc", 0)), 4),
            "precision_at_100": round(float(metrics.get("precision_at_100", 0)), 4),
            "precision_at_1000": round(float(metrics.get("precision_at_1000", 0)), 4),
            "recall": round(float(metrics.get("recall", 0)), 4),
            "precision": round(float(metrics.get("precision", 0)), 4),
            "n_fraud": int(metrics.get("n_fraud", 0)),
            "n_total": int(metrics.get("n_total", 0)),
            "per_pattern_recall": {
                k: round(float(v), 4)
                for k, v in (metrics.get("per_pattern_recall") or {}).items()
            },
        }
    return {
        "split": metrics.split,
        "pr_auc": round(float(metrics.pr_auc), 4),
        "roc_auc": round(float(metrics.roc_auc), 4),
        "precision_at_100": round(float(metrics.precision_at_100), 4),
        "precision_at_1000": round(float(metrics.precision_at_1000), 4),
        "recall": round(float(metrics.recall), 4),
        "precision": round(float(metrics.precision), 4),
        "n_fraud": int(metrics.n_fraud),
        "n_total": int(metrics.n_total),
        "per_pattern_recall": {
            k: round(float(v), 4) for k, v in metrics.per_pattern_recall.items()
        },
    }
