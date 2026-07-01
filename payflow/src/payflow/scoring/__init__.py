"""Risk scoring: load a trained GraphSAGE and score accounts.

The trained model produces, per account:
  - risk_score: P(fraud) in [0,1] — the headline number for the UI/ranking
  - embedding:  hidden-layer vector — for "find accounts that look like this one"
                (similarity search / clustering of risky behaviour)

Inductive property in action: scoring works on ANY account whose features +
neighbourhood can be computed, including accounts the model never saw in
training. That's the whole reason we chose GraphSAGE over GCN.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np


def load_checkpoint(path: str | Path):
    """Load a saved model + its config. Returns (model, model_cfg, metrics)."""
    import torch

    from payflow.gnn.model import GraphSAGE, SAGEConfig

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = SAGEConfig(**ckpt["model_cfg"])
    model = GraphSAGE(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, cfg, ckpt.get("final_metrics", {})


def score_graph(model, graph, *, device: str = "cpu") -> dict:
    """Score every account in a GraphData object. Returns per-account arrays.

    Output dict:
      account_ids : [n]    original account ids
      risk_score  : [n]    P(fraud), the model's confidence each is fraudulent
      embedding   : [n, h] hidden-layer embedding for similarity search
      predicted   : [n]    int 0/1, threshold-0.5 flag
    """
    import torch

    dev = torch.device(device)
    model = model.to(dev)
    x = torch.from_numpy(graph.x).to(dev)
    ei = torch.from_numpy(graph.edge_index).to(dev)

    with torch.no_grad():
        logits = model(x, ei)
        prob = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        emb = model.embed(x, ei).cpu().numpy()

    return {
        "account_ids": graph.account_ids,
        "risk_score": prob.astype(np.float32),
        "embedding": emb,
        "predicted": (prob >= 0.5).astype(np.int32),
    }


def top_risky(scored: dict, k: int = 20) -> list[dict]:
    """Return the k highest-risk accounts, sorted by risk_score desc.

    This is the operational output a SOC analyst consumes: investigate the
    top suspicious accounts first."""
    order = np.argsort(-scored["risk_score"])[:k]
    return [
        {
            "account_id": int(scored["account_ids"][i]),
            "risk_score": float(scored["risk_score"][i]),
            "predicted_fraud": int(scored["predicted"][i]),
        }
        for i in order
    ]


def find_similar(scored: dict, account_id: int, k: int = 10) -> list[dict]:
    """Find accounts with the closest embedding to a given account (cosine).

    Use case: an analyst flags a known mule, then asks "who else looks like
    this account behaviourally?" — a graph-embedding-driven similarity search."""
    aids = scored["account_ids"]
    idx = int(np.where(aids == account_id)[0][0]) if account_id in aids else None
    if idx is None:
        return []
    emb = scored["embedding"]
    target = emb[idx]
    # Cosine similarity.
    norms = np.linalg.norm(emb, axis=1) * np.linalg.norm(target)
    sims = (emb @ target) / np.where(norms == 0, 1, norms)
    sims[idx] = -1  # exclude self
    order = np.argsort(-sims)[:k]
    return [
        {"account_id": int(aids[i]), "similarity": float(sims[i]),
         "risk_score": float(scored["risk_score"][i])}
        for i in order
    ]
