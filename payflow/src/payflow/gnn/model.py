"""Inductive GraphSAGE model.

Plain SAGEConv stack — deliberately NOT a fancy architecture. The point of
PayFlow v2's GNN is a clean, defensible, INDUCTIVE baseline that beats a
degree-only heuristic, against which fancier models (GAT, GIN) can later be
benchmarked. Inductivity is the load-bearing property: SAGE learns per-layer
aggregation functions, so a trained model scores any new account by walking
its neighbourhood — no retraining needed when new nodes arrive.

``forward`` accepts an optional ``edge_weight`` so edge features (transaction
amounts) can modulate neighbour aggregation — a known fraud signal (large
edges matter more than small ones).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class SAGEConfig:
    """Hyperparameters. Defaults are sane for ~100k-node graphs on a single GPU
    or CPU; tune via conf/payflow.toml's [gnn] section (Part 6)."""

    in_channels: int = 13          # NODE_FEATURE_DIM from features/node_features
    hidden_channels: int = 256
    num_layers: int = 3            # 2-3 hops captures fraud-ring neighbourhoods
    dropout: float = 0.3
    out_channels: int = 2          # binary: legit / fraud
    aggregator: str = "mean"       # SAGE supports mean|max|lstm|pool


class GraphSAGE(nn.Module):
    """A configurable inductive GraphSAGE for node-level fraud classification.

    Architecture: stacked SAGEConv layers with dropout + LeakyReLU between
    them; final layer emits raw class logits. Softmax is applied by the loss
    (CrossEntropyLoss), not here, so the logits can also feed a sigmoid for
    risk-scoring (Part 6) without re-architecting.
    """

    def __init__(self, cfg: SAGEConfig | None = None):
        super().__init__()
        self.cfg = cfg or SAGEConfig()
        from torch_geometric.nn import SAGEConv

        self.convs = nn.ModuleList()
        in_dim = self.cfg.in_channels
        for i in range(self.cfg.num_layers):
            out_dim = self.cfg.hidden_channels
            self.convs.append(SAGEConv(in_dim, out_dim, aggr=self.cfg.aggregator))
            in_dim = out_dim
        # Final classification head: hidden -> out_channels logits.
        self.classifier = nn.Linear(self.cfg.hidden_channels, self.cfg.out_channels)
        self.dropout = nn.Dropout(self.cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per-node class logits [n_nodes, out_channels].

        Note on ``edge_weight``: SAGEConv with mean/max aggregation does NOT
        support per-edge weighting in PyG (the aggregator is structure-only).
        We accept the arg for API symmetry but it's ignored here — plain mean
        aggregation is the canonical inductive GraphSAGE baseline. To make
        aggregation edge-aware (weight big transactions more), swap the layer
        for ``TransformerConv`` or ``GATv2Conv``; that's the documented upgrade
        path, not part of the baseline."""
        del edge_weight  # accepted for API symmetry, not used by mean/max SAGE
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = nn.functional.leaky_relu(x, negative_slope=0.2)
                x = self.dropout(x)
        return self.classifier(x)

    @torch.no_grad()
    def embed(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Return the penultimate-layer embedding [n_nodes, hidden].

        Used by Part 6's scorer for similarity search / clustering of risky
        accounts (find accounts that LOOK like known mules)."""
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = nn.functional.leaky_relu(x, negative_slope=0.2)
        return x

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
