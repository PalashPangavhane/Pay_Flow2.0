"""Feature engineering: turn the fund-flow graph into tensors for GraphSAGE.

The GNN operates on a homogeneous graph of **Account** nodes connected by
**transaction** edges. This package computes:

  - node features  : per-account behavioural signals (degree, txn count/sum,
                     velocity, in/out ratio, account age, ...)
  - edge features  : per-transaction signals (amount, log-amount, channel, ...)
  - optional GDS   : Neo4j GDS structural features (PageRank, triangle count,
                     Louvain community) appended as extra node feature dims

Assembles a ``torch_geometric.data.Data`` with x, edge_index, edge_attr, y
(fraud labels), and inductive train/val/test masks.
"""
