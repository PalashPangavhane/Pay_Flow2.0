"""Subgraph extraction — the k-hop fund flow around an account.

For a flagged account, ARGUS extracts the money's journey: who sent to it,
where it went, recursively up to k hops. This is the "trace the funds"
operation — the topological half of GraphRAG. The result is serialized to a
natural-language text block (graph-to-text) that an LLM can reason over.

Works off polars frames (no live Neo4j needed for the demo). BFS over the
directed transaction graph, bounded by depth and node count to keep the
context window manageable for the LLM.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import polars as pl


@dataclass
class Subgraph:
    """The extracted fund-flow neighbourhood of a focal account."""

    focal_account_id: int
    # Account ids reached, in BFS order (focal first).
    nodes: list[int] = field(default_factory=list)
    # Edges as (from, to, amount, channel, is_fraud, timestamp_iso).
    edges: list[tuple[int, int, int, str, int, str]] = field(default_factory=list)
    # Per-node total in/out within the subgraph.
    inflow: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    outflow: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def to_text(self, max_edges: int = 40) -> str:
        """Serialize the subgraph to a natural-language block for the LLM.

        This is the graph-to-text step from the ARGUS GraphRAG spec. Order:
        focal summary, then each significant edge as a sentence. Capped at
        max_edges to protect the context window."""
        lines = [f"FUND FLOW SUBGRAPH — focal account {self.focal_account_id}"]
        lines.append(
            f"Accounts reached: {len(self.nodes)}. "
            f"Edges traced: {len(self.edges)}."
        )
        lines.append(
            f"Focal inflow: ₹{self.inflow.get(self.focal_account_id, 0):,} | "
            f"outflow: ₹{self.outflow.get(self.focal_account_id, 0):,}."
        )
        lines.append("TRANSACTIONS (chronological):")
        # Sort by timestamp for a coherent money-flow narrative.
        ordered = sorted(self.edges, key=lambda e: e[5])[:max_edges]
        for src, dst, amt, channel, is_fraud, ts in ordered:
            flag = " [FLAGGED FRAUD]" if is_fraud else ""
            lines.append(
                f"  {ts}: Account {src} -> {dst} ₹{amt:,} via {channel}{flag}"
            )
        if len(self.edges) > max_edges:
            lines.append(f"  ... ({len(self.edges) - max_edges} more edges omitted)")
        return "\n".join(lines)


def extract(
    transactions: pl.DataFrame,
    focal_account_id: int,
    *,
    max_depth: int = 3,
    max_nodes: int = 50,
) -> Subgraph:
    """BFS-extract the fund-flow subgraph around ``focal_account_id``.

    Traverses BOTH directions (incoming = who funded it, outgoing = where it
    went), up to ``max_depth`` hops, capped at ``max_nodes`` accounts. The
    cap keeps the LLM context bounded on high-degree hubs (mule rings)."""
    # Build adjacency from the transaction frame once.
    adj_out: dict[int, list[int]] = defaultdict(list)
    adj_in: dict[int, list[int]] = defaultdict(list)
    edge_lookup: dict[tuple[int, int], list[tuple]] = defaultdict(list)
    for row in transactions.select(
        ["from_account_id", "to_account_id", "amount", "channel", "is_fraud", "created_at"]
    ).iter_rows(named=True):
        s, d = int(row["from_account_id"]), int(row["to_account_id"])
        adj_out[s].append(d)
        adj_in[d].append(s)
        edge_lookup[(s, d)].append((
            s, d, int(row["amount"]), str(row["channel"]),
            int(row["is_fraud"]), row["created_at"].isoformat()
        ))

    sub = Subgraph(focal_account_id=focal_account_id)
    visited: set[int] = {focal_account_id}
    sub.nodes.append(focal_account_id)
    # BFS frontier carries (node, depth). Explore in+out alternately.
    frontier: deque[tuple[int, int]] = deque([(focal_account_id, 0)])

    while frontier and len(sub.nodes) < max_nodes:
        node, depth = frontier.popleft()
        if depth >= max_depth:
            continue
        # Neighbours in both directions.
        neighbours = set(adj_out.get(node, []) + adj_in.get(node, []))
        for nb in neighbours:
            # Record any edge between node and neighbour (both directions).
            for key in [(node, nb), (nb, node)]:
                for edge in edge_lookup.get(key, []):
                    if edge not in sub.edges:
                        sub.edges.append(edge)
                        s, d, amt, *_ = edge
                        sub.inflow[d] += amt
                        sub.outflow[s] += amt
            if nb not in visited and len(sub.nodes) < max_nodes:
                visited.add(nb)
                sub.nodes.append(nb)
                frontier.append((nb, depth + 1))

    return sub
