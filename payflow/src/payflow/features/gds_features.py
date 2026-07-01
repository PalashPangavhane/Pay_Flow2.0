"""Optional Neo4j GDS structural feature enrichment.

The behavioural node features in node_features.py are local (degree, velocity).
GraphSAGE already learns neighbourhood structure, but seeding it with pre-
computed global structural signals (PageRank, triangle count, Louvain
community) often improves fraud recall — these capture global position in the
graph that a 2-3 hop SAGE aggregation can miss.

This module writes a GDS graph projection, runs the algorithms, and streams
the results back as extra node feature columns. It's OPTIONAL — the GNN trains
fine without it. Left as a clean integration point; full impl needs GDS plugin
installed on Neo4j (deferred — surface for the team).
"""

from __future__ import annotations


class GDSEnrichment:
    """Streams Neo4j GDS structural features onto the node feature matrix.

    Not yet implemented — this is the integration seam for when GDS is wired
    up. The contract: given a node feature matrix + uid->index map, append
    [pagerank, triangle_count, community_id_onehot...] columns and return the
    augmented matrix.

    Algorithms of interest (matches the team's "GraphSAGE / Neo4j use kar
    sakte hai" question):
      - gds.pageRank.stream      — global centrality
      - gds.triangleCount.stream — local clustering (mule hubs have low tri count)
      - gds.louvain.stream       — community membership (fraud rings form dense
                                   communities distinct from the legit graph)
      - gds.nodeSimilarity.stream— structural peers (finds accounts behaving
                                   like known mules)
    """

    def __init__(self, driver):
        self.driver = driver

    def available(self) -> bool:
        """True iff the GDS plugin is installed on the connected Neo4j."""
        with self.driver.session() as s:
            rec = s.run("CALL gds.version() YIELD version RETURN version").single()
            return rec is not None

    def enrich(self, uid_to_idx: dict[str, int], n_nodes: int) -> dict[str, list[float]]:
        """Return {algorithm: [per-node values]} keyed by uid index.

        Raises NotImplementedError until GDS projection + streaming is wired.
        The GNN's build_pyg will skip enrichment gracefully if this raises."""
        raise NotImplementedError(
            "GDS enrichment not yet wired. Install the GDS plugin on Neo4j and "
            "implement graph projection + algorithm streaming here."
        )
