"""Unit tests for the runtime focal-entity join-path connector
(build_focal_join_paths) — BFS over edges to scaffold the 3-4 hop chains the
pre-computed graph_paths miss. Pure/deterministic; no DB or LLM needed."""
import unittest

from kgbot.orchestrator.context_builder import build_focal_join_paths

# A → B → C → D chain (+ a decoy branch A → X), edge_endpoints = {table: (from, to)}
EDGES = {
    "edge_a_to_b": ("A", "B"),
    "edge_b_to_c": ("B", "C"),
    "edge_c_to_d": ("C", "D"),
    "edge_a_to_x": ("A", "X"),
}


class TestFocalPaths(unittest.TestCase):

    def test_deep_path_found_and_rendered_forward(self):
        paths = build_focal_join_paths(["A", "D"], EDGES)
        self.assertEqual(len(paths), 1)
        s, d, tmpl = paths[0]
        self.assertEqual((s, d), ("A", "D"))
        # Forward traversal A→B→C→D: edge.from_uid on the prev side.
        self.assertIn("FROM entity_a t0", tmpl)
        self.assertIn("JOIN edge_a_to_b e1 ON e1.from_uid = t0.uid", tmpl)
        self.assertIn("JOIN entity_b t1 ON t1.uid = e1.to_uid", tmpl)
        self.assertIn("JOIN edge_c_to_d e3 ON e3.from_uid = t2.uid", tmpl)
        self.assertIn("JOIN entity_d t3 ON t3.uid = e3.to_uid", tmpl)

    def test_reverse_direction_handled(self):
        # Same chain, asked D→A: every edge is traversed backwards (to_uid side).
        paths = build_focal_join_paths(["D", "A"], EDGES)
        self.assertEqual(len(paths), 1)
        _, _, tmpl = paths[0]
        self.assertIn("FROM entity_d t0", tmpl)
        self.assertIn("JOIN edge_c_to_d e1 ON e1.to_uid = t0.uid", tmpl)
        self.assertIn("JOIN entity_c t1 ON t1.uid = e1.from_uid", tmpl)

    def test_one_hop_pairs_skipped(self):
        # A–B is a single hop — trivial / already covered by graph_paths.
        self.assertEqual(build_focal_join_paths(["A", "B"], EDGES), [])

    def test_max_hops_bounds_search(self):
        # A→D is 3 hops; capping at 2 finds nothing.
        self.assertEqual(build_focal_join_paths(["A", "D"], EDGES, max_hops=2), [])

    def test_shortest_path_chosen(self):
        # Add a direct A→D shortcut; the 1-hop path is now trivial → skipped,
        # so NO deep path is emitted for that pair (BFS prefers the shortcut).
        edges = dict(EDGES, edge_a_to_d=("A", "D"))
        self.assertEqual(build_focal_join_paths(["A", "D"], edges), [])

    def test_graceful_on_empty(self):
        self.assertEqual(build_focal_join_paths(["A", "B"], {}), [])
        self.assertEqual(build_focal_join_paths([], EDGES), [])
        self.assertEqual(build_focal_join_paths(["A", "Z"], EDGES), [])  # Z unknown

    def test_max_paths_cap(self):
        # Many focal entities → bounded output.
        out = build_focal_join_paths(["A", "B", "C", "D"], EDGES, max_paths=2)
        self.assertLessEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
