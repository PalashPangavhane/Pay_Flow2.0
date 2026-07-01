"""Tests for Week 7 — graph-path loading + JOIN-template rendering (kgbot).

Covers:
  - ontology_loader.load_graph_paths parses the graph_paths block
  - GraphPath/PathHop dataclasses
  - _render_join_template emits correct from_uid/to_uid joins per direction
  - render_scoped_schema_doc renders only paths whose endpoints are in scope
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kgbot.endpoints.base import GraphPath, PathHop
from kgbot.ontology_loader import load_graph_paths
from kgbot.orchestrator.context_builder import (
    ScopedSchema, render_scoped_schema_doc, _render_join_template,
)


_ONTOLOGY_WITH_PATHS = """\
mission: test
entities:
  - name: Person
    source_table: public.profiles
    card_template: c
graph_paths:
  - from_entity: Person
    to_entity: Batch
    purpose: "Reach Batch from Person via Person → Enrollment → Batch"
    hops:
      - {edge: ENROLLED_IN, from_entity: Person, to_entity: Enrollment, forward: true}
      - {edge: BELONGS_TO, from_entity: Enrollment, to_entity: Batch, forward: true}
  - from_entity: Center
    to_entity: Person
    purpose: "backward chain"
    hops:
      - {edge: AT, from_entity: Batch, to_entity: Center, forward: false}
      - {edge: ENROLLED_IN, from_entity: Person, to_entity: Batch, forward: false}
"""


class TestLoadGraphPaths(unittest.TestCase):

    def _load(self, text):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ontology.yaml"
            p.write_text(text)
            return load_graph_paths(p)

    def test_paths_parsed(self):
        paths = self._load(_ONTOLOGY_WITH_PATHS)
        self.assertEqual(len(paths), 2)
        pb = next(p for p in paths if p.to_entity == "Batch")
        self.assertEqual(pb.from_entity, "Person")
        self.assertEqual(len(pb.hops), 2)
        self.assertEqual(pb.hops[0].edge, "ENROLLED_IN")
        self.assertTrue(pb.hops[0].forward)

    def test_backward_flag_parsed(self):
        paths = self._load(_ONTOLOGY_WITH_PATHS)
        cp = next(p for p in paths if p.from_entity == "Center")
        self.assertFalse(cp.hops[0].forward)

    def test_missing_file_empty(self):
        self.assertEqual(load_graph_paths(Path("/nonexistent/o.yaml")), [])

    def test_no_graph_paths_key_empty(self):
        paths = self._load("entities: []\nedges: []\n")
        self.assertEqual(paths, [])

    def test_hopless_path_skipped(self):
        paths = self._load("""\
graph_paths:
  - from_entity: A
    to_entity: B
    hops: []
""")
        self.assertEqual(paths, [])


class TestRenderJoinTemplate(unittest.TestCase):

    def test_forward_chain(self):
        path = GraphPath(
            from_entity="Person", to_entity="Batch",
            hops=[
                PathHop(edge="ENROLLED_IN", from_entity="Person", to_entity="Enrollment", forward=True),
                PathHop(edge="BELONGS_TO", from_entity="Enrollment", to_entity="Batch", forward=True),
            ],
        )
        sql = _render_join_template(path)
        self.assertIn("FROM entity_person t0", sql)
        # forward: edge.from_uid = prev.uid ; entity.uid = edge.to_uid
        self.assertIn("edge_person_enrolled_in_enrollment e1 ON e1.from_uid = t0.uid", sql)
        self.assertIn("entity_enrollment t1 ON t1.uid = e1.to_uid", sql)
        self.assertIn("edge_enrollment_belongs_to_batch e2 ON e2.from_uid = t1.uid", sql)
        self.assertIn("entity_batch t2 ON t2.uid = e2.to_uid", sql)

    def test_backward_chain(self):
        path = GraphPath(
            from_entity="Center", to_entity="Batch",
            hops=[
                PathHop(edge="AT", from_entity="Batch", to_entity="Center", forward=False),
            ],
        )
        sql = _render_join_template(path)
        self.assertIn("FROM entity_center t0", sql)
        # backward: edge.to_uid = prev.uid ; entity.uid = edge.from_uid
        self.assertIn("edge_batch_at_center e1 ON e1.to_uid = t0.uid", sql)
        self.assertIn("entity_batch t1 ON t1.uid = e1.from_uid", sql)


class TestRenderPathsBlock(unittest.TestCase):

    def _scope(self, names):
        return ScopedSchema(
            entity_names=names,
            entity_tables=[f"entity_{n.lower()}" for n in names],
            edge_tables=[], fail_open=False, rationale="test",
        )

    _CATALOG = {"entity_person": ["uid", "label"], "entity_batch": ["uid", "label"]}

    def _path(self):
        return GraphPath(
            from_entity="Person", to_entity="Batch", purpose="Reach Batch from Person",
            hops=[PathHop(edge="ENROLLED_IN", from_entity="Person", to_entity="Batch", forward=True)],
        )

    def test_path_rendered_when_endpoints_in_scope(self):
        doc = render_scoped_schema_doc(
            self._scope(["Person", "Batch"]), catalog=self._CATALOG,
            graph_paths=[self._path()], db_name="x",
        )
        self.assertIn("Relationship paths", doc)
        self.assertIn("Person → Batch", doc)
        self.assertIn("FROM entity_person", doc)

    def test_path_omitted_when_endpoint_out_of_scope(self):
        # Batch not in scope → the Person→Batch path is filtered out
        doc = render_scoped_schema_doc(
            self._scope(["Person"]), catalog=self._CATALOG,
            graph_paths=[self._path()], db_name="x",
        )
        self.assertNotIn("Relationship paths", doc)

    def test_no_paths_no_block(self):
        doc = render_scoped_schema_doc(
            self._scope(["Person", "Batch"]), catalog=self._CATALOG,
            graph_paths=[], db_name="x",
        )
        self.assertNotIn("Relationship paths", doc)

    def test_max_paths_cap(self):
        paths = [GraphPath(from_entity="Person", to_entity="Batch",
                           hops=[PathHop(edge=f"E{i}", from_entity="Person", to_entity="Batch")])
                 for i in range(20)]
        doc = render_scoped_schema_doc(
            self._scope(["Person", "Batch"]), catalog=self._CATALOG,
            graph_paths=paths, max_paths=3, db_name="x",
        )
        # At most 3 "Person → Batch" path headers
        self.assertLessEqual(doc.count("Person → Batch"), 3)


if __name__ == "__main__":
    unittest.main()
