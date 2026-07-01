"""Tests for the new tools.py — pure tool registry + dispatch.

Uses a fake GuardedGateway so we exercise dispatch flow without psycopg
or a live DB. Verifies:
  - tunnel-aware filtering (signed-manifest contract preserved)
  - dispatch through gateway succeeds on enabled tunnels
  - exceptions never escape (returned as plain text)
  - the answer tool is always available and acts as terminator
  - OpenAI schema conversion is well-formed
"""
from __future__ import annotations

import json
import unittest
from dataclasses import dataclass, field

from kgbot.orchestrator.tools import (
    ToolContext, ToolDef, build_tools_for, dispatch, is_terminator,
    tool_to_openai_schema, all_tool_names,
)


# ─── fakes for the gateway protocol ──────────────────────────────────────


@dataclass
class _FakeResult:
    columns: list = field(default_factory=lambda: ["a", "b"])
    rows: list = field(default_factory=lambda: [(1, 2), (3, 4)])
    refused: bool = False
    reason: str = ""


@dataclass
class _FakeCard:
    db: str = "testdb"
    uid: str = "abc123def456ghi789"
    label: str = "Person"
    text: str = "Sample card text"
    rank: float = 0.75


@dataclass
class _FakeSubgraph:
    nodes: list = field(default_factory=lambda: [{"uid": "n1", "label": "Person"}])
    edges: list = field(default_factory=list)


@dataclass
class _FakeCatalog:
    db: str = "testdb"
    entities: list = field(default_factory=lambda: ["Person", "Batch"])
    edges: list = field(default_factory=lambda: ["edge_person_enrolled_in_batch"])


@dataclass
class _FakeWatermark:
    built_at: str = "2026-05-31 18:30:46"
    def render(self): return f"KG built: {self.built_at}"


@dataclass
class _FakeManifest:
    tunnels: list = field(default_factory=lambda: ["sql", "semantic", "graph", "metadata", "freshness"])


@dataclass
class _FakeGateway:
    """Implements just enough of GuardedGateway for dispatch tests."""
    m: _FakeManifest = field(default_factory=_FakeManifest)
    result: _FakeResult = field(default_factory=_FakeResult)
    raise_on: str | None = None    # set to e.g. "query_sql" to test error path

    def query_sql(self, db, sql, *, tier=1):
        if self.raise_on == "query_sql":
            raise RuntimeError("simulated DB error")
        return self.result

    def search_semantic(self, db, text, k=8, *, tier=1):
        return [_FakeCard(text=f"matched on {text}")]

    def search_cards(self, db, text, k=8, *, tier=1, mode=None):
        return [_FakeCard(text=f"matched on {text}")]

    def traverse_graph(self, db, start_uid, pattern, max_hops=2, *, tier=1):
        return _FakeSubgraph(nodes=[{"uid": start_uid, "label": "Person"}])

    def get_metadata(self, db):
        return _FakeCatalog()

    def get_freshness(self, db):
        return _FakeWatermark()


def _ctx(gw=None) -> ToolContext:
    return ToolContext(db="testdb", tier=1, gateway=gw or _FakeGateway())


# ─── tunnel-aware filtering ──────────────────────────────────────────────


class TestBuildToolsFor(unittest.TestCase):

    def test_full_tunnels_yields_all_tools(self):
        all_tools = ["sql", "semantic", "graph", "metadata", "freshness"]
        tools = build_tools_for(all_tools)
        names = {t.name for t in tools}
        # all five data tools + the always-available calc + answer
        self.assertEqual(names, {"query_sql", "search_cards", "traverse_graph",
                                  "list_metadata", "get_freshness", "calc", "answer"})

    def test_sql_only_yields_sql_plus_answer(self):
        tools = build_tools_for(["sql"])
        names = {t.name for t in tools}
        # calc is tunnel-free (pure compute) → always present alongside answer
        self.assertEqual(names, {"query_sql", "calc", "answer"})

    def test_empty_tunnels_still_includes_answer(self):
        # answer is the terminator + calc is tunnel-free — both always available
        tools = build_tools_for([])
        self.assertEqual({t.name for t in tools}, {"calc", "answer"})

    def test_none_tunnels(self):
        tools = build_tools_for(None)
        self.assertEqual({t.name for t in tools}, {"calc", "answer"})

    def test_graph_disabled_means_no_traverse(self):
        tools = build_tools_for(["sql", "metadata"])
        names = {t.name for t in tools}
        self.assertNotIn("traverse_graph", names)
        self.assertIn("query_sql", names)


# ─── dispatch contract ───────────────────────────────────────────────────


class TestDispatchHappyPath(unittest.TestCase):

    def test_query_sql_returns_csv(self):
        out = dispatch("query_sql", {"sql": "SELECT a, b FROM t"}, _ctx())
        self.assertIn("a,b", out)
        self.assertIn("1,2", out)
        self.assertIn("3,4", out)

    def test_search_cards_returns_bullets(self):
        out = dispatch("search_cards", {"text": "Pune Hub"}, _ctx())
        self.assertIn("Pune Hub", out)
        self.assertIn("[Person]", out)

    def test_traverse_graph_returns_json(self):
        out = dispatch("traverse_graph",
                        {"start_uid": "v1", "pattern": "-[:ENROLLED_IN]->()"},
                        _ctx())
        payload = json.loads(out)
        self.assertEqual(payload["nodes"][0]["uid"], "v1")

    def test_list_metadata_summarizes(self):
        out = dispatch("list_metadata", {}, _ctx())
        self.assertIn("Person", out)
        self.assertIn("Batch", out)

    def test_get_freshness_returns_watermark(self):
        out = dispatch("get_freshness", {}, _ctx())
        self.assertIn("2026-05-31", out)

    def test_answer_returns_text(self):
        out = dispatch("answer", {"text": "hello world"}, _ctx())
        self.assertEqual(out, "hello world")


class TestDispatchErrors(unittest.TestCase):

    def test_unknown_tool_returns_error_string(self):
        out = dispatch("definitely_not_a_tool", {}, _ctx())
        self.assertIn("ERROR", out)
        self.assertIn("definitely_not_a_tool", out)

    def test_exception_in_handler_is_caught(self):
        gw = _FakeGateway(raise_on="query_sql")
        out = dispatch("query_sql", {"sql": "SELECT 1"}, _ctx(gw=gw))
        self.assertIn("ERROR", out)
        self.assertIn("RuntimeError", out)
        self.assertIn("simulated DB error", out)

    def test_tunnel_disabled_at_dispatch_returns_error(self):
        gw = _FakeGateway(m=_FakeManifest(tunnels=["metadata"]))  # no sql
        out = dispatch("query_sql", {"sql": "SELECT 1"}, _ctx(gw=gw))
        self.assertIn("ERROR", out)
        self.assertIn("requires tunnel", out)

    def test_refused_result_surfaces_reason(self):
        gw = _FakeGateway(result=_FakeResult(refused=True, reason="blocked: pg_catalog"))
        out = dispatch("query_sql", {"sql": "SELECT * FROM pg_catalog.pg_user"}, _ctx(gw=gw))
        self.assertIn("REFUSED", out)
        self.assertIn("blocked: pg_catalog", out)


# ─── result formatting edge cases ────────────────────────────────────────


class TestResultFormatting(unittest.TestCase):

    def test_empty_rows_renders_meaningful_text(self):
        gw = _FakeGateway(result=_FakeResult(rows=[]))
        out = dispatch("query_sql", {"sql": "SELECT 1 WHERE FALSE"}, _ctx(gw=gw))
        self.assertIn("no rows", out)

    def test_long_result_is_truncated(self):
        many_rows = [(i, i + 1) for i in range(500)]
        gw = _FakeGateway(result=_FakeResult(rows=many_rows))
        out = dispatch("query_sql", {"sql": "SELECT a, b FROM t"}, _ctx(gw=gw))
        # Caps at 50 rows of CSV
        self.assertIn("more rows omitted", out)


# ─── schema generation ───────────────────────────────────────────────────


class TestOpenAISchema(unittest.TestCase):

    def test_schema_shape(self):
        td = build_tools_for(["sql"])[0]   # query_sql or answer
        schema = tool_to_openai_schema(td)
        self.assertEqual(schema["type"], "function")
        self.assertIn("function", schema)
        self.assertIn("name", schema["function"])
        self.assertIn("parameters", schema["function"])

    def test_query_sql_schema_requires_sql(self):
        td = next(t for t in build_tools_for(["sql"]) if t.name == "query_sql")
        schema = tool_to_openai_schema(td)
        self.assertIn("sql", schema["function"]["parameters"]["required"])

    def test_all_tools_serialize(self):
        for td in build_tools_for(["sql", "semantic", "graph", "metadata", "freshness"]):
            schema = tool_to_openai_schema(td)
            # Must serialize to JSON cleanly; OpenAI-compatible endpoints expect it.
            json.dumps(schema)


# ─── terminator + introspection ──────────────────────────────────────────


class TestTerminator(unittest.TestCase):

    def test_answer_is_terminator(self):
        self.assertTrue(is_terminator("answer"))

    def test_query_sql_is_not_terminator(self):
        self.assertFalse(is_terminator("query_sql"))

    def test_unknown_is_not_terminator(self):
        self.assertFalse(is_terminator("zzz"))


class TestIntrospection(unittest.TestCase):

    def test_all_tool_names_includes_six(self):
        names = set(all_tool_names())
        # data tools + answer
        self.assertGreaterEqual(len(names), 6)
        self.assertIn("answer", names)


if __name__ == "__main__":
    unittest.main()
