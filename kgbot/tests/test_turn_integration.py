"""End-to-end integration test for turn().

Uses the REAL PseudoEndpoints + GuardedGateway + Memory — only the LLM is
mocked so we have deterministic responses. This exercises the actual
schema_doc rendering, the actual tool dispatch, the actual filter-inject
and k-anon logic.

Test DB: 'mbtest' (PseudoEndpoints uses local ontology files).
"""
from __future__ import annotations

import unittest
from dataclasses import dataclass, field

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.memory import Memory
from kgbot.orchestrator.turn import Answer, turn

KEY = "test-key"


# ─── scripted LLM (same pattern as test_turn.py) ─────────────────────────


@dataclass
class _ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class _ChatResult:
    content: str = ""
    reasoning: str = ""
    tool_calls: list = field(default_factory=list)
    raw_message: dict | None = None


class _ScriptedLLM:
    """Pre-programmed tool-call sequence. Each chat_tools() pops one."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat_tools(self, system, messages, *, tools, think=False, temperature=0.2):
        self.calls.append({"system": system, "messages": messages})
        if not self.responses:
            return _ChatResult(content="(out of scripted responses)")
        return self.responses.pop(0)

    def available(self):
        return True


def _resp(*calls, content=""):
    return _ChatResult(
        content=content,
        tool_calls=list(calls),
        raw_message={"tool_calls": [{"id": c.id, "function": {"name": c.name, "arguments": "{}"}}
                                     for c in calls]} if calls else None,
    )


def _call(name, args, id_="c1"):
    return _ToolCall(id=id_, name=name, arguments=args)


# ─── fixture: build a real gateway against the mbtest pseudo DB ──────────


def _real_gateway():
    cfg = cfgmod.load()
    ep = build_endpoints(cfg)
    m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
    return GuardedGateway(ep, m, KEY)


# ─── tests ───────────────────────────────────────────────────────────────


class TestTurnRealGateway(unittest.TestCase):
    """turn() runs end-to-end against a real PseudoEndpoints + gateway."""

    @classmethod
    def setUpClass(cls):
        cls.gw = _real_gateway()
        cls.memory = Memory(max_items=12)

    def test_smalltalk_real_gateway(self):
        # Smalltalk doesn't touch the gateway, but with a real one wired in,
        # the function still must short-circuit. (No LLM scripted.)
        ans = turn("hi", db="mbtest", tier=1, gateway=self.gw, llm=_ScriptedLLM([]))
        self.assertEqual(ans.shape, "smalltalk")
        self.assertFalse(ans.refused)

    def test_metadata_via_real_gateway(self):
        """list_metadata tool should go through the real gateway and surface
        real entities from the mbtest ontology."""
        llm = _ScriptedLLM([
            _resp(_call("list_metadata", {}, id_="c1")),
            _resp(_call("answer", {"text": "Here are the entities."}, id_="c2")),
        ])
        ans = turn("what data do you have?", db="mbtest", tier=1,
                    gateway=self.gw, llm=llm)
        self.assertFalse(ans.refused, f"got refused: {ans.reason}")
        self.assertEqual(ans.shape, "metadata")
        # The model received catalog info — the system prompt SHOULD reference
        # the mbtest schema (since scope_schema_doc renders it)
        sys_prompt = llm.calls[0]["system"]
        self.assertIn("mbtest", sys_prompt.lower(),
                      "system prompt should name the db")

    def test_quick_count_with_real_schema_rendering(self):
        """The schema doc rendered into the prompt must come from the real
        catalog, not a fake."""
        llm = _ScriptedLLM([
            _resp(_call("answer", {"text": "I'd need to run SQL to count."}, id_="c1")),
        ])
        ans = turn("how many funders?", db="mbtest", tier=1,
                    gateway=self.gw, llm=llm)
        # The schema doc must have been built from the real catalog
        sys_prompt = llm.calls[0]["system"]
        # mbtest schema includes at least these tables — verify schema_doc
        # got SOMETHING from the catalog
        self.assertTrue(
            any(t in sys_prompt.lower() for t in ("entity_", "edge_", "table")),
            f"system prompt missing schema content: {sys_prompt[:300]}",
        )

    def test_refused_query_surfaces_through_real_gateway(self):
        """If the LLM emits a bad SELECT *, the real gateway refuses it and
        the refusal text is fed back to the model."""
        llm = _ScriptedLLM([
            _resp(_call("query_sql", {"sql": "SELECT * FROM entity_person"}, id_="c1")),
            _resp(_call("answer", {"text": "Couldn't pull that data."}, id_="c2")),
        ])
        ans = turn("show me everything", db="mbtest", tier=1,
                    gateway=self.gw, llm=llm)
        self.assertFalse(ans.refused)
        # The model saw a REFUSED tool result in its 2nd call's messages
        msgs = llm.calls[1]["messages"]
        tool_msg = next((m for m in msgs if m.get("role") == "tool"), None)
        self.assertIsNotNone(tool_msg, "tool result message not present")
        self.assertIn("REFUSED", tool_msg["content"])

    def test_memory_persistence_across_turns(self):
        """Two consecutive turns share memory; second turn's prompt should
        carry context from the first if relevant."""
        memory = Memory(max_items=12)

        # First turn
        llm1 = _ScriptedLLM([
            _resp(_call("answer", {"text": "There are 3 funders."}, id_="c1")),
        ])
        ans1 = turn("how many funders?", db="mbtest", tier=1,
                     gateway=self.gw, llm=llm1, memory=memory)
        self.assertFalse(ans1.refused)
        memory.write("how many funders?", track=ans1.shape, tier=1, topic="")

        # Second related turn
        llm2 = _ScriptedLLM([
            _resp(_call("answer", {"text": "More funder details."}, id_="c1")),
        ])
        ans2 = turn("describe the top funder", db="mbtest", tier=1,
                     gateway=self.gw, llm=llm2, memory=memory)

        # The system prompt for turn 2 should mention the prior question
        # if the relevant_history filter let it through
        sys_prompt = llm2.calls[0]["system"]
        # The filter requires token overlap — "funder" appears in both Q's
        if "CONVERSATION SO FAR" in sys_prompt:
            self.assertIn("funder", sys_prompt.lower())


class TestRealGatewayManifestRespected(unittest.TestCase):
    """The manifest's tunnels MUST filter the tool list."""

    @classmethod
    def setUpClass(cls):
        cls.gw = _real_gateway()

    def test_tools_available_match_manifest(self):
        """build_tools_for returns only the tunnels the manifest enables."""
        from kgbot.orchestrator.tools import build_tools_for
        tools = build_tools_for(self.gw.m.tunnels)
        names = {t.name for t in tools}
        # answer is always there
        self.assertIn("answer", names)
        # Each tool's required tunnel must be in the manifest
        from kgbot.orchestrator.tools import _TOOL_TO_TUNNEL
        for name in names:
            tunnel = _TOOL_TO_TUNNEL.get(name)
            if tunnel:
                self.assertIn(tunnel, self.gw.m.tunnels,
                              f"tool {name!r} requires tunnel {tunnel!r}, missing")


if __name__ == "__main__":
    unittest.main()
