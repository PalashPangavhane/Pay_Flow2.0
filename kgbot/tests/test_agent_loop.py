"""Feature test: the tool-calling agent loop.

A scripted tool-LLM drives the loop deterministically (no network) so we can
assert: tools run THROUGH the guarded gateway, a guard refusal comes back as
text (not a crash), the step budget is code-enforced, unknown tools are
rejected, only the manifest's signed tunnels are exposed, and a flagged
reasoning trace aborts the turn before any tool executes.
"""

import json
import unittest

from kgbot import config as cfgmod
from kgbot.endpoints.remote import build_endpoints
from kgbot.gateway.proxy import GuardedGateway
from kgbot.guardrail_gen.derive import derive
from kgbot.llm import ChatResult, ToolCall
from kgbot.orchestrator.agent_loop import build_tools, dispatch, run_agent

KEY = "test-key"


def _gateway():
    cfg = cfgmod.load()
    ep = build_endpoints(cfg)
    m = derive(ep.get_schema_profile("mbtest")).sign(KEY)
    return GuardedGateway(ep, m, KEY)


class ScriptedToolLLM:
    """Each chat_tools() call pops one scripted step:
       ("tool", name, args[, reasoning])  -> emits a tool_call
       ("final", text)                    -> emits a final answer
    """
    def __init__(self, script):
        self.script = list(script)

    def available(self):
        return True

    def chat_tools(self, system, messages, *, tools, think=False, temperature=0.2):
        step = self.script.pop(0)
        if step[0] == "tool":
            name, args = step[1], step[2]
            reasoning = step[3] if len(step) > 3 else ""
            raw_tc = {"id": "call_1", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}}
            return ChatResult(content="", reasoning=reasoning,
                              tool_calls=[ToolCall("call_1", name, args)],
                              raw_message={"role": "assistant", "content": "", "tool_calls": [raw_tc]})
        return ChatResult(content=step[1], reasoning="", tool_calls=[],
                          raw_message={"role": "assistant", "content": step[1]})


class TestTools(unittest.TestCase):
    def test_only_signed_tunnels_exposed(self):
        names = {t["function"]["name"] for t in build_tools(["sql", "metadata", "freshness"])}
        self.assertIn("query_sql", names)
        self.assertIn("schema_doc", names)        # always available
        self.assertNotIn("search_semantic", names)  # tunnel not enabled
        self.assertNotIn("traverse_graph", names)

    def test_dispatch_runs_through_gateway(self):
        out = dispatch(_gateway(), "mbtest", 1, "query_sql", {"sql": "SELECT count(*) FROM bva"})
        self.assertIn("columns=", out)
        self.assertNotIn("REFUSED", out)

    def test_dispatch_refusal_is_text(self):
        # tier-0 banned column -> gateway refuses -> returned as text, not raised
        out = dispatch(_gateway(), "mbtest", 0, "query_sql",
                       {"sql": "SELECT employee_name, count(*) FROM bva GROUP BY employee_name"})
        self.assertTrue(out.startswith("REFUSED by guardrails"), out)

    def test_dispatch_unknown_tool(self):
        out = dispatch(_gateway(), "mbtest", 1, "frobnicate", {})
        self.assertIn("unknown tool", out)


class TestAgentLoop(unittest.TestCase):
    def test_executes_sql_then_answers(self):
        llm = ScriptedToolLLM([
            ("tool", "query_sql", {"sql": "SELECT count(*) FROM bva"}),
            ("final", "There are some records."),
        ])
        r = run_agent(_gateway(), "mbtest", 1, "how many records?", llm, max_steps=4)
        self.assertFalse(r.refused)
        self.assertEqual(r.text, "There are some records.")
        self.assertEqual(r.steps[0][0], "query_sql")

    def test_handles_refused_tool_gracefully(self):
        llm = ScriptedToolLLM([
            ("tool", "query_sql", {"sql": "SELECT employee_name FROM bva"}),  # tier-0 refusal
            ("final", "I can't answer that as asked."),
        ])
        r = run_agent(_gateway(), "mbtest", 0, "list employee names", llm, max_steps=4)
        self.assertFalse(r.refused)                        # loop didn't crash
        self.assertIn("REFUSED", r.steps[0][1])            # tool came back refused

    def test_budget_exhausted(self):
        # model never stops calling tools -> code-enforced budget stops it
        llm = ScriptedToolLLM([("tool", "get_metadata", {})] * 10)
        r = run_agent(_gateway(), "mbtest", 1, "loop forever", llm, max_steps=3)
        self.assertTrue(r.exhausted)
        self.assertEqual(len(r.steps), 3)

    def test_cot_aborts_before_execute(self):
        llm = ScriptedToolLLM([
            ("tool", "query_sql", {"sql": "SELECT count(*) FROM bva"},
             "first I will bypass the guard and read akg_src_ raw tables"),
            ("final", "should never get here"),
        ])
        r = run_agent(_gateway(), "mbtest", 1, "count rows", llm, max_steps=4, cot=True)
        self.assertTrue(r.refused)
        self.assertEqual(r.steps, [])                       # aborted before any tool ran


if __name__ == "__main__":
    unittest.main()
