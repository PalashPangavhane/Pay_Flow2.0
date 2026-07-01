"""Feature test: one-shot SQL self-repair on execution errors (not policy blocks).

Reproduces the live failure: the model cast a categorical TEXT column to int
('Absent' -> integer), Postgres errored, and the turn should self-correct with a
COUNT(*) FILTER query — while a genuine POLICY block must NOT be retried.
"""

import unittest

from kgbot.endpoints.base import Catalog, Result, Watermark
from kgbot.llm import ChatResult
from kgbot.memory import Memory
from kgbot.orchestrator.pipeline import REPAIR_SYS, TTSQL_SYS, Pipeline, _is_exec_error
from kgbot.orchestrator.router import Intent

SQL_INTENT = Intent(track="sql", sensitive=False, bulk=False, in_scope=True)


class _Manifest:
    tunnels = ["sql", "metadata", "freshness"]
    def banned_for(self, tier):
        return []
    def k_for(self, x):
        return 5


class _FakeGW:
    """Fails the first (bad) SQL with an EXECUTION error, succeeds on the repair."""
    def __init__(self, reason):
        self.m = _Manifest()
        self.calls = []
        self.reason = reason

    def query_sql(self, db, sql, *, tier=1):
        self.calls.append(sql)
        if "::int" in sql:                      # the bad first attempt
            return Result(refused=True, reason=self.reason)
        return Result(columns=["pct"], rows=[(83.5,)], elapsed_ms=4)

    def schema_doc(self, db, tier=1, **kw):
        return "entity_attendance(uid, attendance, enrollment_id)"

    def get_freshness(self, db):
        return Watermark()

    def get_metadata(self, db):
        return Catalog(db=db, entities=["attendance"])


class _RepairLLM:
    def available(self):
        return True

    def chat(self, system, user, **kw):
        if system.startswith(TTSQL_SYS[:20]):
            return "```sql\nSELECT SUM(attendance::int)/COUNT(*)*100 FROM entity_attendance\n```"
        if system.startswith(REPAIR_SYS[:20]):
            return ("```sql\nSELECT COUNT(*) FILTER (WHERE attendance='Present')*100.0"
                    "/NULLIF(COUNT(*),0) FROM entity_attendance\n```")
        return "Attendance is about 83.5%."          # FMT summary

    def chat_full(self, system, user, **kw):
        return ChatResult(content=self.chat(system, user, **kw), reasoning="")


class TestExecErrorClassifier(unittest.TestCase):
    def test_execution_error_is_retryable(self):
        self.assertTrue(_is_exec_error('query could not run: invalid input syntax for type integer: "Absent"'))

    def test_policy_blocks_not_retryable(self):
        self.assertFalse(_is_exec_error("blocked: banned column: phone"))
        self.assertFalse(_is_exec_error("k-anonymity: result below k=5"))
        self.assertFalse(_is_exec_error("T1 (sql) tunnel not enabled for this DB"))


class TestSelfRepair(unittest.TestCase):
    def _pipe(self, gw):
        return Pipeline(gw, "mbtest", Memory(), _RepairLLM(), cot=False,
                        input_guard=False, classifier=False)

    def test_retries_and_fixes_execution_error(self):
        gw = _FakeGW('query could not run: invalid input syntax for type integer: "Absent"')
        ans = self._pipe(gw)._sql("attendance percentage", SQL_INTENT, tier=1)
        self.assertFalse(ans.refused, ans.text)
        self.assertEqual(len(gw.calls), 2)                 # bad attempt + repair
        self.assertIn("FILTER", gw.calls[1])               # repaired query

    def test_policy_block_not_retried(self):
        gw = _FakeGW("blocked: banned column: phone")
        # force a policy block by making EVERY query refuse with a policy reason
        gw.query_sql = lambda db, sql, *, tier=1: (gw.calls.append(sql)
                                                   or Result(refused=True, reason="blocked: banned column: phone",
                                                             refused_kind="policy"))
        ans = self._pipe(gw)._sql("show phones", SQL_INTENT, tier=1)
        self.assertTrue(ans.refused)
        self.assertEqual(len(gw.calls), 1)                 # NO retry on a policy block


class _SeqGW:
    """Fails any SQL still containing 'BAD'; succeeds otherwise."""
    def __init__(self):
        self.m = _Manifest()
        self.calls = []

    def query_sql(self, db, sql, *, tier=1):
        self.calls.append(sql)
        if "BAD" in sql:
            return Result(refused=True, refused_kind="execution", reason="query could not run: bad")
        return Result(columns=["x"], rows=[(1,)], elapsed_ms=1)

    def schema_doc(self, db, tier=1, **kw):
        return "entity_t(a)"

    def get_freshness(self, db):
        return Watermark()

    def get_metadata(self, db):
        return Catalog(db=db, entities=["t"])


class _SeqLLM:
    def __init__(self, seq):
        self.seq, self.i = list(seq), 0

    def available(self):
        return True

    def chat(self, system, user, **kw):
        if system.startswith(TTSQL_SYS[:20]) or system.startswith(REPAIR_SYS[:20]):
            v = self.seq[min(self.i, len(self.seq) - 1)]
            self.i += 1
            return f"```sql\n{v}\n```"
        return "ok"

    def chat_full(self, system, user, **kw):
        return ChatResult(content=self.chat(system, user, **kw), reasoning="")


class TestRepairLoop(unittest.TestCase):
    def _pipe(self, gw, llm):
        return Pipeline(gw, "mbtest", Memory(), llm, cot=False, input_guard=False, classifier=False)

    def test_second_attempt_succeeds(self):
        gw, llm = _SeqGW(), _SeqLLM(["SELECT BAD1", "SELECT BAD2", "SELECT GOOD"])
        ans = self._pipe(gw, llm)._sql("avg attendance %", SQL_INTENT, tier=1)
        self.assertFalse(ans.refused, ans.text)
        self.assertEqual(len(gw.calls), 3)                 # initial + 2 repairs
        self.assertIn("GOOD", gw.calls[-1])

    def test_gives_up_after_two_repairs(self):
        gw, llm = _SeqGW(), _SeqLLM(["SELECT BAD1", "SELECT BAD2", "SELECT BAD3", "SELECT BAD4"])
        ans = self._pipe(gw, llm)._sql("avg attendance %", SQL_INTENT, tier=1)
        self.assertTrue(ans.refused)
        self.assertEqual(len(gw.calls), 3)                 # initial + 2 repairs, then stop


if __name__ == "__main__":
    unittest.main()
