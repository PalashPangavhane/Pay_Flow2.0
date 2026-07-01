"""Unit tests for the live-progress streaming primitives in turn.py:
_LiveTrace pushes each step to a callback as it's appended (so the REPL can show
progress mid-turn), and _result_preview summarizes a SQL result in one line."""
import unittest

from kgbot.orchestrator.turn import _LiveTrace, _result_preview, TraceStep


class TestLiveTrace(unittest.TestCase):
    def test_append_fires_callback_in_order(self):
        seen = []
        tr = _LiveTrace(seen.append)
        tr.append(TraceStep("classify", "quick_count"))
        tr.append(TraceStep("tool_call", "query_sql", "SELECT 1"))
        self.assertEqual([s.kind for s in tr], ["classify", "tool_call"])
        self.assertEqual([s.kind for s in seen], ["classify", "tool_call"])  # streamed live

    def test_is_a_plain_list(self):
        tr = _LiveTrace(None)             # no callback → still works
        tr.append(TraceStep("final", "answer"))
        self.assertIsInstance(tr, list)
        self.assertEqual(len(tr), 1)

    def test_callback_failure_never_breaks_turn(self):
        def boom(_):
            raise RuntimeError("display died")
        tr = _LiveTrace(boom)
        tr.append(TraceStep("classify", "x"))   # must not raise
        self.assertEqual(len(tr), 1)


class TestResultPreview(unittest.TestCase):
    def test_csv_rows_counted(self):
        out = _result_preview("region,total\nWest,120\nEast,90\nNorth,30")
        self.assertTrue(out.startswith("3 rows"), out)
        self.assertIn("region,total", out)

    def test_single_row_singular(self):
        self.assertTrue(_result_preview("n\n42").startswith("1 row "))

    def test_truncated_marked_with_plus(self):
        body = "id,v\n" + "\n".join(f"{i},x" for i in range(50)) + "\n…(900 more rows omitted)"
        self.assertTrue(_result_preview(body).startswith("50+ rows"))

    def test_no_rows_and_errors(self):
        self.assertEqual(_result_preview("(no rows) — hint…"), "0 rows")
        self.assertTrue(_result_preview("QUERY ERROR: bad syntax").startswith("QUERY ERROR"))
        self.assertTrue(_result_preview("REFUSED: k-anon").startswith("REFUSED"))


if __name__ == "__main__":
    unittest.main()
