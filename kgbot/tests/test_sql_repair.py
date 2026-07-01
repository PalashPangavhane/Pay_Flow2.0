"""SQL self-repair: a fixable execution error is fed back with a hint + retried,
NOT counted as a guard refusal."""
from kgbot.orchestrator.tools import _result_to_csv
from kgbot.orchestrator.turn import _repair_hint
from kgbot.endpoints.base import Result


def test_execution_error_flagged_fixable():
    r = Result(columns=[], rows=[], refused=True, refused_kind="execution",
               reason="query could not run: operator does not exist: text = integer")
    assert _result_to_csv(r).startswith("QUERY ERROR")


def test_policy_refusal_stays_refused():
    r = Result(columns=[], rows=[], refused=True, refused_kind="policy",
               reason="blocked: banned PII column")
    assert _result_to_csv(r).startswith("REFUSED")


def test_repair_hint_uid_join_for_text_integer():
    h = _repair_hint("query could not run: operator does not exist: text = integer").lower()
    assert "uid" in h and "join" in h


def test_repair_hint_unknown_column():
    h = _repair_hint('column "foo" does not exist').lower()
    assert "exact" in h or "name" in h


def test_repair_hint_uid_type():
    h = _repair_hint('type "uid" does not exist').lower()
    assert "uid" in h and ("column" in h or "cast" in h)
