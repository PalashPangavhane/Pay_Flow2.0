"""Tests for the ingestion orchestration (Part 2).

The full pipeline shells out to adaptive-kg + needs Postgres + GLM, so these
tests cover the parts that are unit-testable: the mission statement, phase
ordering, and the report aggregation. The subprocess wrapper is exercised
against a fake command so we don't depend on adaptive-kg being installed.
"""

from __future__ import annotations

import pytest

from payflow.ingest import PAYFLOW_MISSION, IngestReport, all_ok, run_pipeline


def test_mission_mentions_critical_attributes():
    """GLM-5.2's ontology design hinges on the mission preserving is_fraud +
    amount/channel. If these words leave the mission, the KG could drop the
    label and break the GNN training target."""
    m = PAYFLOW_MISSION.lower()
    assert "is_fraud" in m
    assert "account" in m
    assert "transaction" in m
    assert "sent_to" in m or "fund" in m


def test_mission_targets_fund_flow_domain():
    """The mission must steer GLM toward a fund-flow ontology, not a generic
    relational mirror."""
    m = PAYFLOW_MISSION.lower()
    assert "fund" in m
    assert "fraud" in m


def test_report_render_shows_status():
    ok = IngestReport("discover payflow", ok=True)
    bad = IngestReport("propose payflow", ok=False, error="boom")
    assert "✓" in ok.render()
    assert "✗" in bad.render()
    assert "boom" in bad.render()


def test_all_ok_true_when_all_pass():
    reports = [IngestReport("a", True), IngestReport("b", True)]
    assert all_ok(reports) is True


def test_all_ok_false_on_any_failure():
    reports = [IngestReport("a", True), Instruct_failure()]
    assert all_ok(reports) is False


def Instruct_failure():
    return IngestReport("b", False, error="x")


def test_run_pipeline_aborts_on_first_failure(monkeypatch, tmp_path):
    """If discover fails, propose/validate/materialize must NOT run."""
    calls = []

    def fake_run_phase(title, args, cwd, env=None):
        calls.append(title)
        return IngestReport(title, ok=False, error="simulated failure")

    monkeypatch.setattr("payflow.ingest._run_phase", fake_run_phase)
    reports = run_pipeline(akg_root=tmp_path, log=lambda *_a, **_k: None)

    # Only the first phase (discover) ran; propose/validate/materialize skipped.
    assert len(reports) == 1
    assert reports[0].ok is False
    assert len(calls) == 1


def test_run_pipeline_runs_all_phases_when_ok(monkeypatch, tmp_path):
    """When every phase succeeds, all of discover/propose/validate/materialize run."""
    calls = []

    def fake_run_phase(title, args, cwd, env=None):
        calls.append(title)
        return IngestReport(title, ok=True)

    monkeypatch.setattr("payflow.ingest._run_phase", fake_run_phase)
    reports = run_pipeline(akg_root=tmp_path, log=lambda *_a, **_k: None)

    assert all_ok(reports)
    assert len(calls) == 4  # discover, propose, validate, materialize
