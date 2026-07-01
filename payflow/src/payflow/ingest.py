"""Ingestion orchestration — drive adaptive-kg to build the KG via GLM-5.2.

Part 2 of PayFlow. Takes the generated synthetic data (or a loaded dataset) and
runs it through adaptive-kg's full pipeline so GLM-5.2 auto-designs the
fund-flow ontology + materializes the KG:

    data (postgres)  ->  register  ->  discover  ->  propose (GLM-5.2)
                                                   ->  validate  ->  materialize
                                                   ->  (KG in akg_payflow)

adaptive-kg is invoked as a SUBPROCESS (the same pattern its own `build`
command uses internally) so this package stays decoupled from adaptive-kg's
internals — PayFlow only depends on the CLI contract, never imports adaptive-kg
code. The GLM-5.2 wiring Swayam set up (AKG_LLM_* env vars) is inherited by
the subprocess automatically.

The KEY invariant: the fraud label (is_fraud) must survive materialization as
an Account attribute, so the KG carries it for downstream use. We pass a
fund-flow-specific mission so GLM-5.2 designs the right ontology (Account,
Transaction, Merchant entities; SENT_TO edges).
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# The PayFlow mission statement for GLM-5.2's ontology design. Tuned so the
# proposer builds a fund-flow KG (accounts + transactions as entities, money
# movement as edges) rather than a generic relational mirror.
PAYFLOW_MISSION = (
    "Track the end-to-end movement of funds between bank accounts to detect "
    "fraud. Key entities: Account (the actors) and Transaction (the fund-flow "
    "edges between them), plus Merchant and Beneficiary. Critical: every "
    "Account must retain its 'is_fraud' attribute and every Transaction its "
    "'amount', 'channel', and 'is_fraud' attributes — these drive downstream "
    "graph analysis and fraud scoring. Design entities for Account and "
    "Transaction, and SENT_TO edges (Account -> Account via Transaction). "
    "Support questions like 'trace funds from account X' and 'which accounts "
    "received the most from high-risk sources'."
)


@dataclass
class IngestReport:
    """Outcome of each pipeline phase — for the CLI to display."""

    phase: str
    ok: bool
    output: str = ""
    error: str = ""

    def render(self) -> str:
        mark = "✓" if self.ok else "✗"
        lines = [f"  {mark} {self.phase}"]
        if self.error:
            lines.append(f"      error: {self.error[:300]}")
        return "\n".join(lines)


def _run_phase(title: str, args: list[str], cwd: str | Path, env: dict | None = None) -> IngestReport:
    """Run one adaptive-kg phase as a subprocess. Returns an IngestReport."""
    cmd = [sys.executable, "-m", "adaptive_kg", *args]
    try:
        result = subprocess.run(
            cmd, cwd=str(cwd), capture_output=True, text=True,
            env=env, timeout=1800,  # 30 min ceiling per phase
        )
    except FileNotFoundError as e:
        return IngestReport(title, ok=False, error=f"adaptive-kg not found: {e}")
    except subprocess.TimeoutExpired:
        return IngestReport(title, ok=False, error="timed out after 30 min")

    return IngestReport(
        title, ok=(result.returncode == 0),
        output=result.stdout,
        error=result.stderr.strip() if result.returncode != 0 else "",
    )


def run_pipeline(
    *,
    name: str = "payflow",
    akg_root: str | Path = "/workspace/adaptive-kg",
    skip_propose: bool = False,
    log=print,
) -> list[IngestReport]:
    """Run the full adaptive-kg pipeline for PayFlow.

    Assumes the synthetic data is already loaded into the source DB
    (``payflow generate --sink postgres`` does this). Phases run in order:
    register -> discover -> propose -> validate -> materialize.

    Set skip_propose=True to reuse an existing ontology.yaml (faster iteration)."""
    reports: list[IngestReport] = []
    phases = [
        ("discover payflow", ["discover", name]),
    ]
    if not skip_propose:
        phases.append(("propose payflow (GLM-5.2)", ["propose", name, "--mission", PAYFLOW_MISSION]))
    phases += [
        ("validate payflow", ["validate", name]),
        ("materialize payflow", ["materialize", name]),
    ]

    for title, args in phases:
        log(f"━━━ {title} ━━━")
        rep = _run_phase(title, args, cwd=akg_root)
        reports.append(rep)
        log(rep.render())
        if not rep.ok:
            log(f"  aborting: {title} failed.")
            break
    return reports


def all_ok(reports: list[IngestReport]) -> bool:
    return all(r.ok for r in reports)
