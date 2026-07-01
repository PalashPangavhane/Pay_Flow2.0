"""SAR / FIU Evidence Package generator — ARGUS's headline output.

Given a flagged account, assembles the full evidence package an FIU
investigator needs and has GLM-5.2 write the narrative. Per the ARGUS spec:

    Step 1 (Graph):  extract the k-hop fund flow subgraph
    Step 2 (SQL):    tabular stats (volume, velocity)
    Step 3 (Vector): KYC documents for the entities involved
    Step 4 (LLM):    synthesize a Suspicious Activity Report narrative

The report structure:
    - Executive Summary (LLM)
    - Risk Assessment (deterministic: mismatch findings + suspicion score)
    - Fund Flow Narrative (LLM, grounded on the subgraph text)
    - Behavioral Discrepancies (the mismatch findings, verbatim — auditable)
    - KYC Profile (the declared customer data)
    - Transaction Evidence (the tabular subgraph edges)

CRITICAL design rule: every FACTUAL claim in the report comes from the
deterministic layers (graph, mismatch detector, KYC). The LLM only writes
prose that CONNECTS those facts. If a fact isn't in the context, the LLM is
instructed to say "Insufficient data" — this is the anti-hallucination
guarantee from ARGUS's defensive Q&A.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..documents.behavior import ObservedBehavior
from ..documents.kyc_generator import CustomerProfile
from ..retrieval.subgraph import Subgraph
from .llm_client import chat
from .mismatch import MismatchReport

_DEFAULT_SYSTEM_PROMPT = """You are a senior FIU (Financial Intelligence Unit) investigator writing a Suspicious Activity Report (SAR).

CRITICAL GROUNDING RULES:
1. Use ONLY the facts provided in the context (fund flow subgraph, behavioral discrepancies, KYC profile). Do NOT invent transactions, amounts, names, or dates.
2. If the context does not contain something, write "Insufficient data" rather than guessing.
3. The fund flow path is MATHEMATICAL TRUTH from the knowledge graph — never contradict it.
4. Write in formal regulatory tone. Be specific: cite amounts, account numbers, and time windows from the context.
5. Highlight discrepancies between the customer's DECLARED profile (KYC) and their OBSERVED fund movement — these are the core red flags.
6. Keep the narrative tight and professional. This will be submitted to regulators."""

# Prefer the operator-authored FIU/STR system prompt (argus/prompts/fiu_str_system_prompt.md);
# fall back to the built-in default if that file is missing.
_FIU_PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "fiu_str_system_prompt.md"
try:
    _SYSTEM_PROMPT = _FIU_PROMPT_FILE.read_text(encoding="utf-8").strip() or _DEFAULT_SYSTEM_PROMPT
except OSError:
    _SYSTEM_PROMPT = _DEFAULT_SYSTEM_PROMPT


@dataclass
class EvidenceContext:
    """All the deterministic inputs the LLM reasons over — assembled before the
    LLM is ever called, so the facts are fixed and auditable."""

    profile: CustomerProfile
    behavior: ObservedBehavior | None
    mismatch: MismatchReport
    subgraph: Subgraph

    def to_context_text(self) -> str:
        """The full grounded context block injected into the LLM prompt."""
        lines = ["=== INVESTIGATION CONTEXT ==="]
        lines.append("\n--- DECLARED CUSTOMER PROFILE (KYC) ---")
        lines.append(self.profile.to_kyc_text())
        lines.append("\n--- OBSERVED BEHAVIOR (from transaction graph) ---")
        if self.behavior:
            lines.append(
                f"Monthly inflow: ₹{self.behavior.monthly_inflow:,.0f}\n"
                f"Max single transaction: ₹{self.behavior.max_single_txn:,}\n"
                f"Typical transaction size: ₹{self.behavior.typical_txn_size:,.0f}\n"
                f"Total transactions: {self.behavior.n_transactions}\n"
                f"Distinct counterparties: {self.behavior.distinct_counterparties}\n"
                f"Cross-border activity: {self.behavior.cross_border}\n"
                f"Structuring pattern detected: {self.behavior.structured_pattern}\n"
                f"Rapid burst detected: {self.behavior.rapid_burst}"
            )
        else:
            lines.append("No transaction history available.")
        lines.append("\n--- BEHAVIORAL DISCREPANCIES (DETERMINISTIC FINDINGS) ---")
        if self.mismatch.findings:
            for f in sorted(self.mismatch.findings, key=lambda x: -x.score):
                lines.append(f"[{f.severity.upper()}] {f.rule}: {f.reason}")
        else:
            lines.append("No discrepancies detected against declared profile.")
        lines.append(f"\nSuspicion score: {self.mismatch.suspicion_score:.0f}/100 ({self.mismatch.risk_band})")
        lines.append("\n--- FUND FLOW SUBGRAPH (k-hop trace) ---")
        lines.append(self.subgraph.to_text())
        return "\n".join(lines)


def build_evidence(
    profile: CustomerProfile,
    behavior: ObservedBehavior | None,
    mismatch: MismatchReport,
    subgraph: Subgraph,
) -> EvidenceContext:
    """Assemble the deterministic evidence (no LLM call). Returns the context
    that ``generate_report`` will ground the LLM on."""
    return EvidenceContext(profile, behavior, mismatch, subgraph)


def generate_report(
    ctx: EvidenceContext, *, llm_cfg=None, narrative_only: bool = False
) -> str:
    """Generate the full SAR evidence package.

    If ``narrative_only`` is False (default), returns the complete package
    (LLM narrative + structured sections). If True, returns just the LLM's
    narrative — useful for the GraphRAG query path."""
    # The LLM narrative — grounded on the assembled context.
    narrative = chat(
        [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _narrative_prompt(ctx)},
        ],
        cfg=llm_cfg,
    )

    if narrative_only:
        return narrative

    # Assemble the full package: structured sections wrap the LLM narrative.
    return _format_package(ctx, narrative)


def _narrative_prompt(ctx: EvidenceContext) -> str:
    return (
        "Write the narrative sections of a Suspicious Activity Report for the "
        "account below. Produce three sections:\n\n"
        "1. EXECUTIVE SUMMARY: 2-3 sentences stating why this account is suspicious.\n"
        "2. FUND FLOW NARRATIVE: Trace the money movement in plain English, grounded "
        "strictly on the subgraph. Then explain the discrepancies between the declared "
        "KYC profile and the observed behaviour, naming the red-flag typologies present.\n"
        "3. RECOMMENDATION (HOW TO PROCEED): the recommended next action to the Principal "
        "Officer, framed as a recommendation not a decision (e.g. file STR within 7 days / "
        "enhanced monitoring / freeze pending review), with the FIU-guided rationale.\n\n"
        "Use ONLY the facts in the context. Cite specific amounts and account numbers. "
        "Use calibrated language (\"appears\", \"is inconsistent with\", \"reasonable grounds of suspicion\").\n\n"
        + ctx.to_context_text()
    )


def _format_package(ctx: EvidenceContext, narrative: str) -> str:
    """Lay out the full FIU evidence package as Markdown."""
    p = ctx.profile
    m = ctx.mismatch
    b = ctx.behavior
    lines = [
        "# SUSPICIOUS ACTIVITY REPORT (SAR)",
        f"**Account:** {p.account_id}    **Customer:** {p.customer_name}",
        f"**Suspicion Score:** {m.suspicion_score:.0f}/100 "
        f"({m.risk_band.upper()} RISK)",
        f"**Generated by:** ARGUS Neuro-Symbolic Intelligence Engine",
        "",
        "---",
        "",
        narrative.strip(),
        "",
        "---",
        "",
        "## RISK ASSESSMENT (Deterministic)",
        "",
        f"- Suspicion score: **{m.suspicion_score:.0f}/100**",
        f"- Risk band: **{m.risk_band}**",
        f"- Findings: {len(m.findings)}",
        "",
    ]
    if m.findings:
        lines.append("## BEHAVIORAL DISCREPANCIES")
        lines.append("")
        for f in sorted(m.findings, key=lambda x: -x.score):
            lines.append(f"- **[{f.severity.upper()}] {f.rule}** — {f.reason}")
        lines.append("")

    lines += [
        "## DECLARED CUSTOMER PROFILE (KYC)",
        "",
        f"- Occupation: {p.declared_occupation}",
        f"- Business type: {p.declared_business_type}",
        f"- Declared monthly income: ₹{p.declared_monthly_income:,}",
        f"- Declared source of funds: {p.declared_source_of_funds}",
        f"- Declared risk appetite: {p.declared_risk_appetite}",
        f"- KYC verification date: {p.kyc_date}",
        "",
        "## TRANSACTION EVIDENCE (Subgraph)",
        "",
        "```",
        ctx.subgraph.to_text(),
        "```",
        "",
        "---",
        "*This report was generated by ARGUS. Factual claims are derived from the "
        "deterministic knowledge graph and mismatch detector; the narrative was "
        "synthesized by GLM-5.2 strictly grounded on those facts.*",
    ]
    return "\n".join(lines)
