"""Model evaluation — fraud-specific metrics.

Fraud is rare (~3%), so ACCURACY IS MISLEADING (predict "always legit" → 97%
accuracy, useless). The metrics that matter:

    PR-AUC (primary)  — area under precision-recall; sensitive to the rare class
    ROC-AUC           — area under ROC; threshold-independent ranking quality
    precision@k       — of the top-k riskiest accounts, how many are fraud?
                         (this is how a SOC analyst actually uses the model:
                         investigate the top suspicious accounts first)
    recall @ fixed precision — how much fraud we catch while keeping precision usable

Also reports per-pattern recall (does the model catch rings vs chains?) when
ground-truth pattern labels are provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Metrics:
    """All metrics for one split (train/val/test), rendered as a table."""

    split: str
    pr_auc: float
    roc_auc: float
    precision_at_100: float = 0.0
    precision_at_1000: float = 0.0
    recall: float = 0.0          # at the default 0.5 threshold
    precision: float = 0.0       # at the default 0.5 threshold
    n_fraud: int = 0
    n_total: int = 0
    per_pattern_recall: dict[str, float] = field(default_factory=dict)

    def render(self) -> str:
        lines = [
            f"  [{self.split}] PR-AUC={self.pr_auc:.4f}  ROC-AUC={self.roc_auc:.4f}",
            f"          p@100={self.precision_at_100:.2%}  p@1000={self.precision_at_1000:.2%}",
            f"          recall={self.recall:.2%} (thr=0.5)  precision={self.precision:.2%}",
            f"          fraud in split: {self.n_fraud}/{self.n_total} ({self.n_fraud/self.n_total:.2%})"
            if self.n_total else f"          fraud in split: 0/0",
        ]
        if self.per_pattern_recall:
            lines.append("          per-pattern recall:")
            for pat, r in sorted(self.per_pattern_recall.items()):
                lines.append(f"            {pat:16s} {r:.2%}")
        return "\n".join(lines)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,            # P(fraud) per node
    split: str = "test",
    *,
    account_pattern: dict[int, str] | None = None,
    account_ids: np.ndarray | None = None,
) -> Metrics:
    """Compute the full metric bundle for a split.

    ``y_prob`` is the predicted fraud probability for each node (sigmoid of the
    fraud logit). ``account_pattern`` (optional) maps account_id -> the fraud
    pattern that flagged it, for per-pattern recall breakdown.
    """
    from sklearn.metrics import (
        average_precision_score, roc_auc_score, precision_recall_fscore_support,
    )

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)

    # PR-AUC / ROC-AUC — only defined if both classes present.
    pr_auc = float(average_precision_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0
    try:
        roc_auc = float(roc_auc_score(y_true, y_prob)) if y_true.sum() > 0 else 0.0
    except ValueError:
        roc_auc = 0.0

    # Precision@k: sort by predicted risk descending, take top-k, count fraud.
    order = np.argsort(-y_prob)
    def p_at(k: int) -> float:
        k = min(k, len(y_true))
        if k == 0:
            return 0.0
        return float(y_true[order[:k]].sum()) / k

    # Threshold-fixed metrics at 0.5 (the "would we flag this?" cutoff).
    y_pred = (y_prob >= 0.5).astype(int)
    prec, rec, _, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    m = Metrics(
        split=split, pr_auc=pr_auc, roc_auc=roc_auc,
        precision_at_100=p_at(100), precision_at_1000=p_at(1000),
        recall=float(rec), precision=float(prec),
        n_fraud=int(y_true.sum()), n_total=int(len(y_true)),
    )

    # Per-pattern recall: of accounts flagged with pattern X, how many did the
    # model catch (prob >= 0.5)? Shows WHICH topologies the model has learned.
    if account_pattern and account_ids is not None:
        aid_to_prob = {int(a): float(p) for a, p in zip(account_ids, y_prob)}
        by_pattern: dict[str, list[int]] = {}
        for aid, pat in account_pattern.items():
            by_pattern.setdefault(pat, []).append(int(aid))
        for pat, aids in by_pattern.items():
            caught = sum(1 for a in aids if aid_to_prob.get(a, 0.0) >= 0.5)
            m.per_pattern_recall[pat] = caught / len(aids) if aids else 0.0

    return m
