"""Ground-truth label assignment.

The fraud-pattern injectors (patterns.py) already know which accounts and
transactions they touched. This module rolls those up into the ``is_fraud``
columns on the ``account`` and ``transaction`` tables — deterministic,
complete, no heuristics.

Why deterministic labelling (and not a risk-score heuristic): the GNN needs
clean ground truth to learn from. A heuristic label would make the model learn
the heuristic, not the underlying topology. The injected patterns ARE the
truth; everything else is legitimate.
"""

from __future__ import annotations

from collections import Counter

import polars as pl

from .patterns import PendingTxn


def label_accounts(
    accounts: pl.DataFrame,
    flagged_account_ids: set[int],
) -> pl.DataFrame:
    """Set ``is_fraud=1`` on every account touched by a fraud injector.

    The generator seeds ``account.is_fraud`` at 0; this promotes the flagged
    ones to 1. Idempotent — safe to call on an already-labelled frame."""
    if accounts.height == 0:
        return accounts
    flagged = pl.lit(False)
    if flagged_account_ids:
        flagged = pl.col("account_id").is_in(list(flagged_account_ids))
    return accounts.with_columns(
        pl.when(flagged).then(1).otherwise(0).cast(pl.Int8).alias("is_fraud")
    )


def label_transactions(
    transactions: pl.DataFrame, fraud_txns: list[PendingTxn]
) -> pl.DataFrame:
    """Stamp ``is_fraud`` + ``fraud_pattern`` on transactions.

    Fraud transactions are matched by the (from, to, amount, approx-time)
    identity the generator wrote them with. Rather than fuzzy-match, the
    generator assigns each fraud txn a stable ``transaction_id`` BEFORE this
    step (see generator.build_fraud_txns), so here we just carry the labels
    forward from the PendingTxn list into the assembled frame.

    The cleanest contract: the caller passes the fraud rows already assembled
    into a frame with ``is_fraud=1`` + ``fraud_pattern`` set, and we only have
    to ensure legit rows carry 0/"". That keeps labelling exact (no
    re-derivation from amounts).
    """
    if transactions.height == 0:
        return transactions
    return transactions.with_columns(
        pl.col("is_fraud").fill_null(0).cast(pl.Int8),
        pl.col("fraud_pattern").fill_null(""),
    )


def label_summary(
    accounts: pl.DataFrame, transactions: pl.DataFrame
) -> dict:
    """Report label coverage — sanity check before training.

    Catches mistakes like "patterns injected but never flagged" or a wildly
    off-target fraud fraction. Printed by the CLI after generation."""
    n_acc = accounts.height
    n_fraud_acc = (
        int(accounts.filter(pl.col("is_fraud") == 1).height) if n_acc else 0
    )
    n_txn = transactions.height
    n_fraud_txn = (
        int(transactions.filter(pl.col("is_fraud") == 1).height) if n_txn else 0
    )
    by_pattern: Counter = Counter()
    if n_txn:
        rows = (
            transactions.filter(pl.col("is_fraud") == 1)
            .group_by("fraud_pattern")
            .len()
            .iter_rows()
        )
        for pat, cnt in rows:
            by_pattern[pat] = int(cnt)
    return {
        "accounts_total": n_acc,
        "accounts_fraud": n_fraud_acc,
        "accounts_fraud_fraction": (n_fraud_acc / n_acc) if n_acc else 0.0,
        "transactions_total": n_txn,
        "transactions_fraud": n_fraud_txn,
        "transactions_fraud_fraction": (n_fraud_txn / n_txn) if n_txn else 0.0,
        "fraud_txns_by_pattern": dict(by_pattern),
    }
