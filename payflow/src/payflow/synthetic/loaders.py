"""Dataset loaders: map external fraud datasets into our schema.

The team decided on IBM AML + PaySim as the base data (team chat, 2:56pm).
These are real Kaggle datasets with their own schemas; this module adapts them
to OUR schema (accounts / transactions with clean FKs) so the rest of the
pipeline — adaptive-kg ingestion, feature engineering, GraphSAGE, ARGUS —
treats them identically to our synthetic generator's output.

Design: schema-agnostic COLUMN MAPPERS, not hardcoded CSV assumptions. Each
loader takes a source frame and projects it through a mapping table, so it
survives minor column-name variations across dataset versions. Missing
optional columns are filled with sane defaults; required columns raise.

Both loaders produce the SAME frame shapes the synthetic generator emits
(account / transaction), so `payflow train` / `payflow investigate` work on
either source with no code changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import polars as pl

from .generator import GeneratedData  # reuse the output contract


# ─── IBM AML Synthetic Dataset ────────────────────────────────────────────
# Kaggle: "IBM AML Synthetic Data" (typical columns). The dataset models mule
# networks, layering, and fan-in/fan-out — exactly our use case. Schema varies
# by release; we map by recognized aliases and default the rest.
#
# Typical columns:
#   Time, From_Bank, From_Account, To_Bank, To_Account, Amount, Currency,
#   Received, Payment_Type, Is_Laundering

_IBM_TXN_ALIASES = {
    "timestamp":   ["Time", "Timestamp", "time", "ts"],
    "from_bank":   ["From_Bank", "from_bank"],
    "from_account":["From_Account", "from_account", "Originator_Account"],
    "to_bank":     ["To_Bank", "to_bank"],
    "to_account":  ["To_Account", "to_account", "Beneficiary_Account"],
    "amount":      ["Amount", "amount", "Amount_Paid"],
    "currency":    ["Currency", "currency"],
    "payment_type":["Payment_Type", "Format", "payment_type"],
    "is_fraud":    ["Is_Laundering", "is_laundering", "IsFraud"],
}


def load_ibm_aml(transactions_csv: str | Path) -> GeneratedData:
    """Load the IBM AML dataset into our schema.

    Reads the transactions CSV (the dataset's main table), extracts the
    distinct account set, maps columns to ours, and assigns deterministic
    integer account_ids (the source uses bank+account strings)."""
    df = _read_any(transactions_csv)

    def pick(aliases: list[str]):
        for a in aliases:
            if a in df.columns:
                return df[a]
        return None

    # ── account extraction: union of all from/to accounts, stable ids ──────
    from_col = pick(_IBM_TXN_ALIASES["from_account"])
    to_col = pick(_IBM_TXN_ALIASES["to_account"])
    if from_col is None or to_col is None:
        raise ValueError(
            "IBM AML: could not find From_Account / To_Account columns. "
            f"Got: {df.columns}")

    # Build a stable account-name -> integer-id map.
    from_bank = pick(_IBM_TXN_ALIASES["from_bank"])
    to_bank = pick(_IBM_TXN_ALIASES["to_bank"])
    from_key = _account_keys(from_col, from_bank)
    to_key = _account_keys(to_col, to_bank)
    all_keys = sorted(set(from_key) | set(to_key))
    key_to_id = {k: i + 1 for i, k in enumerate(all_keys)}

    # Fraud account set: any account appearing in a laundering row.
    is_fraud_col = pick(_IBM_TXN_ALIASES["is_fraud"])
    fraud_mask = (
        is_fraud_col.cast(pl.Int8) == 1 if is_fraud_col is not None
        else pl.lit(False)
    )

    accounts = pl.DataFrame({
        "account_id": list(key_to_id.values()),
        "account_key": list(key_to_id.keys()),
    }).with_columns(
        customer_name=pl.lit("(unknown)"),
        account_type=pl.lit("current"),
        country=pl.lit("IN"),
        kyc_status=pl.lit("full"),
        opened_at=pl.lit("2024-01-01").str.to_datetime(),
        is_fraud=pl.col("account_id").is_in(
            _fraud_account_ids(from_key, to_key, fraud_mask, key_to_id)
        ).cast(pl.Int8),
    ).drop("account_key")

    # ── transactions ───────────────────────────────────────────────────────
    amount = pick(_IBM_TXN_ALIASES["amount"])
    ts = pick(_IBM_TXN_ALIASES["timestamp"])
    ptype = pick(_IBM_TXN_ALIASES["payment_type"])
    currency = pick(_IBM_TXN_ALIASES["currency"])

    transactions = pl.DataFrame({
        "from_account_id": [key_to_id[k] for k in from_key],
        "to_account_id": [key_to_id[k] for k in to_key],
    }).with_columns(
        transaction_id=pl.int_range(1, pl.len() + 1),
        amount=(amount.fill_null(0).cast(pl.Int64) if amount is not None
                else pl.lit(0)),
        channel=_map_channel(ptype) if ptype is not None else pl.lit("neft"),
        is_fraud=fraud_mask.cast(pl.Int8),
        fraud_pattern=pl.when(fraud_mask).then(pl.lit("ibm_aml_laundering"))
                        .otherwise(pl.lit("")),
        merchant_id=pl.lit(None).cast(pl.Int64),
    )
    if ts is not None:
        transactions = transactions.with_columns(
            created_at=_parse_time(ts),
        )
    else:
        transactions = transactions.with_columns(
            created_at=pl.lit("2026-06-01").str.to_datetime(),
        )

    report = {"source": "ibm_aml", "n_accounts": accounts.height,
              "n_transactions": transactions.height,
              "fraud_fraction": float(accounts["is_fraud"].mean() or 0)}
    return GeneratedData(
        merchant=_empty_merchants(), account=accounts,
        card=_empty("card"), beneficiary=_empty("beneficiary"),
        transaction=transactions, report=report,
    )


# ─── PaySim (Mobile Money) ────────────────────────────────────────────────
# Kaggle: "PaySim". Columns: step, type, amount, nameOrig, nameDest,
# oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest, isFraud.
# Transaction types: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER.
# PaySim is perfect for channel differentiation + rapid layering flows.

_PAYSIM_TYPE_TO_CHANNEL = {
    "CASH_IN": "imps", "CASH_OUT": "imps", "TRANSFER": "rtgs",
    "PAYMENT": "upi", "DEBIT": "card",
}


def load_paysim(transactions_csv: str | Path) -> GeneratedData:
    """Load the PaySim mobile-money dataset into our schema."""
    df = _read_any(transactions_csv)

    def pick(names): 
        return next((df[n] for n in names if n in df.columns), None)

    orig = pick(["nameOrig", "nameorig", "Origin"])
    dest = pick(["nameDest", "namedest", "Destination"])
    if orig is None or dest is None:
        raise ValueError(f"PaySim: missing nameOrig/nameDest. Got: {df.columns}")

    amount = pick(["amount", "Amount"])
    is_fraud = pick(["isFraud", "isfraud", "fraud"])
    txn_type = pick(["type", "Type"])
    step = pick(["step", "Step"])

    all_keys = sorted(set(orig.to_list()) | set(dest.to_list()))
    key_to_id = {k: i + 1 for i, k in enumerate(all_keys)}

    accounts = pl.DataFrame({
        "account_id": list(key_to_id.values()),
    }).with_columns(
        customer_name=pl.lit("(paysim)"),
        account_type=pl.lit("wallet"),
        country=pl.lit("IN"),
        kyc_status=pl.lit("full"),
        opened_at=pl.lit("2024-01-01").str.to_datetime(),
        is_fraud=pl.lit(0).cast(pl.Int8),
    )

    # Flag accounts involved in any fraudulent transaction.
    if is_fraud is not None:
        fraud_orig = set(orig.filter(is_fraud.cast(pl.Int8) == 1).to_list())
        fraud_dest = set(dest.filter(is_fraud.cast(pl.Int8) == 1).to_list())
        fraud_accts = {key_to_id[k] for k in (fraud_orig | fraud_dest) if k in key_to_id}
        accounts = accounts.with_columns(
            is_fraud=pl.col("account_id").is_in(sorted(fraud_accts)).cast(pl.Int8)
        )

    transactions = pl.DataFrame({
        "from_account_id": [key_to_id[k] for k in orig.to_list()],
        "to_account_id": [key_to_id[k] for k in dest.to_list()],
    }).with_columns(
        transaction_id=pl.int_range(1, pl.len() + 1),
        amount=(amount.fill_null(0).cast(pl.Int64) if amount is not None else pl.lit(0)),
        channel=_map_channel(txn_type, mapping=_PAYSIM_TYPE_TO_CHANNEL)
                if txn_type is not None else pl.lit("upi"),
        is_fraud=((is_fraud.cast(pl.Int8)) if is_fraud is not None else pl.lit(0)),
        fraud_pattern=pl.when(
            (is_fraud.cast(pl.Int8) == 1) if is_fraud is not None else pl.lit(False)
        ).then(pl.lit("paysim_fraud")).otherwise(pl.lit("")),
        merchant_id=pl.lit(None).cast(pl.Int64),
    )
    # PaySim `step` is a 1-hour unit; convert to a timestamp from a base.
    transactions = transactions.with_columns(
        created_at=(pl.lit("2026-01-01").str.to_datetime()
                    + pl.duration(hours=(step.fill_null(0).cast(pl.Int64)
                                         if step is not None else pl.lit(0))))
    )

    report = {"source": "paysim", "n_accounts": accounts.height,
              "n_transactions": transactions.height,
              "fraud_fraction": float(accounts["is_fraud"].mean() or 0)}
    return GeneratedData(
        merchant=_empty_merchants(), account=accounts,
        card=_empty("card"), beneficiary=_empty("beneficiary"),
        transaction=transactions, report=report,
    )


# ─── shared helpers ───────────────────────────────────────────────────────


def _read_any(path: str | Path) -> pl.DataFrame:
    """Read CSV or parquet by extension. Polars auto-detects compression."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pl.read_parquet(p)
    return pl.read_csv(p)


def _account_keys(acct_col, bank_col):
    """Composite account key (bank|account) if bank present, else account name."""
    if bank_col is None:
        return [str(x) for x in acct_col.to_list()]
    return [f"{b}|{a}" for a, b in zip(acct_col.to_list(), bank_col.to_list())]


def _fraud_account_ids(from_keys, to_keys, fraud_mask, key_to_id):
    """Account ids touched by a fraud row (from or to side)."""
    fm = fraud_mask.to_list()
    ids = set()
    for fk, tk, is_f in zip(from_keys, to_keys, fm):
        if is_f:
            ids.add(key_to_id[fk]); ids.add(key_to_id[tk])
    return sorted(ids)


def _map_channel(type_col, mapping=None) -> pl.Expr:
    """Map a free-text payment-type column to our channel vocabulary via replace."""
    mapping = mapping or {"WIRE": "rtgs", "ACH": "neft", "CHECK": "neft",
                          "CASH": "imps", "CARD": "card", "CRYPTO": "card"}
    return (type_col.cast(pl.Utf8).str.to_uppercase()
            .replace_strict(mapping, default="neft", return_dtype=pl.Utf8))


def _parse_time(col) -> pl.Expr:
    """Parse a timestamp-ish column. Falls back to a string-to-datetime cast."""
    # IBM AML Time is often a float epoch; try numeric, else string parse.
    try:
        return pl.from_epoch(col.cast(pl.Int64), time_unit="s")
    except Exception:
        return col.cast(pl.Utf8).str.to_datetime(strict=False)


def _empty_merchants() -> pl.DataFrame:
    return pl.DataFrame(schema={
        "merchant_id": pl.Int64, "name": pl.Utf8, "category": pl.Utf8,
        "country": pl.Utf8, "risk_tier": pl.Int8, "created_at": pl.Datetime("us"),
    })


def _empty(name: str) -> pl.DataFrame:
    schemas = {
        "card": {"card_id": pl.Int64, "account_id": pl.Int64, "card_type": pl.Utf8,
                 "status": pl.Utf8, "issued_at": pl.Datetime("us")},
        "beneficiary": {"beneficiary_id": pl.Int64, "account_id": pl.Int64,
                        "counterparty_account_id": pl.Int64, "nickname": pl.Utf8,
                        "added_at": pl.Datetime("us")},
    }
    return pl.DataFrame(schema=schemas[name])
