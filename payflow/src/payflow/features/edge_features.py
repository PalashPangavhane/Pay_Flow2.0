"""Edge features for transaction edges.

Each transaction edge (from_account -> to_account) carries:

    [log_amount, channel_code, is_high_value, hour_of_day]

``log_amount`` (not raw amount) so the magnitude is comparable across channels.
``channel_code`` is an integer encoding of the payment rail. These let the
GraphSAGE message function weight neighborhood aggregation by edge type/size.
"""

from __future__ import annotations

import polars as pl

# Stable channel encoding (the GNN sees integers; decode for display only).
CHANNEL_CODES = {
    "imps": 0, "upi": 1, "rtgs": 2, "neft": 3, "card": 4,
}
CHANNEL_DIM = len(CHANNEL_CODES)  # used for one-hot width if expanded later

# "High value" threshold for the binary edge flag (INR). Below RBI large-value
# reporting context but well above typical retail.
HIGH_VALUE_THRESHOLD = 200_000


def compute_edge_features(transactions: pl.DataFrame) -> pl.DataFrame:
    """Return transactions with edge-feature columns added. Preserves row order
    and the from/to/amount columns the graph builder needs."""
    if transactions.height == 0:
        return transactions.with_columns(
            log_amount=pl.lit(0.0),
            channel_code=pl.lit(0),
            is_high_value=pl.lit(0),
            hour_of_day=pl.lit(0),
        )
    return transactions.with_columns(
        # log1p(amount) compresses the wide amount range into something the
        # GNN can aggregate stably (raw amounts span 100..2,000,000). Native
        # expr is far faster than map_elements over 1M rows.
        log_amount=pl.col("amount").cast(pl.Float64).log1p(),
        # replace_strict maps known channels; unknown -> 0 (treated as IMPS-like).
        channel_code=pl.col("channel").replace_strict(
            CHANNEL_CODES, default=0, return_dtype=pl.Int8
        ),
        is_high_value=(pl.col("amount") >= HIGH_VALUE_THRESHOLD).cast(pl.Int8),
        hour_of_day=pl.col("created_at").dt.hour().cast(pl.Int8),
    ).with_columns(
        # Normalize hour to [0,1] so it's on the same scale as other features.
        hour_of_day_norm=(pl.col("hour_of_day") / 23.0),
    )


EDGE_FEATURE_COLUMNS = [
    "log_amount", "channel_code", "is_high_value", "hour_of_day_norm",
]
EDGE_FEATURE_DIM = len(EDGE_FEATURE_COLUMNS)
