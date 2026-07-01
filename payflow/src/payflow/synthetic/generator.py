"""Schema-driven synthetic fund-flow generator.

Produces five labelled Polars frames (merchant, account, card, beneficiary,
transaction) conforming to ``schema.sql``. The flow is:

    1. generate legitimate accounts / merchants / cards / beneficiaries
    2. generate legitimate account→account transactions (background activity)
    3. inject fraud patterns (mule rings, layering chains, cycles, smurfing)
       using a reserved pool of accounts, drawing every knob from config
    4. label accounts + transactions from the injector ground truth

Every behavioural knob (counts, amounts, decays, windows, pattern mix) comes
from ``PayflowConfig`` (conf/payflow.toml). Change the data, not the code.

Output sinks (CLI picks one):
    - ``to_postgres(dsn)`` — write into the source DB adaptive-kg reads
    - ``to_parquet(dir)``   — file sink, no DB needed (used by unit tests)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ..config import PayflowConfig
from . import patterns
from .labels import label_accounts, label_summary


# ─── name pools (small, deterministic, seeded) ───────────────────────────

_FIRST = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Ananya", "Diya", "Saanvi", "Aadhya", "Kavya", "Pari",
    "Riya", "Myra", "Anika", "Navya",
]
_LAST = [
    "Sharma", "Verma", "Patel", "Gupta", "Singh", "Kumar", "Mehta", "Reddy",
    "Nair", "Joshi", "Iyer", "Das", "Bose", "Rao", "Khan",
]
_MERCHANT_WORDS = [
    "Metro", "Bazaar", "Mart", "Stores", "Traders", "Enterprises", "Hub",
    "Outlet", "Deals", "Express",
]
_MERCHANT_PREFIX = [
    "Sai", "Royal", "City", "Global", "Prime", "Star", "Sun", "Moon", "Quick",
]
_CATEGORIES = [
    "retail", "retail", "retail", "food", "food", "travel", "fuel", "utility",
    "entertainment", "gambling",
]
_ACCOUNT_TYPES = ["savings", "savings", "savings", "current", "wallet"]
_KYC = ["full", "full", "full", "minimal", "none"]


@dataclass
class GeneratedData:
    """The five frames + the generation report (label coverage etc.)."""

    merchant: pl.DataFrame
    account: pl.DataFrame
    card: pl.DataFrame
    beneficiary: pl.DataFrame
    transaction: pl.DataFrame
    report: dict

    def to_parquet(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in ("merchant", "account", "card", "beneficiary", "transaction"):
            getattr(self, name).write_parquet(out_dir / f"{name}.parquet")
        (out_dir / "report.json").write_text(
            __import__("json").dumps(self.report, indent=2, default=str)
        )


# ─── generation ───────────────────────────────────────────────────────────


def generate(cfg: PayflowConfig, *, now: datetime | None = None) -> GeneratedData:
    """Produce the full labelled dataset from config. Deterministic given
    ``cfg.scale.random_seed``."""
    rng = random.Random(cfg.scale.random_seed)
    np_rng = np.random.default_rng(cfg.scale.random_seed)
    now = now or datetime(2026, 6, 1, tzinfo=UTC)
    s, syn = cfg.scale, cfg.synthetic

    # ── 1. merchants ──────────────────────────────────────────────────────
    merchant = _gen_merchants(rng, s.n_merchants, syn.geography)

    # ── 2. accounts ───────────────────────────────────────────────────────
    account = _gen_accounts(rng, np_rng, s.n_accounts, syn.geography, now)

    # ── 3. cards + beneficiaries ──────────────────────────────────────────
    card = _gen_cards(rng, account, s.n_cards_per_account, now)
    beneficiary = _gen_beneficiaries(rng, account, s.n_beneficiaries_per_account, now)

    # ── 4. background (legit) transactions ────────────────────────────────
    legit_txns = _gen_legit_transactions(
        rng, np_rng, account, merchant, s.avg_txn_per_account, syn, now
    )

    # ── 5. fraud injection ────────────────────────────────────────────────
    # Reserve a pool of accounts for fraud. The fraud budget (how many accounts
    # end up labelled) is derived below from target_fraud_fraction; this pool is
    # just the draw source, sized to the full population. Patterns reuse accounts
    # within a pattern but draw fresh ones across patterns to keep topologies
    # clean (recycling only kicks in if the pool is exhausted).
    flagged: set[int] = set()
    all_account_ids = account["account_id"].to_list()
    pool = list(all_account_ids)
    rng.shuffle(pool)
    pool_iter = iter(pool)

    fraud_txns: list[patterns.PendingTxn] = []
    pats = syn.patterns
    fmin, fmax = syn.money.fraud_min, syn.money.fraud_max

    def take(n: int) -> list[int]:
        # `nonlocal` so the recycle branch can rebind the outer pool_iter.
        # Without it, the assignment below would make Python treat pool_iter
        # as local to this closure (UnboundLocalError on the first next()).
        nonlocal pool_iter
        out = []
        for _ in range(n):
            try:
                out.append(next(pool_iter))
            except StopIteration:
                # Pool exhausted: recycle accounts. Patterns stay topologically
                # valid even if an account appears in >1 pattern.
                pool2 = list(all_account_ids)
                rng.shuffle(pool2)
                pool_iter = iter(pool2)
                try:
                    out.append(next(pool_iter))
                except StopIteration:
                    break
        return out

    # Each pattern config carries its own count knob + size range; build a
    # per-injector spec so we only pass the kwargs that injector accepts.
    specs = [
        ("mule_ring", patterns.inject_mule_ring, pats.mule_ring,
         dict(ring_size=pats.mule_ring.ring_size, hub_benefit=pats.mule_ring.hub_benefit),
         pats.mule_ring.n_rings),
        ("layering_chain", patterns.inject_layering_chain, pats.layering_chain,
         dict(chain_depth=pats.layering_chain.chain_depth,
              decay_per_hop=pats.layering_chain.decay_per_hop),
         pats.layering_chain.n_chains),
        ("cycle", patterns.inject_cycle, pats.cycle,
         dict(cycle_length=pats.cycle.cycle_length),
         pats.cycle.n_cycles),
        ("smurfing", patterns.inject_smurfing, pats.smurfing,
         dict(shards=pats.smurfing.shards, threshold=pats.smurfing.threshold),
         pats.smurfing.n_smurfs),
    ]
    # Fraud budget: cap total flagged accounts at target_fraud_fraction of the
    # population. The per-pattern `n_*` config values are UPPER BOUNDS — we stop
    # injecting the moment the budget is hit, so the final fraud fraction is
    # controllable regardless of how the counts are sized. Without this cap the
    # flagged set balloons (small datasets saw 75%+ fraud because pattern counts
    # were sized for 100k accounts but applied to 10k).
    #
    # Split the budget evenly across enabled patterns so no single pattern
    # (mule_ring runs first) starves the others — the GNN needs all four
    # topologies present to learn them.
    enabled_patterns = [sp for sp in specs if sp[2].enabled]
    n_enabled = max(1, len(enabled_patterns))
    total_budget = max(50, int(s.n_accounts * s.target_fraud_fraction))
    per_pattern_budget = max(20, total_budget // n_enabled)

    for _name, inj, cfg_block, kwargs, n_instances in specs:
        if not cfg_block.enabled:
            continue
        per_instance = _max_accounts_per_instance(cfg_block)
        pattern_flagged = 0
        for _ in range(n_instances):
            if pattern_flagged >= per_pattern_budget:
                break  # this pattern's share of the budget exhausted
            batch = take(per_instance + 2)
            if len(batch) < 3:
                continue
            result = inj(
                rng, batch,
                merchant_id=None,
                window_hours=cfg_block.window_hours,
                fraud_min=fmin, fraud_max=fmax,
                origin=now,
                **kwargs,
            )
            fraud_txns.extend(result.txns)
            new_flags = result.flagged_accounts - flagged
            flagged.update(result.flagged_accounts)
            pattern_flagged += len(new_flags)

    # Build the fraud-transaction frame with stable IDs and labels.
    fraud_frame = _fraud_txns_to_frame(fraud_txns, start_id=legit_txns.height + 1)

    # ── 6. assemble + label ───────────────────────────────────────────────
    transaction = pl.concat([legit_txns, fraud_frame], how="vertical_relaxed")
    account = label_accounts(account, flagged)
    report = label_summary(account, transaction)
    report["n_injected_patterns"] = len(fraud_txns)
    report["target_fraud_fraction"] = s.target_fraud_fraction
    return GeneratedData(merchant, account, card, beneficiary, transaction, report)


# ─── legit frame builders ─────────────────────────────────────────────────


def _gen_merchants(
    rng: random.Random, n: int, geo
) -> pl.DataFrame:
    rows = []
    for i in range(1, n + 1):
        country = rng.choices(geo.countries, k=1)[0]
        risk = 0
        if country in geo.high_risk_countries:
            risk = rng.choices([1, 2], weights=[0.6, 0.4])[0]
        elif rng.random() < 0.05:
            risk = 1
        rows.append(
            {
                "merchant_id": i,
                "name": f"{rng.choice(_MERCHANT_PREFIX)} {rng.choice(_MERCHANT_WORDS)} {i}",
                "category": rng.choice(_CATEGORIES),
                "country": country,
                "risk_tier": risk,
                "created_at": datetime(2024, 1, 1, tzinfo=UTC)
                + timedelta(days=rng.randint(0, 500)),
            }
        )
    return pl.DataFrame(rows, schema={
        "merchant_id": pl.Int64, "name": pl.Utf8, "category": pl.Utf8,
        "country": pl.Utf8, "risk_tier": pl.Int8, "created_at": pl.Datetime("us"),
    })


def _gen_accounts(
    rng: random.Random, np_rng, n: int, geo, now: datetime
) -> pl.DataFrame:
    ids = np.arange(1, n + 1, dtype=np.int64)
    countries = rng.choices(geo.countries, k=n)
    ages_days = np_rng.integers(1, 2000, size=n)
    opened = [now - timedelta(days=int(d)) for d in ages_days]
    names = [f"{rng.choice(_FIRST)} {rng.choice(_LAST)}" for _ in range(n)]
    return pl.DataFrame(
        {
            "account_id": ids,
            "customer_name": names,
            "account_type": rng.choices(_ACCOUNT_TYPES, k=n),
            "country": countries,
            "kyc_status": rng.choices(_KYC, k=n),
            "opened_at": opened,
            "is_fraud": np.zeros(n, dtype=np.int8),
        },
        schema={
            "account_id": pl.Int64, "customer_name": pl.Utf8, "account_type": pl.Utf8,
            "country": pl.Utf8, "kyc_status": pl.Utf8, "opened_at": pl.Datetime("us"),
            "is_fraud": pl.Int8,
        },
    )


def _gen_cards(
    rng: random.Random, account: pl.DataFrame, lo_hi, now: datetime
) -> pl.DataFrame:
    rows = []
    cid = 1
    for acc_id in account["account_id"].to_list():
        n = rng.randint(*lo_hi)
        for _ in range(n):
            issued = now - timedelta(days=rng.randint(1, 1500))
            rows.append(
                {
                    "card_id": cid,
                    "account_id": acc_id,
                    "card_type": rng.choice(["debit", "debit", "credit"]),
                    "status": rng.choices(["active", "blocked"], weights=[0.97, 0.03])[0],
                    "issued_at": issued,
                }
            )
            cid += 1
    return pl.DataFrame(rows, schema={
        "card_id": pl.Int64, "account_id": pl.Int64, "card_type": pl.Utf8,
        "status": pl.Utf8, "issued_at": pl.Datetime("us"),
    })


def _gen_beneficiaries(
    rng: random.Random, account: pl.DataFrame, lo_hi, now: datetime
) -> pl.DataFrame:
    rows = []
    bid = 1
    acc_ids = account["account_id"].to_list()
    for acc_id in acc_ids:
        n = rng.randint(*lo_hi)
        if n == 0:
            continue
        counterparties = rng.sample(acc_ids, min(n, len(acc_ids)))
        for cp in counterparties:
            if cp == acc_id:
                continue
            rows.append(
                {
                    "beneficiary_id": bid,
                    "account_id": acc_id,
                    "counterparty_account_id": cp,
                    "nickname": f"{rng.choice(_FIRST)}{rng.randint(1,99)}",
                    "added_at": now - timedelta(days=rng.randint(1, 1000)),
                }
            )
            bid += 1
    return pl.DataFrame(rows, schema={
        "beneficiary_id": pl.Int64, "account_id": pl.Int64,
        "counterparty_account_id": pl.Int64, "nickname": pl.Utf8,
        "added_at": pl.Datetime("us"),
    })


def _gen_legit_transactions(
    rng: random.Random, np_rng, account: pl.DataFrame, merchant: pl.DataFrame,
    avg_per_account: float, syn, now: datetime,
) -> pl.DataFrame:
    """Background P2P + merchant activity. Amounts are log-normal-ish (most
    small, long right tail). Every row is ``is_fraud=0``."""
    acc_ids = account["account_id"].to_list()
    n_acc = len(acc_ids)
    n_txn = int(n_acc * avg_per_account)
    mids = merchant["merchant_id"].to_list()

    # Sender/receiver sampling: weighted so a few accounts transact a lot
    # (long-tail degree distribution — more realistic than uniform).
    weights = np_rng.exponential(scale=1.0, size=n_acc)
    weights /= weights.sum()
    src_idx = np_rng.choice(n_acc, size=n_txn, p=weights)
    dst_idx = np_rng.choice(n_acc, size=n_txn, p=weights)

    # Log-normal amounts in INR, clipped to [min, max].
    mu = float(np.log(max(syn.money.legit_mean, 1.0)))
    sigma = float(syn.money.legit_sigma) / 20_000.0 + 0.5
    amounts = np.exp(np_rng.normal(mu, sigma, size=n_txn)).astype(np.int64)
    amounts = np.clip(amounts, syn.money.legit_min, syn.money.legit_max)

    channels = rng.choices(
        ["imps", "upi", "rtgs", "neft", "card"],
        weights=[syn.channels.imps, syn.channels.upi, syn.channels.rtgs,
                 syn.channels.neft, syn.channels.card],
        k=n_txn,
    )
    # ~40% of transactions are merchant payments (carry a merchant_id).
    merchant_link = [rng.choice(mids) if rng.random() < 0.4 else None for _ in range(n_txn)]
    times = [now - timedelta(days=rng.uniform(0, 90)) for _ in range(n_txn)]

    src_ids = np.asarray(acc_ids)[src_idx]
    dst_ids = np.asarray(acc_ids)[dst_idx]
    # Avoid self-loops in legit traffic (shift any i where src==dst).
    self_loop = src_ids == dst_ids
    if self_loop.any():
        dst_ids = np.where(self_loop, np.roll(dst_ids, 1), dst_ids)

    return pl.DataFrame(
        {
            "transaction_id": np.arange(1, n_txn + 1, dtype=np.int64),
            "from_account_id": src_ids.astype(np.int64),
            "to_account_id": dst_ids.astype(np.int64),
            "merchant_id": merchant_link,
            "amount": amounts,
            "channel": channels,
            "is_fraud": np.zeros(n_txn, dtype=np.int8),
            "fraud_pattern": [""] * n_txn,
            "created_at": times,
        },
        schema={
            "transaction_id": pl.Int64, "from_account_id": pl.Int64,
            "to_account_id": pl.Int64, "merchant_id": pl.Int64,
            "amount": pl.Int64, "channel": pl.Utf8, "is_fraud": pl.Int8,
            "fraud_pattern": pl.Utf8, "created_at": pl.Datetime("us"),
        },
    )


# ─── fraud frame assembly ─────────────────────────────────────────────────


def _fraud_txns_to_frame(
    fraud_txns: list[patterns.PendingTxn], start_id: int
) -> pl.DataFrame:
    """Convert injector output into a transaction frame with stable IDs and
    labels already set. The legit frame occupies IDs [1..start_id-1]."""
    if not fraud_txns:
        return pl.DataFrame(schema={
            "transaction_id": pl.Int64, "from_account_id": pl.Int64,
            "to_account_id": pl.Int64, "merchant_id": pl.Int64,
            "amount": pl.Int64, "channel": pl.Utf8, "is_fraud": pl.Int8,
            "fraud_pattern": pl.Utf8, "created_at": pl.Datetime("us"),
        })
    rows = []
    for i, t in enumerate(fraud_txns, start=start_id):
        rows.append(
            {
                "transaction_id": i,
                "from_account_id": t.from_account_id,
                "to_account_id": t.to_account_id,
                "merchant_id": None,
                "amount": t.amount,
                "channel": t.channel,
                "is_fraud": 1,
                "fraud_pattern": t.pattern,
                "created_at": t.created_at,
            }
        )
    return pl.DataFrame(rows, schema={
        "transaction_id": pl.Int64, "from_account_id": pl.Int64,
        "to_account_id": pl.Int64, "merchant_id": pl.Int64,
        "amount": pl.Int64, "channel": pl.Utf8, "is_fraud": pl.Int8,
        "fraud_pattern": pl.Utf8, "created_at": pl.Datetime("us"),
    })


# ─── helpers for sizing fraud pools ───────────────────────────────────────

# Map each pattern config block to the (min,max) field describing how many
# nodes one instance consumes — used to batch from the reserved account pool.
_SIZE_FIELD = {
    "MuleRing": "ring_size",
    "LayeringChain": "chain_depth",
    "Cycle": "cycle_length",
    "Smurfing": "shards",
}


def _max_accounts_per_instance(cfg_block) -> int:
    """Upper bound on distinct accounts one instance can consume — used to
    batch from the reserved pool. Uses the high end of the pattern's size
    range, +2 for hub/cashout/sink where applicable."""
    field = _SIZE_FIELD.get(type(cfg_block).__name__, "ring_size")
    lo_hi = getattr(cfg_block, field, (2, 2))
    return int(lo_hi[1]) + 2


# ─── timezone shim (Python 3.11 has datetime.UTC only from 3.11) ─────────

try:
    from datetime import UTC  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - Python <3.11 fallback
    from datetime import timezone
    UTC = timezone.utc
