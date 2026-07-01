"""Fraud-pattern injectors.

Each function takes a pool of "compromised" accounts and produces a list of
``PendingTxn`` edges that, when written to the transactions table, realize a
recognizable fraud topology (mule ring, layering chain, cycle, smurfing).

These four shapes are what GraphSAGE has to learn to detect. The topologies are
deliberately distinct so the model can develop different internal
representations for each:

    mule ring       — one hub with high in-degree, fans out (star)
    layering chain  — a long directed path with decaying amounts
    cycle           — a directed cycle (money returns to origin)
    smurfing        — many parallel small edges between the same two nodes

All amount/decay/window maths lives here so it is unit-testable without a
database.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class PendingTxn:
    """A transaction edge not yet written to the DB.

    ``pattern`` is the diagnostic tag (NOT a model feature) used by the
    evaluator to break down recall per pattern type."""

    from_account_id: int
    to_account_id: int
    amount: int
    channel: str
    created_at: datetime
    pattern: str  # 'mule_ring' | 'layering_chain' | 'cycle' | 'smurfing'

    def involved_accounts(self) -> set[int]:
        return {self.from_account_id, self.to_account_id}


@dataclass
class PatternResult:
    """All edges produced by one pattern instance + the accounts it flagged."""

    txns: list[PendingTxn] = field(default_factory=list)
    flagged_accounts: set[int] = field(default_factory=set)

    def add(self, txn: PendingTxn) -> None:
        self.txns.append(txn)
        self.flagged_accounts.update(txn.involved_accounts())


# ─── helpers ──────────────────────────────────────────────────────────────


def _sample_range(rng: random.Random, lo_hi: tuple[int, int]) -> int:
    """Inclusive uniform sample from a (min, max) pair."""
    lo, hi = lo_hi
    return rng.randint(lo, hi)


def _window_start(rng: random.Random, origin: datetime, window_hours: int) -> datetime:
    """Pick a random start time within ``window_hours`` before ``origin``.

    Patterns are compressed into short windows (hours, not days) — that
    velocity itself is a fraud signal the GNN should pick up."""
    span = timedelta(hours=window_hours)
    back = rng.uniform(0, span.total_seconds())
    return origin - timedelta(seconds=back)


def _stagger(
    rng: random.Random, start: datetime, n_steps: int, window_hours: int
) -> list[datetime]:
    """Return ``n_steps`` increasing timestamps within ``window_hours`` of start.

    Edges within a pattern are time-ordered (a chain flows forward in time)."""
    end = start + timedelta(hours=window_hours)
    secs = sorted(rng.uniform(0, (end - start).total_seconds()) for _ in range(n_steps))
    return [start + timedelta(seconds=s) for s in secs]


# ─── pattern: mule ring ───────────────────────────────────────────────────


def inject_mule_ring(
    rng: random.Random,
    accounts: list[int],
    *,
    merchant_id: int | None,
    ring_size: tuple[int, int],
    hub_benefit: float,
    window_hours: int,
    fraud_min: int,
    fraud_max: int,
    origin: datetime,
) -> PatternResult:
    """Star topology: ``n`` leaves each send to a central hub; the hub forwards
    ``hub_benefit`` of its total inflow out to a cash-out account.

    Leaves -> hub (n inflows), hub -> cashout (1 large outflow). The hub ends
    up with very high in-degree + one large outflow — a recognizable mule
    signature."""
    if len(accounts) < 4:
        return PatternResult()
    res = PatternResult()
    n_leaves = _sample_range(rng, ring_size)
    # Need: 1 hub + n_leaves leaves + 1 cashout, all distinct.
    need = n_leaves + 2
    if len(accounts) < need:
        n_leaves = len(accounts) - 2
    picks = rng.sample(accounts, n_leaves + 2)
    hub, cashout, *leaves = picks

    start = _window_start(rng, origin, window_hours)
    channel = rng.choice(["imps", "upi", "neft"])
    total_in = 0
    for leaf in leaves:
        amt = rng.randint(fraud_min, fraud_max)
        total_in += amt
        ts = start + timedelta(seconds=rng.uniform(0, window_hours * 3600 * 0.3))
        res.add(
            PendingTxn(leaf, hub, amt, channel, ts, "mule_ring")
        )
    # Hub fans out (benefit) to the cash-out account as one consolidated edge.
    out_amt = max(1, int(total_in * hub_benefit))
    res.add(
        PendingTxn(hub, cashout, out_amt, channel,
                   start + timedelta(hours=window_hours * 0.8), "mule_ring")
    )
    return res


# ─── pattern: layering chain ──────────────────────────────────────────────


def inject_layering_chain(
    rng: random.Random,
    accounts: list[int],
    *,
    merchant_id: int | None,
    chain_depth: tuple[int, int],
    decay_per_hop: float,
    window_hours: int,
    fraud_min: int,
    fraud_max: int,
    origin: datetime,
) -> PatternResult:
    """Directed path: source -> a1 -> a2 -> ... -> sink, with amount * decay at
    each hop (each intermediary skims a cut). Long paths of pass-through
    accounts with decaying amounts are a hallmark of layering."""
    depth = _sample_range(rng, chain_depth)
    need = depth + 1  # depth edges need depth+1 nodes
    if len(accounts) < need:
        depth = len(accounts) - 1
    if depth < 2:
        return PatternResult()
    chain = rng.sample(accounts, depth + 1)

    start = _window_start(rng, origin, window_hours)
    timestamps = _stagger(rng, start, depth, window_hours)
    amount = rng.randint(fraud_min, fraud_max)
    channel = rng.choice(["rtgs", "neft", "imps"])
    res = PatternResult()
    for i in range(depth):
        amount = max(1, int(amount * decay_per_hop)) if i > 0 else amount
        res.add(
            PendingTxn(chain[i], chain[i + 1], amount, channel, timestamps[i],
                       "layering_chain")
        )
    return res


# ─── pattern: cycle ───────────────────────────────────────────────────────


def inject_cycle(
    rng: random.Random,
    accounts: list[int],
    *,
    merchant_id: int | None,
    cycle_length: tuple[int, int],
    window_hours: int,
    fraud_min: int,
    fraud_max: int,
    origin: datetime,
) -> PatternResult:
    """Directed cycle: a0 -> a1 -> ... -> a_{n-1} -> a0. Money returns to its
    origin to obscure the trail. Cycle detection over the transaction graph
    flags these; GraphSAGE should learn the cyclical neighbourhood signature."""
    length = _sample_range(rng, cycle_length)
    if len(accounts) < length:
        length = len(accounts)
    if length < 3:
        return PatternResult()
    cycle = rng.sample(accounts, length)

    start = _window_start(rng, origin, window_hours)
    timestamps = _stagger(rng, start, length, window_hours)
    amount = rng.randint(fraud_min, fraud_max)
    channel = rng.choice(["imps", "upi"])
    res = PatternResult()
    for i in range(length):
        src = cycle[i]
        dst = cycle[(i + 1) % length]
        res.add(PendingTxn(src, dst, amount, channel, timestamps[i], "cycle"))
    return res


# ─── pattern: smurfing ────────────────────────────────────────────────────


def inject_smurfing(
    rng: random.Random,
    accounts: list[int],
    *,
    merchant_id: int | None,
    shards: tuple[int, int],
    threshold: int,
    window_hours: int,
    fraud_min: int,
    fraud_max: int,
    origin: datetime,
) -> PatternResult:
    """Structuring: ``k`` sub-``threshold`` edges from one source to one
    beneficiary, all within a short window. The intent is to move a LARGE total
    (drawn from the fraud-amount range) while keeping every individual edge
    below the INR 1 lakh reporting floor. High parallel-edge multiplicity
    between two nodes is the signature.

    Math: pick a target total T in [fraud_min, fraud_max]; split T into n
    shards, each jittered but capped at threshold-1 so no single edge trips the
    reporting rule. The last shard absorbs the remainder so the sum is exactly
    T (large), regardless of per-shard rounding."""
    if len(accounts) < 2:
        return PatternResult()
    src, dst = rng.sample(accounts, 2)
    n_shards = _sample_range(rng, shards)

    start = _window_start(rng, origin, window_hours)
    # Target aggregate is a fraud-scale amount ABOVE the reporting threshold —
    # that's the whole point of structuring: the launderer is moving more than
    # the floor that would trigger a single-txn report, so they shard it.
    low = max(fraud_min, threshold + 1)
    high = max(fraud_max, threshold + 2)
    target_total = rng.randint(low, high)
    # Base per-shard share, capped so each stays under threshold.
    base = min(target_total // n_shards, threshold - 1)
    base = max(base, 100)
    # Generate n-1 shards jittered around the base, then one remainder shard.
    shards_amt: list[int] = []
    paid = 0
    for i in range(n_shards - 1):
        jitter = rng.randint(-max(base // 10, 1), max(base // 10, 1))
        amt = max(100, min(base + jitter, threshold - 1))
        shards_amt.append(amt)
        paid += amt
    # Remainder: as much of target_total as fits, but at least base, capped
    # under threshold. If remainder would exceed threshold, push it down and
    # accept a slightly smaller total (still in the fraud range, still large).
    remainder = max(100, min(target_total - paid, threshold - 1))
    shards_amt.append(remainder)

    timestamps = _stagger(rng, start, n_shards, window_hours)
    channel = rng.choice(["upi", "imps"])
    res = PatternResult()
    for amt, ts in zip(shards_amt, timestamps):
        res.add(PendingTxn(src, dst, amt, channel, ts, "smurfing"))
    return res


# ─── registry / dispatch ──────────────────────────────────────────────────

PATTERN_NAMES = ("mule_ring", "layering_chain", "cycle", "smurfing")


def dispatch(name: str) -> callable:
    """Look up an injector by name. Used by the generator to iterate the
    declarative pattern config in ``fraud_scenarios``."""
    table = {
        "mule_ring": inject_mule_ring,
        "layering_chain": inject_layering_chain,
        "cycle": inject_cycle,
        "smurfing": inject_smurfing,
    }
    if name not in table:
        raise KeyError(f"unknown fraud pattern {name!r}; known: {list(table)}")
    return table[name]
