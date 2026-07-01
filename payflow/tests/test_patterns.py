"""Unit tests for fraud-pattern topology math.

These verify the structural shapes the GraphSAGE model will learn — without
needing a database. If a pattern stops producing its signature topology, the
GNN's training signal breaks, so these matter.
"""

from __future__ import annotations

import random
from datetime import datetime, timezone

import pytest

from payflow.synthetic import patterns


ORIGIN = datetime(2026, 6, 1, tzinfo=timezone.utc)
# A pool of 50 distinct accounts for injectors to draw from.
POOL = list(range(1000, 1050))


def _rng():
    return random.Random(1234)


# ─── mule ring ────────────────────────────────────────────────────────────


def test_mule_ring_is_star_with_one_outflow():
    """Hub has high in-degree (one per leaf) and exactly one large outflow."""
    res = patterns.inject_mule_ring(
        _rng(), POOL, merchant_id=None,
        ring_size=(5, 5), hub_benefit=0.9,
        window_hours=48, fraud_min=50_000, fraud_max=100_000, origin=ORIGIN,
    )
    # All edges tagged mule_ring.
    assert all(t.pattern == "mule_ring" for t in res.txns)
    # Find the hub: the node with the most incoming edges.
    from collections import Counter

    inflow = Counter(t.to_account_id for t in res.txns)
    outflow = Counter(t.from_account_id for t in res.txns)
    hub = inflow.most_common(1)[0][0]
    # Hub collects >=5 inflows and has exactly 1 outflow.
    assert inflow[hub] >= 5
    assert outflow[hub] == 1
    # The outflow target is distinct from all leaves.
    out_edge = next(t for t in res.txns if t.from_account_id == hub)
    leaves = {t.from_account_id for t in res.txns if t.to_account_id == hub}
    assert out_edge.to_account_id not in leaves
    assert out_edge.to_account_id != hub


def test_mule_ring_outflow_proportional_to_inflow():
    """Hub forwards hub_benefit × total inflow."""
    res = patterns.inject_mule_ring(
        _rng(), POOL, merchant_id=None,
        ring_size=(8, 8), hub_benefit=0.5,
        window_hours=48, fraud_min=50_000, fraud_max=50_000, origin=ORIGIN,
    )
    from collections import Counter

    inflow = Counter(t.to_account_id for t in res.txns)
    hub = inflow.most_common(1)[0][0]
    total_in = sum(t.amount for t in res.txns if t.to_account_id == hub)
    out = next(t for t in res.txns if t.from_account_id == hub)
    assert out.amount == pytest.approx(total_in * 0.5, rel=0.02)


# ─── layering chain ───────────────────────────────────────────────────────


def test_layering_chain_is_directed_path():
    """Edges form a single path with no branches; amounts decay."""
    res = patterns.inject_layering_chain(
        _rng(), POOL, merchant_id=None,
        chain_depth=(5, 5), decay_per_hop=0.9,
        window_hours=72, fraud_min=100_000, fraud_max=100_000, origin=ORIGIN,
    )
    assert len(res.txns) == 5
    # Build adjacency: each internal node should have exactly one in + one out.
    from collections import Counter, defaultdict

    adj = defaultdict(list)
    indeg = Counter()
    outdeg = Counter()
    for t in res.txns:
        adj[t.from_account_id].append(t.to_account_id)
        outdeg[t.from_account_id] += 1
        indeg[t.to_account_id] += 1
    # Source: outdeg 1, indeg 0. Sink: indeg 1, outdeg 0. Internal: both 1.
    sources = [n for n in outdeg if indeg[n] == 0]
    sinks = [n for n in indeg if outdeg[n] == 0]
    assert len(sources) == 1 and len(sinks) == 1
    # Walk the path from source — must visit every edge exactly once.
    node = sources[0]
    visited = 0
    while node in adj:
        assert len(adj[node]) == 1, "chain branched — should be a single path"
        node = adj[node][0]
        visited += 1
    assert visited == 5
    assert node == sinks[0]


def test_layering_chain_amounts_decay_monotonically():
    """Amount strictly decreases at each hop (intermediary skims)."""
    res = patterns.inject_layering_chain(
        _rng(), POOL, merchant_id=None,
        chain_depth=(6, 6), decay_per_hop=0.5,
        window_hours=72, fraud_min=100_000, fraud_max=100_000, origin=ORIGIN,
    )
    # Order by timestamp gives hop order (stagger is sorted).
    ordered = sorted(res.txns, key=lambda t: t.created_at)
    amounts = [t.amount for t in ordered]
    # First hop keeps full amount; each subsequent strictly smaller.
    assert amounts[0] == 100_000
    for prev, cur in zip(amounts, amounts[1:]):
        assert cur < prev


# ─── cycle ────────────────────────────────────────────────────────────────


def test_cycle_returns_to_origin():
    """Following edges from the source returns to it — it's a closed loop."""
    res = patterns.inject_cycle(
        _rng(), POOL, merchant_id=None,
        cycle_length=(5, 5), window_hours=120,
        fraud_min=50_000, fraud_max=50_000, origin=ORIGIN,
    )
    assert len(res.txns) == 5
    from collections import defaultdict

    adj = defaultdict(list)
    for t in res.txns:
        adj[t.from_account_id].append(t.to_account_id)
    # Walk: each node has exactly one successor, must return to start.
    start = res.txns[0].from_account_id
    node = start
    seen = []
    for _ in range(5):
        assert len(adj[node]) == 1, "cycle node should have exactly one out-edge"
        node = adj[node][0]
        seen.append(node)
    assert node == start, "cycle did not close back to origin"


# ─── smurfing ─────────────────────────────────────────────────────────────


def test_smurfing_is_parallel_edges_under_threshold():
    """Many edges between the same (src, dst) pair, each below threshold."""
    res = patterns.inject_smurfing(
        _rng(), POOL, merchant_id=None,
        shards=(10, 10), threshold=100_000,
        window_hours=24, fraud_min=50_000, fraud_max=200_000, origin=ORIGIN,
    )
    assert len(res.txns) == 10
    pairs = {(t.from_account_id, t.to_account_id) for t in res.txns}
    assert len(pairs) == 1, "smurfing should target a single beneficiary"
    src, dst = next(iter(pairs))
    assert src != dst
    for t in res.txns:
        assert t.amount < 100_000, "each smurf shard must stay under threshold"
    # But the aggregate is large (that's the point of structuring).
    total = sum(t.amount for t in res.txns)
    assert total >= 100_000


def test_smurfing_timestamps_within_window():
    res = patterns.inject_smurfing(
        _rng(), POOL, merchant_id=None,
        shards=(8, 8), threshold=100_000,
        window_hours=6, fraud_min=50_000, fraud_max=200_000, origin=ORIGIN,
    )
    times = [t.created_at for t in res.txns]
    span = max(times) - min(times)
    assert span <= __import__("datetime").timedelta(hours=6)


# ─── flagged accounts ────────────────────────────────────────────────────


def test_every_pattern_flags_all_involved_accounts():
    """Flagged set must contain every account that appears in any edge —
    otherwise the GNN trains on incomplete labels."""
    for inj, kwargs in [
        (patterns.inject_mule_ring, dict(ring_size=(5, 5), hub_benefit=0.9)),
        (patterns.inject_layering_chain, dict(chain_depth=(4, 4), decay_per_hop=0.9)),
        (patterns.inject_cycle, dict(cycle_length=(4, 4))),
        (patterns.inject_smurfing, dict(shards=(8, 8), threshold=100_000)),
    ]:
        res = inj(_rng(), POOL, merchant_id=None, window_hours=48,
                  fraud_min=50_000, fraud_max=100_000, origin=ORIGIN, **kwargs)
        involved = set()
        for t in res.txns:
            involved.update(t.involved_accounts())
        assert involved == res.flagged_accounts, f"{inj.__name__} missed flagged accounts"


# ─── dispatch ─────────────────────────────────────────────────────────────


def test_dispatch_resolves_all_patterns():
    for name in patterns.PATTERN_NAMES:
        fn = patterns.dispatch(name)
        assert callable(fn)


def test_dispatch_rejects_unknown_pattern():
    with pytest.raises(KeyError):
        patterns.dispatch("ponzi")
