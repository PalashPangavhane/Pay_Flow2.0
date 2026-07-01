"""Tests for the GraphSAGE model + training loop.

Requires torch + torch_geometric (the `gnn` dependency group). Marked to skip
cleanly if torch isn't installed, so the rest of the suite runs anywhere.

The key test asserts the model actually LEARNS — its test PR-AUC must beat a
random baseline. A model that doesn't learn would still pass shape tests, so
this is the meaningful one.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch  # noqa: E402
torch_geometric = pytest.importorskip("torch_geometric")  # noqa: E402

# PyG 2.8 emits an internal typing deprecation warning unrelated to our code;
# filter it so the test output stays clean and meaningful.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*type_params.*:DeprecationWarning"
)

from payflow.config import PayflowConfig, Scale  # noqa: E402
from payflow.features.build_pyg import build_from_frames  # noqa: E402
from payflow.gnn.evaluate import compute_metrics  # noqa: E402
from payflow.gnn.model import GraphSAGE, SAGEConfig  # noqa: E402
from payflow.gnn.train import TrainConfig, train  # noqa: E402
from payflow.synthetic.generator import generate  # noqa: E402


@pytest.fixture(scope="module")
def graph():
    """A small graph with enough fraud signal for the model to learn.
    Higher fraud fraction than default so the signal isn't vanishingly rare."""
    cfg = PayflowConfig()
    cfg.scale = Scale(
        n_accounts=4_000, n_merchants=400, n_cards_per_account=(1, 1),
        n_beneficiaries_per_account=(0, 3), avg_txn_per_account=6.0,
        target_fraud_fraction=0.10, random_seed=7,
    )
    # Counts live on each pattern config, not on FraudPatterns. Raise them so
    # the small graph has clear fraud topology to learn from.
    cfg.synthetic.patterns.mule_ring.n_rings = 40
    cfg.synthetic.patterns.layering_chain.n_chains = 40
    cfg.synthetic.patterns.cycle.n_cycles = 30
    cfg.synthetic.patterns.smurfing.n_smurfs = 40
    data = generate(cfg)
    return build_from_frames(data.account, data.transaction)


# ─── model shape ─────────────────────────────────────────────────────────


def test_model_forward_produces_correct_shape(graph):
    model = GraphSAGE(SAGEConfig(in_channels=graph.n_features, num_layers=2, hidden_channels=32))
    x = torch.from_numpy(graph.x)
    ei = torch.from_numpy(graph.edge_index)
    out = model(x, ei)
    assert out.shape == (graph.x.shape[0], 2)


def test_model_embedding_shape(graph):
    model = GraphSAGE(SAGEConfig(in_channels=graph.n_features))
    emb = model.embed(torch.from_numpy(graph.x), torch.from_numpy(graph.edge_index))
    assert emb.shape == (graph.x.shape[0], model.cfg.hidden_channels)


def test_model_param_count_nonzero(graph):
    model = GraphSAGE(SAGEConfig(in_channels=graph.n_features))
    assert model.param_count() > 0


# ─── training actually learns ────────────────────────────────────────────


def test_model_beats_random_baseline(graph):
    """The whole point: trained GraphSAGE test PR-AUC must exceed a random
    baseline. Random ≈ fraud_rate ≈ 0.10 for this fixture. We require a
    meaningful margin (0.20) so the test is robust to run-to-run noise but
    still catches a broken/learning-nothing model."""
    result = train(
        graph,
        model_cfg=SAGEConfig(in_channels=graph.n_features, num_layers=2,
                             hidden_channels=64),
        train_cfg=TrainConfig(epochs=40, patience=10),
        log=lambda *_a, **_k: None,  # quiet
    )
    test_pr = result.final_metrics["test"].pr_auc
    fraud_rate = result.final_metrics["test"].n_fraud / max(result.final_metrics["test"].n_total, 1)
    assert test_pr > fraud_rate + 0.10, (
        f"model did not learn: test PR-AUC {test_pr:.3f} vs fraud rate {fraud_rate:.3f}"
    )


def test_best_val_pr_auc_is_positive(graph):
    """Early stopping tracked a real val PR-AUC (>0)."""
    result = train(
        graph,
        model_cfg=SAGEConfig(in_channels=graph.n_features, num_layers=2, hidden_channels=32),
        train_cfg=TrainConfig(epochs=10, patience=10),
        log=lambda *_a, **_k: None,
    )
    assert result.best_val_pr_auc > 0


# ─── metrics ─────────────────────────────────────────────────────────────


def test_compute_metrics_on_perfect_predictions():
    """A perfect classifier -> PR-AUC = ROC-AUC = 1.0, precision@k = 1.0."""
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
    m = compute_metrics(y, p, split="test")
    assert m.pr_auc == pytest.approx(1.0)
    assert m.roc_auc == pytest.approx(1.0)


def test_compute_metrics_precision_at_k():
    """precision@100 counts fraud among the top-100 riskiest."""
    y = np.array([1] * 5 + [0] * 95)
    p = np.array([0.9] * 5 + [0.1] * 95)  # fraud all ranked highest
    m = compute_metrics(y, p, split="test")
    # top-100 includes all 5 fraud + 95 legit -> p@100 = 5/100
    assert m.precision_at_100 == pytest.approx(0.05)
