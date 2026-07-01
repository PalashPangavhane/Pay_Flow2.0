"""Training loop for GraphSAGE.

Inductive node classification with CLASS-WEIGHTED cross-entropy (fraud is
~3%, so without weighting the model learns "always predict legit"). Early-
stops on validation PR-AUC — the metric that actually reflects fraud-detection
quality (accuracy is misleading on imbalanced data).

The whole graph (including test nodes + their edges) is passed to forward()
on each step — that's the inductive-graph convention: message passing sees
all structure, but the LOSS is only computed on train nodes. Test labels never
touch the loss or the standardization (handled in build_pyg), so there's no
label leakage; what leaks is structure, which is fine because in production
the model would see the same graph topology.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .evaluate import compute_metrics
from .model import GraphSAGE, SAGEConfig


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float = 1e-3
    weight_decay: float = 5e-4
    patience: int = 15            # early-stop on val PR-AUC
    use_edge_weight: bool = True # modulate aggregation by transaction size
    # Class weight for the fraud class. None -> auto-computed from train balance
    # (fraud_count / legit_count, the standard inverse-frequency weight).
    fraud_class_weight: float | None = None


@dataclass
class TrainResult:
    model: GraphSAGE
    best_val_pr_auc: float
    best_epoch: int
    history: list[dict]           # [{epoch, train_loss, val_pr_auc}, ...]
    final_metrics: dict           # {split_name: Metrics dict}


def _to_tensor_data(graph, device):
    """Convert the numpy-backed GraphData to torch tensors on `device`."""
    x = torch.from_numpy(graph.x).to(device)
    edge_index = torch.from_numpy(graph.edge_index).to(device)
    edge_attr = torch.from_numpy(graph.edge_attr).to(device)
    y = torch.from_numpy(graph.y).to(device)
    masks = {
        name: torch.from_numpy(getattr(graph, name)).to(device)
        for name in ("train_mask", "val_mask", "test_mask")
    }
    return x, edge_index, edge_attr, y, masks


def train(
    graph,
    *,
    model_cfg: SAGEConfig | None = None,
    train_cfg: TrainConfig | None = None,
    device: str = "cpu",
    log=print,
) -> TrainResult:
    """Train GraphSAGE on the inductive split. Returns the model + best metrics."""
    model_cfg = model_cfg or SAGEConfig(in_channels=graph.n_features)
    train_cfg = train_cfg or TrainConfig()

    device = torch.device(device)
    torch.manual_seed(42)

    x, edge_index, edge_attr, y, masks = _to_tensor_data(graph, device)

    # Edge weight = first edge-feature dim (log_amount, already standardized) —
    # exponentiate back to a positive scale so messages from big transfers weigh more.
    edge_weight = None
    if train_cfg.use_edge_weight and edge_attr.shape[1] > 0:
        # The 0th edge feature is log_amount (standardized to ~N(0,1)); shift to
        # positive so it scales messages rather than flipping their sign.
        ew = edge_attr[:, 0]
        edge_weight = torch.exp(ew - ew.mean())

    model = GraphSAGE(model_cfg).to(device)
    log(f"model: GraphSAGE ({model.param_count():,} params, {model_cfg.num_layers} layers, "
        f"hidden={model_cfg.hidden_channels})")

    # Class weights: inverse frequency, with the fraud class up-weighted.
    train_y = y[masks["train_mask"]]
    n_legit = int((train_y == 0).sum())
    n_fraud = int((train_y == 1).sum())
    fraud_w = train_cfg.fraud_class_weight
    if fraud_w is None:
        fraud_w = max(1.0, n_legit / max(n_fraud, 1))
    weight = torch.tensor([1.0, float(fraud_w)], device=device, dtype=torch.float32)
    log(f"class balance (train): {n_legit} legit / {n_fraud} fraud -> fraud weight {fraud_w:.2f}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay
    )
    criterion = torch.nn.CrossEntropyLoss(weight=weight)

    best_val_pr = -1.0
    best_epoch = 0
    best_state = None
    history: list[dict] = []

    for epoch in range(1, train_cfg.epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index, edge_weight=edge_weight)
        # Inductive: loss only on train nodes.
        loss = criterion(out[masks["train_mask"]], y[masks["train_mask"]])
        loss.backward()
        optimizer.step()

        # Evaluate on val (no grad) — PR-AUC is the early-stop signal.
        val_pr = _eval_pr_auc(model, x, edge_index, edge_weight, y, masks["val_mask"])
        history.append({"epoch": epoch, "train_loss": loss.item(), "val_pr_auc": val_pr})

        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= train_cfg.patience:
            log(f"epoch {epoch}: early stopping (no val PR-AUC gain for {train_cfg.patience} epochs)")
            break

        if epoch % 5 == 0 or epoch == 1:
            log(f"epoch {epoch:3d}  loss={loss.item():.4f}  val PR-AUC={val_pr:.4f}")

    # Restore best checkpoint.
    if best_state is not None:
        model.load_state_dict(best_state)
    log(f"best val PR-AUC={best_val_pr:.4f} @ epoch {best_epoch}")

    # Final metrics on all splits.
    final = {}
    for split in ("train", "val", "test"):
        m = _eval_full(model, x, edge_index, edge_weight, y, masks[split + "_mask"], split, graph)
        final[split] = m
        log(m.render())

    return TrainResult(
        model=model, best_val_pr_auc=best_val_pr, best_epoch=best_epoch,
        history=history, final_metrics=final,
    )


@torch.no_grad()
def _eval_pr_auc(model, x, edge_index, edge_weight, y, mask) -> float:
    """Quick PR-AUC on a mask (used for early stopping, no full metric bundle)."""
    from sklearn.metrics import average_precision_score

    model.eval()
    out = model(x, edge_index, edge_weight=edge_weight)
    prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
    y_np = y.cpu().numpy()
    mask_np = mask.cpu().numpy()
    if y_np[mask_np].sum() == 0:
        return 0.0
    return float(average_precision_score(y_np[mask_np], prob[mask_np]))


@torch.no_grad()
def _eval_full(model, x, edge_index, edge_weight, y, mask, split, graph) -> "Metrics":
    model.eval()
    out = model(x, edge_index, edge_weight=edge_weight)
    prob = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
    y_np = y.cpu().numpy()
    mask_np = mask.cpu().numpy()
    return compute_metrics(
        y_np[mask_np], prob[mask_np], split=split,
        account_ids=graph.account_ids[mask_np] if hasattr(graph, "account_ids") else None,
    )


def save_checkpoint(result: TrainResult, path: str | Path) -> None:
    """Persist model weights + config + metrics for Part 6's scorer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": result.model.state_dict(),
        "model_cfg": asdict(result.model.cfg),
        "best_val_pr_auc": result.best_val_pr_auc,
        "best_epoch": result.best_epoch,
        "final_metrics": {k: asdict(v) for k, v in result.final_metrics.items()},
    }, path)
