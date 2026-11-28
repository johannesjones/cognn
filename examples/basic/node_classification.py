"""Node classification on Cora.

Usage:
    python examples/basic/node_classification.py [--hidden_dim 64] [--encoder lap_pe]
"""

import argparse
import os
from types import SimpleNamespace

import torch
from torch_geometric.datasets import Planetoid

from cognn import CoGNN, get_laplacian_pe, get_random_walk_features

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))

DEFAULTS = dict(
    hidden_dim=64,
    num_layers=3,
    dropout=0.5,
    lr=0.01,
    epochs=200,
    encoder=None,  # None, "lap_pe", "rwse", "degree", ...
    gnn_type="gcn",
    device="cpu",
)


def parse_args():
    parser = argparse.ArgumentParser(description="CoGNN node classification on Cora")
    parser.add_argument("--hidden_dim", type=int, default=DEFAULTS["hidden_dim"])
    parser.add_argument("--num_layers", type=int, default=DEFAULTS["num_layers"])
    parser.add_argument("--dropout", type=float, default=DEFAULTS["dropout"])
    parser.add_argument("--lr", type=float, default=DEFAULTS["lr"])
    parser.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    parser.add_argument("--encoder", type=str, default=DEFAULTS["encoder"])
    parser.add_argument("--gnn_type", type=str, default=DEFAULTS["gnn_type"])
    parser.add_argument("--device", type=str, default=DEFAULTS["device"])
    return parser.parse_args()


def encoder_inputs(encoder, data):
    """Precompute the encoder inputs once instead of on every forward pass."""
    if encoder == "lap_pe":
        eigvals, eigvecs = get_laplacian_pe(data.edge_index, data.num_nodes)
        return {"eigvals": eigvals, "eigvecs": eigvecs}
    if encoder == "rwse":
        return {
            "rw_landings": get_random_walk_features(data.edge_index, data.num_nodes)
        }
    return {}


def run_node_classification(args=None, root=DATA_ROOT):
    """Train CoGNN on Cora.

    Args:
        args: Object with any of the attributes in ``DEFAULTS``; missing ones
            fall back to the defaults.
        root: Directory the dataset is downloaded to.

    Returns:
        dict with per-epoch ``train_loss``, ``train_acc``, ``val_acc``, ``test_acc``.
    """
    cfg = SimpleNamespace(**{k: getattr(args, k, v) for k, v in DEFAULTS.items()})

    dataset = Planetoid(root=os.path.join(root, "Cora"), name="Cora")
    data = dataset[0].to(cfg.device)
    extras = {k: v.to(cfg.device) for k, v in encoder_inputs(cfg.encoder, data).items()}

    model = CoGNN(
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        gnn_type=cfg.gnn_type,
        encoder=cfg.encoder,
        config={
            "env_hidden_dim": cfg.hidden_dim,
            "env_layers": cfg.num_layers,
            "env_dropout": cfg.dropout,
        },
    ).to(cfg.device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = torch.nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_acc": [], "test_acc": []}

    def train_epoch():
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, **extras)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def evaluate():
        model.eval()
        pred = model(data.x, data.edge_index, **extras).argmax(dim=-1)
        return {
            f"{split}_acc": pred[mask].eq(data.y[mask]).float().mean().item()
            for split in ("train", "val", "test")
            for mask in [getattr(data, f"{split}_mask")]
        }

    best_val_acc = best_test_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        history["train_loss"].append(train_epoch())
        metrics = evaluate()
        for k, v in metrics.items():
            history[k].append(v)
        if metrics["val_acc"] > best_val_acc:
            best_val_acc, best_test_acc = metrics["val_acc"], metrics["test_acc"]
        if epoch % 20 == 0:
            print(
                f"Epoch {epoch:03d}, Loss: {history['train_loss'][-1]:.4f}, "
                f"Train: {metrics['train_acc']:.4f}, Val: {metrics['val_acc']:.4f}, "
                f"Test: {metrics['test_acc']:.4f}"
            )

    print(f"Best val: {best_val_acc:.4f}, test at best val: {best_test_acc:.4f}")
    return history


if __name__ == "__main__":
    run_node_classification(parse_args())
