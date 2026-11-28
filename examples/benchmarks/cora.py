"""Cora node classification benchmark with epoch timing and memory tracking.

Usage:
    python examples/benchmarks/cora.py
"""

import os

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

from cognn import CoGNN
from cognn.utils import PerformanceTracker

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))


class CoraExperiment:
    """Train and evaluate CoGNN on the public Cora split."""

    def __init__(self, hidden_dim=64, num_layers=2, root=DATA_ROOT):
        self.tracker = PerformanceTracker()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dataset = Planetoid(
            root=os.path.join(root, "Cora"), name="Cora", transform=NormalizeFeatures()
        )
        self.data = self.dataset[0].to(self.device)

        self.model = CoGNN(
            in_dim=self.dataset.num_features,
            out_dim=self.dataset.num_classes,
            gnn_type="gcn",
            config={
                "env_layers": num_layers,
                "env_hidden_dim": hidden_dim,
                "env_dropout": 0.5,
            },
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=0.01, weight_decay=5e-4
        )
        self.criterion = torch.nn.CrossEntropyLoss()

        self.results = {
            "train_loss": [],
            "train_acc": [],
            "val_acc": [],
            "test_acc": [],
        }

    @torch.no_grad()
    def evaluate(self):
        """Accuracy on the train/val/test masks."""
        self.model.eval()
        pred = self.model(self.data.x, self.data.edge_index).argmax(dim=-1)

        results = {}
        for split in ["train", "val", "test"]:
            mask = getattr(self.data, f"{split}_mask")
            results[f"{split}_acc"] = (
                pred[mask].eq(self.data.y[mask]).float().mean().item()
            )
        return results

    @PerformanceTracker.track_epoch
    def train_epoch(self):
        self.model.train()
        self.optimizer.zero_grad()
        out = self.model(self.data.x, self.data.edge_index)
        loss = self.criterion(
            out[self.data.train_mask], self.data.y[self.data.train_mask]
        )
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def run(self, epochs=200, log_interval=20):
        """Train for ``epochs`` epochs.

        Returns:
            dict with the test accuracy at the best validation accuracy and
            timing/memory statistics.
        """
        best_val_acc = test_acc = 0.0

        for epoch in range(1, epochs + 1):
            loss = self.train_epoch()
            self.results["train_loss"].append(loss)

            metrics = self.evaluate()
            for k, v in metrics.items():
                self.results[k].append(v)

            if metrics["val_acc"] > best_val_acc:
                best_val_acc = metrics["val_acc"]
                test_acc = metrics["test_acc"]

            if epoch % log_interval == 0:
                print(
                    f"Epoch {epoch:03d}, Loss: {loss:.4f}, "
                    f'Train: {metrics["train_acc"]:.4f}, '
                    f'Val: {metrics["val_acc"]:.4f}, '
                    f'Test: {metrics["test_acc"]:.4f}'
                )

        performance = self.tracker.get_summary()
        print("\nPerformance Summary:")
        print(f"Average epoch time: {performance['avg_epoch_time']:.3f}s")
        print(f"Maximum memory usage: {performance['max_memory']:.2f}MB")
        print(f"Test accuracy at best validation accuracy: {test_acc:.4f}")

        return {
            "test_accuracy": test_acc,
            "best_val_accuracy": best_val_acc,
            "performance": performance,
        }


def run_cora_benchmark(epochs=200, root=DATA_ROOT):
    """Run the Cora benchmark with the standard configuration."""
    return CoraExperiment(root=root).run(epochs=epochs)


if __name__ == "__main__":
    run_cora_benchmark()
