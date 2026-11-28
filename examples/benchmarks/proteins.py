"""PROTEINS graph classification benchmark with k-fold cross-validation.

Requires scikit-learn (``pip install -e ".[examples]"``).

Usage:
    python examples/benchmarks/proteins.py
"""

import os

import torch
from sklearn.model_selection import KFold
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

from cognn import CoGNN
from cognn.utils import PerformanceTracker

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))


class ProteinClassifier(torch.nn.Module):
    """CoGNN graph embedding (sum pooling) followed by an MLP classifier."""

    def __init__(self, num_features, num_classes, hidden_dim=64, num_layers=3):
        super().__init__()
        self.gnn = CoGNN(
            in_dim=num_features,
            out_dim=hidden_dim,
            gnn_type="gin",
            config={
                "env_layers": num_layers,
                "env_hidden_dim": hidden_dim,
                "pool": "sum",
                "gin_batch_norm": False,
            },
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, data):
        graph_emb = self.gnn(data.x, data.edge_index, batch=data.batch)
        return self.classifier(graph_emb)

    def reset_parameters(self):
        self.gnn.reset_parameters()
        for module in self.classifier:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()


class ProteinsExperiment:
    """Cross-validated training of :class:`ProteinClassifier` on PROTEINS."""

    def __init__(self, hidden_dim=64, num_layers=3, root=DATA_ROOT):
        self.tracker = PerformanceTracker()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.dataset = TUDataset(root=os.path.join(root, "PROTEINS"), name="PROTEINS")
        self.model = ProteinClassifier(
            num_features=self.dataset.num_features,
            num_classes=self.dataset.num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(self.device)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = None

    def reset(self):
        """Fresh parameters and optimizer state for a new fold."""
        self.model.reset_parameters()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

    @PerformanceTracker.track_epoch
    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion(self.model(data), data.y)
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss) * data.num_graphs
        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        correct = 0
        for data in loader:
            data = data.to(self.device)
            correct += int((self.model(data).argmax(dim=1) == data.y).sum())
        return correct / len(loader.dataset)

    def run_fold(self, train_loader, val_loader, epochs=100, patience=20):
        """Train one fold with early stopping; returns the best validation accuracy."""
        best_val_acc = 0.0
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            self.train_epoch(train_loader)
            val_acc = self.evaluate(val_loader)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
            else:
                patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

        return best_val_acc

    def run_cross_validation(self, k_folds=10, epochs=100, seed=0):
        """Run k-fold cross-validation.

        Returns:
            dict with mean/std accuracy, per-fold accuracies and timing statistics.
        """
        kf = KFold(n_splits=k_folds, shuffle=True, random_state=seed)
        accuracies = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(self.dataset)))):
            print(f"\nFold {fold + 1}/{k_folds}")
            train_loader = DataLoader(
                self.dataset[train_idx.tolist()], batch_size=32, shuffle=True
            )
            val_loader = DataLoader(self.dataset[val_idx.tolist()], batch_size=32)

            self.reset()
            acc = self.run_fold(train_loader, val_loader, epochs=epochs)
            accuracies.append(acc)
            print(f"Fold {fold + 1} accuracy: {acc:.4f}")

        accs = torch.tensor(accuracies)
        mean_acc = accs.mean().item()
        std_acc = accs.std().item() if len(accuracies) > 1 else 0.0
        performance = self.tracker.get_summary()

        print("\nFinal Results:")
        print(f"Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Average epoch time: {performance['avg_epoch_time']:.3f}s")
        print(f"Maximum memory usage: {performance['max_memory']:.2f}MB")

        return {
            "accuracy_mean": mean_acc,
            "accuracy_std": std_acc,
            "accuracies": accuracies,
            "performance": performance,
        }


def run_proteins_benchmark(k_folds=10, epochs=100, root=DATA_ROOT):
    """Run the PROTEINS benchmark with the standard configuration."""
    return ProteinsExperiment(root=root).run_cross_validation(
        k_folds=k_folds, epochs=epochs
    )


if __name__ == "__main__":
    run_proteins_benchmark()
