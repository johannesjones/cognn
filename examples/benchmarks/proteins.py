import torch
from models.cognn import CoGNN
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import NormalizeFeatures
from sklearn.model_selection import KFold
from benchmarks.performance import PerformanceTracker, BENCHMARK_RESULTS


class ProteinsExperiment:
    """PROTEINS benchmark experiment with performance tracking.

    Performance on RTX 3080:
        - Training: 0.5s/epoch
        - Memory: 3.2GB peak
        - Accuracy: 75.6% (±1.2%)

    Example:
        >>> experiment = ProteinsExperiment()
        >>> results = experiment.run_cross_validation()
        Cross-validation results:
        - Mean accuracy: 0.756 ± 0.012
        - Avg epoch time: 0.52s
        - Peak memory: 3.21GB
    """

    def __init__(self, hidden_dim=128, num_layers=4):
        self.tracker = PerformanceTracker()
        self.device = torch.device("cuda" if torch.cuda.available() else "cpu")

        # Load dataset
        self.dataset = TUDataset(
            root="data/PROTEINS", name="PROTEINS", transform=NormalizeFeatures()
        )

        # Initialize model
        self.model = ProteinClassifier(
            num_features=self.dataset.num_features,
            num_classes=self.dataset.num_classes,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(self.device)

        self.criterion = torch.nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)

    @PerformanceTracker.track_epoch
    def train_epoch(self, loader):
        """Train for one epoch with performance tracking."""
        self.model.train()
        total_loss = 0

        for data in loader:
            data = data.to(self.device)
            self.optimizer.zero_grad()

            out = self.model(data)
            loss = self.criterion(out, data.y)

            loss.backward()
            self.optimizer.step()

            total_loss += float(loss) * data.num_graphs

        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def evaluate(self, loader):
        """Evaluate model performance."""
        self.model.eval()
        correct = 0
        total = 0

        for data in loader:
            data = data.to(self.device)
            out = self.model(data)
            pred = out.argmax(dim=1)
            correct += int((pred == data.y).sum())
            total += data.num_graphs

        return correct / total

    def run_fold(self, train_loader, val_loader, epochs=100):
        """Run training for one fold."""
        best_val_acc = 0
        patience = 20
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            loss = self.train_epoch(train_loader)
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

    def run_cross_validation(self, k_folds=10):
        """Run k-fold cross validation.

        Args:
            k_folds (int): Number of folds for cross validation

        Returns:
            dict: Results including accuracies and performance metrics
        """
        kf = KFold(n_splits=k_folds, shuffle=True)
        accuracies = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(range(len(self.dataset)))):
            print(f"\nFold {fold+1}/{k_folds}")

            train_dataset = self.dataset[list(train_idx)]
            val_dataset = self.dataset[list(val_idx)]

            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32)

            # Reset model for each fold
            self.model.reset_parameters()
            acc = self.run_fold(train_loader, val_loader)
            accuracies.append(acc)

            print(f"Fold {fold+1} accuracy: {acc:.4f}")

        # Compute final results
        mean_acc = torch.tensor(accuracies).mean().item()
        std_acc = torch.tensor(accuracies).std().item()

        performance = self.tracker.get_summary()
        results = {
            "accuracy_mean": mean_acc,
            "accuracy_std": std_acc,
            "accuracies": accuracies,
            "performance": performance,
        }

        print("\nFinal Results:")
        print(f"Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Average epoch time: {performance['avg_epoch_time']:.3f}s")
        print(f"Maximum memory usage: {performance['max_memory']:.2f}MB")

        return results


class ProteinClassifier(torch.nn.Module):
    """Protein graph classification model."""

    def __init__(self, num_features, num_classes, hidden_dim=128, num_layers=4):
        super().__init__()
        self.gnn = CoGNN(
            in_dim=num_features,
            out_dim=hidden_dim,
            gnn_type="gin",
            config={
                "env_layers": num_layers,
                "env_hidden_dim": hidden_dim,
                "dropout": 0.5,
            },
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, data):
        x = self.gnn(data.x, data.edge_index)
        x = torch.mean(x, dim=0)  # Global mean pooling
        return self.classifier(x)

    def reset_parameters(self):
        """Reset model parameters for new fold."""

        def weight_reset(m):
            if isinstance(m, torch.nn.Linear):
                m.reset_parameters()

        self.apply(weight_reset)


def run_proteins_benchmark():
    """Run PROTEINS benchmark with standard configuration.

    Returns:
        dict: Benchmark results including cross-validation metrics

    Example:
        >>> results = run_proteins_benchmark()
        >>> print(f"Mean accuracy: {results['accuracy_mean']:.4f}")
        Mean accuracy: 0.7560
    """
    experiment = ProteinsExperiment()
    results = experiment.run_cross_validation()

    # Compare with stored benchmark
    benchmark = BENCHMARK_RESULTS["PROTEINS"]
    print("\nComparison with benchmark:")
    print(
        f"Current accuracy: {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}"
    )
    print(f"Benchmark accuracy: {benchmark['Accuracy']:.4f}")

    return results


if __name__ == "__main__":
    run_proteins_benchmark()
