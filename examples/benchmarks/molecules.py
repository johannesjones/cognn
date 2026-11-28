"""ESOL molecular property regression benchmark.

Requires RDKit (used by ``torch_geometric.datasets.MoleculeNet``) and
scikit-learn: ``pip install -e ".[examples]"``.

Usage:
    python examples/benchmarks/molecules.py
"""

import copy
import os

import torch
from sklearn.metrics import mean_absolute_error, r2_score
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.utils.smiles import e_map, x_map

from cognn import CoGNN
from cognn.encoders import AtomEncoder, BondEncoder
from cognn.utils import PerformanceTracker

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))


class MoleculePredictor(torch.nn.Module):
    """CoGNN with atom/bond type embeddings and sum pooling.

    PyG's SMILES featurisation stores the atomic number and chirality tag in
    the first two columns of ``x`` and the bond type and stereo tag in the
    first two columns of ``edge_attr``.
    """

    def __init__(self, num_tasks, hidden_dim=64, num_layers=5):
        super().__init__()
        self.gnn = CoGNN(
            in_dim=len(x_map),
            out_dim=num_tasks,
            gnn_type="gin",
            encoder=AtomEncoder(
                dim_pe=hidden_dim,
                num_atom_types=len(x_map["atomic_num"]),
                num_chirality_types=len(x_map["chirality"]),
            ),
            edge_encoder=lambda dim: BondEncoder(
                dim_pe=dim,
                num_bond_types=len(e_map["bond_type"]),
                num_bond_dirs=len(e_map["stereo"]),
            ),
            config={
                "env_layers": num_layers,
                "env_hidden_dim": hidden_dim,
                # Solubility depends on molecule size, which mean pooling
                # discards; sum pooling keeps it.
                "pool": "sum",
                "dec_layers": 2,
                "skip": True,
                "layer_norm": True,
                "env_dropout": 0.0,
                "act_dropout": 0.0,
            },
        )

    def forward(self, data):
        return self.gnn(
            data.x, data.edge_index, edge_attr=data.edge_attr, batch=data.batch
        )


class MoleculesExperiment:
    """Train and evaluate :class:`MoleculePredictor` on ESOL (random 80/10/10 split)."""

    def __init__(self, hidden_dim=64, num_layers=5, root=DATA_ROOT, seed=0):
        self.tracker = PerformanceTracker()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        torch.manual_seed(seed)
        dataset = MoleculeNet(
            root=os.path.join(root, "molecules"), name="ESOL"
        ).shuffle()
        n = len(dataset)
        n_train, n_val = int(0.8 * n), int(0.1 * n)
        self.train_loader = DataLoader(dataset[:n_train], batch_size=32, shuffle=True)
        self.val_loader = DataLoader(dataset[n_train : n_train + n_val], batch_size=32)
        self.test_loader = DataLoader(dataset[n_train + n_val :], batch_size=32)

        self.model = MoleculePredictor(
            # ESOL is a regression task: one target column per molecule.
            # (dataset.num_classes would count the distinct target values.)
            num_tasks=dataset[0].y.size(-1),
            hidden_dim=hidden_dim,
            num_layers=num_layers,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        self.criterion = torch.nn.MSELoss()

        self.results = {"train_loss": [], "val_mae": [], "val_r2": []}

    @PerformanceTracker.track_epoch
    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        for batch in self.train_loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion(self.model(batch), batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss) * batch.num_graphs
        return total_loss / len(self.train_loader.dataset)

    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval()
        y_true, y_pred = [], []
        for batch in loader:
            batch = batch.to(self.device)
            y_true.append(batch.y.cpu())
            y_pred.append(self.model(batch).cpu())
        y_true = torch.cat(y_true).numpy()
        y_pred = torch.cat(y_pred).numpy()
        return {
            "mae": mean_absolute_error(y_true, y_pred),
            "r2": r2_score(y_true, y_pred),
        }

    def run(self, epochs=200, early_stopping=20):
        """Train with early stopping on the validation MAE.

        Returns:
            dict with test metrics of the best model and timing statistics.
        """
        best_val_mae = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        patience_counter = 0

        for epoch in range(1, epochs + 1):
            loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)
            self.results["train_loss"].append(loss)
            self.results["val_mae"].append(val_metrics["mae"])
            self.results["val_r2"].append(val_metrics["r2"])

            if val_metrics["mae"] < best_val_mae:
                best_val_mae = val_metrics["mae"]
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch:03d}, Loss: {loss:.4f}, "
                    f'Val MAE: {val_metrics["mae"]:.4f}, Val R²: {val_metrics["r2"]:.4f}'
                )
            if patience_counter >= early_stopping:
                print(f"Early stopping at epoch {epoch}")
                break

        self.model.load_state_dict(best_state)
        test_metrics = self.evaluate(self.test_loader)
        performance = self.tracker.get_summary()

        print("\nFinal Results:")
        print(f"Test MAE: {test_metrics['mae']:.4f}")
        print(f"Test R²: {test_metrics['r2']:.4f}")
        print(f"Average epoch time: {performance['avg_epoch_time']:.3f}s")
        print(f"Maximum memory usage: {performance['max_memory']:.2f}MB")

        return {
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"],
            "best_val_mae": best_val_mae,
            "performance": performance,
            "training_history": self.results,
        }


def run_molecules_benchmark(epochs=200, root=DATA_ROOT):
    """Run the ESOL benchmark with the standard configuration."""
    return MoleculesExperiment(root=root).run(epochs=epochs)


if __name__ == "__main__":
    run_molecules_benchmark()
