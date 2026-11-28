"""Graph classification on PROTEINS with sum pooling.

Usage:
    python examples/basic/graph_classification.py
"""

import os

import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

from cognn import CoGNN

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))


def run_graph_classification(epochs=100, batch_size=32, root=DATA_ROOT, seed=0):
    """Train CoGNN on PROTEINS (90/10 random split).

    Returns:
        The trained model and a dict with per-epoch ``train_loss`` and ``test_acc``.
    """
    torch.manual_seed(seed)
    dataset = TUDataset(root=os.path.join(root, "PROTEINS"), name="PROTEINS").shuffle()
    n_test = len(dataset) // 10
    test_loader = DataLoader(dataset[:n_test], batch_size=batch_size)
    train_loader = DataLoader(dataset[n_test:], batch_size=batch_size, shuffle=True)

    model = CoGNN(
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        gnn_type="gin",
        config={"env_layers": 3, "env_hidden_dim": 64, "pool": "sum"},
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    history = {"train_loss": [], "test_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch=batch.batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs
        history["train_loss"].append(total_loss / len(train_loader.dataset))

        model.eval()
        correct = 0
        with torch.no_grad():
            for batch in test_loader:
                pred = model(batch.x, batch.edge_index, batch=batch.batch).argmax(-1)
                correct += int((pred == batch.y).sum())
        history["test_acc"].append(correct / len(test_loader.dataset))

        if epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}, Loss: {history['train_loss'][-1]:.4f}, "
                f"Test acc: {history['test_acc'][-1]:.4f}"
            )

    return model, history


if __name__ == "__main__":
    run_graph_classification()
