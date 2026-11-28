"""Link prediction on Cora.

Requires scikit-learn (``pip install -e ".[examples]"``).

Usage:
    python examples/basic/link_prediction.py
"""

import os

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.utils import negative_sampling

from cognn import CoGNN

DATA_ROOT = os.environ.get("COGNN_DATA", os.path.expanduser("~/.cognn/data"))


class LinkPredictor(torch.nn.Module):
    """CoGNN node embeddings followed by an MLP edge scorer."""

    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.model = CoGNN(
            in_dim=in_dim,
            out_dim=hidden_dim,
            gnn_type="gcn",
            config={"env_layers": 2, "env_hidden_dim": hidden_dim},
        )
        self.link_predictor = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim * 2, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index):
        return self.model(x, edge_index)

    def decode(self, z, edge_label_index):
        row, col = edge_label_index
        return self.link_predictor(torch.cat([z[row], z[col]], dim=-1)).view(-1)


def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    z = model(data.x, data.edge_index)

    # One negative edge per positive (message passing) edge
    neg_edge_index = negative_sampling(
        data.edge_index,
        num_nodes=data.num_nodes,
        num_neg_samples=data.edge_index.size(1),
    )
    edge_label_index = torch.cat([data.edge_index, neg_edge_index], dim=-1)
    edge_label = torch.cat(
        [torch.ones(data.edge_index.size(1)), torch.zeros(neg_edge_index.size(1))]
    ).to(z.device)

    loss = F.binary_cross_entropy_with_logits(
        model.decode(z, edge_label_index), edge_label
    )
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def test(model, data):
    """ROC-AUC on the labelled edges of a ``RandomLinkSplit`` split."""
    model.eval()
    z = model(data.x, data.edge_index)
    scores = model.decode(z, data.edge_label_index).sigmoid()
    return roc_auc_score(data.edge_label.cpu().numpy(), scores.cpu().numpy())


def run_link_prediction(epochs=100, root=DATA_ROOT, seed=0):
    """Train a link predictor on Cora.

    Returns:
        The trained model and the test ROC-AUC.
    """
    torch.manual_seed(seed)
    dataset = Planetoid(root=os.path.join(root, "Cora"), name="Cora")
    train_data, val_data, test_data = RandomLinkSplit(
        num_val=0.05, num_test=0.1, is_undirected=True
    )(dataset[0])

    model = LinkPredictor(in_dim=dataset.num_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_data, optimizer)
        if epoch % 10 == 0:
            print(
                f"Epoch: {epoch:03d}, Loss: {loss:.4f}, "
                f"Val AUC: {test(model, val_data):.4f}"
            )

    test_auc = test(model, test_data)
    print(f"Test AUC: {test_auc:.4f}")
    return model, test_auc


if __name__ == "__main__":
    run_link_prediction()
