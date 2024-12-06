import torch
import torch.nn.functional as F
from models.cognn import CoGNN
from torch_geometric.utils import negative_sampling
from sklearn.metrics import roc_auc_score


class LinkPredictor(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.model = CoGNN(
            in_dim=in_dim,
            out_dim=hidden_dim,
            gnn_type="gcn",
            config={
                "env_layers": 2,
                "env_hidden_dim": hidden_dim,
                "use_edge_features": True,
            },
        )
        self.link_predictor = torch.nn.Sequential(
            torch.nn.Linear(hidden_dim * 2, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index):
        node_emb = self.model(x, edge_index)
        return node_emb

    def decode(self, z, edge_label_index):
        row, col = edge_label_index
        edge_feat = torch.cat([z[row], z[col]], dim=-1)
        return self.link_predictor(edge_feat)


def train_epoch(model, x, edge_index, optimizer):
    model.train()
    optimizer.zero_grad()

    z = model(x, edge_index)

    # Generate negative samples
    neg_edge_index = negative_sampling(edge_index)

    # Combine positive and negative samples
    edge_label_index = torch.cat([edge_index, neg_edge_index], dim=-1)
    edge_label = torch.cat(
        [torch.ones(edge_index.size(1)), torch.zeros(neg_edge_index.size(1))], dim=0
    )

    link_logits = model.decode(z, edge_label_index)
    loss = F.binary_cross_entropy_with_logits(link_logits.view(-1), edge_label)

    loss.backward()
    optimizer.step()
    return loss


def test(model, x, edge_index, pos_edge_index, neg_edge_index):
    model.eval()
    with torch.no_grad():
        z = model(x, edge_index)
        pos_out = model.decode(z, pos_edge_index)
        neg_out = model.decode(z, neg_edge_index)

        pred = torch.cat([pos_out, neg_out], dim=0).sigmoid().numpy()
        y = torch.cat(
            [torch.ones(pos_out.size(0)), torch.zeros(neg_out.size(0))], dim=0
        ).numpy()

        return roc_auc_score(y, pred)


def run_link_prediction():
    # Dataset loading and preprocessing...
    model = LinkPredictor(in_dim=dataset.num_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for epoch in range(100):
        loss = train_epoch(model, data.x, data.edge_index, optimizer)
        if epoch % 10 == 0:
            auc = test(
                model,
                data.x,
                data.edge_index,
                data.val_pos_edge_index,
                data.val_neg_edge_index,
            )
            print(f"Epoch: {epoch:03d}, Loss: {loss:.4f}, AUC: {auc:.4f}")


if __name__ == "__main__":
    run_link_prediction()
