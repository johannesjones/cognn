import torch
from models.cognn import CoGNN
from torch_geometric.datasets import Planetoid


def run_node_classification():
    # Load dataset
    dataset = Planetoid(root="/tmp/Cora", name="Cora")
    data = dataset[0]

    # Initialize model
    model = CoGNN(
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        gnn_type="gcn",
        encoder="lap_pe",
    )

    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    # Training loop
    model.train()
    for epoch in range(200):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

    # Evaluation
    model.eval()
    pred = model(data.x, data.edge_index).argmax(dim=-1)
    correct = (pred[data.test_mask] == data.y[data.test_mask]).sum()
    acc = int(correct) / int(data.test_mask.sum())
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    run_node_classification()
