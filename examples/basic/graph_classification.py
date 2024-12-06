import torch
from models.cognn import CoGNN
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader


def run_graph_classification():
    # Load dataset
    dataset = TUDataset(root="/tmp/PROTEINS", name="PROTEINS")
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Create model
    model = CoGNN(
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        gnn_type="gin",
        config={"env_layers": 3, "env_hidden_dim": 64},
    )

    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = torch.nn.CrossEntropyLoss()

    # Training loop
    model.train()
    for epoch in range(100):
        for batch in loader:
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch=batch.batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    run_graph_classification()
