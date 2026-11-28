"""Graphs with typed (categorical) node and edge features.

Node types are embedded by an ``AtomEncoder`` combined with a ``DegreeEncoder``;
edge types are embedded by a ``BondEncoder`` and added to the messages.

Usage:
    python examples/advanced/heterogeneous_graphs.py
"""

import torch

from cognn import CoGNN
from cognn.encoders import AtomEncoder, BondEncoder, DegreeEncoder, MultiEncoder


def make_typed_graph(num_nodes=12, num_node_types=5, num_edge_types=3, seed=0):
    """Random ring graph with integer node and edge type features."""
    g = torch.Generator().manual_seed(seed)
    src = torch.arange(num_nodes)
    dst = (src + 1) % num_nodes
    edge_index = torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)
    # x: [node type, chirality-like tag]; edge_attr: [edge type, direction tag]
    x = torch.stack(
        [
            torch.randint(0, num_node_types, (num_nodes,), generator=g),
            torch.randint(0, 2, (num_nodes,), generator=g),
        ],
        dim=1,
    )
    edge_attr = torch.stack(
        [
            torch.randint(0, num_edge_types, (edge_index.size(1),), generator=g),
            torch.randint(0, 2, (edge_index.size(1),), generator=g),
        ],
        dim=1,
    )
    return x, edge_index, edge_attr


def run_heterogeneous_example():
    """Build the model and run one forward pass.

    Returns:
        The model and the node embeddings ``[num_nodes, 32]``.
    """
    x, edge_index, edge_attr = make_typed_graph()

    # Node encoder: learned softmax-weighted sum of type and degree embeddings
    node_encoder = MultiEncoder(
        encoders=[AtomEncoder(dim_pe=64), DegreeEncoder(dim_pe=64)],
        combination="weighted_sum",
    )

    model = CoGNN(
        in_dim=x.size(1),
        out_dim=32,
        gnn_type={"env_net": "gin", "action_net": "sage"},
        encoder=node_encoder,
        edge_encoder=lambda dim: BondEncoder(dim_pe=dim),
        config={"env_layers": 3, "env_hidden_dim": 64},
    )

    model.eval()
    with torch.no_grad():
        out = model(x, edge_index, edge_attr=edge_attr)
    print(f"Node embeddings: {tuple(out.shape)}")
    return model, out


if __name__ == "__main__":
    run_heterogeneous_example()
