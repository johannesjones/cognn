import pytest
import torch
from torch_geometric.data import Batch, Data


def ring_edge_index(num_nodes: int) -> torch.Tensor:
    """Undirected ring: every node is connected to its two neighbours."""
    src = torch.arange(num_nodes)
    dst = (src + 1) % num_nodes
    return torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def sample_graph():
    return Data(
        x=torch.randn(10, 16),
        edge_index=ring_edge_index(10),
        y=torch.randint(0, 2, (10,)),
    )


@pytest.fixture
def sample_batch():
    """Three ring graphs with 4, 6 and 8 nodes."""
    graphs = [
        Data(
            x=torch.randn(n, 16), edge_index=ring_edge_index(n), y=torch.tensor([i % 2])
        )
        for i, n in enumerate((4, 6, 8))
    ]
    return Batch.from_data_list(graphs)
