import pytest
import torch
from torch_geometric.data import Data


@pytest.fixture
def sample_graph():
    return Data(
        x=torch.randn(10, 16),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long),
        y=torch.randint(0, 2, (10,)),
    )
