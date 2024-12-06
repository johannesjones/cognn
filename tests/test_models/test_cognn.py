import pytest
import torch
from models.cognn import CoGNN, CoGNNConfig


class TestCoGNN:
    def test_initialization(self):
        model = CoGNN(in_dim=16, out_dim=8)
        assert model.in_dim == 16
        assert isinstance(model.config, CoGNNConfig)

    def test_forward(self, sample_graph):
        model = CoGNN(in_dim=16, out_dim=8)
        out = model(sample_graph.x, sample_graph.edge_index)
        assert out.size() == (10, 8)

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            CoGNN(in_dim=16, out_dim=8, config={"env_layers": 0})

    def test_attention_weights(self):
        model = CoGNN(in_dim=16, out_dim=8, gnn_type="gat")
        x = torch.randn(10, 16)
        edge_index = torch.tensor([[0, 1], [1, 0]])
        out = model(x, edge_index, return_attention=True)
        assert isinstance(out, dict)
        assert "attention_weights" in out
