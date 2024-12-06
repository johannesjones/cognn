import torch
import pytest
from encoders import DegreeEncoder, CentralityEncoder
from torch_geometric.utils import degree


class TestDegreeEncoder:
    def test_initialization(self):
        """Verify DegreeEncoder initializes with correct parameters."""
        encoder = DegreeEncoder(dim_pe=16, max_degree=128)
        assert encoder.dim_pe == 16
        assert encoder.embedding.num_embeddings == 129  # max_degree + 1

    def test_forward_pass(self, sample_graph):
        """Test forward pass produces correct output dimensions."""
        encoder = DegreeEncoder(dim_pe=16)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert out.size() == (sample_graph.num_nodes, 16)

    def test_degree_encoding(self):
        """Verify degree encoding preserves node degree information."""
        x = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])

        encoder = DegreeEncoder(dim_pe=16)
        out = encoder(x, edge_index)

        degrees = degree(edge_index[0], num_nodes=5)
        # Nodes with same degree should have similar encodings
        for i in range(5):
            for j in range(5):
                if degrees[i] == degrees[j]:
                    assert torch.allclose(out[i], out[j])


class TestCentralityEncoder:
    def test_initialization(self):
        """Verify CentralityEncoder initializes with correct parameters."""
        encoder = CentralityEncoder(dim_pe=16, num_bins=32, centrality_type="degree")
        assert encoder.dim_pe == 16
        assert encoder.num_bins == 32

    def test_forward_pass(self, sample_graph):
        """Test forward pass produces correct output dimensions."""
        encoder = CentralityEncoder(dim_pe=16)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert out.size() == (sample_graph.num_nodes, 16)

    def test_invalid_centrality_type(self):
        """Verify encoder raises error for invalid centrality type."""
        encoder = CentralityEncoder(centrality_type="invalid")
        x = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1], [1, 0]])

        with pytest.raises(ValueError, match="Unknown centrality type"):
            encoder(x, edge_index)

    @pytest.mark.parametrize("centrality_type", ["degree", "eigenvector"])
    def test_centrality_types(self, centrality_type, sample_graph):
        """Test different centrality types produce valid encodings."""
        encoder = CentralityEncoder(dim_pe=16, centrality_type=centrality_type)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert not torch.isnan(out).any()
