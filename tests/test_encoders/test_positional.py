# tests/test_encoders/test_positional.py
import torch
import pytest
from encoders import LapPEEncoder, RWSEEncoder
from torch_geometric.utils import get_laplacian


@pytest.fixture
def sample_laplacian_data():
    num_nodes = 10
    x = torch.randn(num_nodes, 16)
    eigvals = torch.randn(num_nodes)
    eigvecs = torch.randn(num_nodes, num_nodes)
    return x, eigvals, eigvecs


@pytest.fixture
def sample_rw_data():
    num_nodes = 10
    x = torch.randn(num_nodes, 16)
    num_steps = 20
    rw_landings = torch.randn(num_nodes, num_steps)
    return x, rw_landings


class TestLapPEEncoder:
    def test_initialization(self):
        encoder = LapPEEncoder(dim_pe=16)
        assert encoder.dim_pe == 16
        assert encoder.max_freqs == 10  # default value

    def test_forward_pass(self, sample_laplacian_data):
        x, eigvals, eigvecs = sample_laplacian_data
        encoder = LapPEEncoder(dim_pe=16)
        out = encoder(x, eigvals, eigvecs)
        assert out.size() == (10, 16)

    def test_with_batch_norm(self, sample_laplacian_data):
        x, eigvals, eigvecs = sample_laplacian_data
        encoder = LapPEEncoder(dim_pe=16, batch_norm=True)
        out = encoder(x, eigvals, eigvecs)
        assert out.size() == (10, 16)

    def test_different_models(self, sample_laplacian_data):
        x, eigvals, eigvecs = sample_laplacian_data

        # Test DeepSet model
        encoder_deepset = LapPEEncoder(dim_pe=16, model="DeepSet")
        out_deepset = encoder_deepset(x, eigvals, eigvecs)

        # Test Transformer model
        encoder_transformer = LapPEEncoder(dim_pe=16, model="Transformer")
        out_transformer = encoder_transformer(x, eigvals, eigvecs)

        assert out_deepset.size() == out_transformer.size()


class TestRWSEEncoder:
    def test_initialization(self):
        encoder = RWSEEncoder(dim_pe=28)
        assert encoder.dim_pe == 28
        assert encoder.num_steps == 20  # default value

    def test_forward_pass(self, sample_rw_data):
        x, rw_landings = sample_rw_data
        encoder = RWSEEncoder(dim_pe=28)
        out = encoder(x, rw_landings)
        assert out.size() == (10, 28)

    def test_different_models(self, sample_rw_data):
        x, rw_landings = sample_rw_data

        # Test Linear model
        encoder_linear = RWSEEncoder(dim_pe=28, model="Linear")
        out_linear = encoder_linear(x, rw_landings)

        # Test MLP model
        encoder_mlp = RWSEEncoder(dim_pe=28, model="MLP")
        out_mlp = encoder_mlp(x, rw_landings)

        assert out_linear.size() == out_mlp.size()
