import pytest
import torch

from cognn.encoders import LapPEEncoder, RWSEEncoder
from cognn.utils import get_laplacian_pe, get_random_walk_features


@pytest.fixture
def laplacian_inputs(sample_graph):
    eigvals, eigvecs = get_laplacian_pe(sample_graph.edge_index, 10, max_freqs=10)
    return sample_graph.x, eigvals, eigvecs


class TestLapPEEncoder:
    def test_initialization(self):
        encoder = LapPEEncoder(dim_pe=16)
        assert encoder.dim_pe == 16
        assert encoder.max_freqs == 10  # default value
        assert encoder.output_dim == 16

    @pytest.mark.parametrize("model", ["DeepSet", "Transformer"])
    @pytest.mark.parametrize("n_layers", [1, 2, 3])
    def test_forward_pass(self, model, n_layers, laplacian_inputs):
        x, eigvals, eigvecs = laplacian_inputs
        encoder = LapPEEncoder(dim_pe=16, model=model, n_layers=n_layers)
        out = encoder(x, eigvals=eigvals, eigvecs=eigvecs)
        assert out.shape == (10, 16)
        assert torch.isfinite(out).all()

    def test_with_batch_norm(self, laplacian_inputs):
        x, eigvals, eigvecs = laplacian_inputs
        encoder = LapPEEncoder(dim_pe=16, batch_norm=True)
        assert encoder(x, eigvals=eigvals, eigvecs=eigvecs).shape == (10, 16)

    @pytest.mark.parametrize("eigval_shape", ["k", "n_k", "n_k_1"])
    def test_accepted_eigenvalue_shapes(self, eigval_shape, laplacian_inputs):
        x, eigvals, eigvecs = laplacian_inputs
        given = {"k": eigvals[0], "n_k": eigvals, "n_k_1": eigvals.unsqueeze(-1)}
        encoder = LapPEEncoder(dim_pe=16, use_sign_flip=False).eval()
        expected = encoder(x, eigvals=eigvals, eigvecs=eigvecs)
        out = encoder(x, eigvals=given[eigval_shape], eigvecs=eigvecs)
        assert torch.allclose(out, expected)

    def test_computed_on_the_fly_matches_precomputed(
        self, sample_graph, laplacian_inputs
    ):
        x, eigvals, eigvecs = laplacian_inputs
        encoder = LapPEEncoder(dim_pe=16).eval()
        on_the_fly = encoder(x, edge_index=sample_graph.edge_index)
        assert torch.allclose(on_the_fly, encoder(x, eigvals=eigvals, eigvecs=eigvecs))

    def test_requires_inputs(self, sample_graph):
        with pytest.raises(ValueError, match="eigvals"):
            LapPEEncoder()(sample_graph.x)

    def test_small_graphs_are_padded(self, sample_batch):
        """Graphs with fewer nodes than max_freqs must not produce NaNs."""
        encoder = LapPEEncoder(dim_pe=16, max_freqs=10)
        out = encoder(
            sample_batch.x, edge_index=sample_batch.edge_index, batch=sample_batch.batch
        )
        assert out.shape == (sample_batch.num_nodes, 16)
        assert torch.isfinite(out).all()

    def test_sign_flip_only_in_training(self, laplacian_inputs):
        x, eigvals, eigvecs = laplacian_inputs
        encoder = LapPEEncoder(dim_pe=16).eval()
        a = encoder(x, eigvals=eigvals, eigvecs=eigvecs)
        b = encoder(x, eigvals=eigvals, eigvecs=eigvecs)
        assert torch.equal(a, b)

    def test_invalid_model(self):
        with pytest.raises(ValueError):
            LapPEEncoder(model="CNN")


class TestRWSEEncoder:
    def test_initialization(self):
        encoder = RWSEEncoder(dim_pe=28)
        assert encoder.dim_pe == 28
        assert encoder.num_steps == 20  # default value

    @pytest.mark.parametrize("model", ["Linear", "MLP"])
    def test_forward_pass(self, model, sample_graph):
        rw = get_random_walk_features(sample_graph.edge_index, 10, num_steps=20)
        encoder = RWSEEncoder(dim_pe=28, model=model)
        assert encoder(sample_graph.x, rw_landings=rw).shape == (10, 28)

    def test_computed_on_the_fly_matches_precomputed(self, sample_graph):
        rw = get_random_walk_features(sample_graph.edge_index, 10, num_steps=20)
        encoder = RWSEEncoder(dim_pe=28).eval()
        on_the_fly = encoder(sample_graph.x, edge_index=sample_graph.edge_index)
        assert torch.allclose(on_the_fly, encoder(sample_graph.x, rw_landings=rw))

    def test_requires_inputs(self, sample_graph):
        with pytest.raises(ValueError, match="rw_landings"):
            RWSEEncoder()(sample_graph.x)

    def test_invalid_model(self):
        with pytest.raises(ValueError):
            RWSEEncoder(model="Transformer")
