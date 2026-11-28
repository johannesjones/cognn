import pytest
import torch
from torch_geometric.utils import degree

from cognn.encoders import (
    AtomEncoder,
    BondEncoder,
    CentralityEncoder,
    DegreeEncoder,
    FourierEncoder,
    LapPEEncoder,
    MultiEncoder,
    RWSEEncoder,
    SpectralEncoder,
    get_encoder,
)


class TestDegreeEncoder:
    def test_initialization(self):
        encoder = DegreeEncoder(dim_pe=16, max_degree=128)
        assert encoder.dim_pe == 16
        assert encoder.embedding.num_embeddings == 129  # max_degree + 1

    def test_forward_pass(self, sample_graph):
        encoder = DegreeEncoder(dim_pe=16)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert out.shape == (sample_graph.num_nodes, 16)

    def test_same_degree_gives_same_encoding(self):
        x = torch.randn(5, 8)
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        out = DegreeEncoder(dim_pe=16).eval()(x, edge_index)

        degrees = degree(edge_index[0], num_nodes=5)
        for i in range(5):
            for j in range(5):
                assert torch.equal(out[i], out[j]) == bool(degrees[i] == degrees[j])

    def test_degree_above_max_is_clamped(self):
        x = torch.randn(6, 8)
        hub = torch.zeros(5, dtype=torch.long)
        edge_index = torch.stack([hub, torch.arange(1, 6)])  # node 0 has degree 5
        out = DegreeEncoder(dim_pe=4, max_degree=2)(x, edge_index)
        assert out.shape == (6, 4)


class TestCentralityEncoder:
    def test_initialization(self):
        encoder = CentralityEncoder(dim_pe=16, num_bins=32, centrality_type="degree")
        assert encoder.dim_pe == 16
        assert encoder.num_bins == 32

    def test_invalid_centrality_type(self):
        with pytest.raises(ValueError, match="Unknown centrality type"):
            CentralityEncoder(centrality_type="invalid")

    @pytest.mark.parametrize(
        "centrality_type", ["degree", "eigenvector", "betweenness", "closeness"]
    )
    def test_centrality_types(self, centrality_type, sample_graph):
        encoder = CentralityEncoder(dim_pe=16, centrality_type=centrality_type)
        out = encoder(sample_graph.x, sample_graph.edge_index)
        assert out.shape == (sample_graph.num_nodes, 16)
        assert torch.isfinite(out).all()

    def test_graph_with_isolated_nodes(self):
        """The most central node has score 1.0 and must map to a valid bin."""
        x = torch.randn(10, 8)
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]])
        for ctype in ("degree", "eigenvector"):
            out = CentralityEncoder(dim_pe=16, centrality_type=ctype)(x, edge_index)
            assert out.shape == (10, 16)


class TestSpectralAndFourier:
    def test_spectral_from_edge_index(self, sample_graph):
        encoder = SpectralEncoder(dim_pe=16, max_freqs=10, fourier_modes=4)
        assert encoder(sample_graph.x, sample_graph.edge_index).shape == (10, 16)

    def test_spectral_from_eigenvalues(self, sample_graph):
        encoder = SpectralEncoder(dim_pe=16, max_freqs=6)
        out = encoder(sample_graph.x, eigvals=torch.rand(10, 6))
        assert out.shape == (10, 16)

    @pytest.mark.parametrize("pos_dim", [1, 3])
    def test_fourier(self, pos_dim, sample_graph):
        encoder = FourierEncoder(dim_pe=16, num_freq_bands=6, pos_dim=pos_dim)
        assert encoder(sample_graph.x, pos=torch.rand(10, pos_dim)).shape == (10, 16)

    def test_fourier_requires_pos(self, sample_graph):
        with pytest.raises(ValueError, match="pos"):
            FourierEncoder()(sample_graph.x)


class TestMolecularEncoders:
    def test_atom_encoder(self):
        x = torch.tensor([[6, 0], [8, 1], [7, 2]])
        encoder = AtomEncoder(dim_pe=32)
        assert encoder.replaces_features
        assert encoder(x).shape == (3, 32)

    def test_bond_encoder(self):
        edge_attr = torch.tensor([[0, 0], [1, 2], [3, 1]])
        assert BondEncoder(dim_pe=32)(edge_attr).shape == (3, 32)


class TestMultiEncoder:
    def test_concat_default_output_dim(self, sample_graph):
        encoder = MultiEncoder([LapPEEncoder(dim_pe=16), DegreeEncoder(dim_pe=8)])
        assert encoder.output_dim == 24
        assert encoder(sample_graph.x, sample_graph.edge_index).shape == (10, 24)

    def test_concat_with_projection(self, sample_graph):
        encoder = MultiEncoder(
            [LapPEEncoder(dim_pe=16), RWSEEncoder(dim_pe=28)], output_dim=32
        )
        assert encoder(sample_graph.x, sample_graph.edge_index).shape == (10, 32)

    @pytest.mark.parametrize("combination", ["sum", "mean", "max", "weighted_sum"])
    def test_elementwise_combinations(self, combination, sample_graph):
        encoder = MultiEncoder(
            [DegreeEncoder(dim_pe=16), CentralityEncoder(dim_pe=16)],
            combination=combination,
        )
        assert encoder.output_dim == 16
        assert encoder(sample_graph.x, sample_graph.edge_index).shape == (10, 16)
        assert hasattr(encoder, "weights") == (combination == "weighted_sum")

    def test_elementwise_needs_equal_sizes(self):
        with pytest.raises(ValueError, match="equal output size"):
            MultiEncoder(
                [DegreeEncoder(dim_pe=16), DegreeEncoder(dim_pe=8)], combination="sum"
            )

    def test_unknown_combination(self):
        with pytest.raises(ValueError, match="Unknown combination"):
            MultiEncoder([DegreeEncoder()], combination="product")

    def test_replaces_features_is_inherited(self):
        assert MultiEncoder([AtomEncoder(16), DegreeEncoder(16)]).replaces_features
        assert not MultiEncoder([DegreeEncoder(16)]).replaces_features


class TestFactory:
    @pytest.mark.parametrize(
        "name, cls",
        [
            ("lap_pe", LapPEEncoder),
            ("rwse", RWSEEncoder),
            ("spectral", SpectralEncoder),
            ("fourier", FourierEncoder),
            ("degree", DegreeEncoder),
            ("centrality", CentralityEncoder),
            ("atom", AtomEncoder),
        ],
    )
    def test_by_name(self, name, cls):
        assert isinstance(get_encoder(name), cls)

    def test_kwargs_and_dict(self):
        assert get_encoder("lap_pe", dim_pe=8).output_dim == 8
        config = {"type": "degree", "dim_pe": 4}
        assert get_encoder(config).output_dim == 4
        assert config == {"type": "degree", "dim_pe": 4}  # not mutated

    def test_multi(self, sample_graph):
        encoder = get_encoder("multi:lap_pe+degree", output_dim=32)
        assert isinstance(encoder, MultiEncoder)
        assert encoder(sample_graph.x, sample_graph.edge_index).shape == (10, 32)

    def test_unknown(self):
        with pytest.raises(ValueError, match="Unknown encoder type"):
            get_encoder("nope")
