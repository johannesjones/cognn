import pytest
import torch

from cognn import CoGNN, CoGNNConfig
from cognn.encoders import (
    AtomEncoder,
    BondEncoder,
    DegreeEncoder,
    LapPEEncoder,
    MultiEncoder,
)

GNN_TYPES = ["gcn", "gin", "sage", "sum_gnn", "gat"]


class TestConstruction:
    def test_defaults(self):
        model = CoGNN(in_dim=16, out_dim=8)
        assert model.in_dim == 16
        assert isinstance(model.config, CoGNNConfig)
        assert model.env_type == model.act_type == "gcn"
        assert len(model.env_net) == model.config.env_layers

    def test_config_object_and_dict_are_equivalent(self):
        a = CoGNN(16, 8, config=CoGNNConfig(env_layers=2, skip=True))
        b = CoGNN(16, 8, config={"env_layers": 2, "skip": True})
        assert a.config == b.config

    def test_separate_env_and_action_types(self):
        model = CoGNN(16, 8, gnn_type={"env_net": "gin", "action_net": "lin"})
        assert (model.env_type, model.act_type) == ("gin", "lin")

    @pytest.mark.parametrize(
        "config",
        [
            {"env_layers": 0},
            {"act_layers": 0},
            {"env_dropout": 1.5},
            {"pool": "max"},
            {"activation": "tanh"},
            {"temp_init": 0.0},
            {"dropout": 0.5},  # unknown option
        ],
    )
    def test_invalid_config(self, config):
        with pytest.raises(ValueError):
            CoGNN(in_dim=16, out_dim=8, config=config)

    def test_unknown_gnn_type(self):
        with pytest.raises(ValueError, match="Unknown GNN type"):
            CoGNN(16, 8, gnn_type="transformer")

    def test_lin_is_not_an_environment_network(self):
        with pytest.raises(ValueError):
            CoGNN(16, 8, gnn_type="lin")

    def test_encoder_must_fit_into_hidden_dim(self):
        with pytest.raises(ValueError, match="must be smaller"):
            CoGNN(16, 8, encoder=LapPEEncoder(dim_pe=32), config={"env_hidden_dim": 32})


class TestForward:
    @pytest.mark.parametrize("gnn_type", GNN_TYPES)
    @pytest.mark.parametrize("training", [True, False])
    def test_node_level_output(self, gnn_type, training, sample_graph):
        model = CoGNN(in_dim=16, out_dim=8, gnn_type=gnn_type).train(training)
        out = model(sample_graph.x, sample_graph.edge_index)
        assert out.shape == (10, 8)
        assert torch.isfinite(out).all()

    @pytest.mark.parametrize("pool", ["mean", "sum"])
    def test_graph_level_output(self, pool, sample_batch):
        model = CoGNN(16, 3, gnn_type="gin", config={"pool": pool})
        out = model(sample_batch.x, sample_batch.edge_index, batch=sample_batch.batch)
        assert out.shape == (sample_batch.num_graphs, 3)

    @pytest.mark.parametrize(
        "config",
        [
            {"learn_temp": True},
            {"learn_temp": True, "temp_gnn_type": "gcn"},
            {"learn_temp": True, "temp_gnn_type": "mlp"},
            {"skip": True, "layer_norm": True},
            {"act_layers": 3, "act_hidden_dim": 8},
            {"dec_layers": 3, "activation": "gelu"},
            {"gin_batch_norm": False},
        ],
    )
    def test_config_variants(self, config, sample_graph):
        model = CoGNN(16, 8, gnn_type="gin", config=config)
        assert model(sample_graph.x, sample_graph.edge_index).shape == (10, 8)

    def test_edge_weights_are_binary_masks(self, sample_graph):
        model = CoGNN(16, 8, config={"env_layers": 4})
        out, edge_weights = model(
            sample_graph.x, sample_graph.edge_index, return_edge_weights=True
        )
        assert out.shape == (10, 8)
        assert len(edge_weights) == 4
        for w in edge_weights:
            assert w.shape == (sample_graph.edge_index.size(1),)
            assert set(w.unique().tolist()) <= {0.0, 1.0}

    def test_isolating_every_node_equals_a_graph_without_edges(self, sample_graph):
        model = CoGNN(16, 8, gnn_type={"env_net": "sage", "action_net": "lin"}).eval()
        with torch.no_grad():
            # Force the "listen" action network to always pick action 1 (drop).
            final = model.in_act_net.net[-1]
            final.weight.zero_()
            final.bias.copy_(torch.tensor([-100.0, 100.0]))

            out, edge_weights = model(
                sample_graph.x, sample_graph.edge_index, return_edge_weights=True
            )
            no_edges = torch.empty((2, 0), dtype=torch.long)
            expected = model(sample_graph.x, no_edges)
        assert all((w == 0).all() for w in edge_weights)
        assert torch.allclose(out, expected, atol=1e-6)

    def test_gradients_reach_action_networks(self, sample_graph):
        """The straight-through estimator must pass gradients to the policy."""
        model = CoGNN(16, 8, gnn_type="sage")
        model(sample_graph.x, sample_graph.edge_index).sum().backward()
        for net in (model.in_act_net, model.out_act_net):
            grads = [p.grad for p in net.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in grads)
            assert any(g.abs().sum() > 0 for g in grads)

    def test_actions_are_sampled_unless_deterministic_eval(self, sample_graph):
        x, edge_index = sample_graph.x, sample_graph.edge_index
        sampled = CoGNN(16, 8, config={"temp_init": 5.0}).eval()
        outs = [sampled(x, edge_index) for _ in range(5)]
        assert any(not torch.equal(outs[0], o) for o in outs[1:])

        fixed = CoGNN(
            16, 8, config={"temp_init": 5.0, "deterministic_eval": True}
        ).eval()
        assert torch.equal(fixed(x, edge_index), fixed(x, edge_index))

    def test_state_dict_round_trip(self, sample_graph):
        cfg = {"deterministic_eval": True, "learn_temp": True}
        a = CoGNN(16, 8, gnn_type="gin", config=cfg).eval()
        b = CoGNN(16, 8, gnn_type="gin", config=cfg).eval()
        b.load_state_dict(a.state_dict())
        x, edge_index = sample_graph.x, sample_graph.edge_index
        assert torch.equal(a(x, edge_index), b(x, edge_index))

    def test_reset_parameters(self):
        model = CoGNN(16, 8, gnn_type="gin")
        before = [p.clone() for p in model.parameters()]
        model.reset_parameters()
        assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))

    def test_training_step_reduces_loss(self, sample_graph):
        model = CoGNN(
            16, 2, gnn_type="sage", config={"env_dropout": 0.0, "act_dropout": 0.0}
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        losses = []
        for _ in range(60):
            optimizer.zero_grad()
            out = model(sample_graph.x, sample_graph.edge_index)
            loss = torch.nn.functional.cross_entropy(out, sample_graph.y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        assert sum(losses[-5:]) / 5 < sum(losses[:5]) / 5


class TestEdgeFeatures:
    def test_continuous_edge_features(self, sample_graph):
        x, edge_index = sample_graph.x, sample_graph.edge_index
        edge_attr = torch.randn(edge_index.size(1), 5)
        model = CoGNN(
            16,
            8,
            gnn_type="gin",
            edge_dim=5,
            config={"deterministic_eval": True, "act_layers": 2},
        ).eval()
        with_attr = model(x, edge_index, edge_attr=edge_attr)
        assert with_attr.shape == (10, 8)
        assert not torch.allclose(with_attr, model(x, edge_index))

    def test_gcn_has_no_edge_encoder(self):
        assert CoGNN(16, 8, gnn_type="gcn", edge_dim=5).env_edge_encoder is None

    def test_categorical_node_and_edge_features(self):
        x = torch.randint(0, 4, (10, 2))
        edge_index = torch.randint(0, 10, (2, 30))
        edge_attr = torch.randint(0, 3, (30, 2))
        model = CoGNN(
            in_dim=2,
            out_dim=8,
            gnn_type="gin",
            encoder=AtomEncoder(dim_pe=32),
            edge_encoder=lambda dim: BondEncoder(dim_pe=dim),
            config={"env_hidden_dim": 32},
        )
        assert model.lin_x is None  # AtomEncoder embeds x itself
        assert model(x, edge_index, edge_attr=edge_attr).shape == (10, 8)


class TestEncoders:
    @pytest.mark.parametrize(
        "encoder", ["lap_pe", "rwse", "degree", "centrality", "spectral"]
    )
    def test_encoder_by_name(self, encoder, sample_graph):
        model = CoGNN(16, 8, encoder=encoder)
        assert model(sample_graph.x, sample_graph.edge_index).shape == (10, 8)

    def test_encoder_from_dict(self, sample_graph):
        model = CoGNN(16, 8, encoder={"type": "lap_pe", "dim_pe": 8, "max_freqs": 4})
        assert model.encoder.output_dim == 8
        assert model.lin_x.out_features == model.config.env_hidden_dim - 8
        assert model(sample_graph.x, sample_graph.edge_index).shape == (10, 8)

    def test_precomputed_encoder_inputs(self, sample_graph):
        from cognn.utils import get_laplacian_pe

        eigvals, eigvecs = get_laplacian_pe(sample_graph.edge_index, 10, max_freqs=10)
        model = CoGNN(16, 8, encoder=LapPEEncoder(dim_pe=16))
        out = model(
            sample_graph.x, sample_graph.edge_index, eigvals=eigvals, eigvecs=eigvecs
        )
        assert out.shape == (10, 8)

    def test_multi_encoder_with_pooling(self, sample_batch):
        encoder = MultiEncoder(
            encoders=[LapPEEncoder(dim_pe=16), DegreeEncoder(dim_pe=16)], output_dim=32
        )
        model = CoGNN(16, 3, gnn_type="gin", encoder=encoder, config={"pool": "mean"})
        out = model(sample_batch.x, sample_batch.edge_index, batch=sample_batch.batch)
        assert out.shape == (sample_batch.num_graphs, 3)
