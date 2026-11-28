import pytest
import torch

from cognn.models import (
    ActionNet,
    GATConv,
    GCNConv,
    GINConv,
    GraphLinear,
    SAGEConv,
    TempMLP,
    TempSoftPlus,
    build_gnn_layers,
    get_gnn_layer,
)

LAYER_NAMES = ["gcn", "gin", "sage", "mean_gnn", "sum_gnn", "gat"]


@pytest.fixture
def graph(sample_graph):
    return sample_graph.x, sample_graph.edge_index


@pytest.mark.parametrize("name", LAYER_NAMES + ["lin"])
def test_output_shape(name, graph):
    x, edge_index = graph
    layer = get_gnn_layer(name, 16, 32, heads=4)
    assert layer(x, edge_index).shape == (10, 32)


@pytest.mark.parametrize("name", LAYER_NAMES)
def test_unit_edge_weight_is_a_no_op(name, graph):
    x, edge_index = graph
    layer = get_gnn_layer(name, 16, 32, heads=2).eval()
    ones = torch.ones(edge_index.size(1))
    assert torch.allclose(
        layer(x, edge_index), layer(x, edge_index, edge_weight=ones), atol=1e-6
    )


@pytest.mark.parametrize("name", LAYER_NAMES)
def test_zero_edge_weight_removes_all_messages(name, graph):
    """Weight 0 on every edge must equal message passing on a graph without edges."""
    x, edge_index = graph
    layer = get_gnn_layer(name, 16, 32, heads=2).eval()
    zeros = torch.zeros(edge_index.size(1))
    no_edges = torch.empty((2, 0), dtype=torch.long)
    assert torch.allclose(
        layer(x, edge_index, edge_weight=zeros), layer(x, no_edges), atol=1e-6
    )


@pytest.mark.parametrize("name", ["gin", "sage", "sum_gnn"])
def test_edge_attr_changes_messages(name, graph):
    x, edge_index = graph
    layer = get_gnn_layer(name, 16, 32).eval()
    edge_attr = torch.randn(edge_index.size(1), 16)
    assert not torch.allclose(
        layer(x, edge_index), layer(x, edge_index, edge_attr=edge_attr)
    )


def test_gcn_handles_existing_self_loops(graph):
    x, edge_index = graph
    loops = torch.arange(3).repeat(2, 1)
    with_loops = torch.cat([edge_index, loops], dim=1)
    conv = GCNConv(16, 32)
    weight = torch.ones(with_loops.size(1))
    edge_attr = torch.randn(with_loops.size(1), 16)
    assert conv(x, with_loops, edge_weight=weight, edge_attr=edge_attr).shape == (
        10,
        32,
    )
    # Existing self-loops are replaced by exactly one self-loop per node.
    assert torch.allclose(conv(x, with_loops), conv(x, edge_index), atol=1e-6)


def test_gat_heads(graph):
    x, edge_index = graph
    conv = GATConv(in_channels=16, out_channels=32, heads=4)
    assert (conv.in_channels, conv.out_channels, conv.heads) == (16, 32, 4)
    assert conv(x, edge_index).shape == (10, 32 * 4)
    assert GATConv(16, 32, heads=4, concat=False)(x, edge_index).shape == (10, 32)


def test_layer_attributes():
    for cls in (GCNConv, GINConv, SAGEConv):
        conv = cls(in_channels=16, out_channels=32)
        assert (conv.in_channels, conv.out_channels) == (16, 32)


def test_graph_linear_ignores_graph(graph):
    x, edge_index = graph
    lin = GraphLinear(16, 4)
    assert torch.equal(lin(x, edge_index), lin(x))


def test_unknown_layer_type():
    with pytest.raises(ValueError, match="Unknown GNN type"):
        get_gnn_layer("transformer", 16, 32)


def test_build_gnn_layers_dims():
    layers = build_gnn_layers("gcn", in_dim=16, hidden_dim=8, out_dim=2, num_layers=3)
    assert [(l.in_channels, l.out_channels) for l in layers] == [
        (16, 8),
        (8, 8),
        (8, 2),
    ]
    with pytest.raises(ValueError):
        build_gnn_layers("gcn", 16, 8, 2, num_layers=0)
    with pytest.raises(ValueError):
        build_gnn_layers("lin", 16, 8, 2, num_layers=1, edges_required=True)


@pytest.mark.parametrize("name", LAYER_NAMES + ["lin"])
@pytest.mark.parametrize("num_layers", [1, 3])
def test_action_net_outputs_two_logits(name, num_layers, graph):
    x, edge_index = graph
    net = ActionNet(name, in_dim=16, hidden_dim=8, num_layers=num_layers)
    assert net(x, edge_index).shape == (10, 2)


@pytest.mark.parametrize("temp_cls", [TempSoftPlus, TempMLP])
def test_temperature_range(temp_cls, graph):
    x, edge_index = graph
    temp = temp_cls(env_dim=16, tau0=0.5)(x, edge_index)
    assert temp.shape == (10, 1)
    assert ((temp > 0) & (temp <= 1 / 0.5)).all()
