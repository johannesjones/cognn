import torch

from examples.advanced.dynamic_graphs import run_dynamic_example
from examples.advanced.heterogeneous_graphs import run_heterogeneous_example
from examples.advanced.multi_task import run_multi_task_example


def test_heterogeneous_example():
    model, out = run_heterogeneous_example()
    assert isinstance(model, torch.nn.Module)
    assert model.encoder is not None and model.env_edge_encoder is not None
    assert out.shape == (12, 32)


def test_dynamic_example():
    model = run_dynamic_example(num_snapshots=7)
    assert isinstance(model, torch.nn.Module)
    assert len(model.memory) == model.memory_size == 5
    model.reset_memory()
    assert len(model.memory) == 0


def test_multi_task():
    model, criterion = run_multi_task_example(steps=2)
    assert isinstance(model, torch.nn.Module)
    assert len(model.task_nets) == 3

    x = torch.randn(10, 64)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    outputs = model(x, edge_index)
    assert outputs["node_class"].shape == (10, 7)
    assert outputs["node_link"].shape == (10, 1)
    assert outputs["graph_reg"].shape == (1, 1)
    assert set(model(x, edge_index, tasks=["node_class"])) == {"node_class"}
