import pytest
import torch
from examples.advanced.heterogeneous_graphs import run_heterogeneous_example
from examples.advanced.dynamic_graphs import run_dynamic_example
from examples.advanced.multi_task import run_multi_task_example


def test_heterogeneous_example():
    model = run_heterogeneous_example()
    assert isinstance(model, torch.nn.Module)
    assert hasattr(model, "encoder")


def test_dynamic_example():
    model = run_dynamic_example()
    assert isinstance(model, torch.nn.Module)
    assert hasattr(model, "memory")
    assert len(model.memory) == 0


def test_multi_task():
    model, criterion = run_multi_task_example()
    assert isinstance(model, torch.nn.Module)
    assert len(model.task_nets) == 3

    # Test forward pass
    x = torch.randn(10, 64)
    edge_index = torch.tensor([[0, 1], [1, 0]])
    outputs = model(x, edge_index)
    assert isinstance(outputs, dict)
    assert all(k in outputs for k in ["node_class", "link_pred", "graph_reg"])
