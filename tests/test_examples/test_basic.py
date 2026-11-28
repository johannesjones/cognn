"""Smoke tests for the dataset-based examples.

They download Cora / PROTEINS on first use (cached under ``$COGNN_DATA`` or
``~/.cognn/data``).  Skip them with ``pytest -m "not network"``.
"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.network


def test_node_classification():
    from examples.basic.node_classification import run_node_classification

    history = run_node_classification(SimpleNamespace(epochs=3))
    assert len(history["train_loss"]) == 3
    assert all(0 <= acc <= 1 for acc in history["val_acc"])


@pytest.mark.parametrize("hidden_dim", [32, 64])
@pytest.mark.parametrize("encoder", ["lap_pe", "rwse"])
def test_node_classification_params(hidden_dim, encoder):
    from examples.basic.node_classification import run_node_classification

    args = SimpleNamespace(
        hidden_dim=hidden_dim,
        num_layers=2,
        dropout=0.5,
        lr=0.01,
        epochs=2,
        encoder=encoder,
        device="cpu",
    )
    history = run_node_classification(args)
    assert len(history["train_loss"]) == 2


def test_graph_classification():
    from examples.basic.graph_classification import run_graph_classification

    model, history = run_graph_classification(epochs=1)
    assert isinstance(model, torch.nn.Module)
    assert 0 <= history["test_acc"][0] <= 1


def test_link_prediction():
    pytest.importorskip("sklearn")
    from examples.basic.link_prediction import run_link_prediction

    model, auc = run_link_prediction(epochs=2)
    assert hasattr(model, "decode")
    assert 0 <= auc <= 1


def test_cora_benchmark():
    from examples.benchmarks.cora import run_cora_benchmark

    results = run_cora_benchmark(epochs=2)
    assert 0 <= results["test_accuracy"] <= 1
    assert results["performance"]["total_epochs"] == 2


def test_proteins_benchmark():
    pytest.importorskip("sklearn")
    from examples.benchmarks.proteins import run_proteins_benchmark

    results = run_proteins_benchmark(k_folds=2, epochs=1)
    assert len(results["accuracies"]) == 2


def test_molecules_benchmark():
    pytest.importorskip("sklearn")
    pytest.importorskip("rdkit")
    from examples.benchmarks.molecules import run_molecules_benchmark

    results = run_molecules_benchmark(epochs=2)
    assert results["test_mae"] > 0
    assert len(results["training_history"]["train_loss"]) == 2
