import pytest
import torch
from examples.basic.node_classification import run_node_classification
from examples.basic.graph_classification import run_graph_classification
from examples.basic.link_prediction import run_link_prediction


def test_node_classification():
    # Test basic run
    history = run_node_classification()
    assert "train_loss" in history
    assert "val_acc" in history
    assert all(0 <= acc <= 1 for acc in history["val_acc"])


@pytest.mark.parametrize("hidden_dim", [32, 64])
def test_node_classification_params(hidden_dim):
    class Args:
        def __init__(self):
            self.hidden_dim = hidden_dim
            self.num_layers = 2
            self.dropout = 0.5
            self.lr = 0.01
            self.epochs = 5
            self.encoder = "lap_pe"
            self.device = "cpu"

    history = run_node_classification(Args())
    assert len(history["train_loss"]) == 5


def test_graph_classification():
    model = run_graph_classification()
    assert isinstance(model, torch.nn.Module)


def test_link_prediction():
    model = run_link_prediction()
    assert isinstance(model, torch.nn.Module)
    assert hasattr(model, "decode")
