import pytest
import torch
from torch_geometric.data import Data

from cognn.utils import (
    AddLaplacianPE,
    AddRandomWalkSE,
    PerformanceTracker,
    get_centrality_scores,
    get_laplacian_features,
    get_laplacian_pe,
    get_random_walk_features,
    get_structural_features,
)


class TestSpectral:
    def test_laplacian_features(self, sample_graph):
        eigvals, eigvecs = get_laplacian_features(sample_graph.edge_index, 10, k=4)
        assert eigvals.shape == (4,)
        assert eigvecs.shape == (10, 4)
        assert eigvals[0] == pytest.approx(0.0, abs=1e-5)  # connected graph
        assert (eigvals[1:] > 1e-4).all()
        assert (eigvals[:-1] <= eigvals[1:]).all()

    def test_k_larger_than_graph(self):
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        eigvals, eigvecs = get_laplacian_features(edge_index, 3, k=10)
        assert eigvals.shape == (3,)
        assert eigvecs.shape == (3, 3)

    def test_laplacian_pe_is_padded_with_nan(self):
        edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
        eigvals, eigvecs = get_laplacian_pe(edge_index, 3, max_freqs=5)
        assert eigvals.shape == eigvecs.shape == (3, 5)
        assert (
            torch.isfinite(eigvals[:, :3]).all()
            and torch.isfinite(eigvecs[:, :3]).all()
        )
        assert torch.isnan(eigvals[:, 3:]).all() and torch.isnan(eigvecs[:, 3:]).all()

    def test_laplacian_pe_per_graph(self, sample_batch):
        """Batched computation must equal computing every graph on its own."""
        eigvals, eigvecs = get_laplacian_pe(
            sample_batch.edge_index,
            sample_batch.num_nodes,
            max_freqs=5,
            batch=sample_batch.batch,
        )
        for i, graph in enumerate(sample_batch.to_data_list()):
            vals, vecs = get_laplacian_pe(
                graph.edge_index, graph.num_nodes, max_freqs=5
            )
            mask = sample_batch.batch == i
            assert torch.allclose(eigvals[mask], vals, atol=1e-5, equal_nan=True)
            # Eigenvectors are defined up to sign (and rotation inside an
            # eigenspace), so compare the projection matrices V V^T instead.
            a = torch.nan_to_num(eigvecs[mask])
            b = torch.nan_to_num(vecs)
            assert torch.allclose(a @ a.T, b @ b.T, atol=1e-4)

    def test_random_walk_on_ring(self, sample_graph):
        rw = get_random_walk_features(sample_graph.edge_index, 10, num_steps=4)
        assert rw.shape == (10, 4)
        # On a ring you cannot be back after an odd number of steps (10 is even).
        assert torch.allclose(rw[:, 0], torch.zeros(10))
        assert torch.allclose(rw[:, 1], torch.full((10,), 0.5))
        assert torch.allclose(rw[:, 2], torch.zeros(10))
        assert torch.allclose(rw[:, 3], torch.full((10,), 6 / 16))

    def test_random_walk_isolated_node(self):
        edge_index = torch.tensor([[0, 1], [1, 0]])
        rw = get_random_walk_features(edge_index, 3, num_steps=2)
        assert torch.isfinite(rw).all()
        assert (rw[2] == 0).all()


class TestStructural:
    @pytest.mark.parametrize(
        "centrality_type", ["degree", "eigenvector", "betweenness", "closeness"]
    )
    def test_centrality_scores(self, centrality_type):
        # Star graph: node 0 is the hub.
        leaves = torch.arange(1, 6)
        hub = torch.zeros(5, dtype=torch.long)
        edge_index = torch.cat(
            [torch.stack([hub, leaves]), torch.stack([leaves, hub])], dim=1
        )
        scores = get_centrality_scores(edge_index, 6, centrality_type)
        assert scores.shape == (6,)
        assert scores.argmax() == 0
        assert scores.min() >= 0 and scores.max() <= 1

    def test_unknown_centrality(self, sample_graph):
        with pytest.raises(ValueError, match="Unknown centrality type"):
            get_centrality_scores(sample_graph.edge_index, 10, "pagerank")

    def test_structural_features(self, sample_graph):
        feats = get_structural_features(sample_graph.edge_index, 10)
        assert set(feats) == {
            "in_degree",
            "out_degree",
            "total_degree",
            "clustering",
            "degree_centrality",
            "eigenvector_centrality",
            "betweenness_centrality",
            "closeness_centrality",
        }
        assert all(v.shape == (10,) for v in feats.values())
        assert torch.equal(feats["in_degree"], torch.full((10,), 2.0))
        assert torch.equal(
            feats["clustering"], torch.zeros(10)
        )  # a ring has no triangles


class TestTransforms:
    def test_add_laplacian_pe(self, sample_graph):
        data = AddLaplacianPE(max_freqs=6)(sample_graph)
        assert data.eigvals.shape == data.eigvecs.shape == (10, 6)

    def test_add_random_walk_se(self, sample_graph):
        data = AddRandomWalkSE(num_steps=8)(sample_graph)
        assert data.rw_landings.shape == (10, 8)

    def test_transformed_graphs_can_be_batched(self):
        from torch_geometric.data import Batch

        from tests.conftest import ring_edge_index

        transform = AddLaplacianPE(max_freqs=5)
        graphs = [
            transform(Data(x=torch.randn(n, 4), edge_index=ring_edge_index(n)))
            for n in (3, 6)
        ]
        batch = Batch.from_data_list(graphs)
        assert batch.eigvals.shape == batch.eigvecs.shape == (9, 5)


class TestPerformanceTracker:
    def test_start_end(self):
        tracker = PerformanceTracker()
        assert tracker.get_summary()["total_epochs"] == 0
        for _ in range(3):
            tracker.start_epoch()
            tracker.end_epoch()
        summary = tracker.get_summary()
        assert summary["total_epochs"] == 3
        assert summary["avg_epoch_time"] >= 0
        assert summary["max_memory"] > 0

    def test_decorator(self):
        class Experiment:
            def __init__(self):
                self.tracker = PerformanceTracker()

            @PerformanceTracker.track_epoch
            def train_epoch(self, value):
                return value * 2

        exp = Experiment()
        assert exp.train_epoch(21) == 42
        assert exp.tracker.get_summary()["total_epochs"] == 1
