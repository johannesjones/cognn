"""Dataset transforms that precompute encoder inputs once per graph.

Use them as ``transform``/``pre_transform`` of a PyG dataset and pass the
stored attributes to the model, e.g.::

    dataset = TUDataset(root, "PROTEINS", pre_transform=AddLaplacianPE(max_freqs=10))
    out = model(batch.x, batch.edge_index, batch=batch.batch,
                eigvals=batch.eigvals, eigvecs=batch.eigvecs)
"""

from typing import Optional

from torch_geometric.data import Data
from torch_geometric.transforms import BaseTransform

from .spectral import get_laplacian_pe, get_random_walk_features


class AddLaplacianPE(BaseTransform):
    """Store ``data.eigvals`` and ``data.eigvecs`` (``[num_nodes, max_freqs]``)."""

    def __init__(self, max_freqs: int = 10, normalization: Optional[str] = "sym"):
        self.max_freqs = max_freqs
        self.normalization = normalization

    def forward(self, data: Data) -> Data:
        data.eigvals, data.eigvecs = get_laplacian_pe(
            data.edge_index,
            data.num_nodes,
            max_freqs=self.max_freqs,
            normalization=self.normalization,
        )
        return data


class AddRandomWalkSE(BaseTransform):
    """Store ``data.rw_landings`` (``[num_nodes, num_steps]``)."""

    def __init__(self, num_steps: int = 20):
        self.num_steps = num_steps

    def forward(self, data: Data) -> Data:
        data.rw_landings = get_random_walk_features(
            data.edge_index, data.num_nodes, num_steps=self.num_steps
        )
        return data
