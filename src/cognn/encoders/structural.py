from typing import Optional

import torch
import torch.nn as nn

from ..utils.structural import CENTRALITY_TYPES, get_centrality_scores
from .base import BaseEncoder


class DegreeEncoder(BaseEncoder):
    """Embeds the out-degree of every node (clamped to ``max_degree``)."""

    def __init__(self, dim_pe: int = 16, max_degree: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dim_pe = dim_pe
        self.max_degree = max_degree

        self.embedding = nn.Embedding(max_degree + 1, dim_pe)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        if edge_index is None:
            raise ValueError("DegreeEncoder needs `edge_index`.")
        deg = torch.bincount(edge_index[0], minlength=x.size(0))
        return self.dropout(self.embedding(deg.clamp(max=self.max_degree)))

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class CentralityEncoder(BaseEncoder):
    """Embeds a binned node centrality score.

    ``degree`` is computed in PyTorch; ``eigenvector``, ``betweenness`` and
    ``closeness`` use NetworkX on the CPU on every call.
    """

    def __init__(
        self,
        dim_pe: int = 16,
        num_bins: int = 32,
        centrality_type: str = "degree",
        dropout: float = 0.1,
    ):
        super().__init__()
        if centrality_type not in CENTRALITY_TYPES:
            raise ValueError(
                f"Unknown centrality type: {centrality_type}. "
                f"Available types: {list(CENTRALITY_TYPES)}"
            )
        self.dim_pe = dim_pe
        self.num_bins = num_bins
        self.centrality_type = centrality_type

        self.embedding = nn.Embedding(num_bins, dim_pe)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        if edge_index is None:
            raise ValueError("CentralityEncoder needs `edge_index`.")
        num_nodes = x.size(0)
        if self.centrality_type == "degree":
            deg = torch.bincount(edge_index[0], minlength=num_nodes).float()
            centrality = deg / deg.max().clamp(min=1.0)
        else:
            centrality = get_centrality_scores(
                edge_index, num_nodes, self.centrality_type, normalize=True
            ).to(x.device)

        # Scores lie in [0, 1]; a score of exactly 1 falls into the last bin.
        binned = (centrality * self.num_bins).long().clamp(0, self.num_bins - 1)
        return self.dropout(self.embedding(binned))

    @property
    def output_dim(self) -> int:
        return self.dim_pe
