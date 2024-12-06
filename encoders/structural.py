import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from encoders.base import BaseEncoder


class DegreeEncoder(BaseEncoder):
    """Node degree encoder."""

    def __init__(self, dim_pe: int = 16, max_degree: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dim_pe = dim_pe

        self.embedding = nn.Embedding(max_degree + 1, dim_pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        row, _ = edge_index
        deg = torch.bincount(row, minlength=x.size(0))
        return self.dropout(self.embedding(deg))

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class CentralityEncoder(BaseEncoder):
    """Node centrality encoder."""

    def __init__(
        self,
        dim_pe: int = 16,
        num_bins: int = 32,
        centrality_type: str = "degree",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.num_bins = num_bins
        self.centrality_type = centrality_type

        self.embedding = nn.Embedding(num_bins, dim_pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.centrality_type == "degree":
            centrality = self._degree_centrality(edge_index, x.size(0))
        else:
            raise ValueError(f"Unknown centrality type: {self.centrality_type}")

        # Bin the values
        bins = torch.linspace(0, 1, self.num_bins + 1, device=x.device)
        binned = torch.bucketize(centrality, bins) - 1
        return self.dropout(self.embedding(binned))

    def _degree_centrality(
        self, edge_index: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        row, _ = edge_index
        deg = torch.bincount(row, minlength=num_nodes).float()
        return deg / deg.max()

    @property
    def output_dim(self) -> int:
        return self.dim_pe
