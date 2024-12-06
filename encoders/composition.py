import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Union
from encoders.base import BaseEncoder


class MultiEncoder(BaseEncoder):
    """Combines multiple encoders with flexible combination strategies."""

    def __init__(
        self,
        encoders: List[BaseEncoder],
        output_dim: int,
        combination: str = "concat",
        weighted: bool = False,
        dropout: float = 0.1,
        batch_norm: bool = True,
    ):
        super().__init__()
        self.encoders = nn.ModuleList(encoders)
        self._output_dim = output_dim
        self.combination = combination
        self.weighted = weighted

        # Calculate total input dimension
        self.input_dim = sum(enc.output_dim for enc in encoders)

        # Weights for weighted combination
        if weighted:
            self.weights = nn.Parameter(torch.ones(len(encoders)))

        # Batch normalization
        if batch_norm:
            self.batch_norm = nn.BatchNorm1d(self.input_dim)
        else:
            self.batch_norm = nn.Identity()

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Output projection if needed
        if self.combination == "concat" and self.input_dim != output_dim:
            self.projection = nn.Sequential(
                nn.Linear(self.input_dim, output_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(output_dim * 2, output_dim),
            )
        else:
            self.projection = nn.Identity()

    def combine_encodings(self, encodings: List[torch.Tensor]) -> torch.Tensor:
        """Combine encodings using the specified strategy."""
        if self.weighted:
            weights = F.softmax(self.weights, dim=0)
            encodings = [enc * w for enc, w in zip(encodings, weights)]

        if self.combination == "concat":
            combined = torch.cat(encodings, dim=-1)
        elif self.combination == "sum":
            combined = torch.stack(encodings).sum(dim=0)
        elif self.combination == "mean":
            combined = torch.stack(encodings).mean(dim=0)
        elif self.combination == "max":
            combined = torch.stack(encodings).max(dim=0)[0]
        else:
            raise ValueError(f"Unknown combination method: {self.combination}")

        return combined

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        # Get encodings from all encoders
        encodings = []
        for encoder in self.encoders:
            encoding = encoder(x, edge_index=edge_index, edge_attr=edge_attr, **kwargs)
            encodings.append(encoding)

        # Combine encodings
        combined = self.combine_encodings(encodings)

        # Apply batch norm
        combined = self.batch_norm(combined)

        # Apply dropout
        combined = self.dropout(combined)

        # Project if needed
        return self.projection(combined)

    @property
    def output_dim(self) -> int:
        return self._output_dim
