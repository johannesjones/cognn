from typing import Any, List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from .base import BaseEncoder

COMBINATIONS = ("concat", "sum", "mean", "max", "weighted_sum")


class MultiEncoder(BaseEncoder):
    """Combines several node encoders.

    Args:
        encoders: Node encoders to combine.
        output_dim: Output size.  Defaults to the size of the combined
            encodings; if it differs, an MLP projects to ``output_dim``.
        combination: ``"concat"``, ``"sum"``, ``"mean"``, ``"max"`` or
            ``"weighted_sum"`` (sum with learned softmax weights).  All but
            ``"concat"`` need encoders of equal output size.
        weighted: Scale every encoding by a learned softmax weight before
            combining (implied by ``"weighted_sum"``).
    """

    def __init__(
        self,
        encoders: List[BaseEncoder],
        output_dim: Optional[int] = None,
        combination: str = "concat",
        weighted: bool = False,
        dropout: float = 0.1,
        batch_norm: bool = True,
    ):
        super().__init__()
        if not encoders:
            raise ValueError("MultiEncoder needs at least one encoder.")
        if combination not in COMBINATIONS:
            raise ValueError(
                f"Unknown combination method: {combination}. "
                f"Available: {list(COMBINATIONS)}"
            )
        self.encoders = nn.ModuleList(encoders)
        self.combination = "sum" if combination == "weighted_sum" else combination
        self.weighted = weighted or combination == "weighted_sum"
        self.replaces_features = any(
            getattr(enc, "replaces_features", False) for enc in encoders
        )

        dims = [enc.output_dim for enc in encoders]
        if self.combination == "concat":
            self.input_dim = sum(dims)
        else:
            if len(set(dims)) != 1:
                raise ValueError(
                    f"combination='{combination}' needs encoders of equal output "
                    f"size, got {dims}."
                )
            self.input_dim = dims[0]
        self._output_dim = self.input_dim if output_dim is None else output_dim

        if self.weighted:
            self.weights = nn.Parameter(torch.ones(len(encoders)))

        self.batch_norm = (
            nn.BatchNorm1d(self.input_dim) if batch_norm else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout)

        if self.input_dim != self._output_dim:
            self.projection = nn.Sequential(
                nn.Linear(self.input_dim, self._output_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self._output_dim * 2, self._output_dim),
            )
        else:
            self.projection = nn.Identity()

    def combine_encodings(self, encodings: List[torch.Tensor]) -> torch.Tensor:
        """Combine encodings using the configured strategy."""
        if self.weighted:
            weights = F.softmax(self.weights, dim=0)
            encodings = [enc * w for enc, w in zip(encodings, weights)]

        if self.combination == "concat":
            return torch.cat(encodings, dim=-1)
        stacked = torch.stack(encodings)
        if self.combination == "sum":
            return stacked.sum(dim=0)
        if self.combination == "mean":
            return stacked.mean(dim=0)
        return stacked.max(dim=0)[0]

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        encodings = [enc(x, edge_index=edge_index, **kwargs) for enc in self.encoders]
        combined = self.combine_encodings(encodings)
        combined = self.dropout(self.batch_norm(combined))
        return self.projection(combined)

    @property
    def output_dim(self) -> int:
        return self._output_dim
