from abc import ABC, abstractmethod
from typing import Optional

import torch
from torch import nn


class BaseEncoder(nn.Module, ABC):
    """Base node encoder interface.

    Encoders are called as ``encoder(x, edge_index=..., batch=..., **extras)``
    and return ``[num_nodes, output_dim]``.  Each encoder picks the keyword
    arguments it needs and ignores the rest, so encoders can be combined.

    ``replaces_features`` tells :class:`cognn.CoGNN` how to use the output:
    ``False`` (default) means the encoding is concatenated to a linear
    projection of ``x``; ``True`` means the encoder embeds ``x`` itself.
    """

    replaces_features: bool = False

    @abstractmethod
    def forward(
        self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        """Forward pass of the encoder."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Get output dimension of the encoder."""

    def extra_repr(self) -> str:
        """String representation of extra parameters."""
        return f"output_dim={self.output_dim}"
