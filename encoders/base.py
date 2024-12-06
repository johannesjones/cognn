from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Any, Optional, Dict


class BaseEncoder(nn.Module, ABC):
    """Base encoder interface."""

    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """Forward pass of the encoder."""
        pass

    @property
    @abstractmethod
    def output_dim(self) -> int:
        """Get output dimension of the encoder."""
        pass

    def extra_repr(self) -> str:
        """String representation of extra parameters."""
        return f"output_dim={self.output_dim}"
