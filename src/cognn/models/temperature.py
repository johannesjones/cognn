"""Learnable Gumbel-softmax temperature models.

``TempSoftPlus`` is a port of ``models/temp.py`` from
https://github.com/benfinkelshtein/CoGNN.  ``TempMLP`` is an alternative that is
not part of the reference code.  Both return one temperature per node,
``tau = 1 / (softplus(f(x)) + tau0)``, so ``tau`` lies in ``(0, 1 / tau0]``.
"""

from typing import Optional

import torch.nn as nn
from torch import Tensor

from .layers import get_gnn_layer


class TempModel(nn.Module):
    """Base class for temperature models."""

    def __init__(self, tau0: float = 0.5):
        super().__init__()
        if tau0 <= 0:
            raise ValueError(f"tau0 must be > 0, got {tau0}")
        self.tau0 = tau0
        self.softplus = nn.Softplus(beta=1)

    def _to_temperature(self, raw: Tensor) -> Tensor:
        temp = (self.softplus(raw) + self.tau0).pow(-1)
        return temp.masked_fill(temp == float("inf"), 0.0)

    def forward(
        self,
        x: Tensor,
        edge_index: Optional[Tensor] = None,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        raise NotImplementedError


class TempSoftPlus(TempModel):
    """Single bias-free layer followed by softplus (reference temperature model)."""

    def __init__(
        self, env_dim: int, tau0: float = 0.5, gnn_type: str = "lin", **layer_kwargs
    ):
        super().__init__(tau0)
        self.layer = get_gnn_layer(gnn_type, env_dim, 1, bias=False, **layer_kwargs)

    def forward(
        self,
        x: Tensor,
        edge_index: Optional[Tensor] = None,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        return self._to_temperature(self.layer(x, edge_index, edge_attr=edge_attr))


class TempMLP(TempModel):
    """Two-hidden-layer MLP on the node state followed by softplus."""

    def __init__(
        self, env_dim: int, hidden_dim: Optional[int] = None, tau0: float = 0.5
    ):
        super().__init__(tau0)
        hidden_dim = hidden_dim or max(env_dim // 2, 1)
        self.net = nn.Sequential(
            nn.Linear(env_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Optional[Tensor] = None,
        edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        return self._to_temperature(self.net(x))
