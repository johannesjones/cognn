import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TempModel(nn.Module):
    """Base temperature model."""

    def __init__(self, tau0: float = 0.5):
        super().__init__()
        self.tau0 = tau0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class TempSoftPlus(TempModel):
    """Temperature model using softplus activation."""

    def __init__(
        self,
        env_dim: int,
        hidden_dim: Optional[int] = None,
        tau0: float = 0.5,
        min_temp: float = 0.1,
    ):
        super().__init__(tau0)
        if hidden_dim is None:
            hidden_dim = env_dim // 2

        self.min_temp = min_temp

        self.net = nn.Sequential(
            nn.Linear(env_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )
        self.softplus = nn.Softplus(beta=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute temperature value.

        Args:
            x: Node features [num_nodes, env_dim]

        Returns:
            Temperature values [num_nodes, 1]
        """
        # Get raw temperature values
        temp = self.net(x)

        # Apply softplus and add base temperature
        temp = self.softplus(temp) + self.tau0

        # Invert temperature and clamp minimum
        temp = temp.pow(-1)
        temp = temp.clamp(min=self.min_temp)

        return temp


class TempMLP(TempModel):
    """Temperature model using MLP with multiple outputs."""

    def __init__(
        self,
        env_dim: int,
        num_temps: int = 1,
        hidden_dim: Optional[int] = None,
        tau0: float = 0.5,
        min_temp: float = 0.1,
    ):
        super().__init__(tau0)
        if hidden_dim is None:
            hidden_dim = env_dim // 2

        self.min_temp = min_temp

        self.net = nn.Sequential(
            nn.Linear(env_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_temps),
        )
        self.softplus = nn.Softplus(beta=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temp = self.net(x)
        temp = self.softplus(temp) + self.tau0
        temp = temp.pow(-1)
        return temp.clamp(min=self.min_temp)
