"""Action network: the per-node policy that decides whether to listen/broadcast.

Port of ``models/action.py`` from https://github.com/benfinkelshtein/CoGNN.
"""

from typing import Callable, Optional

import torch.nn as nn
from torch import Tensor

from .layers import build_gnn_layers


class ActionNet(nn.Module):
    """GNN that maps node states to two logits per node (keep, drop)."""

    def __init__(
        self,
        gnn_type: str,
        in_dim: int,
        hidden_dim: int,
        num_layers: int = 1,
        dropout: float = 0.0,
        act: Callable[[Tensor], Tensor] = nn.functional.relu,
        **layer_kwargs,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.net = nn.ModuleList(
            build_gnn_layers(
                gnn_type,
                in_dim=in_dim,
                hidden_dim=hidden_dim,
                out_dim=2,
                num_layers=num_layers,
                bias=True,
                **layer_kwargs,
            )
        )
        self.dropout = nn.Dropout(dropout)
        self.act = act

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        env_edge_attr: Optional[Tensor] = None,
        act_edge_attr: Optional[Tensor] = None,
    ) -> Tensor:
        # The first layer sees edge embeddings of the environment size, later
        # layers see edge embeddings of the action network's hidden size.
        edge_attrs = [env_edge_attr] + (self.num_layers - 1) * [act_edge_attr]
        for edge_attr, layer in zip(edge_attrs[:-1], self.net[:-1]):
            x = layer(x, edge_index, edge_attr=edge_attr)
            x = self.dropout(x)
            x = self.act(x)
        return self.net[-1](x, edge_index, edge_attr=edge_attrs[-1])
