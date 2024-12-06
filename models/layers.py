import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import remove_self_loops, add_self_loops, softmax
from typing import Optional, Union, Tuple
import math
from utils.attention import scaled_dot_product_attention


class BaseConv(MessagePassing):
    """Base convolution layer for all GNN layers."""

    def __init__(self, aggr: str = "add"):
        super().__init__(aggr=aggr)

    def message(
        self, x_j: torch.Tensor, edge_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return x_j if edge_weight is None else edge_weight.view(-1, 1) * x_j

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return aggr_out


class GCNConv(BaseConv):
    """Graph Convolutional Network layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        improved: bool = False,
        bias: bool = True,
    ):
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.improved = improved

        self.weight = nn.Parameter(torch.Tensor(in_channels, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,  # Not used but kept for consistency
    ) -> torch.Tensor:
        # Add self-loops to the adjacency matrix
        edge_index, edge_weight = self._normalize_edges(
            edge_index, x.size(0), edge_weight
        )

        # Linear transformation
        x = torch.matmul(x, self.weight)

        # Convolution
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)

        if self.bias is not None:
            out += self.bias

        return out

    def _normalize_edges(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_weight is None:
            edge_weight = torch.ones((edge_index.size(1),), device=edge_index.device)

        # Add self-loops
        edge_index, tmp_edge_weight = add_self_loops(
            edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes
        )
        assert tmp_edge_weight is not None
        edge_weight = tmp_edge_weight

        # Compute normalization
        row, col = edge_index[0], edge_index[1]
        deg = scatter_add(edge_weight, row, dim=0, dim_size=num_nodes)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)

        return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


class GINConv(BaseConv):
    """Graph Isomorphism Network layer with learnable epsilon."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        eps: float = 0.0,
        train_eps: bool = False,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Epsilon parameter
        if train_eps:
            self.eps = nn.Parameter(torch.Tensor([eps]))
        else:
            self.register_buffer("eps", torch.Tensor([eps]))

        # MLP layers
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 2 * out_channels, bias=bias),
            nn.BatchNorm1d(2 * out_channels),
            nn.ReLU(),
            nn.Linear(2 * out_channels, out_channels, bias=bias),
        )

        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.mlp:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,  # Not used but kept for consistency
    ) -> torch.Tensor:
        # Message passing
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)

        # Update node embeddings
        out = (1 + self.eps) * x + out
        out = self.mlp(out)

        return out


class GATConv(BaseConv):
    """Graph Attention Network layer with multi-head attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr="add", **kwargs)
        self.heads = heads
        self.concat = concat
        self.dropout = dropout

        # Projections for Q, K, V
        self.q_proj = nn.Linear(in_channels, heads * out_channels)
        self.k_proj = nn.Linear(in_channels, heads * out_channels)
        self.v_proj = nn.Linear(in_channels, heads * out_channels)

        if bias and concat:
            self.bias = nn.Parameter(torch.Tensor(heads * out_channels))
        elif bias and not concat:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        return_attention_weights: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        # Reshape for multi-head attention
        B, N = x.size(0), x.size(0)  # B is batch size (num_nodes), N is num_nodes

        # Project input for each head
        q = self.q_proj(x).view(B, self.heads, -1)
        k = self.k_proj(x).view(B, self.heads, -1)
        v = self.v_proj(x).view(B, self.heads, -1)

        # Create attention mask from edge_index
        mask = torch.zeros((B, N), device=x.device)
        mask[edge_index[0], edge_index[1]] = 1
        mask = mask.unsqueeze(1)  # Add head dimension

        # Apply scaled dot-product attention
        out, attention_weights = scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            mask=mask,
            dropout=self.dropout if self.training else 0.0,
        )

        # Reshape output
        out = out.view(B, -1) if self.concat else out.mean(dim=1)

        if self.bias is not None:
            out = out + self.bias

        if return_attention_weights:
            return out, (edge_index, attention_weights)
        return out

    def message(self, x_j: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        return alpha.unsqueeze(-1) * x_j


class SAGEConv(BaseConv):
    """GraphSAGE convolutional layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        normalize: bool = False,
        bias: bool = True,
        **kwargs,
    ):
        super().__init__(aggr="mean", **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize = normalize

        self.weight = nn.Parameter(torch.Tensor(in_channels * 2, out_channels))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Message passing
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)

        # Concatenate with self features
        out = torch.cat([x, out], dim=-1)

        # Linear transformation
        out = torch.matmul(out, self.weight)

        if self.bias is not None:
            out += self.bias

        if self.normalize:
            out = F.normalize(out, p=2, dim=-1)

        return out


def get_gnn_layer(name: str, **kwargs) -> BaseConv:
    """Get GNN layer by name."""
    layers = {"gcn": GCNConv, "gin": GINConv, "gat": GATConv, "sage": SAGEConv}

    if name not in layers:
        raise ValueError(
            f"Unknown GNN type: {name}. Available types: {list(layers.keys())}"
        )

    return layers[name](**kwargs)
