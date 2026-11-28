"""Edge-weighted message passing layers used by CoGNN.

``WeightedConv``, ``WeightedGCNConv``, ``WeightedGINConv``, ``WeightedGNNConv`` and
``GraphLinear`` are ports of the layers in the reference implementation
(https://github.com/benfinkelshtein/CoGNN, ``models/layers.py``).
``WeightedGATConv`` is an extension that is not part of the reference code.

Every layer shares the call signature
``layer(x, edge_index, edge_attr=None, edge_weight=None)``.  ``edge_weight`` holds
one scalar per edge; CoGNN sets it to 1 for edges that are kept and 0 for edges
that are dropped by the action networks.
"""

from typing import Callable, List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_remaining_self_loops, scatter, softmax

OptTensor = Optional[Tensor]
MlpFunc = Callable[[int, int, bool], nn.Module]


def gin_mlp(in_channels: int, out_channels: int, bias: bool = True) -> nn.Module:
    """Default GIN update MLP of the reference implementation (with BatchNorm)."""
    return Sequential(
        Linear(in_channels, 2 * in_channels, bias=bias),
        BatchNorm1d(2 * in_channels),
        ReLU(),
        Linear(2 * in_channels, out_channels, bias=bias),
    )


def gin_mlp_no_norm(
    in_channels: int, out_channels: int, bias: bool = True
) -> nn.Module:
    """GIN update MLP without BatchNorm (reference: social network / protein datasets)."""
    return Sequential(
        Linear(in_channels, 2 * in_channels, bias=bias),
        ReLU(),
        Linear(2 * in_channels, out_channels, bias=bias),
    )


class WeightedConv(MessagePassing):
    """Base class: messages are ``edge_weight * (x_j + edge_attr)``."""

    def __init__(self, aggr: str = "add"):
        super().__init__(aggr=aggr)

    def message(
        self, x_j: Tensor, edge_attr: OptTensor = None, edge_weight: OptTensor = None
    ) -> Tensor:
        msg = x_j if edge_attr is None else x_j + edge_attr
        return msg if edge_weight is None else edge_weight.view(-1, 1) * msg

    def update(self, aggr_out: Tensor) -> Tensor:
        return aggr_out


class WeightedGCNConv(WeightedConv):
    """GCN layer with per-edge weights and symmetric normalisation."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin = Linear(in_channels, out_channels, bias=bias)

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        num_nodes = x.size(self.node_dim)

        # Drop existing self-loops (keeping weights and attributes aligned); one
        # self-loop of weight 1 per node is added back by ``gcn_norm``.
        keep = edge_index[0] != edge_index[1]
        edge_index = edge_index[:, keep]
        if edge_weight is not None:
            edge_weight = edge_weight[keep]
        if edge_attr is not None:
            _, edge_attr = add_remaining_self_loops(
                edge_index, edge_attr[keep], fill_value=1.0, num_nodes=num_nodes
            )

        edge_index, edge_weight = gcn_norm(
            edge_index, edge_weight, num_nodes, False, True, self.flow, x.dtype
        )
        out = self.propagate(
            edge_index, x=x, edge_weight=edge_weight, edge_attr=edge_attr
        )
        return self.lin(out)


class WeightedGINConv(WeightedConv):
    """GIN layer with per-edge weights and a learnable epsilon."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
        mlp_func: Optional[MlpFunc] = None,
    ):
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.mlp = (mlp_func or gin_mlp)(
            in_channels=in_channels, out_channels=out_channels, bias=bias
        )
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        out = self.propagate(
            edge_index, x=x, edge_weight=edge_weight, edge_attr=edge_attr
        )
        return self.mlp((1 + self.eps) * x + out)


class WeightedGNNConv(WeightedConv):
    """Sum/mean aggregation followed by a linear layer on ``[x, aggregated]``."""

    def __init__(
        self, in_channels: int, out_channels: int, aggr: str = "add", bias: bool = True
    ):
        super().__init__(aggr=aggr)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin = Linear(2 * in_channels, out_channels, bias=bias)

    def reset_parameters(self):
        super().reset_parameters()
        self.lin.reset_parameters()

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        out = self.propagate(
            edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight
        )
        return self.lin(torch.cat((x, out), dim=-1))


class SAGEConv(WeightedGNNConv):
    """Mean-aggregation ``WeightedGNNConv`` (``MEAN_GNN`` in the reference code)."""

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True):
        super().__init__(in_channels, out_channels, aggr="mean", bias=bias)


class GraphLinear(Linear):
    """Linear layer that ignores the graph; for action/temperature networks only."""

    def forward(  # type: ignore[override]
        self,
        x: Tensor,
        edge_index: OptTensor = None,
        edge_attr: OptTensor = None,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        return super().forward(x)


class WeightedGATConv(nn.Module):
    """Multi-head graph attention with per-edge weights.

    Not part of the reference implementation.  Attention coefficients are
    normalised over the incoming edges with non-zero ``edge_weight`` and then
    multiplied by ``edge_weight``, so an edge with weight 0 passes no message
    and does not dilute the attention of the remaining edges.  ``edge_attr`` is
    accepted for interface compatibility and ignored.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        add_self_loops: bool = True,
        negative_slope: float = 0.2,
        bias: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.add_self_loops = add_self_loops
        self.negative_slope = negative_slope

        self.lin = Linear(in_channels, heads * out_channels, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        if bias:
            self.bias = nn.Parameter(
                torch.empty(heads * out_channels if concat else out_channels)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        self.lin.reset_parameters()
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: OptTensor = None,
        edge_weight: OptTensor = None,
    ) -> Tensor:
        num_nodes = x.size(0)
        if self.add_self_loops:
            keep = edge_index[0] != edge_index[1]
            edge_index = edge_index[:, keep]
            if edge_weight is not None:
                edge_weight = edge_weight[keep]
            edge_index, edge_weight = add_remaining_self_loops(
                edge_index, edge_weight, fill_value=1.0, num_nodes=num_nodes
            )
        src, dst = edge_index

        h = self.lin(x).view(num_nodes, self.heads, self.out_channels)
        alpha_src = (h * self.att_src).sum(dim=-1)
        alpha_dst = (h * self.att_dst).sum(dim=-1)
        alpha = F.leaky_relu(alpha_src[src] + alpha_dst[dst], self.negative_slope)
        if edge_weight is not None:
            # Dropped edges must not take part in the normalisation either.
            dropped = (edge_weight <= 0).view(-1, 1)
            alpha = alpha.masked_fill(dropped, torch.finfo(alpha.dtype).min)
        alpha = softmax(alpha, dst, num_nodes=num_nodes)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        if edge_weight is not None:
            alpha = alpha * edge_weight.view(-1, 1)

        out = scatter(
            h[src] * alpha.unsqueeze(-1), dst, dim=0, dim_size=num_nodes, reduce="sum"
        )
        out = out.flatten(1) if self.concat else out.mean(dim=1)
        return out if self.bias is None else out + self.bias


# Short public aliases.
GCNConv = WeightedGCNConv
GINConv = WeightedGINConv
GATConv = WeightedGATConv

GNN_TYPES = ("gcn", "gin", "sage", "mean_gnn", "sum_gnn", "gat", "lin")


def get_gnn_layer(
    name: str,
    in_channels: int,
    out_channels: int,
    bias: bool = True,
    gin_mlp_func: Optional[MlpFunc] = None,
    heads: int = 1,
    attention_dropout: float = 0.0,
) -> nn.Module:
    """Build a single layer by name.

    ``sage`` and ``mean_gnn`` are the same layer.  ``gat`` averages its heads so
    that the output size is ``out_channels``.  ``lin`` ignores the graph.
    """
    name = name.lower()
    if name == "gcn":
        return WeightedGCNConv(in_channels, out_channels, bias=bias)
    if name == "gin":
        return WeightedGINConv(
            in_channels, out_channels, bias=bias, mlp_func=gin_mlp_func
        )
    if name in ("sage", "mean_gnn"):
        return WeightedGNNConv(in_channels, out_channels, aggr="mean", bias=bias)
    if name == "sum_gnn":
        return WeightedGNNConv(in_channels, out_channels, aggr="add", bias=bias)
    if name == "gat":
        return WeightedGATConv(
            in_channels,
            out_channels,
            heads=heads,
            concat=False,
            dropout=attention_dropout,
            bias=bias,
        )
    if name == "lin":
        return GraphLinear(in_channels, out_channels, bias=bias)
    raise ValueError(f"Unknown GNN type: {name!r}. Available types: {list(GNN_TYPES)}")


def build_gnn_layers(
    name: str,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
    num_layers: int,
    bias: bool = True,
    edges_required: bool = False,
    **layer_kwargs,
) -> List[nn.Module]:
    """Build ``num_layers`` layers with sizes ``in_dim -> hidden_dim ... -> out_dim``."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    if edges_required and name.lower() == "lin":
        raise ValueError(
            "'lin' ignores edges and cannot be used as environment network"
        )
    dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
    return [
        get_gnn_layer(name, dims[i], dims[i + 1], bias=bias, **layer_kwargs)
        for i in range(num_layers)
    ]
