import torch
from typing import Optional, Union, Tuple
from torch_geometric.data import Data


def add_self_loops(
    data: Data, fill_value: Union[int, float] = 1, force_undirected: bool = True
) -> Data:
    """Add self-loops to graph data.

    Args:
        data: PyG Data object
        fill_value: Value for self-loop edge features
        force_undirected: Whether to ensure undirected graph

    Returns:
        Updated Data object with self-loops
    """
    num_nodes = data.num_nodes
    edge_index = data.edge_index

    # Add self-loops
    diagonal = torch.arange(num_nodes, device=edge_index.device)
    diagonal = diagonal.unsqueeze(0).repeat(2, 1)
    edge_index = torch.cat([edge_index, diagonal], dim=1)

    # Update edge attributes if present
    if hasattr(data, "edge_attr") and data.edge_attr is not None:
        edge_attr = data.edge_attr
        self_loop_attr = torch.full(
            (num_nodes, edge_attr.size(1)),
            fill_value,
            device=edge_attr.device,
            dtype=edge_attr.dtype,
        )
        edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)
        data.edge_attr = edge_attr

    # Make undirected if needed
    if force_undirected:
        row, col = edge_index
        edge_index = torch.cat([edge_index, torch.stack([col, row])], dim=1)
        if hasattr(data, "edge_attr") and data.edge_attr is not None:
            data.edge_attr = torch.cat([data.edge_attr, data.edge_attr], dim=0)

    data.edge_index = edge_index
    return data
