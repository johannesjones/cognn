import torch
from typing import Dict, Optional
import networkx as nx
from torch_geometric.utils import to_networkx


def get_centrality_scores(
    edge_index: torch.Tensor,
    num_nodes: int,
    centrality_type: str = "degree",
    normalize: bool = True,
) -> torch.Tensor:
    """Compute various node centrality measures.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        centrality_type: Type of centrality to compute
        normalize: Whether to normalize scores to [0, 1]

    Returns:
        Centrality scores for each node
    """
    # Convert to NetworkX for centrality computation
    G = to_networkx(edge_index, num_nodes=num_nodes)

    # Compute centrality
    if centrality_type == "degree":
        scores = nx.degree_centrality(G)
    elif centrality_type == "eigenvector":
        scores = nx.eigenvector_centrality_numpy(G)
    elif centrality_type == "betweenness":
        scores = nx.betweenness_centrality(G)
    elif centrality_type == "closeness":
        scores = nx.closeness_centrality(G)
    else:
        raise ValueError(f"Unknown centrality type: {centrality_type}")

    # Convert to tensor
    scores = torch.tensor([scores[i] for i in range(num_nodes)], dtype=torch.float)

    if normalize:
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    return scores


def get_structural_features(
    edge_index: torch.Tensor, num_nodes: int
) -> Dict[str, torch.Tensor]:
    """Compute various structural features for nodes.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph

    Returns:
        Dictionary of structural features
    """
    row, col = edge_index

    # Degree features
    in_degree = torch.bincount(col, minlength=num_nodes).float()
    out_degree = torch.bincount(row, minlength=num_nodes).float()
    total_degree = in_degree + out_degree

    # Local clustering coefficient
    G = to_networkx(edge_index, num_nodes=num_nodes)
    clustering = torch.tensor(
        [nx.clustering(G, i) for i in range(num_nodes)], dtype=torch.float
    )

    # Centrality measures
    centrality_types = ["degree", "eigenvector", "betweenness", "closeness"]
    centrality_scores = {
        f"{ctype}_centrality": get_centrality_scores(edge_index, num_nodes, ctype)
        for ctype in centrality_types
    }

    return {
        "in_degree": in_degree,
        "out_degree": out_degree,
        "total_degree": total_degree,
        "clustering": clustering,
        **centrality_scores,
    }
