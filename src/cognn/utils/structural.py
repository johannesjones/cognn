from typing import Dict

import networkx as nx
import torch

CENTRALITY_TYPES = ("degree", "eigenvector", "betweenness", "closeness")


def _to_networkx(edge_index: torch.Tensor, num_nodes: int) -> nx.Graph:
    """Undirected NetworkX graph with nodes ``0..num_nodes-1``."""
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from((u, v) for u, v in edge_index.t().tolist() if u != v)
    return G


def get_centrality_scores(
    edge_index: torch.Tensor,
    num_nodes: int,
    centrality_type: str = "degree",
    normalize: bool = True,
) -> torch.Tensor:
    """Compute a node centrality measure (the graph is treated as undirected).

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        centrality_type: 'degree', 'eigenvector', 'betweenness' or 'closeness'
        normalize: Whether to min-max normalize scores to [0, 1]

    Returns:
        Centrality scores for each node, ``[num_nodes]``.
    """
    if centrality_type not in CENTRALITY_TYPES:
        raise ValueError(
            f"Unknown centrality type: {centrality_type}. "
            f"Available types: {list(CENTRALITY_TYPES)}"
        )
    G = _to_networkx(edge_index, num_nodes)

    if centrality_type == "degree":
        scores = nx.degree_centrality(G)
    elif centrality_type == "eigenvector":
        # Power iteration also works on disconnected graphs.
        scores = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-6)
    elif centrality_type == "betweenness":
        scores = nx.betweenness_centrality(G)
    else:
        scores = nx.closeness_centrality(G)

    scores = torch.tensor(
        [scores[i] for i in range(num_nodes)],
        dtype=torch.float,
        device=edge_index.device,
    )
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
        Dictionary of structural features, each of shape ``[num_nodes]``.
    """
    row, col = edge_index

    in_degree = torch.bincount(col, minlength=num_nodes).float()
    out_degree = torch.bincount(row, minlength=num_nodes).float()
    total_degree = in_degree + out_degree

    G = _to_networkx(edge_index, num_nodes)
    clustering_dict = nx.clustering(G)
    clustering = torch.tensor(
        [clustering_dict[i] for i in range(num_nodes)],
        dtype=torch.float,
        device=edge_index.device,
    )

    centrality_scores = {
        f"{ctype}_centrality": get_centrality_scores(edge_index, num_nodes, ctype)
        for ctype in CENTRALITY_TYPES
    }

    return {
        "in_degree": in_degree,
        "out_degree": out_degree,
        "total_degree": total_degree,
        "clustering": clustering,
        **centrality_scores,
    }
