import torch
import numpy as np
from typing import Tuple, Optional
from scipy.sparse import coo_matrix
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix, to_undirected
from torch_scatter import scatter_add


def get_laplacian_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    k: int = 10,
    normalization: Optional[str] = "sym",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute Laplacian eigenvalues and eigenvectors.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        k: Number of smallest eigenvalues/vectors to compute
        normalization: Laplacian normalization type ('sym' or None)

    Returns:
        Tuple of eigenvalues and eigenvectors
    """
    # Convert to undirected if needed
    edge_index = to_undirected(edge_index)

    # Get Laplacian
    L = to_scipy_sparse_matrix(
        *get_laplacian(edge_index, normalization=normalization, num_nodes=num_nodes)
    )

    # Compute eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(L.toarray())

    # Select k smallest non-zero eigenvalues/vectors
    idx = eigvals.argsort()[:k]
    eigvals = eigvals[idx].clip(0)  # Ensure non-negative
    eigvecs = eigvecs[:, idx]

    return (torch.from_numpy(eigvals).float(), torch.from_numpy(eigvecs).float())


def get_random_walk_features(
    edge_index: torch.Tensor, num_nodes: int, num_steps: int = 20, space_dim: int = 0
) -> torch.Tensor:
    """Compute Random Walk landing probabilities.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        num_steps: Number of random walk steps
        space_dim: Dimensionality of space for correction

    Returns:
        Random walk landing probabilities for each node
    """
    row, col = edge_index

    # Compute transition probabilities
    deg = scatter_add(
        torch.ones_like(row, dtype=torch.float), row, dim=0, dim_size=num_nodes
    )
    deg_inv = 1.0 / deg
    deg_inv[deg_inv == float("inf")] = 0

    # Create transition matrix
    trans_mat = torch.sparse_coo_tensor(
        edge_index, deg_inv[row], (num_nodes, num_nodes)
    ).to_dense()

    # Compute landing probabilities
    rw_landings = []
    P = trans_mat

    for t in range(1, num_steps + 1):
        # Get diagonal elements (landing probs)
        landing_prob = torch.diagonal(P)

        # Apply space dimension correction if needed
        if space_dim > 0:
            landing_prob = landing_prob * (t ** (space_dim / 2))

        rw_landings.append(landing_prob)

        # Update transition matrix
        P = P @ trans_mat

    return torch.stack(rw_landings, dim=1)
