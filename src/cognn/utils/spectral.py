from typing import Optional, Tuple

import numpy as np
import torch
from torch_geometric.utils import (
    degree,
    get_laplacian,
    subgraph,
    to_scipy_sparse_matrix,
    to_undirected,
)


def get_laplacian_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    k: int = 10,
    normalization: Optional[str] = "sym",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the ``k`` smallest Laplacian eigenvalues and their eigenvectors.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        k: Number of smallest eigenvalues/vectors to compute
        normalization: Laplacian normalization type ('sym', 'rw' or None)

    Returns:
        Eigenvalues ``[min(k, num_nodes)]`` and eigenvectors
        ``[num_nodes, min(k, num_nodes)]``.
    """
    device = edge_index.device
    edge_index = to_undirected(edge_index.cpu(), num_nodes=num_nodes)

    L = to_scipy_sparse_matrix(
        *get_laplacian(edge_index, normalization=normalization, num_nodes=num_nodes),
        num_nodes=num_nodes,
    )
    eigvals, eigvecs = np.linalg.eigh(L.toarray())

    idx = eigvals.argsort()[:k]
    eigvals = eigvals[idx].clip(0)  # Ensure non-negative
    eigvecs = eigvecs[:, idx]

    return (
        torch.from_numpy(eigvals).float().to(device),
        torch.from_numpy(eigvecs).float().to(device),
    )


def get_laplacian_pe(
    edge_index: torch.Tensor,
    num_nodes: int,
    max_freqs: int = 10,
    normalization: Optional[str] = "sym",
    batch: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-node Laplacian positional encoding inputs for ``LapPEEncoder``.

    Graphs with fewer than ``max_freqs`` nodes are padded with NaN, which the
    encoder masks out.  When ``batch`` is given the decomposition is computed
    separately for every graph in the mini-batch.

    Returns:
        ``eigvals`` and ``eigvecs``, both of shape ``[num_nodes, max_freqs]``.
    """
    device = edge_index.device
    eigvals = torch.full((num_nodes, max_freqs), float("nan"), device=device)
    eigvecs = torch.full((num_nodes, max_freqs), float("nan"), device=device)

    if batch is None:
        groups = [torch.arange(num_nodes, device=device)]
    else:
        groups = [(batch == g).nonzero().view(-1) for g in batch.unique()]

    for nodes in groups:
        if len(groups) == 1:
            sub_edge_index = edge_index
        else:
            sub_edge_index, _ = subgraph(
                nodes, edge_index, relabel_nodes=True, num_nodes=num_nodes
            )
        vals, vecs = get_laplacian_features(
            sub_edge_index, nodes.numel(), k=max_freqs, normalization=normalization
        )
        vecs = torch.nn.functional.normalize(vecs, p=2, dim=0, eps=1e-12)
        n_freqs = vals.numel()
        eigvecs[nodes, :n_freqs] = vecs
        eigvals[nodes, :n_freqs] = vals.unsqueeze(0).expand(nodes.numel(), -1)

    return eigvals, eigvecs


def get_random_walk_features(
    edge_index: torch.Tensor, num_nodes: int, num_steps: int = 20, space_dim: int = 0
) -> torch.Tensor:
    """Compute random walk landing (return) probabilities.

    Uses a dense ``[num_nodes, num_nodes]`` transition matrix, so precompute it
    once per graph (see :class:`cognn.utils.AddRandomWalkSE`) for large graphs.

    Args:
        edge_index: Graph connectivity in COO format
        num_nodes: Number of nodes in the graph
        num_steps: Number of random walk steps
        space_dim: Dimensionality of space for correction

    Returns:
        ``[num_nodes, num_steps]`` return probabilities after 1..num_steps steps.
    """
    row, col = edge_index

    deg = degree(row, num_nodes=num_nodes, dtype=torch.float)
    deg_inv = 1.0 / deg
    deg_inv[deg_inv == float("inf")] = 0

    trans_mat = torch.sparse_coo_tensor(
        edge_index, deg_inv[row], (num_nodes, num_nodes)
    ).to_dense()

    rw_landings = []
    P = trans_mat
    for t in range(1, num_steps + 1):
        landing_prob = torch.diagonal(P)
        if space_dim > 0:
            landing_prob = landing_prob * (t ** (space_dim / 2))
        rw_landings.append(landing_prob)
        P = P @ trans_mat

    return torch.stack(rw_landings, dim=1)
