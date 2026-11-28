from typing import Optional

import torch
import torch.nn as nn

from .base import BaseEncoder
from .positional import resolve_laplacian_inputs


class SpectralEncoder(BaseEncoder):
    """Encodes Laplacian eigenvalues with learnable Fourier frequencies.

    Takes ``eigvals`` (and, for interface symmetry with ``LapPEEncoder``,
    ``eigvecs``) as keyword arguments or computes them from ``edge_index``.
    """

    def __init__(
        self,
        dim_pe: int = 16,
        max_freqs: int = 10,
        fourier_modes: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.max_freqs = max_freqs
        self.fourier_modes = fourier_modes

        # Learnable frequencies
        self.freqs = nn.Parameter(torch.randn(fourier_modes))

        self.encoder = nn.Sequential(
            nn.Linear(2 * fourier_modes * max_freqs, dim_pe * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_pe * 2, dim_pe),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        eigvals: Optional[torch.Tensor] = None,
        eigvecs: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if eigvals is not None and eigvecs is None:
            # Only the eigenvalues are used; a placeholder keeps shapes aligned.
            eigvecs = torch.zeros(x.size(0), self.max_freqs, device=x.device)
        eigvals, _ = resolve_laplacian_inputs(
            x, edge_index, eigvals, eigvecs, self.max_freqs, batch
        )
        eigvals = torch.nan_to_num(eigvals, nan=0.0)  # [num_nodes, max_freqs]

        phase = eigvals.unsqueeze(-1) * self.freqs.abs()  # [N, max_freqs, modes]
        features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        return self.encoder(features.flatten(1))

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class FourierEncoder(BaseEncoder):
    """Fourier features of node coordinates passed as ``pos``."""

    def __init__(
        self,
        dim_pe: int = 16,
        num_freq_bands: int = 6,
        max_freq: float = 10.0,
        dropout: float = 0.1,
        pos_dim: int = 1,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.num_freq_bands = num_freq_bands
        self.pos_dim = pos_dim

        freq_bands = torch.linspace(1.0, max_freq, num_freq_bands)
        self.register_buffer("freq_bands", freq_bands)

        self.encoder = nn.Sequential(
            nn.Linear(2 * num_freq_bands * pos_dim, dim_pe * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_pe * 2, dim_pe),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if pos is None:
            raise ValueError("FourierEncoder needs node coordinates: pass `pos=...`.")
        if pos.dim() == 1:
            pos = pos.unsqueeze(-1)
        if pos.size(-1) != self.pos_dim:
            raise ValueError(
                f"Expected pos with {self.pos_dim} column(s), got {pos.size(-1)}."
            )
        phase = pos.float().unsqueeze(-1) * self.freq_bands  # [N, pos_dim, bands]
        features = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
        return self.encoder(features.flatten(1))

    @property
    def output_dim(self) -> int:
        return self.dim_pe
