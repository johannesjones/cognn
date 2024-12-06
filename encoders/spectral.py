import torch
import torch.nn as nn
import torch.nn.functional as F
from encoders.base import BaseEncoder


class SpectralEncoder(BaseEncoder):
    """Spectral encoder using eigendecomposition."""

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

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(2 * fourier_modes * max_freqs, dim_pe * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_pe * 2, dim_pe),
        )

    def forward(
        self, x: torch.Tensor, eigvals: torch.Tensor, eigvecs: torch.Tensor
    ) -> torch.Tensor:
        batch_size = eigvals.size(0)

        # Compute Fourier features
        features = []
        for i in range(self.fourier_modes):
            freq = torch.abs(self.freqs[i])
            phase = freq * eigvals.unsqueeze(-1)  # [batch, max_freqs, 1]

            # Sine and cosine features
            features.append(torch.sin(phase))
            features.append(torch.cos(phase))

        # Combine features
        features = torch.cat(features, dim=-1)  # [batch, max_freqs, 2*fourier_modes]
        features = features.view(batch_size, -1)  # [batch, max_freqs * 2*fourier_modes]

        # Encode
        return self.encoder(features)

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class FourierEncoder(BaseEncoder):
    """Fourier features encoder."""

    def __init__(
        self,
        dim_pe: int = 16,
        num_freq_bands: int = 6,
        max_freq: float = 10.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.num_freq_bands = num_freq_bands

        # Generate frequencies
        freq_bands = torch.linspace(1.0, max_freq, num_freq_bands)
        self.register_buffer("freq_bands", freq_bands)

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(2 * num_freq_bands, dim_pe * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_pe * 2, dim_pe),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # Compute Fourier features
        features = []
        for freq in self.freq_bands:
            features.append(torch.sin(freq * pos))
            features.append(torch.cos(freq * pos))

        # Combine and encode
        features = torch.cat(features, dim=-1)
        return self.encoder(features)

    @property
    def output_dim(self) -> int:
        return self.dim_pe
