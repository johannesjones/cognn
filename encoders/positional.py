import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from encoders.base import BaseEncoder


class LapPEEncoder(BaseEncoder):
    """Laplacian Positional Encoding encoder."""

    def __init__(
        self,
        dim_pe: int = 16,
        max_freqs: int = 10,
        model: str = "DeepSet",
        n_layers: int = 2,
        dropout: float = 0.1,
        batch_norm: bool = True,
        use_sign_flip: bool = True,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.max_freqs = max_freqs
        self.use_sign_flip = use_sign_flip

        # Initial projection
        self.linear_A = nn.Linear(2, dim_pe)

        # Batch normalization
        self.batch_norm = nn.BatchNorm1d(max_freqs) if batch_norm else nn.Identity()

        # PE encoder
        if model == "Transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim_pe, nhead=4, dropout=dropout, batch_first=True
            )
            self.pe_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:  # DeepSet
            layers = []
            layers.extend([nn.Linear(2, 2 * dim_pe), nn.ReLU()])
            if batch_norm:
                layers.append(nn.BatchNorm1d(2 * dim_pe))
            layers.append(nn.Dropout(dropout))

            for _ in range(n_layers - 2):
                layers.extend([nn.Linear(2 * dim_pe, 2 * dim_pe), nn.ReLU()])
                if batch_norm:
                    layers.append(nn.BatchNorm1d(2 * dim_pe))
                layers.append(nn.Dropout(dropout))

            layers.extend([nn.Linear(2 * dim_pe, dim_pe), nn.ReLU()])
            self.pe_encoder = nn.Sequential(*layers)

    def forward(
        self, x: torch.Tensor, eigvals: torch.Tensor, eigvecs: torch.Tensor
    ) -> torch.Tensor:
        if self.training and self.use_sign_flip:
            sign_flip = torch.rand(eigvecs.size(1), device=eigvecs.device)
            sign_flip[sign_flip >= 0.5] = 1.0
            sign_flip[sign_flip < 0.5] = -1.0
            eigvecs = eigvecs * sign_flip.unsqueeze(0)

        # Combine eigenvalues and eigenvectors
        pos_enc = torch.cat((eigvecs.unsqueeze(2), eigvals), dim=2)

        # Handle missing values
        empty_mask = torch.isnan(pos_enc)
        pos_enc[empty_mask] = 0

        # Apply batch norm if needed
        if isinstance(self.batch_norm, nn.BatchNorm1d):
            pos_enc = self.batch_norm(pos_enc)

        # Apply positional encoder
        if isinstance(self.pe_encoder, nn.TransformerEncoder):
            pos_enc = self.pe_encoder(pos_enc, src_key_padding_mask=empty_mask[:, :, 0])
        else:
            pos_enc = self.pe_encoder(pos_enc)

        # Pool and return
        return torch.sum(pos_enc, dim=1)

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class RWSEEncoder(BaseEncoder):
    """Random Walk Structural Encoding encoder."""

    def __init__(
        self,
        dim_pe: int = 28,
        num_steps: int = 20,
        model: str = "Linear",
        n_layers: int = 3,
        dropout: float = 0.1,
        batch_norm: bool = True,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.num_steps = num_steps

        if model == "Linear":
            self.encoder = nn.Sequential(
                nn.Linear(num_steps, dim_pe),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            )
        else:  # MLP
            layers = []
            layers.extend([nn.Linear(num_steps, 2 * dim_pe), nn.ReLU()])
            if batch_norm:
                layers.append(nn.BatchNorm1d(2 * dim_pe))
            layers.append(nn.Dropout(dropout))

            for _ in range(n_layers - 2):
                layers.extend([nn.Linear(2 * dim_pe, 2 * dim_pe), nn.ReLU()])
                if batch_norm:
                    layers.append(nn.BatchNorm1d(2 * dim_pe))
                layers.append(nn.Dropout(dropout))

            layers.extend([nn.Linear(2 * dim_pe, dim_pe), nn.ReLU()])
            self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, rw_landings: torch.Tensor) -> torch.Tensor:
        return self.encoder(rw_landings)

    @property
    def output_dim(self) -> int:
        return self.dim_pe
