"""Positional / structural encoders.

``LapPEEncoder`` and ``RWSEEncoder`` follow ``lrgb/encoders/laplace.py`` and
``lrgb/encoders/kernel.py`` of https://github.com/benfinkelshtein/CoGNN (which
in turn are adapted from GraphGPS), but return only the encoding; CoGNN
concatenates it to the projected node features.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..utils.spectral import get_laplacian_pe, get_random_walk_features
from .base import BaseEncoder


def resolve_laplacian_inputs(
    x: torch.Tensor,
    edge_index: Optional[torch.Tensor],
    eigvals: Optional[torch.Tensor],
    eigvecs: Optional[torch.Tensor],
    max_freqs: int,
    batch: Optional[torch.Tensor] = None,
    normalization: Optional[str] = "sym",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``eigvals`` and ``eigvecs`` of shape ``[num_nodes, max_freqs]``.

    Missing inputs are computed from ``edge_index``.  ``eigvals`` may be given
    as ``[k]``, ``[num_nodes, k]`` or ``[num_nodes, k, 1]``; fewer than
    ``max_freqs`` frequencies are padded with NaN, extra ones are dropped.
    """
    num_nodes = x.size(0)
    if eigvals is None or eigvecs is None:
        if edge_index is None:
            raise ValueError(
                "Pass precomputed `eigvals` and `eigvecs`, or `edge_index` to "
                "compute them on the fly."
            )
        return get_laplacian_pe(
            edge_index, num_nodes, max_freqs, normalization=normalization, batch=batch
        )

    if eigvals.dim() == 3:
        eigvals = eigvals.squeeze(-1)
    if eigvals.dim() == 1:
        eigvals = eigvals.unsqueeze(0).expand(num_nodes, -1)

    def fit(t: torch.Tensor) -> torch.Tensor:
        t = t[:, :max_freqs]
        if t.size(1) < max_freqs:
            pad = t.new_full((t.size(0), max_freqs - t.size(1)), float("nan"))
            t = torch.cat((t, pad), dim=1)
        return t

    return fit(eigvals.float()), fit(eigvecs.float())


class LapPEEncoder(BaseEncoder):
    """Laplacian positional encoding.

    Inputs are the ``max_freqs`` smallest Laplacian eigenvalues/eigenvectors,
    passed as ``eigvals``/``eigvecs`` (see :class:`cognn.utils.AddLaplacianPE`)
    or computed from ``edge_index`` on every call, which is slow for large
    graphs.
    """

    def __init__(
        self,
        dim_pe: int = 16,
        max_freqs: int = 10,
        model: str = "DeepSet",
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.0,
        batch_norm: bool = False,
        use_sign_flip: bool = True,
        normalization: Optional[str] = "sym",
    ):
        super().__init__()
        if model not in ("DeepSet", "Transformer"):
            raise ValueError(f"Unexpected PE model {model}")
        self.dim_pe = dim_pe
        self.max_freqs = max_freqs
        self.model_type = model
        self.use_sign_flip = use_sign_flip
        self.normalization = normalization

        # Normalisation of the raw (eigenvector entry, eigenvalue) pairs
        self.raw_norm = nn.BatchNorm1d(max_freqs) if batch_norm else None

        if model == "Transformer":
            self.linear_A = nn.Linear(2, dim_pe)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim_pe, nhead=n_heads, dropout=dropout, batch_first=True
            )
            self.pe_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:
            layers = []
            if n_layers == 1:
                self.linear_A = nn.Linear(2, dim_pe)
                layers.append(nn.ReLU())
            else:
                self.linear_A = nn.Linear(2, 2 * dim_pe)
                layers.append(nn.ReLU())
                for _ in range(n_layers - 2):
                    layers.extend([nn.Linear(2 * dim_pe, 2 * dim_pe), nn.ReLU()])
                layers.extend([nn.Linear(2 * dim_pe, dim_pe), nn.ReLU()])
            self.pe_encoder = nn.Sequential(*layers)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        eigvals: Optional[torch.Tensor] = None,
        eigvecs: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        eigvals, eigvecs = resolve_laplacian_inputs(
            x, edge_index, eigvals, eigvecs, self.max_freqs, batch, self.normalization
        )

        if self.training and self.use_sign_flip:
            sign_flip = torch.rand(eigvecs.size(1), device=eigvecs.device)
            sign_flip = torch.where(sign_flip >= 0.5, 1.0, -1.0)
            eigvecs = eigvecs * sign_flip.unsqueeze(0)

        # (num_nodes) x (max_freqs) x 2
        pos_enc = torch.stack((eigvecs, eigvals), dim=2)
        empty_mask = torch.isnan(pos_enc)
        pos_enc = pos_enc.masked_fill(empty_mask, 0.0)
        if self.raw_norm is not None:
            pos_enc = self.raw_norm(pos_enc)
        pos_enc = self.linear_A(pos_enc)

        if self.model_type == "Transformer":
            pos_enc = self.pe_encoder(
                src=pos_enc, src_key_padding_mask=empty_mask[:, :, 0]
            )
        else:
            pos_enc = self.pe_encoder(pos_enc)

        # Zero out padded frequencies, then sum-pool over frequencies.
        pos_enc = pos_enc.masked_fill(empty_mask[:, :, 0].unsqueeze(2), 0.0)
        return self.dropout(pos_enc.sum(dim=1))

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class RWSEEncoder(BaseEncoder):
    """Random walk structural encoding.

    Inputs are the return probabilities after ``1..num_steps`` random walk
    steps, passed as ``rw_landings`` (see :class:`cognn.utils.AddRandomWalkSE`)
    or computed from ``edge_index`` on every call.
    """

    def __init__(
        self,
        dim_pe: int = 28,
        num_steps: int = 20,
        model: str = "Linear",
        n_layers: int = 3,
        dropout: float = 0.0,
        batch_norm: bool = True,
    ):
        super().__init__()
        self.dim_pe = dim_pe
        self.num_steps = num_steps

        self.raw_norm = nn.BatchNorm1d(num_steps) if batch_norm else None

        model = model.lower()
        if model == "linear":
            self.pe_encoder = nn.Linear(num_steps, dim_pe)
        elif model == "mlp":
            if n_layers == 1:
                layers = [nn.Linear(num_steps, dim_pe), nn.ReLU()]
            else:
                layers = [nn.Linear(num_steps, 2 * dim_pe), nn.ReLU()]
                for _ in range(n_layers - 2):
                    layers.extend([nn.Linear(2 * dim_pe, 2 * dim_pe), nn.ReLU()])
                layers.extend([nn.Linear(2 * dim_pe, dim_pe), nn.ReLU()])
            self.pe_encoder = nn.Sequential(*layers)
        else:
            raise ValueError(f"RWSEEncoder does not support '{model}' encoder model.")

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        rw_landings: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if rw_landings is None:
            if edge_index is None:
                raise ValueError(
                    "Pass precomputed `rw_landings`, or `edge_index` to compute "
                    "them on the fly."
                )
            rw_landings = get_random_walk_features(
                edge_index, x.size(0), num_steps=self.num_steps
            )
        pos_enc = rw_landings.float()
        if self.raw_norm is not None:
            pos_enc = self.raw_norm(pos_enc)
        return self.dropout(self.pe_encoder(pos_enc))

    @property
    def output_dim(self) -> int:
        return self.dim_pe
