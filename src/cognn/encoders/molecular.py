from typing import Optional

import torch
import torch.nn as nn

from .base import BaseEncoder


class AtomEncoder(BaseEncoder):
    """Embeds categorical atom features.

    Column 0 of ``x`` is the atom type, column 1 the chirality tag; further
    columns are ignored.  The encoder embeds ``x`` itself, so CoGNN does not
    apply a linear projection to ``x``.
    """

    replaces_features = True

    def __init__(
        self,
        dim_pe: int = 16,
        num_atom_types: int = 128,
        num_chirality_types: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe

        self.atom_embedding = nn.Embedding(num_atom_types, dim_pe)
        self.chirality_embedding = nn.Embedding(num_chirality_types, dim_pe)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(dim_pe * 2, dim_pe)

    def forward(
        self, x: torch.Tensor, edge_index: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:
        atom_emb = self.atom_embedding(x[:, 0].long())
        chirality_emb = self.chirality_embedding(x[:, 1].long())
        h = self.output_proj(torch.cat([atom_emb, chirality_emb], dim=-1))
        return self.dropout(h)

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class BondEncoder(nn.Module):
    """Embeds categorical bond features; an *edge* encoder.

    Column 0 of ``edge_attr`` is the bond type, column 1 the bond direction /
    stereo tag.  Use it through the ``edge_encoder`` argument of CoGNN::

        CoGNN(..., edge_encoder=lambda dim: BondEncoder(dim_pe=dim))
    """

    def __init__(
        self,
        dim_pe: int = 16,
        num_bond_types: int = 4,
        num_bond_dirs: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe

        self.bond_embedding = nn.Embedding(num_bond_types, dim_pe)
        self.direction_embedding = nn.Embedding(num_bond_dirs, dim_pe)
        self.dropout = nn.Dropout(dropout)
        self.output_proj = nn.Linear(dim_pe * 2, dim_pe)

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        type_emb = self.bond_embedding(edge_attr[:, 0].long())
        dir_emb = self.direction_embedding(edge_attr[:, 1].long())
        h = self.output_proj(torch.cat([type_emb, dir_emb], dim=-1))
        return self.dropout(h)

    @property
    def output_dim(self) -> int:
        return self.dim_pe
