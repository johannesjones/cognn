import torch
import torch.nn as nn
from encoders.base import BaseEncoder


class AtomEncoder(BaseEncoder):
    """Atom feature encoder."""

    def __init__(
        self,
        dim_pe: int = 16,
        num_atom_types: int = 128,
        num_chirality_types: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe

        # Atom type embedding
        self.atom_embedding = nn.Embedding(num_atom_types, dim_pe)

        # Chirality embedding
        self.chirality_embedding = nn.Embedding(num_chirality_types, dim_pe)

        self.dropout = nn.Dropout(dropout)

        # Output projection
        self.output_proj = nn.Linear(dim_pe * 2, dim_pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split features
        atom_type = x[:, 0].long()
        chirality = x[:, 1].long()

        # Get embeddings
        atom_emb = self.atom_embedding(atom_type)
        chirality_emb = self.chirality_embedding(chirality)

        # Combine and project
        h = torch.cat([atom_emb, chirality_emb], dim=-1)
        h = self.output_proj(h)

        return self.dropout(h)

    @property
    def output_dim(self) -> int:
        return self.dim_pe


class BondEncoder(BaseEncoder):
    """Bond feature encoder."""

    def __init__(
        self,
        dim_pe: int = 16,
        num_bond_types: int = 4,
        num_bond_dirs: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim_pe = dim_pe

        # Bond type embedding
        self.bond_embedding = nn.Embedding(num_bond_types, dim_pe)

        # Bond direction embedding
        self.direction_embedding = nn.Embedding(num_bond_dirs, dim_pe)

        self.dropout = nn.Dropout(dropout)

        # Output projection
        self.output_proj = nn.Linear(dim_pe * 2, dim_pe)

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        # Split features
        bond_type = edge_attr[:, 0].long()
        bond_dir = edge_attr[:, 1].long()

        # Get embeddings
        type_emb = self.bond_embedding(bond_type)
        dir_emb = self.direction_embedding(bond_dir)

        # Combine and project
        h = torch.cat([type_emb, dir_emb], dim=-1)
        h = self.output_proj(h)

        return self.dropout(h)

    @property
    def output_dim(self) -> int:
        return self.dim_pe
