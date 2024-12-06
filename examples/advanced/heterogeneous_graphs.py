import torch
from models.cognn import CoGNN
from encoders import MultiEncoder, AtomEncoder, BondEncoder


def run_heterogeneous_example():
    # Create encoders for different node types
    atom_enc = AtomEncoder(dim_pe=32)
    bond_enc = BondEncoder(dim_pe=32)

    # Combined encoder
    combined_enc = MultiEncoder(
        encoders=[atom_enc, bond_enc],
        output_dim=64,
        combination="weighted_sum",
        weighted=True,
    )

    # Create model
    model = CoGNN(
        in_dim=64,
        out_dim=32,
        gnn_type={"env_net": "gat", "action_net": "gin"},
        encoder=combined_enc,
        config={"env_layers": 3, "attention_heads": 4},
    )

    return model
