import torch
from models.cognn import CoGNN, CoGNNConfig
from torch_geometric.data import Data, Batch
from typing import List, Optional


class TemporalCoGNN(torch.nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, memory_size: int = 5, hidden_dim: int = 64
    ):
        super().__init__()
        self.memory_size = memory_size

        self.config = CoGNNConfig(
            env_hidden_dim=hidden_dim, env_layers=2, temporal_attention=True
        )

        self.model = CoGNN(in_dim=in_dim, out_dim=hidden_dim, config=self.config)

        self.temporal_attn = torch.nn.Linear(hidden_dim * 2, 1)
        self.out_layer = torch.nn.Linear(hidden_dim, out_dim)

        self.memory = []

    def update_memory(self, emb: torch.Tensor):
        self.memory.append(emb)
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Get current embeddings
        current_emb = self.model(x, edge_index, batch)

        # Update memory
        self.update_memory(current_emb)

        # Apply temporal attention
        if len(self.memory) > 1:
            attn_scores = []
            for past_emb in self.memory[:-1]:
                score = self.temporal_attn(
                    torch.cat([current_emb, past_emb], dim=-1)
                ).sigmoid()
                attn_scores.append(score)

            attn_scores = torch.stack(attn_scores, dim=1)
            attn_weights = torch.softmax(attn_scores, dim=1)

            temporal_context = sum(
                w * m for w, m in zip(attn_weights.unbind(1), self.memory[:-1])
            )
            current_emb = current_emb + temporal_context

        return self.out_layer(current_emb)


def run_dynamic_example():
    # Example setup
    model = TemporalCoGNN(in_dim=64, out_dim=10)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()

    # Training loop would go here
    return model
