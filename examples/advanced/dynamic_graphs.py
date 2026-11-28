"""Graphs that change over time: CoGNN embeddings with temporal attention.

The node set is fixed; edges change between snapshots.  Embeddings of the last
``memory_size`` snapshots are kept and attended over.

Usage:
    python examples/advanced/dynamic_graphs.py
"""

from typing import Optional

import torch

from cognn import CoGNN, CoGNNConfig


class TemporalCoGNN(torch.nn.Module):
    def __init__(
        self, in_dim: int, out_dim: int, memory_size: int = 5, hidden_dim: int = 64
    ):
        super().__init__()
        self.memory_size = memory_size

        self.config = CoGNNConfig(env_hidden_dim=hidden_dim, env_layers=2)
        self.model = CoGNN(in_dim=in_dim, out_dim=hidden_dim, config=self.config)

        self.temporal_attn = torch.nn.Linear(hidden_dim * 2, 1)
        self.out_layer = torch.nn.Linear(hidden_dim, out_dim)

        self.memory = []

    def reset_memory(self):
        self.memory = []

    def update_memory(self, emb: torch.Tensor):
        # Past snapshots are treated as constants.
        self.memory.append(emb.detach())
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        current_emb = self.model(x, edge_index, batch=batch)

        if self.memory:
            past = torch.stack(self.memory, dim=1)  # [N, T, H]
            query = current_emb.unsqueeze(1).expand_as(past)
            scores = self.temporal_attn(torch.cat([query, past], dim=-1))  # [N, T, 1]
            context = (torch.softmax(scores, dim=1) * past).sum(dim=1)
            out = current_emb + context
        else:
            out = current_emb

        self.update_memory(current_emb)
        return self.out_layer(out)


def run_dynamic_example(num_snapshots=4, num_nodes=20, seed=0):
    """Run a few training steps over a sequence of random graph snapshots.

    Returns:
        The model (its memory holds the processed snapshots).
    """
    torch.manual_seed(seed)
    model = TemporalCoGNN(in_dim=64, out_dim=10)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = torch.nn.CrossEntropyLoss()

    x = torch.randn(num_nodes, 64)
    y = torch.randint(0, 10, (num_nodes,))

    model.train()
    for t in range(num_snapshots):
        edge_index = torch.randint(0, num_nodes, (2, 3 * num_nodes))
        optimizer.zero_grad()
        loss = criterion(model(x, edge_index), y)
        loss.backward()
        optimizer.step()
        print(f"Snapshot {t}: loss {loss.item():.4f}")

    return model


if __name__ == "__main__":
    run_dynamic_example()
