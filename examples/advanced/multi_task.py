"""Multi-task learning: a shared CoGNN trunk with one CoGNN head per task.

Task names decide the head and the loss:
    ``*_class``  node-level classification (cross entropy)
    ``*_link``   node-level binary logits (binary cross entropy)
    ``graph_*``  graph-level regression (mean pooling, MSE)

Usage:
    python examples/advanced/multi_task.py
"""

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from cognn import CoGNN


class MultiTaskCoGNN(torch.nn.Module):
    def __init__(
        self,
        in_dim: int,
        task_dims: Dict[str, int],
        shared_dim: int = 64,
        shared_layers: int = 2,
        task_layers: int = 1,
    ):
        super().__init__()

        self.shared_net = CoGNN(
            in_dim=in_dim,
            out_dim=shared_dim,
            config={"env_layers": shared_layers, "env_hidden_dim": shared_dim},
        )
        self.task_nets = torch.nn.ModuleDict(
            {
                task: CoGNN(
                    in_dim=shared_dim,
                    out_dim=dim,
                    config={
                        "env_layers": task_layers,
                        "env_hidden_dim": shared_dim,
                        "pool": "mean" if task.startswith("graph_") else "none",
                    },
                )
                for task, dim in task_dims.items()
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        shared_emb = self.shared_net(x, edge_index)
        tasks = list(self.task_nets.keys()) if tasks is None else tasks
        return {
            task: self.task_nets[task](shared_emb, edge_index, batch=batch)
            for task in tasks
        }


class MultiTaskLoss:
    def __init__(self, task_weights: Dict[str, float]):
        self.task_weights = task_weights

    def __call__(
        self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        total = 0.0
        for task, weight in self.task_weights.items():
            if task not in targets:
                continue
            if task.endswith("_class"):
                loss = F.cross_entropy(outputs[task], targets[task])
            elif task.endswith("_link"):
                loss = F.binary_cross_entropy_with_logits(outputs[task], targets[task])
            elif task.startswith("graph_"):
                loss = F.mse_loss(outputs[task], targets[task])
            else:
                raise ValueError(f"Cannot infer the loss for task '{task}'")
            total = total + weight * loss
        return total


def run_multi_task_example(steps=3, num_nodes=20, seed=0):
    """Train the multi-task model for a few steps on random data.

    Returns:
        The model and the loss object.
    """
    torch.manual_seed(seed)
    task_dims = {"node_class": 7, "node_link": 1, "graph_reg": 1}
    model = MultiTaskCoGNN(in_dim=64, task_dims=task_dims)
    criterion = MultiTaskLoss({"node_class": 1.0, "node_link": 0.5, "graph_reg": 0.3})
    optimizer = torch.optim.Adam(model.parameters())

    x = torch.randn(num_nodes, 64)
    edge_index = torch.randint(0, num_nodes, (2, 3 * num_nodes))
    targets = {
        "node_class": torch.randint(0, 7, (num_nodes,)),
        "node_link": torch.randint(0, 2, (num_nodes, 1)).float(),
        "graph_reg": torch.randn(1, 1),
    }

    model.train()
    for step in range(steps):
        optimizer.zero_grad()
        loss = criterion(model(x, edge_index), targets)
        loss.backward()
        optimizer.step()
        print(f"Step {step}: loss {loss.item():.4f}")

    return model, criterion


if __name__ == "__main__":
    run_multi_task_example()
