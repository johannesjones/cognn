import torch
import torch.nn.functional as F
from models.cognn import CoGNN
from typing import Dict, List, Optional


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
            in_dim=in_dim, out_dim=shared_dim, config={"env_layers": shared_layers}
        )

        self.task_nets = torch.nn.ModuleDict(
            {
                task: CoGNN(
                    in_dim=shared_dim, out_dim=dim, config={"env_layers": task_layers}
                )
                for task, dim in task_dims.items()
            }
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        tasks: Optional[List[str]] = None,
    ) -> Dict[str, torch.Tensor]:
        shared_emb = self.shared_net(x, edge_index)

        if tasks is None:
            tasks = self.task_nets.keys()

        return {task: self.task_nets[task](shared_emb, edge_index) for task in tasks}


class MultiTaskLoss:
    def __init__(self, task_weights: Dict[str, float]):
        self.task_weights = task_weights

    def __call__(
        self, outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        losses = []
        for task, weight in self.task_weights.items():
            if task in targets:
                if task.endswith("_class"):
                    loss = F.cross_entropy(outputs[task], targets[task])
                elif task.endswith("_reg"):
                    loss = F.mse_loss(outputs[task], targets[task])
                elif task.endswith("_link"):
                    loss = F.binary_cross_entropy_with_logits(
                        outputs[task], targets[task]
                    )
                losses.append(weight * loss)

        return sum(losses)


def run_multi_task_example():
    task_dims = {"node_class": 7, "link_pred": 1, "graph_reg": 1}

    model = MultiTaskCoGNN(in_dim=64, task_dims=task_dims)

    task_weights = {"node_class": 1.0, "link_pred": 0.5, "graph_reg": 0.3}

    criterion = MultiTaskLoss(task_weights)
    optimizer = torch.optim.Adam(model.parameters())

    return model, criterion
