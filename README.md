# CoGNN: Cooperative Graph Neural Networks

A PyTorch Geometric library version of Cooperative Graph Neural Networks
(Finkelshtein et al., ICML 2024). In a CoGNN every node chooses, at every layer,
whether to **listen** (receive messages) and whether to **broadcast** (send
messages). Two *action networks* make these choices, which are sampled with the
straight-through Gumbel-softmax estimator; the *environment network* then passes
messages only along edges whose source broadcasts and whose target listens.

The model is a port of the reference implementation at
<https://github.com/benfinkelshtein/CoGNN> behind a small library API.

## Requirements

- Python 3.10+
- PyTorch 2.x
- PyTorch Geometric 2.4+

`torch-scatter` and `torch-sparse` are **not** required.

## Installation

```bash
git clone https://github.com/johannesjones/cognn.git
cd cognn

conda create -n cognn_env python=3.10 -y
conda activate cognn_env

# Optional: install the PyTorch build you want first (e.g. a CUDA build).
# Otherwise pip installs torch and torch-geometric as dependencies.
pip install -e ".[dev]"        # library + pytest/black/isort
pip install -e ".[examples]"   # scikit-learn and RDKit for some examples
```

`./install.sh` runs the same steps inside the active conda environment.

## Quick start

```python
import torch
from cognn import CoGNN

model = CoGNN(in_dim=64, out_dim=32, gnn_type="gcn")

x = torch.randn(10, 64)                      # 10 nodes, 64 features
edge_index = torch.tensor([[0, 1], [1, 0]])  # edges as (source, target)
out = model(x, edge_index)                   # [10, 32]
```

## Model

```python
CoGNN(
    in_dim, out_dim,
    gnn_type="gcn",       # or {"env_net": ..., "action_net": ...}
    encoder=None,         # node encoder: name, dict or BaseEncoder
    config=None,          # CoGNNConfig or dict of overrides
    edge_dim=None,        # size of continuous edge features
    edge_encoder=None,    # factory emb_dim -> module for categorical edge features
)

out = model(x, edge_index, edge_attr=None, batch=None,
            return_edge_weights=False, **encoder_inputs)
```

One forward pass: encode nodes to `env_hidden_dim`; then, `env_layers` times,
compute keep/drop logits with the two action networks, sample the actions,
build a 0/1 weight per edge and apply one environment layer; finally pool
(optional) and decode to `out_dim`.

### Layer types

| `gnn_type` | Layer | Notes |
|---|---|---|
| `"gcn"` | `WeightedGCNConv` | symmetric normalisation; ignores edge features |
| `"gin"` | `WeightedGINConv` | MLP update, learnable epsilon |
| `"sage"` / `"mean_gnn"` | `WeightedGNNConv` (mean) | reference default |
| `"sum_gnn"` | `WeightedGNNConv` (sum) | |
| `"gat"` | `WeightedGATConv` | extension, not in the reference code |
| `"lin"` | `GraphLinear` | action/temperature networks only |

```python
model = CoGNN(in_dim=64, out_dim=32, gnn_type={"env_net": "gin", "action_net": "sage"})
```

### Configuration

```python
from cognn import CoGNN, CoGNNConfig

config = CoGNNConfig(env_layers=3, env_hidden_dim=128, layer_norm=True, skip=True)
model = CoGNN(in_dim=64, out_dim=32, config=config)
# or: CoGNN(..., config={"env_layers": 3, "skip": True})
```

| Option | Default | Meaning |
|---|---|---|
| `env_layers` | 3 | number of message passing steps |
| `env_hidden_dim` | 128 | hidden size of the environment network |
| `env_dropout` | 0.2 | dropout in the environment network and decoder |
| `layer_norm` | `False` | LayerNorm before every step |
| `skip` | `False` | residual connections |
| `activation` | `"relu"` | `"relu"` or `"gelu"` |
| `dec_layers` | 1 | linear layers in the decoder |
| `pool` | `"none"` | `"none"` (node-level), `"mean"` or `"sum"` (graph-level) |
| `act_layers` | 1 | layers of each action network |
| `act_hidden_dim` | 16 | hidden size of the action networks |
| `act_dropout` | 0.2 | dropout in the action networks |
| `learn_temp` | `False` | learn a per-node Gumbel-softmax temperature |
| `temp_init` | 0.01 | fixed temperature when `learn_temp=False` |
| `temp_tau0` | 0.5 | learned temperature is `1 / (softplus(f(x)) + temp_tau0)` |
| `temp_gnn_type` | `"lin"` | layer type of the temperature model, or `"mlp"` |
| `deterministic_eval` | `False` | take the arg-max action in eval mode |
| `gin_batch_norm` | `True` | BatchNorm inside the GIN update MLP |
| `attention_heads` | 4 | GAT heads (averaged) |
| `attention_dropout` | 0.0 | GAT attention dropout |

Unknown options and invalid values raise a `ValueError`. Defaults follow the
reference implementation.

Actions are sampled in eval mode too, as in the reference code, so repeated
predictions differ unless `deterministic_eval=True`.

### Graph-level tasks

```python
model = CoGNN(in_dim=dataset.num_features, out_dim=dataset.num_classes,
              gnn_type="gin", config={"pool": "sum"})
out = model(batch.x, batch.edge_index, batch=batch.batch)   # [num_graphs, out_dim]
```

### Inspecting the learned graph

```python
out, edge_weights = model(x, edge_index, return_edge_weights=True)
# one tensor per layer, shape [num_edges], 1.0 = edge kept, 0.0 = edge dropped
kept_ratio = [w.mean().item() for w in edge_weights]
```

### Edge features

```python
# continuous edge features
model = CoGNN(in_dim=64, out_dim=32, gnn_type="gin", edge_dim=8)
out = model(x, edge_index, edge_attr=edge_attr)

# categorical edge features
from cognn.encoders import BondEncoder
model = CoGNN(..., gnn_type="gin", edge_encoder=lambda dim: BondEncoder(dim_pe=dim))
```

Edge embeddings are added to the messages. `"gcn"` and `"gat"` ignore them.

## Node encoders

An encoder adds positional or structural information. Its output is
concatenated to a linear projection of `x`, so its size must be smaller than
`env_hidden_dim`.

```python
from cognn.encoders import LapPEEncoder, DegreeEncoder, MultiEncoder

model = CoGNN(in_dim=64, out_dim=32, encoder="lap_pe")               # by name
model = CoGNN(in_dim=64, out_dim=32, encoder=LapPEEncoder(dim_pe=16))
model = CoGNN(in_dim=64, out_dim=32,
              encoder=MultiEncoder([LapPEEncoder(dim_pe=16), DegreeEncoder(dim_pe=16)],
                                   output_dim=32))
```

| Name | Class | Extra inputs |
|---|---|---|
| `"lap_pe"` | `LapPEEncoder` | `eigvals`, `eigvecs` (computed from `edge_index` if missing) |
| `"rwse"` | `RWSEEncoder` | `rw_landings` (computed from `edge_index` if missing) |
| `"spectral"` | `SpectralEncoder` | `eigvals` (computed if missing) |
| `"fourier"` | `FourierEncoder` | `pos` (required) |
| `"degree"` | `DegreeEncoder` | none |
| `"centrality"` | `CentralityEncoder` | none; `degree`, `eigenvector`, `betweenness`, `closeness` |
| `"atom"` | `AtomEncoder` | none; embeds categorical `x` itself |

`MultiEncoder` combines encoders with `"concat"`, `"sum"`, `"mean"`, `"max"` or
`"weighted_sum"`; `get_encoder("multi:lap_pe+degree", output_dim=32)` builds one
by name.

Computing eigenvectors or random walks on every forward pass is slow. Precompute
them once and pass them to the model:

```python
from cognn.utils import AddLaplacianPE

dataset = TUDataset(root, "PROTEINS", pre_transform=AddLaplacianPE(max_freqs=10))
out = model(batch.x, batch.edge_index, batch=batch.batch,
            eigvals=batch.eigvals, eigvecs=batch.eigvecs)
```

`AddRandomWalkSE` does the same for `rw_landings`.

### Custom encoders

```python
from cognn.encoders import BaseEncoder

class MyEncoder(BaseEncoder):
    def __init__(self, dim_pe):
        super().__init__()
        self.dim_pe = dim_pe
        ...

    def forward(self, x, edge_index=None, **kwargs):
        ...  # return [num_nodes, dim_pe]

    @property
    def output_dim(self):
        return self.dim_pe
```

## Utilities

```python
from cognn.utils import get_structural_features, get_centrality_scores

features = get_structural_features(edge_index, num_nodes=1000)   # dict of [num_nodes] tensors
scores = get_centrality_scores(edge_index, num_nodes=1000, centrality_type="betweenness")
```

`cognn.utils.PerformanceTracker` times epochs and tracks process memory.

## Examples

Scripts live in `examples/` (see `examples/README.md`); datasets are downloaded
to `~/.cognn/data` or `$COGNN_DATA`.

```bash
python examples/basic/node_classification.py --encoder lap_pe
python examples/basic/graph_classification.py
python examples/basic/link_prediction.py
python examples/advanced/multi_task.py
python examples/benchmarks/cora.py
```

## Testing

```bash
pytest                      # everything; the example tests download Cora and PROTEINS
pytest -m "not network"     # offline tests only
pytest --cov=cognn
```

## Formatting

```bash
black src tests examples
isort src tests examples
```

## Project layout

```
src/cognn/
    models/      CoGNN, action network, temperature models, weighted layers
    encoders/    node and edge encoders
    utils/       spectral/structural features, dataset transforms, tracker
examples/        runnable scripts (not installed)
tests/
```

## Acknowledgments

This work builds upon the Cooperative Graph Neural Networks (CoGNN) framework
introduced by Finkelshtein et al. (2024). The original implementation is at
<https://github.com/benfinkelshtein/CoGNN>:

```bibtex
@inproceedings{finkelshtein2023cooperative,
  title = "Cooperative Graph Neural Networks",
  author = "Ben Finkelshtein and Xingyue Huang and Michael Bronstein and {\.I}smail {\.I}lkan Ceylan",
  year = "2024",
  booktitle = "Proceedings of Forty-first International Conference on Machine Learning (ICML)",
  url = "https://arxiv.org/abs/2310.01267",
}
```
