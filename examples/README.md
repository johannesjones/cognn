# CoGNN examples

Runnable scripts that use the installed `cognn` package. Install the library
first (`pip install -e .` in the repository root); some examples need the extras
from `pip install -e ".[examples]"` (scikit-learn, RDKit).

Datasets are downloaded on first use to `~/.cognn/data`; set `COGNN_DATA` to use
another directory.

## Basic

| Script | Task | Notes |
|---|---|---|
| `basic/node_classification.py` | Cora node classification | `--encoder lap_pe`/`rwse`/`degree`, `--gnn_type`, `--hidden_dim`, `--num_layers`, `--dropout`, `--lr`, `--epochs`, `--device` |
| `basic/graph_classification.py` | PROTEINS graph classification | sum pooling via `config={"pool": "sum"}` |
| `basic/link_prediction.py` | Cora link prediction | `RandomLinkSplit`, negative sampling, ROC-AUC (scikit-learn) |

```bash
python examples/basic/node_classification.py --hidden_dim 64 --num_layers 3 --encoder lap_pe
```

## Advanced

| Script | Shows |
|---|---|
| `advanced/heterogeneous_graphs.py` | categorical node and edge types: `AtomEncoder` + `DegreeEncoder` in a `MultiEncoder`, `BondEncoder` as edge encoder |
| `advanced/dynamic_graphs.py` | a `TemporalCoGNN` wrapper that attends over embeddings of past graph snapshots |
| `advanced/multi_task.py` | a shared CoGNN trunk with node-level and graph-level task heads and a weighted loss |

These run on small random graphs and need no download.

## Benchmarks

| Script | Task | Needs |
|---|---|---|
| `benchmarks/cora.py` | Cora, public split, with epoch timing and memory tracking | |
| `benchmarks/proteins.py` | PROTEINS, k-fold cross-validation with early stopping | scikit-learn |
| `benchmarks/molecules.py` | ESOL regression with atom/bond embeddings | scikit-learn, RDKit |

The benchmark scripts print what they measure; they do not ship reference
numbers.

## Using the examples from Python

Every script exposes a `run_*` function, e.g.

```python
from examples.basic.graph_classification import run_graph_classification

model, history = run_graph_classification(epochs=20)
```

(run from the repository root so that `examples` is importable).
