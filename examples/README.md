# CoGNN Examples Documentation

This directory contains example implementations of CoGNN for various graph learning tasks. The examples are organized into three categories: basic usage, advanced applications, and benchmarks.

## Basic Examples

### Node Classification (`basic/node_classification.py`)
Demonstrates how to use CoGNN for node classification tasks.

```python
from models.cognn import CoGNN

# Basic usage
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=dataset.num_classes,
    gnn_type="gcn"
)

# With positional encoding
from cognn.encoders import LapPEEncoder
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=dataset.num_classes,
    gnn_type="gcn",
    encoder=LapPEEncoder(dim_pe=16)
)
```

Key features demonstrated:
- Basic model setup
- Data loading and preprocessing
- Training loop implementation
- Evaluation metrics
- Using encoders

### Graph Classification (`basic/graph_classification.py`)
Shows how to classify entire graphs using CoGNN.

```python
# With graph-level pooling
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=dataset.num_classes,
    gnn_type="gin",
    config={
        "pool": "mean",  # or "sum", "max"
        "env_layers": 3
    }
)
```

Key features demonstrated:
- Batch processing
- Graph-level predictions
- Different pooling strategies
- Handling variable-sized graphs

### Link Prediction (`basic/link_prediction.py`)
Examples of using CoGNN for predicting links between nodes.

```python
# Edge prediction setup
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=embedding_dim,
    gnn_type="gcn",
    config={
        "use_edge_features": True
    }
)
```

Key features demonstrated:
- Edge feature handling
- Negative sampling
- Link scoring functions
- Evaluation metrics for links

## Advanced Examples

### Heterogeneous Graphs (`advanced/heterogeneous_graphs.py`)
Working with graphs that have multiple node and edge types.

```python
# Multi-type encoder setup
from cognn.encoders import MultiEncoder, AtomEncoder, BondEncoder

encoders = MultiEncoder(
    encoders=[
        AtomEncoder(dim_pe=32),
        BondEncoder(dim_pe=32)
    ],
    output_dim=64,
    combination='weighted_sum'
)
```

Features covered:
- Multiple node types
- Type-specific encoders
- Heterogeneous message passing
- Multi-head attention for different types

### Dynamic Graphs (`advanced/dynamic_graphs.py`)
Handling graphs that change over time.

```python
# Temporal attention
model = CoGNN(
    in_dim=features.shape[1],
    out_dim=num_classes,
    gnn_type="gat",
    config={
        "temporal_attention": True,
        "memory_size": 5
    }
)
```

Features covered:
- Temporal dependencies
- Graph evolution
- Memory mechanisms
- Time-aware attention

### Multi-Task Learning (`advanced/multi_task.py`)
Using CoGNN for multiple learning tasks simultaneously.

```python
# Multi-task setup
model = CoGNN(
    in_dim=features.shape[1],
    out_dim={
        "node_class": num_classes,
        "link_pred": 1,
        "graph_class": num_graph_classes
    },
    config={
        "shared_layers": 2,
        "task_specific_layers": 1
    }
)
```

Features covered:
- Task-specific heads
- Shared representations
- Loss balancing
- Multi-objective training

## Benchmarks

### Cora (`benchmarks/cora.py`)
Standard benchmark on the Cora citation network.

Key aspects:
- Feature normalization
- Train/val/test splits
- Hyperparameter optimization
- Performance metrics

### PROTEINS (`benchmarks/proteins.py`)
Protein graph classification benchmark.

Key aspects:
- Molecular features
- Graph augmentation
- Ensemble methods
- Cross-validation

### Molecules (`benchmarks/molecules.py`)
Molecular property prediction.

Key aspects:
- Chemical features
- Multi-property prediction
- Domain-specific metrics
- Data preprocessing

## Running the Examples

### Prerequisites
```bash
pip install -e ".[examples]"
```

### Basic Usage
```bash
# Run a specific example
python -m cognn.examples.basic.node_classification

# Run with custom parameters
python -m cognn.examples.basic.node_classification \
    --hidden_dim 64 \
    --num_layers 3 \
    --dropout 0.2
```

### Configuration
Each example accepts common arguments:
```bash
--model          # Model type (gcn, gat, gin)
--hidden_dim     # Hidden dimension size
--num_layers     # Number of layers
--dropout        # Dropout rate
--lr            # Learning rate
--epochs        # Number of epochs
--device        # cuda or cpu
```

### Data
The examples automatically download required datasets. Default storage location is `~/.cognn/data/`.

## Extending the Examples

### Custom Encoders
```python
from cognn.encoders import BaseEncoder

class CustomEncoder(BaseEncoder):
    def __init__(self, dim_pe):
        super().__init__()
        self.dim_pe = dim_pe
        # Initialize custom encoder
        
    def forward(self, x):
        # Implement custom encoding
        pass
```

### Custom Tasks
```python
from cognn import CoGNN

class CustomTask(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cognn = CoGNN(...)
        # Add task-specific layers
        
    def forward(self, data):
        # Implement custom forward pass
        pass
```

## Troubleshooting Examples

### Common Issues

1. Memory Issues
```python
# Reduce model size
config = {
    "env_hidden_dim": 32,  # Smaller hidden dimension
    "batch_size": 32      # Smaller batch size
}
```

2. Convergence Issues
```python
# Add regularization
config = {
    "dropout": 0.5,
    "weight_decay": 1e-4,
    "layer_norm": True
}
```

3. Performance Issues
```python
# Try different encoders
model = CoGNN(
    encoder=MultiEncoder([
        LapPEEncoder(dim_pe=16),
        DegreeEncoder(dim_pe=16)
    ])
)
```

## Contributing

To add new examples:
1. Create a new file in the appropriate directory
2. Follow the existing template structure
3. Add documentation and comments
4. Include test cases
5. Update this README