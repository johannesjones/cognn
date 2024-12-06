# CoGNN: Cooperative Graph Neural Networks

CoGNN is a PyTorch implementation of Cooperative Graph Neural Networks, which enable dynamic message passing where nodes can choose their communication strategies.

## Requirements

- Python 3.10
- PyTorch 2.x
- CUDA (optional, for GPU support)

## Installation

Since this package is not yet available on PyPI, you can install it in two ways:

### Option 1: Local Installation
Clone the repository and install in development mode:
```bash
# Clone repository
git clone https://github.com/yourusername/cognn.git
cd cognn

# Create and activate virtual environment (recommended)
conda create -p .envs/dev_env python=3.9 # or any python version up to 3.11
conda activate .envs/dev_env 

# Install PyTorch and PyG dependencies
conda install pytorch torchvision torchaudio -c pytorch
conda install pyg pytorch-scatter -c pyg

# Install remaining requirements
pip install -r requirements.txt

# Install package in development mode
pip install -e .

```

### Option 2: Direct Usage
Copy the cognn directory into your project:

```bash

cp -r cognn/ your_project/

```

## Quick Start

```python
import torch
from cognn import CoGNN

# Create a simple model
model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type="gcn"
)

# Forward pass
x = torch.randn(10, 64)  # 10 nodes, 64 features
edge_index = torch.tensor([[0, 1], [1, 0]])  # Edge list
out = model(x, edge_index)
```

## Core Features

### 1. GNN Architectures

CoGNN supports multiple GNN architectures:

```python
# GCN
model = CoGNN(in_dim=64, out_dim=32, gnn_type="gcn")

# GAT
model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type="gat",
    config={"attention_heads": 4}
)

# Custom configuration
model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type={
        "env_net": "gcn",
        "action_net": "gin"
    }
)
```

### 2. Node Encoders

CoGNN provides various node encoding strategies:

```python
from cognn.encoders import LapPEEncoder, DegreeEncoder, MultiEncoder

# Laplacian PE
model = CoGNN(
    in_dim=64,
    out_dim=32,
    encoder=LapPEEncoder(dim_pe=16)
)

# Combined encoders
model = CoGNN(
    in_dim=64,
    out_dim=32,
    encoder=MultiEncoder(
        encoders=[
            LapPEEncoder(dim_pe=16),
            DegreeEncoder(dim_pe=16)
        ],
        output_dim=32,
        combination='concat'
    )
)
```

### 3. Advanced Configuration

```python
from cognn import CoGNNConfig

config = CoGNNConfig(
    env_layers=3,
    env_hidden_dim=128,
    act_layers=2,
    act_hidden_dim=64,
    learn_temp=True,
    layer_norm=True,
    skip=True
)

model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type="gcn",
    config=config
)
```

### 4. Temperature Learning

```python
# Enable temperature learning
model = CoGNN(
    in_dim=64,
    out_dim=32,
    config={
        "learn_temp": True,
        "temp_init": 1.0,
        "temp_tau0": 0.5
    }
)
```

### 5. Structural Features

```python
from cognn.utils.structural import get_structural_features

# Get structural node features
struct_features = get_structural_features(
    edge_index,
    num_nodes=1000
)

# Use with structural encoder
from cognn.encoders import CentralityEncoder

encoder = CentralityEncoder(
    dim_pe=16,
    centrality_type='degree'
)
```

## Examples

### Basic Node Classification

```python
import torch
from cognn import CoGNN
from torch_geometric.datasets import Planetoid

# Load dataset
dataset = Planetoid(root='/tmp/Cora', name='Cora')
data = dataset[0]

# Create model
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=dataset.num_classes,
    gnn_type="gcn",
    encoder="lap_pe"
)

# Training
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = torch.nn.CrossEntropyLoss()

model.train()
optimizer.zero_grad()
out = model(data.x, data.edge_index)
loss = criterion(out[data.train_mask], data.y[data.train_mask])
loss.backward()
optimizer.step()
```

### Graph Classification

```python
from cognn import CoGNN
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader

# Load dataset
dataset = TUDataset(root='/tmp/PROTEINS', name='PROTEINS')
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Create model with composition of encoders
model = CoGNN(
    in_dim=dataset.num_features,
    out_dim=dataset.num_classes,
    gnn_type={
        "env_net": "gin",
        "action_net": "gcn"
    },
    encoder=MultiEncoder(
        encoders=[
            LapPEEncoder(dim_pe=16),
            DegreeEncoder(dim_pe=16)
        ],
        output_dim=32
    )
)
```

## Development

```bash
# Clone repository
git clone https://github.com/yourusername/cognn.git
cd cognn

# Create virtual environment
conda create -p .envs/dev_env python=3.9 # or any python version up to 3.11
conda activate .envs/dev_env 

# Install PyTorch and PyG dependencies
conda install pytorch torchvision torchaudio -c pytorch
conda install pyg pytorch-scatter -c pyg

# Install development dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .

# Run all tests
pytest tests/

# Run specific test categories
pytest tests/test_models/
pytest tests/test_encoders/
pytest tests/test_examples/

# Run with coverage report
pytest --cov=cognn tests/

# Format code
black cognn/
isort cognn/
```

## Detailed Documentation

### Architecture Components

#### 1. Environment Network
The environment network processes node features and updates them based on the graph structure:
```python
# Basic environment network
model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type="gcn",  # Options: "gcn", "gin", "gat", "sage"
    config={
        "env_layers": 3,
        "env_hidden_dim": 128,
        "env_dropout": 0.2
    }
)

# Advanced configuration with different layer types
model = CoGNN(
    in_dim=64,
    out_dim=32,
    gnn_type={
        "env_net": "gat",
        "action_net": "gin"
    },
    config={
        "env_layers": 3,
        "env_hidden_dim": 128,
        "attention_heads": 4,
        "attention_dropout": 0.1
    }
)
```

#### 2. Action Network
The action network determines how nodes communicate:
```python
# Configure action network
model = CoGNN(
    in_dim=64,
    out_dim=32,
    config={
        "act_layers": 2,
        "act_hidden_dim": 64,
        "act_dropout": 0.1
    }
)

# Access action probabilities
out, attention = model(x, edge_index, return_attention=True)
action_probs = attention['action_weights']  # [num_nodes, 4] for each layer
```

#### 3. Temperature System
The temperature system controls the sharpness of action selection:
```python
# Static temperature
model = CoGNN(
    in_dim=64,
    out_dim=32,
    config={
        "learn_temp": False,
        "temp_init": 1.0
    }
)

# Learnable temperature
model = CoGNN(
    in_dim=64,
    out_dim=32,
    config={
        "learn_temp": True,
        "temp_tau0": 0.5,
        "temp_min": 0.1
    }
)
```

### Encoder Types and Usage

#### 1. Positional Encoders
```python
from cognn.encoders import LapPEEncoder, RWSEEncoder

# Laplacian PE
lap_pe = LapPEEncoder(
    dim_pe=16,
    max_freqs=10,
    model='DeepSet',  # or 'Transformer'
    n_layers=2,
    dropout=0.1
)

# Random Walk SE
rwse = RWSEEncoder(
    dim_pe=28,
    num_steps=20,
    model='Linear',  # or 'MLP'
    dropout=0.1
)
```

#### 2. Spectral Encoders
```python
from cognn.encoders import SpectralEncoder, FourierEncoder

# Spectral encoding
spec_enc = SpectralEncoder(
    dim_pe=16,
    max_freqs=10,
    fourier_modes=4
)

# Fourier features
fourier_enc = FourierEncoder(
    dim_pe=16,
    num_freq_bands=6,
    max_freq=10.0
)
```

#### 3. Structural Encoders
```python
from cognn.encoders import DegreeEncoder, CentralityEncoder

# Degree-based
deg_enc = DegreeEncoder(
    dim_pe=16,
    max_degree=128
)

# Centrality-based
cent_enc = CentralityEncoder(
    dim_pe=16,
    num_bins=32,
    centrality_type='degree'  # or 'eigenvector', 'betweenness'
)
```

### Advanced Examples

#### 1. Heterogeneous Node Types
```python
from cognn import CoGNN
from cognn.encoders import MultiEncoder, AtomEncoder, BondEncoder

# Create encoders for different node types
atom_enc = AtomEncoder(dim_pe=32)
bond_enc = BondEncoder(dim_pe=32)

# Combine encoders with weights
combined_enc = MultiEncoder(
    encoders=[atom_enc, bond_enc],
    output_dim=64,
    combination='weighted_sum',
    weighted=True
)

# Use in model
model = CoGNN(
    in_dim=combined_enc.output_dim,
    out_dim=32,
    encoder=combined_enc,
    config={
        "env_layers": 4,
        "skip": True
    }
)
```

#### 2. Graph Classification with Attention
```python
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

class GraphClassifier(torch.nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()
        self.cognn = CoGNN(
            in_dim=num_features,
            out_dim=64,
            gnn_type="gat",
            config={
                "attention_heads": 4,
                "env_layers": 3
            }
        )
        self.pool = torch.nn.Linear(64, 1)  # Attention pooling
        self.classifier = torch.nn.Linear(64, num_classes)
        
    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Get node embeddings
        node_emb = self.cognn(x, edge_index)
        
        # Attention pooling
        scores = self.pool(node_emb)
        scores = F.softmax(scores, dim=0)
        graph_emb = torch.sum(node_emb * scores, dim=0)
        
        # Classification
        return self.classifier(graph_emb)

# Usage
model = GraphClassifier(num_features=dataset.num_features, 
                       num_classes=dataset.num_classes)
```

#### 3. Dynamic Edge Features
```python
class DynamicEdgeCoGNN(CoGNN):
    def __init__(self, edge_dim, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.edge_encoder = nn.Linear(edge_dim, self.config.env_hidden_dim)
    
    def forward(self, x, edge_index, edge_attr):
        # Encode edge features
        edge_emb = self.edge_encoder(edge_attr)
        
        # Use in message passing
        return super().forward(x, edge_index, edge_attr=edge_emb)

# Usage
model = DynamicEdgeCoGNN(
    edge_dim=32,
    in_dim=64,
    out_dim=32,
    gnn_type="gin"
)
```

## Troubleshooting

### Common Issues

1. **Memory Issues**
```
RuntimeError: CUDA out of memory
```
Solutions:
- Reduce batch size
- Decrease model dimensions (`env_hidden_dim`, `act_hidden_dim`)
- Reduce number of layers
- Use gradient checkpointing:
```python
model = CoGNN(..., config={"use_checkpoint": True})
```

2. **Convergence Issues**
```
# Model not learning or unstable training
```
Solutions:
- Adjust temperature parameters:
```python
model = CoGNN(
    ...,
    config={
        "temp_init": 2.0,  # Higher temperature = softer actions
        "temp_tau0": 1.0
    }
)
```
- Add layer normalization:
```python
model = CoGNN(..., config={"layer_norm": True})
```
- Use skip connections:
```python
model = CoGNN(..., config={"skip": True})
```

3. **NaN Values**
```
# NaN values in output or loss
```
Solutions:
- Check input normalization
- Add gradient clipping:
```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
- Adjust minimum temperature:
```python
model = CoGNN(..., config={"temp_min": 0.1})
```

4. **Performance Issues**
```
# Model performing worse than baseline
```
Solutions:
- Try different encoder combinations:
```python
model = CoGNN(
    encoder=MultiEncoder([
        LapPEEncoder(dim_pe=16),
        DegreeEncoder(dim_pe=16)
    ], output_dim=32)
)
```
- Adjust action network:
```python
model = CoGNN(
    config={
        "act_layers": 2,  # More layers for complex decisions
        "act_hidden_dim": 128  # Larger capacity
    }
)
```

### Best Practices

1. **Initialization**
```python
# Initialize weights properly
def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

model.apply(init_weights)
```

2. **Training Loop**
```python
# Use proper training loop
model.train()
for epoch in range(epochs):
    optimizer.zero_grad()
    out = model(x, edge_index)
    loss = criterion(out, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
```

3. **Evaluation**
```python
# Proper evaluation mode
model.eval()
with torch.no_grad():
    out = model(x, edge_index)
```

## Testing

The package includes a comprehensive test suite covering core functionality, encoders, and examples. To run the tests:

```bash
# Run all tests
pytest

# Run specific test categories
pytest tests/test_models/
pytest tests/test_encoders/
pytest tests/test_examples/

# Run with coverage report
pytest --cov=cognn tests/


### Getting Help

## Examples
Comprehensive examples can be found in the `examples/` directory:

### Basic Examples
- Node classification (`examples/basic/node_classification.py`)
- Graph classification (`examples/basic/graph_classification.py`)
- Link prediction (`examples/basic/link_prediction.py`)

### Advanced Examples
- Heterogeneous graphs (`examples/advanced/heterogeneous_graphs.py`)
- Dynamic graphs (`examples/advanced/dynamic_graphs.py`)
- Multi-task learning (`examples/advanced/multi_task.py`)

### Benchmarks
- Cora (`examples/benchmarks/cora.py`)
- PROTEINS (`examples/benchmarks/proteins.py`)
- Molecular graphs (`examples/benchmarks/molecules.py`)

Run any example using:
```bash
python -m cognn.examples.basic.node_classification

```

## Acknowledgments

This work builds upon the Cooperative Graph Neural Networks (CoGNN) framework introduced by Finkelshtein et al. (2024). The original implementation and research can be found at [https://github.com/benfinkelshtein/CoGNN] and is cited as:

@inproceedings{finkelshtein2023cooperative,
  title = "Cooperative Graph Neural Networks",
  author = "Ben Finkelshtein and Xingyue Huang and Michael Bronstein and {\.I}smail {\.I}lkan Ceylan",
  year = "2024",
  booktitle = "Proceedings of Forty-first International Conference on Machine Learning (ICML)",
  url = "https://arxiv.org/abs/2310.01267",
}