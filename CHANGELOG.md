# Changelog
All notable changes to the CoGNN project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Single `src/cognn` package layout; the top-level `models`, `encoders` and `utils` packages are now `cognn.models`, `cognn.encoders` and `cognn.utils`
- Packaging is defined in `pyproject.toml` only (`setup.py`, `requirements.txt` and `pytest.ini` removed); runtime dependencies are declared, `torch-scatter` is no longer needed
- `CoGNN` is now a port of the reference implementation: node encoder, one environment layer per step driven by two action networks with two logits each, optional pooling and a decoder
- `CoGNNConfig` defaults follow the reference implementation; new options `pool`, `dec_layers`, `activation`, `temp_gnn_type`, `deterministic_eval`, `gin_batch_norm`; unknown options raise `ValueError`
- `return_attention` is replaced by `return_edge_weights`, which returns `(output, per-layer 0/1 edge weights)`
- Encoders share the call signature `encoder(x, edge_index=None, **inputs)`; their output is concatenated to a projection of `x`
- `BondEncoder` is an edge encoder, used through the new `edge_encoder` argument; `edge_dim` handles continuous edge features
- Examples are standalone scripts that import `cognn`

### Fixed
- `import cognn` failing outside the repository directory
- `CoGNN` failing at construction or in the forward pass for every GNN type
- Learned temperature was not inverted
- `LapPEEncoder` shape error; `CentralityEncoder` index error for the most central node and missing centrality types
- `get_centrality_scores` / `get_structural_features` passing an edge index to `to_networkx`
- `MultiEncoder` dimensions for non-concat combinations; `"weighted_sum"` combination
- Examples referencing undefined variables and non-existent APIs

### Removed
- Unused `add_self_loops` transform and `scaled_dot_product_attention` helper
- Hard-coded benchmark reference numbers that were not measured

### Added
- `get_laplacian_pe`, `AddLaplacianPE` and `AddRandomWalkSE` for precomputing encoder inputs
- `ActionNet`, `WeightedGATConv` (extension), `PerformanceTracker` in `cognn.utils`
- Laplacian Positional Encoding (LapPEEncoder) for incorporating structural information into node representations
- Random Walk Structural Encoding (RWSEEncoder) to capture higher-order connectivity patterns
- Degree Encoder and Centrality Encoder to leverage node-level structural features
- Multi-Encoder support for combining multiple encoding strategies

### Changed
- Improved the GCNConv, GATConv, GINConv, and SAGEConv layer implementations for better performance and stability
- Updated the temperature model to support both softplus and MLP-based approaches

### Fixed
- Addressed several minor bugs and edge cases in the core CoGNN model
- Improved numerical stability in the attention mechanism

## [0.1.0] - 2023-05-01

### Added
- Initial release of the CoGNN library
- Implemented the core CoGNN model with support for different GNN architectures
- Provided examples for basic tasks like node classification, graph classification, and link prediction
- Set up the project structure, including the Conda-based development environment