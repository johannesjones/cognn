# Changelog
All notable changes to the CoGNN project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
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