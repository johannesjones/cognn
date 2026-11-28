#!/bin/bash
# Development install into the currently active conda environment.
set -euo pipefail

if [[ -z "${CONDA_DEFAULT_ENV:-}" ]]; then
    echo "Please activate your conda environment first, e.g.:"
    echo "  conda create -n cognn_env python=3.10 -y && conda activate cognn_env"
    exit 1
fi

# PyTorch and PyTorch Geometric are also declared as dependencies in
# pyproject.toml; installing them here first lets you pick a CUDA build.
python -c "import torch" 2>/dev/null || pip install torch
python -c "import torch_geometric" 2>/dev/null || pip install torch-geometric

# Package in editable mode plus test/format tooling
pip install -e ".[dev]"

python -c "import torch, torch_geometric, cognn; print(f'PyTorch {torch.__version__}, PyG {torch_geometric.__version__}, cognn {cognn.__version__}')"
