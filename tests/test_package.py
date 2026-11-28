from importlib.metadata import requires, version

import cognn


def test_public_api():
    for name in cognn.__all__:
        assert hasattr(cognn, name), name


def test_version_matches_metadata():
    assert cognn.__version__ == version("cognn")


def test_runtime_dependencies_are_declared():
    declared = {
        req.split(">")[0].split("=")[0].split(";")[0].strip()
        for req in requires("cognn")
    }
    assert {"torch", "torch-geometric", "numpy", "scipy", "networkx"} <= declared


def test_subpackages_import():
    from cognn.encoders import LapPEEncoder, get_encoder  # noqa: F401
    from cognn.models import CoGNN, GCNConv, TempSoftPlus  # noqa: F401
    from cognn.utils import AddLaplacianPE, get_structural_features  # noqa: F401
    from cognn.utils.structural import get_centrality_scores  # noqa: F401
