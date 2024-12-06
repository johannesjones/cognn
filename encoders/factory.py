from typing import Union, Dict, Any
from encoders.base import BaseEncoder
from encoders.positional import LapPEEncoder, RWSEEncoder
from encoders.spectral import SpectralEncoder, FourierEncoder
from encoders.structural import DegreeEncoder, CentralityEncoder
from encoders.molecular import AtomEncoder, BondEncoder
from encoders.composition import MultiEncoder


def get_encoder(name: Union[str, Dict[str, Any]], **kwargs: Any) -> BaseEncoder:
    """Get encoder by name or configuration."""
    if isinstance(name, dict):
        config = name
        name = config.pop("type")
        kwargs.update(config)

    encoders = {
        "lap_pe": LapPEEncoder,
        "rwse": RWSEEncoder,
        "spectral": SpectralEncoder,
        "fourier": FourierEncoder,
        "degree": DegreeEncoder,
        "centrality": CentralityEncoder,
        "atom": AtomEncoder,
        "bond": BondEncoder,
    }

    if name.startswith("multi:"):
        # Parse multi-encoder configuration
        encoder_configs = name.split(":")[1].split("+")
        sub_encoders = [get_encoder(cfg, **kwargs) for cfg in encoder_configs]
        return MultiEncoder(encoders=sub_encoders, **kwargs)

    if name not in encoders:
        raise ValueError(
            f"Unknown encoder type: {name}. Available types: {list(encoders.keys())}"
        )

    return encoders[name](**kwargs)
