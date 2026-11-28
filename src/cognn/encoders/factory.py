from typing import Any, Dict, Union

from .base import BaseEncoder
from .composition import MultiEncoder
from .molecular import AtomEncoder
from .positional import LapPEEncoder, RWSEEncoder
from .spectral import FourierEncoder, SpectralEncoder
from .structural import CentralityEncoder, DegreeEncoder

ENCODERS = {
    "lap_pe": LapPEEncoder,
    "rwse": RWSEEncoder,
    "spectral": SpectralEncoder,
    "fourier": FourierEncoder,
    "degree": DegreeEncoder,
    "centrality": CentralityEncoder,
    "atom": AtomEncoder,
}


def get_encoder(name: Union[str, Dict[str, Any]], **kwargs: Any) -> BaseEncoder:
    """Build a node encoder by name or from a ``{"type": name, ...}`` dict.

    ``"multi:a+b"`` builds a :class:`MultiEncoder` over default-configured
    encoders ``a`` and ``b``; keyword arguments go to the ``MultiEncoder``.
    """
    if isinstance(name, dict):
        config = dict(name)
        name = config.pop("type")
        kwargs = {**config, **kwargs}

    if name.startswith("multi:"):
        sub_encoders = [get_encoder(sub) for sub in name.split(":", 1)[1].split("+")]
        return MultiEncoder(encoders=sub_encoders, **kwargs)

    if name not in ENCODERS:
        raise ValueError(
            f"Unknown encoder type: {name}. Available types: {list(ENCODERS)}"
        )
    return ENCODERS[name](**kwargs)
