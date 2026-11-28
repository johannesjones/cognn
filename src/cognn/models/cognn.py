"""Cooperative Graph Neural Network (CoGNN).

Port of ``models/CoGNN.py`` from https://github.com/benfinkelshtein/CoGNN
(Finkelshtein et al., "Cooperative Graph Neural Networks", ICML 2024).

Per layer, two action networks give every node a binary choice each: whether
to *listen* (receive messages) and whether to *broadcast* (send messages).  The
choices are sampled with the straight-through Gumbel-softmax estimator and
turned into a 0/1 weight per edge; the environment network then performs one
round of message passing over the remaining edges.
"""

from dataclasses import dataclass, fields
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn.pool import global_add_pool, global_mean_pool

from ..encoders import BaseEncoder, get_encoder
from .action import ActionNet
from .layers import build_gnn_layers, gin_mlp, gin_mlp_no_norm
from .temperature import TempMLP, TempSoftPlus

_ACTIVATIONS = {"relu": (F.relu, nn.ReLU), "gelu": (F.gelu, nn.GELU)}
_POOLS = ("none", "mean", "sum")
# Layer types that do not consume edge attributes (the reference code skips the
# edge encoder for GCN; GAT and the plain linear layer ignore them here too).
_NO_EDGE_ATTR = ("gcn", "gat", "lin")


@dataclass
class CoGNNConfig:
    """Hyper-parameters of :class:`CoGNN`.

    Defaults follow the reference implementation's command line defaults.
    """

    # Environment network
    env_layers: int = 3
    env_hidden_dim: int = 128
    env_dropout: float = 0.2
    layer_norm: bool = False
    skip: bool = False
    activation: str = "relu"  # "relu" or "gelu"
    dec_layers: int = 1  # number of linear layers in the decoder
    pool: str = "none"  # "none" (node-level output), "mean" or "sum"

    # Action networks
    act_layers: int = 1
    act_hidden_dim: int = 16
    act_dropout: float = 0.2

    # Gumbel-softmax temperature
    learn_temp: bool = False
    temp_init: float = 0.01  # fixed temperature, used when learn_temp is False
    temp_tau0: float = 0.5  # learned temperature is 1 / (softplus(.) + temp_tau0)
    temp_gnn_type: str = "lin"  # layer type of the temperature model, or "mlp"
    deterministic_eval: bool = False  # take the arg-max action in eval mode

    # Layer options
    gin_batch_norm: bool = True  # BatchNorm inside the GIN update MLP
    attention_heads: int = 4  # GAT only
    attention_dropout: float = 0.0  # GAT only

    def __post_init__(self):
        for name in (
            "env_layers",
            "env_hidden_dim",
            "act_layers",
            "act_hidden_dim",
            "dec_layers",
            "attention_heads",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        for name in ("env_dropout", "act_dropout", "attention_dropout"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {getattr(self, name)}")
        if self.temp_init <= 0 or self.temp_tau0 <= 0:
            raise ValueError("temp_init and temp_tau0 must be > 0")
        if self.activation not in _ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {list(_ACTIVATIONS)}, got {self.activation!r}"
            )
        if self.pool not in _POOLS:
            raise ValueError(f"pool must be one of {list(_POOLS)}, got {self.pool!r}")

    @classmethod
    def from_any(
        cls, config: Optional[Union["CoGNNConfig", Dict[str, Any]]]
    ) -> "CoGNNConfig":
        """Build a config from ``None``, a dict of overrides, or an instance."""
        if config is None:
            return cls()
        if isinstance(config, cls):
            return config
        valid = {f.name for f in fields(cls)}
        unknown = sorted(set(config) - valid)
        if unknown:
            raise ValueError(
                f"Unknown config option(s) {unknown}. Valid options: {sorted(valid)}"
            )
        return cls(**config)


class CoGNN(nn.Module):
    """Cooperative Graph Neural Network.

    Args:
        in_dim: Size of the input node features.
        out_dim: Size of the output (per node, or per graph when pooling).
        gnn_type: Layer type for both networks, or a dict
            ``{"env_net": ..., "action_net": ...}``.  One of ``"gcn"``,
            ``"gin"``, ``"sage"``/``"mean_gnn"``, ``"sum_gnn"``, ``"gat"``;
            the action network additionally accepts ``"lin"``.
        encoder: Optional node encoder: an encoder name (see
            :func:`cognn.encoders.get_encoder`), a dict ``{"type": name, ...}``
            or a :class:`~cognn.encoders.BaseEncoder`.  Positional/structural
            encodings are concatenated to a linear projection of ``x``;
            encoders with ``replaces_features = True`` (e.g. ``AtomEncoder``)
            embed ``x`` themselves.
        config: :class:`CoGNNConfig` or a dict of overrides.
        edge_dim: Size of continuous edge features.  When given, edge
            attributes are linearly embedded and added to the messages.
        edge_encoder: Alternative to ``edge_dim``: a factory
            ``emb_dim -> nn.Module`` whose module maps ``edge_attr`` to
            ``[num_edges, emb_dim]`` (e.g. ``lambda d: BondEncoder(dim_pe=d)``).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        gnn_type: Union[str, Dict[str, str]] = "gcn",
        encoder: Optional[Union[str, Dict[str, Any], BaseEncoder]] = None,
        config: Optional[Union[Dict[str, Any], CoGNNConfig]] = None,
        edge_dim: Optional[int] = None,
        edge_encoder: Optional[Callable[[int], nn.Module]] = None,
    ):
        super().__init__()
        self.config = cfg = CoGNNConfig.from_any(config)
        self.in_dim = in_dim
        self.out_dim = out_dim

        if isinstance(gnn_type, str):
            self.env_type = self.act_type = gnn_type.lower()
        else:
            self.env_type = gnn_type.get("env_net", "gcn").lower()
            self.act_type = gnn_type.get("action_net", self.env_type).lower()

        env_dim, act_dim = cfg.env_hidden_dim, cfg.act_hidden_dim
        self.act, act_module = _ACTIVATIONS[cfg.activation]
        self.dropout = nn.Dropout(cfg.env_dropout)
        layer_kwargs = dict(
            gin_mlp_func=gin_mlp if cfg.gin_batch_norm else gin_mlp_no_norm,
            heads=cfg.attention_heads,
            attention_dropout=cfg.attention_dropout,
        )

        # --- node encoder -------------------------------------------------
        if isinstance(encoder, str):
            encoder = get_encoder(encoder)
        elif isinstance(encoder, dict):
            encoder = get_encoder(dict(encoder))
        self.encoder = encoder
        self.encoder_replaces_features = bool(
            encoder is not None and getattr(encoder, "replaces_features", False)
        )
        enc_dim = encoder.output_dim if encoder is not None else 0
        if self.encoder_replaces_features:
            self.lin_x = None
            self.encoder_proj = (
                nn.Identity() if enc_dim == env_dim else nn.Linear(enc_dim, env_dim)
            )
        else:
            if enc_dim >= env_dim:
                raise ValueError(
                    f"Encoder output size {enc_dim} must be smaller than "
                    f"env_hidden_dim {env_dim}."
                )
            self.lin_x = nn.Linear(in_dim, env_dim - enc_dim)
            self.encoder_proj = None

        # --- edge encoders ------------------------------------------------
        self.env_edge_encoder = self._make_edge_encoder(
            self.env_type, env_dim, edge_dim, edge_encoder
        )
        self.act_edge_encoder = (
            self._make_edge_encoder(self.act_type, act_dim, edge_dim, edge_encoder)
            if cfg.act_layers > 1
            else None
        )

        # --- environment network: one layer per step, env_dim -> env_dim ---
        self.env_net = nn.ModuleList(
            build_gnn_layers(
                self.env_type,
                in_dim=env_dim,
                hidden_dim=env_dim,
                out_dim=env_dim,
                num_layers=cfg.env_layers,
                bias=True,
                edges_required=True,
                **layer_kwargs,
            )
        )
        self.hidden_layer_norm = (
            nn.LayerNorm(env_dim) if cfg.layer_norm else nn.Identity()
        )

        # --- action networks ----------------------------------------------
        def make_action_net() -> ActionNet:
            return ActionNet(
                self.act_type,
                in_dim=env_dim,
                hidden_dim=act_dim,
                num_layers=cfg.act_layers,
                dropout=cfg.act_dropout,
                act=self.act,
                **layer_kwargs,
            )

        self.in_act_net = make_action_net()
        self.out_act_net = make_action_net()

        # --- temperature --------------------------------------------------
        if cfg.learn_temp:
            if cfg.temp_gnn_type.lower() == "mlp":
                self.temp_model = TempMLP(env_dim, tau0=cfg.temp_tau0)
            else:
                self.temp_model = TempSoftPlus(
                    env_dim,
                    tau0=cfg.temp_tau0,
                    gnn_type=cfg.temp_gnn_type,
                    **layer_kwargs,
                )
        else:
            self.temp_model = None

        # --- decoder --------------------------------------------------------
        dec: List[nn.Module] = []
        for _ in range(cfg.dec_layers - 1):
            dec += [
                nn.Linear(env_dim, env_dim),
                nn.Dropout(cfg.env_dropout),
                act_module(),
            ]
        dec.append(nn.Linear(env_dim, out_dim))
        self.decoder = dec[0] if len(dec) == 1 else nn.Sequential(*dec)

    @staticmethod
    def _make_edge_encoder(
        gnn_type: str,
        emb_dim: int,
        edge_dim: Optional[int],
        edge_encoder: Optional[Callable[[int], nn.Module]],
    ) -> Optional[nn.Module]:
        if gnn_type in _NO_EDGE_ATTR:
            return None
        if edge_encoder is not None:
            return edge_encoder(emb_dim)
        if edge_dim is not None:
            return nn.Linear(edge_dim, emb_dim)
        return None

    def reset_parameters(self):
        """Re-initialise all learnable parameters."""
        for module in self.modules():
            if module is not self and hasattr(module, "reset_parameters"):
                module.reset_parameters()
        for module in self.modules():
            eps = getattr(module, "eps", None)
            if isinstance(eps, nn.Parameter):
                nn.init.zeros_(eps)

    # ------------------------------------------------------------------
    def encode_nodes(
        self, x: Tensor, edge_index: Tensor, batch: Optional[Tensor] = None, **kwargs
    ) -> Tensor:
        """Map raw node features to the environment dimension."""
        if self.encoder is None:
            h = self.lin_x(x)
        else:
            enc = self.encoder(x, edge_index=edge_index, batch=batch, **kwargs)
            if self.encoder_replaces_features:
                return self.encoder_proj(enc)
            h = torch.cat((self.lin_x(x.float()), enc), dim=-1)
        return self.act(self.dropout(h))

    def _sample_actions(self, logits: Tensor, temp: Union[float, Tensor]) -> Tensor:
        if self.config.deterministic_eval and not self.training:
            return F.one_hot(logits.argmax(dim=-1), num_classes=2).to(logits.dtype)
        return F.gumbel_softmax(logits, tau=temp, hard=True)

    @staticmethod
    def create_edge_weight(
        edge_index: Tensor, keep_in_prob: Tensor, keep_out_prob: Tensor
    ) -> Tensor:
        """An edge u -> v is kept iff u broadcasts and v listens."""
        u, v = edge_index
        return keep_in_prob[v] * keep_out_prob[u]

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
        return_edge_weights: bool = False,
        **encoder_kwargs,
    ) -> Union[Tensor, Tuple[Tensor, List[Tensor]]]:
        """Run the model.

        Args:
            x: Node features ``[num_nodes, in_dim]``.
            edge_index: Edges ``[2, num_edges]`` (source, target).
            edge_attr: Optional edge features; needs ``edge_dim`` or
                ``edge_encoder`` to be set at construction.
            batch: Graph assignment per node, used for pooling.
            return_edge_weights: Also return the sampled 0/1 edge weights of
                every layer (a list of ``[num_edges]`` tensors).
            **encoder_kwargs: Precomputed inputs for the node encoder, e.g.
                ``eigvals``/``eigvecs`` or ``rw_landings``.

        Returns:
            ``[num_nodes, out_dim]`` for ``pool="none"``, otherwise
            ``[num_graphs, out_dim]``.
        """
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)
        env_edge_emb = act_edge_emb = None
        if edge_attr is not None:
            if self.env_edge_encoder is not None:
                env_edge_emb = self.env_edge_encoder(edge_attr)
            if self.act_edge_encoder is not None:
                act_edge_emb = self.act_edge_encoder(edge_attr)

        x = self.encode_nodes(x, edge_index, batch=batch, **encoder_kwargs)

        edge_weights: List[Tensor] = []
        for env_layer in self.env_net:
            x = self.hidden_layer_norm(x)

            # Actions
            in_logits = self.in_act_net(x, edge_index, env_edge_emb, act_edge_emb)
            out_logits = self.out_act_net(x, edge_index, env_edge_emb, act_edge_emb)
            if self.temp_model is not None:
                temp = self.temp_model(x, edge_index, edge_attr=env_edge_emb)
            else:
                temp = self.config.temp_init
            in_probs = self._sample_actions(in_logits, temp)
            out_probs = self._sample_actions(out_logits, temp)
            edge_weight = self.create_edge_weight(
                edge_index, keep_in_prob=in_probs[:, 0], keep_out_prob=out_probs[:, 0]
            )
            if return_edge_weights:
                edge_weights.append(edge_weight)

            # Environment
            out = env_layer(
                x, edge_index, edge_attr=env_edge_emb, edge_weight=edge_weight
            )
            out = self.act(self.dropout(out))
            x = x + out if self.config.skip else out

        x = self.hidden_layer_norm(x)
        if self.config.pool == "mean":
            x = global_mean_pool(x, batch)
        elif self.config.pool == "sum":
            x = global_add_pool(x, batch)
        x = self.decoder(x)

        if return_edge_weights:
            return x, edge_weights
        return x
