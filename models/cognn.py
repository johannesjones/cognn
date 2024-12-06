import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Union, Optional, Dict, Any, Literal

from models.layers import get_gnn_layer
from encoders import get_encoder
from utils.transform import add_self_loops


@dataclass
class CoGNNConfig:
    """Configuration for CoGNN."""

    env_layers: int = 3
    env_hidden_dim: int = 128
    env_dropout: float = 0.2
    act_layers: int = 2
    act_hidden_dim: int = 64
    act_dropout: float = 0.2
    learn_temp: bool = True
    temp_init: float = 1.0
    temp_tau0: float = 0.5
    layer_norm: bool = False
    skip: bool = False
    attention_heads: int = 4  # For GAT
    use_edge_features: bool = False
    # Graph structure options
    add_self_loops: bool = True
    force_undirected: bool = True
    # Attention options
    attention_dropout: float = 0.1
    use_scaled_attention: bool = True


class CoGNN(nn.Module):
    """Enhanced Cooperative Graph Neural Network."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        gnn_type: Union[str, Dict[str, str]] = "gcn",
        encoder: Optional[Union[str, Dict[str, Any], nn.Module]] = None,
        config: Optional[Union[Dict[str, Any], CoGNNConfig]] = None,
    ):
        super().__init__()
        # Process config
        self.config = (
            config
            if isinstance(config, CoGNNConfig)
            else CoGNNConfig(**config) if config else CoGNNConfig()
        )
        self.add_self_loops = True
        self.force_undirected = True

        # Process GNN type
        if isinstance(gnn_type, str):
            self.env_type = self.act_type = gnn_type
        else:
            self.env_type = gnn_type.get("env_net", "gcn")
            self.act_type = gnn_type.get("action_net", "gin")

        # Setup encoder
        if isinstance(encoder, str):
            self.encoder = get_encoder(encoder)
        elif isinstance(encoder, dict):
            self.encoder = get_encoder(**encoder)
        else:
            self.encoder = encoder

        self.use_encoder = self.encoder is not None
        self.in_dim = in_dim + (self.encoder.output_dim if self.use_encoder else 0)

        # Initialize networks
        self._build_networks(self.in_dim, out_dim)

        # Initialize temperature model
        if self.config.learn_temp:
            self.temp_model = nn.Sequential(
                nn.Linear(self.config.env_hidden_dim, self.config.act_hidden_dim),
                nn.ReLU(),
                nn.Linear(self.config.act_hidden_dim, 1),
                nn.Softplus(),
            )

        # Layer normalization
        if self.config.layer_norm:
            self.layer_norm = nn.LayerNorm(self.config.env_hidden_dim)
        else:
            self.layer_norm = nn.Identity()

    def _build_networks(self, in_dim: int, out_dim: int):
        """Build environment and action networks."""
        # Environment network
        env_dims = (
            [in_dim]
            + [self.config.env_hidden_dim] * (self.config.env_layers - 1)
            + [out_dim]
        )
        self.env_net = nn.ModuleList(
            [
                get_gnn_layer(
                    self.env_type,
                    in_channels=env_dims[i],
                    out_channels=env_dims[i + 1],
                    heads=(
                        self.config.attention_heads if self.env_type == "gat" else None
                    ),
                )
                for i in range(len(env_dims) - 1)
            ]
        )

        # Action networks
        act_dims = (
            [self.config.env_hidden_dim]
            + [self.config.act_hidden_dim] * (self.config.act_layers - 1)
            + [4]
        )
        self.in_act_net = nn.ModuleList(
            [
                get_gnn_layer(
                    self.act_type,
                    in_channels=act_dims[i],
                    out_channels=act_dims[i + 1],
                    heads=(
                        self.config.attention_heads if self.act_type == "gat" else None
                    ),
                )
                for i in range(len(act_dims) - 1)
            ]
        )
        self.out_act_net = nn.ModuleList(
            [
                get_gnn_layer(
                    self.act_type,
                    in_channels=act_dims[i],
                    out_channels=act_dims[i + 1],
                    heads=(
                        self.config.attention_heads if self.act_type == "gat" else None
                    ),
                )
                for i in range(len(act_dims) - 1)
            ]
        )

    def _get_temperature(self, x: torch.Tensor) -> torch.Tensor:
        """Get temperature value."""
        if self.config.learn_temp:
            return self.temp_model(x) + self.config.temp_tau0
        return torch.full_like(x[:, 0:1], self.config.temp_init)

    def _apply_network(
        self,
        net: nn.ModuleList,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        edge_weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply GNN layers with proper activation and dropout."""
        for i, layer in enumerate(net):
            x = layer(x, edge_index, edge_attr=edge_attr, edge_weight=edge_weight)
            if i < len(net) - 1:  # No activation on final layer
                x = F.relu(x)
                x = F.dropout(x, p=self.config.env_dropout, training=self.training)
        return x

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """Forward pass of CoGNN."""
        # Preprocess graph structure
        if self.add_self_loops:
            # Create temporary Data object for transformation
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            data = add_self_loops(
                data, fill_value=1.0, force_undirected=self.force_undirected
            )
            x = data.x
            edge_index = data.edge_index
            edge_attr = data.edge_attr
        # Initial encoding
        if self.encoder is not None:
            encoded = self.encoder(x, edge_index=edge_index, edge_attr=edge_attr)
            x = (
                torch.cat([x, encoded], dim=-1)
                if self.config.use_edge_features
                else encoded
            )

        attentions = [] if return_attention else None

        # Main CoGNN processing
        for _ in range(self.config.env_layers):
            # Layer normalization
            x = self.layer_norm(x)

            # Get actions
            in_logits = self._apply_network(self.in_act_net, x, edge_index, edge_attr)
            out_logits = self._apply_network(self.out_act_net, x, edge_index, edge_attr)

            # Apply Gumbel-softmax
            temp = self._get_temperature(x)
            in_probs = F.gumbel_softmax(in_logits, tau=temp, hard=True)
            out_probs = F.gumbel_softmax(out_logits, tau=temp, hard=True)

            # Create edge weights
            edge_weight = self._create_edge_weights(
                edge_index, in_probs[:, 0], out_probs[:, 0]
            )

            if return_attention:
                attentions.append(edge_weight)

            # Apply environment network
            out = self._apply_network(
                self.env_net, x, edge_index, edge_attr, edge_weight
            )

            # Skip connection if enabled
            x = x + out if self.config.skip else out

        if return_attention:
            return {"embeddings": x, "attention_weights": attentions}
        return x

    def _create_edge_weights(
        self, edge_index: torch.Tensor, in_probs: torch.Tensor, out_probs: torch.Tensor
    ) -> torch.Tensor:
        """Create edge weights from action probabilities."""
        src, dst = edge_index
        return in_probs[dst] * out_probs[src]
