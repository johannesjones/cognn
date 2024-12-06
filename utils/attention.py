import torch
import torch.nn.functional as F
import math
from typing import Optional, Tuple


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot product attention.

    Args:
        query: Query tensor [B, H, N, D]
        key: Key tensor [B, H, N, D]
        value: Value tensor [B, H, N, D]
        mask: Optional attention mask [B, H, N, N]
        dropout: Dropout probability

    Returns:
        Tuple of (attended values, attention weights)
    """
    d_k = query.size(-1)

    # Compute attention scores
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # Apply mask if provided
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # Compute attention weights
    attention_weights = F.softmax(scores, dim=-1)

    if dropout > 0:
        attention_weights = F.dropout(attention_weights, p=dropout)

    # Apply attention to values
    return torch.matmul(attention_weights, value), attention_weights
