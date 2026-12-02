import math
import torch


def multi_head_causal_attention(x: torch.Tensor, w_qkv: torch.Tensor, b_qkv: torch.Tensor,
                                w_proj: torch.Tensor, b_proj: torch.Tensor, heads: int) -> torch.Tensor:
    """
    Returns a (B, T, D) tensor: causal self-attention with several heads, merged and projected.
    """
    B, T, D = x.shape
    h = D // heads

    qkv = x @ w_qkv + b_qkv

    q, k, v = qkv.split(D, dim=-1)

    def split_heads(t):
        return t.view(B, T, heads, h).transpose(1, 2)

    q, k, v = split_heads(q), split_heads(k), split_heads(v)

    scores = q @ k.transpose(-2, -1) / math.sqrt(h)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    out = weights @ v

    merged = out.transpose(1, 2).contiguous().view(B, T, D)

    return merged @ w_proj + b_proj
    pass
