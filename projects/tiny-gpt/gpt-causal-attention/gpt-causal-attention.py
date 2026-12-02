import math
import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple:
    """
    Returns (output, weights) where each position attends only to itself and earlier positions.
    """
    T, d = q.shape[-2], q.shape[-1]

    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)

    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=q.device), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    output = torch.matmul(weights, v)

    return output, weights
    pass
