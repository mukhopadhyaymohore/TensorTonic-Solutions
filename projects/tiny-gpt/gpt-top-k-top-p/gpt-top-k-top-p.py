import torch


def filter_logits(logits: torch.Tensor, temperature: float, top_k: int, top_p: float) -> torch.Tensor:
    """
    Returns next-token probabilities after temperature, top-k and top-p, renormalized to sum to 1.
    """
    V = logits.shape[-1]

    x = logits.float() / temperature

    if 0 < top_k < V:
        kth = torch.topk(x, top_k, dim=-1).values[..., -1:]
        x = x.masked_fill(x < kth, float("-inf"))

    probs = torch.softmax(x, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True, stable=True)

        cum = torch.cumsum(sorted_probs, dim=-1)
        above = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1)
        keep_sorted = above < top_p
        keep = torch.zeros_like(keep_sorted).scatter(-1, sorted_idx, keep_sorted)
        probs = probs * keep

    probs = probs / probs.sum(dim=-1, keepdim=True)
    return probs.to(torch.float32)
    pass