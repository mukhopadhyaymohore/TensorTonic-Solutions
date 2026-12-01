import torch


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Returns the mean cross-entropy over every position whose target is not -1.
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    mask = targets != -1
    safe_targets = targets.clamp(min=0)
    target_log_probs = log_probs.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    loss = -(target_log_probs * mask).sum() / mask.sum()
    return float(loss)
    pass
