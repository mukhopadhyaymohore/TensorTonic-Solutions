def count_parameters(vocab_size: int, block_size: int, n_layer: int, n_embd: int, tie_weights: bool) -> dict:
    """
    Returns the number of learned numbers in each part of a GPT-2 style model, plus the total.
    """
    V, T, L, d = vocab_size, block_size, n_layer, n_embd

    def linear(m, n):
        return m * n + n

    token_embedding = V * d
    position_embedding = T * d

    attention = L * (linear(d, 3 * d) + linear(d, d))

    mlp = L * (linear(d, 4 * d) + linear(4 * d, d))

    layer_norm = (2 * L + 1) * 2 * d

    lm_head = 0 if tie_weights else d * V

    total = (token_embedding + position_embedding + attention
             + mlp + layer_norm + lm_head)

    return {
        "token_embedding": token_embedding,
        "position_embedding": position_embedding,
        "attention": attention,
        "mlp": mlp,
        "layer_norm": layer_norm,
        "lm_head": lm_head,
        "total": total,
    }
    pass
