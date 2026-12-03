import numpy as np

def kfold_split(N: int, k: int, shuffle: bool = True, seed: int = 0) -> list:
    """
    Returns a list of dictionaries with train_idx and val_idx.
    """
    # Write code here
    indices = np.arange(N)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    fold_sizes = np.full(k, N // k, dtype=int)
    fold_sizes[: N % k] += 1

    splits = []
    start = 0
    for size in fold_sizes:
        val_idx = indices[start:start + size]
        train_idx = np.concatenate((indices[:start], indices[start + size:]))
        splits.append({"train_idx": train_idx, "val_idx": val_idx})
        start += size

    return splits
    pass