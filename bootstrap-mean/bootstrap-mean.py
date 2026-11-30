import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)

    indices = rng.integers(0, x.size, size=(n_bootstrap, x.size))
    means = x[indices].mean(axis=1)

    alpha = (1 - ci) / 2
    lower = np.quantile(means, alpha)
    upper = np.quantile(means, 1 - alpha)

    return {
        "bootstrap_mean": float(np.mean(means)),
        "lower": float(lower),
        "upper": float(upper),
    }
    pass