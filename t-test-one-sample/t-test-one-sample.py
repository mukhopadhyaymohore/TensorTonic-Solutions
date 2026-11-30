import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    n = x.size

    if np.all(x == x[0]):
        mean = float(x[0])
        if mean == mu0:
            return 0.0
        return float("inf") if mean > mu0 else float("-inf")

    mean = np.mean(x)
    centered = x - mean
    s = np.sqrt(np.sum(centered ** 2) / (n - 1))

    return float((mean - mu0) / (s / np.sqrt(n)))
    pass