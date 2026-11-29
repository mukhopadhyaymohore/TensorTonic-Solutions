import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    centered = X - np.mean(X, axis=0)
    cov = centered.T @ centered / (n - 1)
    std = np.sqrt(np.diag(cov))

    with np.errstate(divide="ignore", invalid="ignore"):
        return cov / np.outer(std, std)
    pass