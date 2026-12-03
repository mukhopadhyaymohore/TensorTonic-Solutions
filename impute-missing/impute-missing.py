import numpy as np

def impute_missing(X: list, strategy: str = "mean") -> np.ndarray:
    """
    Returns a NumPy array with the same shape as X.
    """
    # Write code here
    arr = np.array(X, dtype=float)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr.reshape(-1, 1)

    for j in range(arr.shape[1]):
        col = arr[:, j]
        missing = np.isnan(col)
        observed = col[~missing]

        if observed.size == 0:
            fill = 0.0
        elif strategy == "mean":
            fill = np.mean(observed)
        else:
            fill = np.median(observed)

        col[missing] = fill

    return arr.ravel() if is_1d else arr
    pass