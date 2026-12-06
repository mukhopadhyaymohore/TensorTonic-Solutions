import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    arr = np.asarray(x, dtype=float)

    e = np.exp(-np.abs(arr))
    result = np.where(arr >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    if result.ndim == 0:
        return float(result)
    return result
    pass