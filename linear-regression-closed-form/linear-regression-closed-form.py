import numpy as np

def linear_regression_closed_form(X: list, y: list) -> list:
    """
    Returns the optimal weight vector as a list.
    """
    # Write code here
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    Xt = X.T
    w = np.linalg.inv(Xt @ X) @ (Xt @ y)

    return w.tolist()
    pass