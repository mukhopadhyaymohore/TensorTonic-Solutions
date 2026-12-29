import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape

    w = np.zeros(d)
    b = 0.0

    for _ in range(steps):
        p = _sigmoid(X @ w + b)
        err = p - y

        grad_w = X.T @ err / n
        grad_b = np.mean(err)

        w = w - lr * grad_w
        b = b - lr * grad_b

    return w, float(b)
    pass