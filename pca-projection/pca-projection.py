import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """
    # Write code here
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    Xc = X - np.mean(X, axis=0)
    C = Xc.T @ Xc / (n - 1)
    eigvals, eigvecs = np.linalg.eigh(C)
    order = np.argsort(eigvals)[::-1]
    W = eigvecs[:, order[:k]]

    for j in range(W.shape[1]):
        i = np.argmax(np.abs(W[:, j]))
        if W[i, j] < 0:
            W[:, j] = -W[:, j]

    return (Xc @ W).tolist()
    pass