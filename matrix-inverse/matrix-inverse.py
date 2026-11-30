import numpy as np

def matrix_inverse(A: list) -> np.ndarray | None:
    """
    Returns the inverse as a NumPy array, or None.
    """
    # Write code here
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    aug = np.concatenate((A, np.eye(n)), axis=1)

    for col in range(n):
        pivot_row = col + np.argmax(np.abs(aug[col:, col]))
        if abs(aug[pivot_row, col]) < 1e-12:
            return None

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        aug[col] = aug[col] / aug[col, col]

        for r in range(n):
            if r != col:
                aug[r] = aug[r] - aug[r, col] * aug[col]

    return aug[:, n:]
    pass