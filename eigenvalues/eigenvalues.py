import numpy as np

def calculate_eigenvalues(matrix: list) -> np.ndarray:
    """
    Returns a sorted NumPy array of real eigenvalues.
    """
    # Write code here
    A = np.asarray(matrix, dtype=float)
    vals = np.linalg.eigvals(A)
    return np.sort(vals.real).astype(float)
    pass