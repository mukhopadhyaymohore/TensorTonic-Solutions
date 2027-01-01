import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y = np.asarray(y)
    if y.size == 0:
        return 0.0

    _, counts = np.unique(y, return_counts=True)
    p = counts / y.size

    # p > 0 always holds here, since unique only reports classes that occur
    return float(-np.sum(p * np.log2(p)) + 0.0)
    pass