import numpy as np

def k_means_assignment(points: list, centroids: list) -> list:
    """
    Returns the nearest-centroid index for every point.
    """
    # Write code here
    P = np.asarray(points, dtype=float)
    C = np.asarray(centroids, dtype=float)

    best_dist = np.full(len(P), np.inf)
    best_idx = np.zeros(len(P), dtype=int)

    for j in range(len(C)):
        dist = np.sum((P - C[j]) ** 2, axis=1)
        closer = dist < best_dist          # strictly smaller only
        best_dist[closer] = dist[closer]
        best_idx[closer] = j

    return best_idx.tolist()
    pass