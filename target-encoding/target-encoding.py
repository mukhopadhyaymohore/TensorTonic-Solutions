def target_encoding(categories: list, targets: list) -> list:
    """
    Returns each category replaced by its mean target.
    """
    # Write code here
    sums = {}
    counts = {}

    for c, t in zip(categories, targets):
        sums[c] = sums.get(c, 0.0) + t
        counts[c] = counts.get(c, 0) + 1

    means = {c: sums[c] / counts[c] for c in sums}
    return [float(means[c]) for c in categories]
    pass