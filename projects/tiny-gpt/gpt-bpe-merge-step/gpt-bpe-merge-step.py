def merge_most_frequent(ids: list, new_id: int) -> tuple:
    """
    Returns (pair, new_ids): the most frequent neighbouring pair and the list with it merged.
    """
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1

    best = max(counts, key=counts.get)

    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1

    return best, new_ids
    pass
