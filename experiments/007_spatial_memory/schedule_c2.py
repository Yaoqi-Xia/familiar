"""Fixed, replayable sample sequences for the three 007-C2 comparisons."""

import numpy as np


def mixed_plan(kinds, original, seed, cycles):
    """Redistribute the exact 007-C multiset across 12 epochs, stratified by motion."""
    if len(kinds) != 512 or original.shape != (12, 512):
        raise ValueError("Expected the twelve original 007-C passes")
    rng = np.random.default_rng([seed, 2201])
    source = original.ravel()
    labels = np.asarray(kinds)[source]
    plans = []
    for _ in range(cycles):
        # Concatenate shuffled strata before dealing them round-robin. Each
        # epoch has 512 draws and counts per kind differ by at most one.
        shuffled = np.concatenate([rng.permutation(source[labels == k]) for k in sorted(set(kinds))])
        cycle = np.stack([rng.permutation(shuffled[i::12]) for i in range(12)])
        if not np.array_equal(np.sort(cycle.ravel()), np.sort(source)):
            raise RuntimeError("The 007-C per-clip budget changed")
        plans.append(cycle)
    return np.concatenate(plans)


def balanced_plan(kinds, seed):
    """Each four passes cover 2,048 clips once, with a 4 + 2 + 2 motion mix per update."""
    labels = np.asarray(kinds)
    groups = [np.flatnonzero(~np.isin(labels, ("occlusion", "out_of_view"))),
              np.flatnonzero(labels == "occlusion"), np.flatnonzero(labels == "out_of_view")]
    if list(map(len, groups)) != [1024, 512, 512]:
        raise ValueError("Unexpected C2-C motion counts")
    rng = np.random.default_rng([seed, 2202])
    plans = []
    for _ in range(12):
        rows = np.concatenate([rng.permutation(g).reshape(256, -1) for g in groups], axis=1)
        plans.append(rng.permuted(rows, axis=1).reshape(4, 512))
    return np.concatenate(plans)
