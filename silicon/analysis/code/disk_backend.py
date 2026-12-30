"""Disk nerve through dimension two. Persistence is over the field of two elements."""
from itertools import combinations
import numpy as np
from core import common_disks


def disk_nerve(points, radii, marks, box=None):
    """Return H0 and H1 intervals for a filtration by disks, optionally clipped.

    The guard box can exclude a center while retaining part of its disk.
    Pair and triangle feasibility is tested after clipping. A three-clique
    alone does not establish a common intersection.
    """
    x, r, a = (np.asarray(v, dtype=float) for v in (points, radii, marks))
    if x.shape != (len(a), 2) or r.shape != a.shape or a.ndim != 1:
        raise ValueError("Inconsistent geometry and mark shapes")
    if box is not None:
        if np.shape(box) != (4,):
            raise ValueError("Expected (xmin, ymin, xmax, ymax)")
        keep = np.linalg.norm(np.clip(x, box[:2], box[2:]) - x, axis=1) <= r + 1e-9
        x, r, a = x[keep], r[keep], a[keep]
    n = len(a)
    dist2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    pairs = np.argwhere(np.triu(dist2 <= (r[:, None] + r + 1e-9)**2, k=1))
    if box is not None:
        pairs = pairs[common_disks(x[pairs], r[pairs], box)]
    pairs = pairs[np.argsort(a[pairs].max(axis=1), kind="stable")]
    edges = [tuple(map(int, pair)) for pair in pairs]
    times = a[pairs].max(axis=1)
    parent = list(range(n))
    bars = [[], []]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def record(dim, birth, death):
        if birth < death:
            bars[dim].append((birth, death))

    # Elder rule for H0. Edges not merging components create cycles.
    cycles = set()
    neighbors = [set() for _ in range(n)]
    for e, (i, j) in enumerate(edges):
        neighbors[i].add(j)
        u, v = root(i), root(j)
        if u == v:
            cycles.add(e)
            continue
        if a[v] < a[u]:
            u, v = v, u
        record(0, a[v], times[e])
        parent[v] = u
    for i in range(n):
        if root(i) == i:
            record(0, a[i], np.inf)

    # Encode a boundary column by a Python integer. XOR adds columns over F2.
    triangles = [(i, j, k) for i, j in edges for k in neighbors[i] & neighbors[j]]
    pivots = {}
    if triangles:
        tr = np.asarray(triangles)
        tr = tr[common_disks(x[tr], r[tr], box)]
        index = {edge: e for e, edge in enumerate(edges)}
        for f in tr[np.argsort(a[tr].max(axis=1), kind="stable")]:
            column = sum(1 << index[pair] for pair in combinations(f, 2))
            while column:
                e = column.bit_length() - 1
                if e not in pivots:
                    if e not in cycles:
                        raise ArithmeticError("Triangle pivot did not create a cycle")
                    record(1, times[e], max(a[f]))
                    pivots[e] = column
                    break
                column ^= pivots[e]
    for e in sorted(cycles - pivots.keys()):
        record(1, times[e], np.inf)
    return [np.asarray(d, dtype=float).reshape(-1, 2) for d in bars]
