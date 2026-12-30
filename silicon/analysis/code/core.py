"""Auditable monotone image/Boolean analysis; all lengths are montage pixels.

Fixed-count models are obtained by rejection of WHOLE configurations. There
is no thinning to N, superposition until N, or uniform top-up. GUDHI's fast
2-D implementation is checked against CubicalComplex over F_2 by tests.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
try:
    import gudhi
except ImportError:
    gudhi = None  # Only the GUDHI reference routines need this module.

try:
    from gudhi._pers_cub_low_dim_ext import _persistence_on_rectangle_from_top_cells
except ImportError:
    _persistence_on_rectangle_from_top_cells = None

T = 1.5
PAIRS = np.array([[0.2, 0.6], [0.6, 1.0], [1.0, 1.4]])
MODELS = ["CSR", "Thomas", "Matern_cluster", "Matern_II", "Perturbed_lattice"]


def rank_marks(x):
    """Empirical CDF: equal grayscale values enter simultaneously."""
    x = np.asarray(x)
    return T * rankdata(x.ravel(), method="max").reshape(x.shape) / x.size


def diagrams(F, reference=False):
    F = np.ascontiguousarray(F, dtype=float)
    if (
        _persistence_on_rectangle_from_top_cells is not None
        and not reference
        and min(F.shape) > 2
    ):
        ds = _persistence_on_rectangle_from_top_cells(F, 0.0)
    else:
        cc = gudhi.CubicalComplex(top_dimensional_cells=F)
        cc.compute_persistence(homology_coeff_field=2)
        ds = [cc.persistence_intervals_in_dimension(p) for p in [0, 1]]
    return [
        d[np.isfinite(d[:, 0]) & (d[:, 0] <= T) & (d[:, 1] > d[:, 0])].copy()
        for d in ds
    ]


def bar_count(d, b, u, finite=False):
    if not len(d):
        return np.zeros(
            np.broadcast_arrays(np.atleast_1d(b), np.atleast_1d(u))[0].shape, dtype=int
        )
    z = (d[:, 0, None] <= np.atleast_1d(b)) & (d[:, 1, None] > np.atleast_1d(u))
    if finite:
        z &= d[:, 1, None] <= T
    return z.sum(0)


def summaries(F, grid):
    return summary_diagrams(diagrams(F), grid)


def summary_diagrams(ds, grid):
    y = []
    for finite in [False, True]:
        for d in ds:
            y.extend(bar_count(d, PAIRS[:, 0], PAIRS[:, 1], finite))
    for d in ds:
        y.extend(bar_count(d, grid, grid))
    return np.asarray(y, dtype=np.int32)


def columns(grid):
    return (
        [f"P{p}_{j}" for p in [0, 1] for j in range(3)]
        + [f"F{p}_{j}" for p in [0, 1] for j in range(3)]
        + [f"B{p}_{j}" for p in [0, 1] for j in range(len(grid))]
    )


def raster(points, radii, arrivals, width, height, cell=2):
    """Centre-sampled closed squares; uncovered squares NEVER arrive."""
    h, w = int(height // cell), int(width // cell)
    F = np.full((h, w), np.inf)
    for (x, y), r, a in zip(points, radii, arrivals):
        x0 = max(0, int(math.floor((x - r) / cell)))
        x1 = min(w, int(math.ceil((x + r) / cell)))
        y0 = max(0, int(math.floor((y - r) / cell)))
        y1 = min(h, int(math.ceil((y + r) / cell)))
        if x0 >= x1 or y0 >= y1:
            continue
        xx = (np.arange(x0, x1) + 0.5) * cell
        yy = (np.arange(y0, y1) + 0.5) * cell
        mask = (xx[None, :] - x) ** 2 + (yy[:, None] - y) ** 2 <= r * r
        view = F[y0:y1, x0:x1]
        view[mask] = np.minimum(view[mask], a)
    return F


def _uniform(rng, n, bounds):
    return rng.uniform(bounds[:2], bounds[2:], size=(n, 2))


def inside(p, w, h):
    return (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)


def unconditioned(model, n, w, h, rng, strength=1.0):
    """Stationary generators restricted to W; N/A is a prescribed intensity.

    Thomas uses an 8-sigma parent buffer (explicit negligible truncation).
    Matérn cluster and Matérn II buffers are exact. Lattice jitter is bounded
    uniform-disc, hence its finite buffer is exact; orientation is random.
    """
    lam = n / (w * h)
    ell = 1 / math.sqrt(lam)
    if model == "CSR":
        return _uniform(rng, rng.poisson(n), [0, 0, w, h])
    if model in ["Thomas", "Matern_cluster"]:
        mu = 4.0
        scale = (0.35 if model == "Thomas" else 0.7) * ell * strength
        b = 8 * scale if model == "Thomas" else scale
        parents = _uniform(
            rng,
            rng.poisson(lam / mu * (w + 2 * b) * (h + 2 * b)),
            [-b, -b, w + b, h + b],
        )
        k = rng.poisson(mu, len(parents))
        p = np.repeat(parents, k, axis=0)
        if model == "Thomas":
            p += rng.normal(0, scale, p.shape)
        else:
            theta = rng.uniform(0, 2 * np.pi, len(p))
            rad = scale * np.sqrt(rng.random(len(p)))
            p += np.c_[rad * np.cos(theta), rad * np.sin(theta)]
        return p[inside(p, w, h)]
    if model == "Matern_II":
        hard = 0.35 * ell * strength
        v = np.pi * hard**2
        if lam * v >= 1:
            raise ValueError("Infeasible Matern II target intensity")
        parent_lam = -np.log1p(-lam * v) / v
        p = _uniform(
            rng,
            rng.poisson(parent_lam * (w + 2 * hard) * (h + 2 * hard)),
            [-hard, -hard, w + hard, h + hard],
        )
        marks = rng.random(len(p))
        keep = np.ones(len(p), bool)
        pairs = cKDTree(p).query_pairs(hard, output_type="ndarray")
        if len(pairs):
            losers = np.where(
                marks[pairs[:, 0]] > marks[pairs[:, 1]], pairs[:, 0], pairs[:, 1]
            )
            keep[losers] = False
        return p[keep & inside(p, w, h)]
    if model == "Perturbed_lattice":
        jitter = 0.2 * ell * strength
        angle = rng.uniform(0, np.pi / 2)
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s], [s, c]])
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) @ rot
        lo = np.floor((corners.min(0) - jitter) / ell).astype(int) - 1
        hi = np.ceil((corners.max(0) + jitter) / ell).astype(int) + 1
        xx, yy = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1))
        p = (np.c_[xx.ravel(), yy.ravel()] * ell + rng.uniform(0, ell, 2)) @ rot.T
        theta = rng.uniform(0, 2 * np.pi, len(p))
        rad = jitter * np.sqrt(rng.random(len(p)))
        p += np.c_[rad * np.cos(theta), rad * np.sin(theta)]
        return p[inside(p, w, h)]
    raise ValueError(model)


def simulate(model, n, w, h, rng, strength=1.0):
    if model == "CSR":
        return _uniform(rng, n, [0, 0, w, h]), 1
    for attempt in range(1, 100001):
        p = unconditioned(model, n, w, h, rng, strength)
        if len(p) == n:
            return p, attempt
    raise RuntimeError("Count conditioning failed; no fallback is allowed")


def circle_intersections(a, ra, b, rb):
    v = b - a
    dist = np.linalg.norm(v)
    if dist == 0 or dist > ra + rb or dist < abs(ra - rb):
        return []
    along = (dist * dist + ra * ra - rb * rb) / (2 * dist)
    perp = math.sqrt(max(0, ra * ra - along * along))
    u = v / dist
    m = a + along * u
    dv = perp * np.array([-u[1], u[0]])
    return [m + dv, m - dv]


def disk_nerve_reference(points, radii, arrivals):
    """Exact (floating point) disk nerve through dimension 2, enough for H0,H1.

    All centres must be in the rectangle. Projecting any intersection point
    onto that rectangle cannot increase distance to a centre in it; therefore
    clipping these grains to W does not change their nerve.
    """
    from itertools import combinations

    st = gudhi.SimplexTree()
    n = len(points)
    for i, a in enumerate(arrivals):
        st.insert([i], float(a))
    neighbours = [set() for _ in range(n)]
    for i, j in combinations(range(n), 2):
        if np.linalg.norm(points[i] - points[j]) <= radii[i] + radii[j]:
            st.insert([i, j], float(max(arrivals[i], arrivals[j])))
            neighbours[i].add(j)
            neighbours[j].add(i)
    for i in range(n):
        for j in sorted(x for x in neighbours[i] if x > i):
            for k in sorted(x for x in neighbours[i] & neighbours[j] if x > j):
                ids = [i, j, k]
                ps = points[ids]
                rs = radii[ids]
                candidates = list(ps)
                for a, b in combinations(range(3), 2):
                    candidates.extend(circle_intersections(ps[a], rs[a], ps[b], rs[b]))
                if any(
                    np.all(np.linalg.norm(ps - q, axis=1) <= rs + 1e-10)
                    for q in candidates
                ):
                    st.insert(ids, float(max(arrivals[ids])))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    return [st.persistence_intervals_in_dimension(p) for p in [0, 1]]


def common_disks(ps, rs, box=None):
    """Vectorized feasibility of intersections of two/three closed disks and a box.

    A nonempty intersection contains a disk centre, a circle-circle boundary
    intersection, a box corner or a circle-box-boundary intersection. Tangency
    is retained to tolerance 1e-9 pixels; all candidates are checked against
    every disk and, when supplied, the rectangle.
    """
    from itertools import combinations

    m, k, _ = ps.shape
    if not m:
        return np.zeros(0, bool)
    found = np.zeros(m, bool)

    def accept(q, valid=None):
        ok = np.all(
            np.sum((ps - q[:, None, :]) ** 2, axis=2) <= (rs + 1e-9) ** 2, axis=1
        )
        if valid is not None:
            ok &= valid
        if box is not None:
            ok &= np.all(q >= np.array(box[:2]) - 1e-9, axis=1) & np.all(
                q <= np.array(box[2:]) + 1e-9, axis=1
            )
        return ok

    for j in range(k):
        found |= accept(ps[:, j])
    for i, j in combinations(range(k), 2):
        v = ps[:, j] - ps[:, i]
        d = np.linalg.norm(v, axis=1)
        safe = np.maximum(d, 1e-100)
        along = (d * d + rs[:, i] ** 2 - rs[:, j] ** 2) / (2 * safe)
        height = np.sqrt(np.maximum(0, rs[:, i] ** 2 - along**2))
        u = v / safe[:, None]
        mid = ps[:, i] + along[:, None] * u
        delta = height[:, None] * np.c_[-u[:, 1], u[:, 0]]
        valid = (
            (d > 0)
            & (d <= rs[:, i] + rs[:, j] + 1e-9)
            & (d >= abs(rs[:, i] - rs[:, j]) - 1e-9)
        )
        found |= accept(mid + delta, valid) | accept(mid - delta, valid)
    if box is not None:
        x0, y0, x1, y1 = box
        for q in [[x0, y0], [x0, y1], [x1, y0], [x1, y1]]:
            found |= accept(np.broadcast_to(q, (m, 2)))
        for j in range(k):
            for axis, limit in [(0, x0), (0, x1), (1, y0), (1, y1)]:
                d = limit - ps[:, j, axis]
                valid = abs(d) <= rs[:, j] + 1e-9
                step = np.sqrt(np.maximum(0, rs[:, j] ** 2 - d * d))
                for sign in [-1, 1]:
                    q = ps[:, j].copy()
                    q[:, axis] = limit
                    q[:, 1 - axis] += sign * step
                    found |= accept(q, valid)
    return found


def disk_nerve_gudhi(points, radii, arrivals, box=None):
    points = np.asarray(points)
    radii = np.asarray(radii)
    arrivals = np.asarray(arrivals)
    n = len(points)
    st = gudhi.SimplexTree()
    keep = np.ones(n, bool)
    if box is not None:
        projected = np.clip(points, np.array(box[:2]), np.array(box[2:]))
        keep = np.linalg.norm(projected - points, axis=1) <= radii + 1e-9
    ids = np.where(keep)[0]
    if not len(ids):
        return [np.empty((0, 2)), np.empty((0, 2))]
    st.insert_batch(ids[None, :], arrivals[ids])
    adj = (
        np.sum((points[:, None] - points[None, :]) ** 2, axis=2)
        <= (radii[:, None] + radii[None, :] + 1e-9) ** 2
    )
    adj &= keep[:, None] & keep[None, :]
    np.fill_diagonal(adj, False)
    edges = np.array(np.where(np.triu(adj, 1))).T
    if box is not None and len(edges):
        ok = common_disks(points[edges], radii[edges], box)
        bad = edges[~ok]
        adj[bad[:, 0], bad[:, 1]] = False
        adj[bad[:, 1], bad[:, 0]] = False
        edges = edges[ok]
    if len(edges):
        st.insert_batch(edges.T, arrivals[edges].max(1))
    triples = []
    for i, j in edges:
        ks = np.where(adj[i] & adj[j] & (np.arange(n) > j))[0]
        triples.extend((i, j, k) for k in ks)
    if triples:
        tr = np.asarray(triples)
        ok = common_disks(points[tr], radii[tr], box)
        tr = tr[ok]
        if len(tr):
            st.insert_batch(tr.T, arrivals[tr].max(1))
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    return [st.persistence_intervals_in_dimension(p) for p in [0, 1]]
