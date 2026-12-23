"""Episode-local action features from the executed route and the current belief."""

import numpy as np
from scipy.sparse.csgraph import dijkstra

from parameter import TRAJECTORY_ANGLE_THRESHOLD, TRAJECTORY_MATCH_RADIUS, TRAJECTORY_SAMPLING_INTERVAL


def _line_free(start, end, belief):
    """Check short connectors in batches, including both endpoints, in (x, y) order."""
    free = np.empty(len(start), dtype=bool)
    height, width = belief.shape
    for left in range(0, len(start), 1024):
        sl = slice(left, left + 1024)
        a, b = start[sl], end[sl]
        diff = b - a
        n = np.maximum(1, np.ceil(2 * np.abs(diff).max(axis=1)).astype(int))
        j = np.arange(n.max() + 1)[None, :]
        pts = a[:, None, :] + j[..., None] * (diff / n[:, None])[:, None, :]
        pts = np.where((j >= n[:, None])[..., None], b[:, None, :], pts)
        ix, iy = np.rint(pts).astype(np.intp).transpose(2, 0, 1)
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        cells = belief[iy.clip(0, height - 1), ix.clip(0, width - 1)]
        free[sl] = np.all(valid & (cells == 255), axis=1)
    return free


def path_repetition(history, ends, belief, radius=TRAJECTORY_MATCH_RADIUS,
                    spacing=TRAJECTORY_SAMPLING_INTERVAL, angle=TRAJECTORY_ANGLE_THRESHOLD):
    """Compute R in candidate order using the geometry from ariadne_path_batch.path_stats_batch."""
    if radius <= 0 or spacing <= 0 or not 0 <= angle < 90:
        raise ValueError('Invalid radius, spacing or angle')
    h = np.asarray(history, dtype=float).reshape(-1, 2)
    ends = np.asarray(ends, dtype=float).reshape(-1, 2)
    k = len(ends)
    if len(h) < 2 or not k:
        return np.zeros(k)
    origin = h[-1]
    d = ends - origin
    lengths = np.linalg.norm(d, axis=1)

    # Reject distant segments and merge identical directed traversals before projecting.
    lo = np.minimum(origin, ends.min(axis=0)) - radius
    hi = np.maximum(origin, ends.max(axis=0)) + radius
    near = ((np.minimum(h[:-1], h[1:]) <= hi) &
            (np.maximum(h[:-1], h[1:]) >= lo)).all(axis=1)
    if not near.any():
        return np.zeros(k)
    seg = np.column_stack((h[:-1][near], h[1:][near]))
    seg, mult = np.unique(seg, axis=0, return_counts=True)
    a = seg[:, :2]
    v = seg[:, 2:] - a
    norms = np.linalg.norm(v, axis=1)
    aligned = np.abs(d @ v.T) >= np.cos(np.deg2rad(angle)) * norms[None, :] * lengths[:, None]
    aligned &= (norms > 1e-8)[None, :] & (lengths >= 1e-8)[:, None]
    if not aligned.any():
        return np.zeros(k)

    # Midpoints for all candidates. Each sample keeps its owner's original row.
    m = np.maximum(1, np.ceil(lengths / spacing).astype(int))
    owner = np.repeat(np.arange(k), m)
    u = np.arange(len(owner)) - (m.cumsum() - m)[owner] + 0.5
    x = origin + u[:, None] * d[owner] / m[owner, None]
    i, j = np.nonzero(aligned[owner])
    t = np.sum((x[i] - a[j]) * v[j], axis=1) / np.sum(v * v, axis=1)[j]
    q = a[j] + t[:, None] * v[j]
    d2 = np.sum((x[i] - q) ** 2, axis=1)
    ok = (t >= 0) & (t < 1) & (d2 < radius ** 2)
    if not ok.any():
        return np.zeros(k)
    i, j, q, d2 = i[ok], j[ok], q[ok], d2[ok]
    keep = _line_free(x[i], q, belief)
    weights = (1 - d2[keep] / radius ** 2) * mult[j[keep]]
    count = np.bincount(i[keep], weights=weights, minlength=len(x))
    return np.bincount(owner, weights=1 - 1 / np.sqrt(1 + count), minlength=k) / m


def frontier_progress(adjacency, utility, current, neighbors, epsilon=1e-6):
    """Return P and a per-action flag for a common reachable positive-utility goal."""
    targets = np.asarray(utility).reshape(-1) > 0
    targets[current] = False
    if not targets.any() or not len(neighbors):
        return np.zeros(len(neighbors)), np.zeros(len(neighbors), dtype=bool)

    sources = np.concatenate(([current], neighbors))
    distances = dijkstra(adjacency, directed=True, indices=sources)[:, targets]
    comparable = np.isfinite(distances[0]) & np.isfinite(distances[1:])
    # Never subtract two infinite distances. Zero is the lower bound on progress.
    gains = np.zeros_like(distances[1:])
    np.subtract(distances[0], distances[1:], out=gains, where=comparable)
    lengths = adjacency.getrow(current).toarray()[0, neighbors]
    progress = np.clip(gains.max(axis=1) / (lengths + epsilon), 0, 1)
    return progress, comparable.any(axis=1)
