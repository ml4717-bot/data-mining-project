"""Reproducible ordered anchor sets for a single immutable object and sample pool."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def _fps(points, k, rng):
    """Greedy Euclidean k-center ordering on all candidates, with O(N) scratch."""
    points = np.ascontiguousarray(points, dtype=np.float64)
    if not 0 < k <= len(points) or not np.isfinite(points).all():
        raise ValueError("Invalid FPS pool or count")
    nearest = np.full(len(points), np.inf)
    buf = np.empty((1, len(points)))
    order = np.empty(k, dtype=np.int64)
    j = int(rng.integers(len(points)))
    for i in range(k):
        if nearest[j] <= 0:
            raise ValueError("Too few distinct FPS candidate positions")
        order[i] = j
        if i + 1 < k:
            cdist(points[j : j + 1], points, metric="sqeuclidean", out=buf)
            np.minimum(nearest, buf[0], out=nearest)
            nearest[j] = -np.inf
            j = int(nearest.argmax())
    return order


def anchors(data, k, seed, *, random=False):
    """Return prefixes of one 1024-point order per sampler/seed, plus setup time.

    D draws area-uniform samples directly from the reference mesh, independently
    of the FPS candidates. Cache only in the live data dictionary for this object.
    """
    if k < 1:
        raise ValueError("Positive anchor count required")
    cache = data.setdefault("_anchor_cache", {})
    key = ("random" if random else "fps", seed)
    if key not in cache or len(cache[key][0]) < k:
        t0 = perf_counter()
        count = max(1024, k)
        rng = np.random.default_rng([seed, 1001 if random else 1002])
        if random:
            mesh = data["mesh"]
            p, fid = trimesh.sample.sample_surface(mesh, count, seed=rng)
            n = mesh.face_normals[fid]
        else:
            x = np.asarray(data["surf_x"], dtype=np.float32)
            if k > len(x):
                raise ValueError("More anchors requested than surface candidates")
            idx = _fps(x, min(count, len(x)), rng)
            p, n = x[idx], np.asarray(data["surf_n"])[idx]
        p, n = np.asarray(p, np.float32), np.asarray(n, np.float32)
        if (
            p.shape != n.shape
            or p.shape[1:] != (3,)
            or not np.isfinite(p).all()
            or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)
        ):
            raise ValueError("Expected finite 3D positions and unit normals")
        if len(np.unique(p, axis=0)) != len(p):
            raise ValueError("Duplicate anchor positions")
        cache[key] = (p, n, perf_counter() - t0)
    p, n, elapsed = cache[key]
    return p[:k], n[:k], elapsed


def calibration(data, k):
    """Shared C/D initial bandwidth, including the cost of seed-0 FPS once."""
    if k < 5:
        raise ValueError("At least five anchors required for four-neighbor calibration")
    p, _, fps_seconds = anchors(data, k, 0)
    cache = data["_anchor_cache"]
    if ("sigma", k) not in cache:
        t0 = perf_counter()
        distances = cKDTree(p).query(p, k=5)[0][:, 1:]
        sigma = float(np.median(distances.mean(axis=1)))
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("Nonpositive or nonfinite bandwidth")
        cache["sigma", k] = (sigma, fps_seconds + (perf_counter() - t0))
    return cache["sigma", k]
