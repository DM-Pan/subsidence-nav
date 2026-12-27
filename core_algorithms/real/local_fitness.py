from __future__ import annotations

import numpy as np

import local_route
import unified_rule
from pathplanner.utils import rng, free_rows_in_column

ALPHA = 31.0


def fitness(x: np.ndarray, G: np.ndarray,
            penalty_base: float | None = None) -> float:
    num = G.shape[0]
    route = np.concatenate(([1], np.asarray(x).ravel(), [num]))
    route = np.clip(np.round(route).astype(int), 1, num)

    h, w = G.shape
    if penalty_base is None:
        penalty_base = float(h * w)

    v = unified_rule.route_violations(route, G)
    nB, nC = v["n_vertices"], v["n_connected"]

    if nB > 0:
        return float(penalty_base * nB)

    if nC > 0:
        return float(penalty_base + ALPHA * nC)

    path = local_route.generate_continuous_route(route, G)
    if path is not None and path.size:
        path = local_route.generate_smooth_path(path, G)
        path = local_route.generate_smooth_path(path, G)
        fx = 0.0
        for i in range(path.shape[0] - 1):
            fx += np.hypot(path[i + 1, 0] - path[i, 0],
                           path[i + 1, 1] - path[i, 1])
        return float(fx)

    return float(penalty_base)


def bounds_reset(s: np.ndarray, xmin: float, xmax: float) -> np.ndarray:
    s = np.asarray(s, dtype=float).copy()
    s[s > xmax] = rng.integers(1, int(xmax) + 1)
    s[s < xmin] = rng.integers(1, int(xmax) + 1)
    return np.round(s).astype(int)


def boundary_check(X: np.ndarray, lb: float, ub: float) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    X[X > ub] = ub
    X[X < lb] = lb
    return X


def local_search(x: np.ndarray, xmax: float, G: np.ndarray,
                 fx0: float | None = None) -> tuple[np.ndarray, float]:
    x = np.asarray(x).astype(float).copy()
    fx = fitness(x, G) if fx0 is None else float(fx0)
    dim = x.size
    free_cache = {c: free_rows_in_column(G, c) for c in range(2, dim + 2)}
    for i in range(dim):
        free = free_cache[i + 2]
        if free.size:
            cand = free[rng.integers(free.size)]
        else:
            cand = rng.integers(1, int(xmax) + 1)
        newx = x.copy()
        newx[i] = cand
        newfx = fitness(newx, G)
        if newfx < fx:
            x = newx
            fx = newfx
    return x, fx
