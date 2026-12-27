from __future__ import annotations

import numpy as np


HALF = 0.5
_EPS = 1e-12


_obs_cache: dict[bytes, np.ndarray] = {}


def segment_rectangle_hit(x1: float, y1: float, x2: float, y2: float,
                          rx: float, ry: float, half: float = HALF) -> bool:
    dx, dy = x2 - x1, y2 - y1
    left, right = rx - half, rx + half
    bottom, top = ry - half, ry + half
    t0, t1 = 0.0, 1.0


    edges = ((-dx, x1 - left), (dx, right - x1),
             (-dy, y1 - bottom), (dy, top - y1))
    for p, q in edges:
        if abs(p) < _EPS:

            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t
    return True


def segment_rectangle_inside(x1: float, y1: float, x2: float, y2: float,
                             rx: float, ry: float, half: float = HALF) -> bool:
    dx, dy = x2 - x1, y2 - y1
    left, right = rx - half, rx + half
    bottom, top = ry - half, ry + half

    def _inner(px: float, py: float) -> bool:
        return (left + _EPS < px < right - _EPS
                and bottom + _EPS < py < top - _EPS)

    if _inner(x1, y1) or _inner(x2, y2):
        return True

    t0, t1 = 0.0, 1.0
    edges = ((-dx, x1 - left), (dx, right - x1),
             (-dy, y1 - bottom), (dy, top - y1))
    for p, q in edges:
        if abs(p) < _EPS:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return False
                if t < t1:
                    t1 = t

    if t1 - t0 <= _EPS:
        return False
    tm = 0.5 * (t0 + t1)
    return _inner(x1 + dx * tm, y1 + dy * tm)


def _seg_collide(x1: float, y1: float, x2: float, y2: float,
                 rx: float, ry: float, half: float, edge_ok: bool) -> bool:
    if edge_ok:
        return segment_rectangle_inside(x1, y1, x2, y2, rx, ry, half)
    return segment_rectangle_hit(x1, y1, x2, y2, rx, ry, half)


def _obstacle_centers(G: np.ndarray) -> np.ndarray:
    key = G.tobytes()
    cached = _obs_cache.get(key)
    if cached is not None:
        return cached
    oi, oj = np.where(G == 1)
    if oi.size == 0:
        obs = np.empty((0, 2))
    else:
        obs = np.column_stack([oj + 1.0, oi + 1.0])
    _obs_cache[key] = obs
    return obs


def route_segment_hits(route: np.ndarray, G: np.ndarray,
                        half: float = HALF, edge_ok: bool = True,
                        ) -> tuple[bool, int]:
    obs = _obstacle_centers(G)
    if obs.size == 0:
        return False, -1
    by_col: dict[int, list[float]] = {}
    for rx, ry in obs:
        by_col.setdefault(int(rx), []).append(float(ry))
    r = np.asarray(route).astype(int).ravel()
    for j in range(1, r.size):
        x1, y1 = float(j), float(r[j - 1])
        x2, y2 = float(j + 1), float(r[j])
        for rx in (j, j + 1):
            for ry in by_col.get(rx, ()):
                if _seg_collide(x1, y1, x2, y2, float(rx), ry, half, edge_ok):
                    return True, j
    return False, -1


def route_clearance(route: np.ndarray, G: np.ndarray,
                    half: float = HALF, edge_ok: bool = True,
                    ) -> tuple[float, bool]:
    obs = _obstacle_centers(G)
    if obs.size == 0:
        return float("inf"), False
    r = np.asarray(route).astype(int).ravel()


    hit = False
    for j in range(1, r.size):
        x1, y1 = float(j), float(r[j - 1])
        x2, y2 = float(j + 1), float(r[j])
        for rx, ry in obs:
            if _seg_collide(x1, y1, x2, y2, rx, ry, half, edge_ok):
                hit = True
                break
        if hit:
            break


    pts = []
    for j in range(1, r.size):
        x1, y1 = float(j), float(r[j - 1])
        x2, y2 = float(j + 1), float(r[j])
        seg_len = float(np.hypot(x2 - x1, y2 - y1))
        n = max(2, int(np.ceil(seg_len / 0.1)) + 1)
        ts = np.linspace(0.0, 1.0, n)[:, None]
        pts.append(np.column_stack([x1 + (x2 - x1) * ts[:, 0],
                                     y1 + (y2 - y1) * ts[:, 0]]))
    P = np.vstack(pts)


    left = obs[:, 0] - half
    right = obs[:, 0] + half
    bottom = obs[:, 1] - half
    top = obs[:, 1] + half

    dx = np.maximum(np.maximum(left[None, :] - P[:, 0, None], 0.0),
                    P[:, 0, None] - right[None, :])
    dy = np.maximum(np.maximum(bottom[None, :] - P[:, 1, None], 0.0),
                    P[:, 1, None] - top[None, :])
    out = np.hypot(dx, dy)
    min_out = float(out.min())
    return min_out, hit
