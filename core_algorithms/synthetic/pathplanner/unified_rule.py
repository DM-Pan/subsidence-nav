from __future__ import annotations

from collections import deque

import numpy as np

_NEIGHBORS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),            (0, 1),
    (1, -1),  (1, 0),   (1, 1),
]


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(v))))


def _free_mask(G: np.ndarray) -> np.ndarray:
    return G == 0


def _in_free(free: np.ndarray, r: int, c: int) -> bool:
    h, w = free.shape
    return 0 <= r < h and 0 <= c < w and bool(free[r, c])


def _step_ok_free(free: np.ndarray, r1: int, c1: int,
                  r2: int, c2: int) -> bool:
    if not _in_free(free, r2, c2):
        return False
    if r1 != r2 and c1 != c2:
        if not _in_free(free, r1, c2) or not _in_free(free, r2, c1):
            return False
    return True


def free0(G: np.ndarray, r: int, c: int) -> bool:
    return _in_free(_free_mask(G), r, c)


def step_ok(G: np.ndarray, r1: int, c1: int, r2: int, c2: int) -> bool:
    return _step_ok_free(_free_mask(G), r1, c1, r2, c2)


def _reachable(free: np.ndarray, a0: int, b0: int,
               g0: int, d0: int) -> bool:
    if not _in_free(free, a0, b0) or not _in_free(free, g0, d0):
        return False
    if (a0, b0) == (g0, d0):
        return True
    visited: set[tuple[int, int]] = {(a0, b0)}
    q: deque[tuple[int, int]] = deque([(a0, b0)])
    while q:
        r, c = q.popleft()
        for dr, dc in _NEIGHBORS:
            nr, nc = r + dr, c + dc
            if nc != b0 and nc != d0:
                continue
            if not _step_ok_free(free, r, c, nr, nc):
                continue
            if (nr, nc) in visited:
                continue
            if (nr, nc) == (g0, d0):
                return True
            visited.add((nr, nc))
            q.append((nr, nc))
    return False


def connect_segment(G: np.ndarray, ra: int, ca: int,
                    rb: int, cb: int) -> list[list[int]] | None:
    free = _free_mask(G)
    a0, b0 = ra - 1, ca - 1
    g0, d0 = rb - 1, cb - 1
    if not _in_free(free, a0, b0) or not _in_free(free, g0, d0):
        return None
    if (a0, b0) == (g0, d0):
        return [[ra, ca]]

    prev: dict[tuple[int, int], tuple[int, int] | None] = {(a0, b0): None}
    q: deque[tuple[int, int]] = deque([(a0, b0)])
    while q:
        r, c = q.popleft()
        if (r, c) == (g0, d0):
            break
        for dr, dc in _NEIGHBORS:
            nr, nc = r + dr, c + dc
            if nc != b0 and nc != d0:
                continue
            if not _step_ok_free(free, r, c, nr, nc):
                continue
            if (nr, nc) in prev:
                continue
            prev[(nr, nc)] = (r, c)
            q.append((nr, nc))

    if (g0, d0) not in prev:
        return None

    pts: list[list[int]] = []
    cur: tuple[int, int] | None = (g0, d0)
    while cur is not None:
        pts.append([cur[0] + 1, cur[1] + 1])
        cur = prev[cur]
    pts.reverse()
    return pts


def vertex_blocked(G: np.ndarray, r: int, c: int) -> bool:
    h, w = G.shape
    if r < 1 or r > h or c < 1 or c > w:
        return True
    return bool(G[r - 1, c - 1] == 1)


def route_violations(route: np.ndarray, G: np.ndarray) -> dict:
    num = G.shape[0]
    r = np.asarray(route).astype(int).ravel()
    r = np.array([_clamp(v, 1, num) for v in r])

    bad_vertices: list[list[int]] = []
    n_vertices = 0
    for j in range(1, r.size - 1):
        if vertex_blocked(G, int(r[j]), j + 1):
            n_vertices += 1
            bad_vertices.append([int(r[j]), j + 1])


    if n_vertices > 0:
        return {"n_vertices": n_vertices, "n_connected": 0,
                "bad_vertices": bad_vertices, "bad_segments": []}

    bad_segments: list[int] = []
    n_connected = 0
    free = _free_mask(G)
    for j in range(1, r.size):
        ra, ca = int(r[j - 1]), j
        rb, cb = int(r[j]), j + 1
        if not _reachable(free, ra - 1, ca - 1, rb - 1, cb - 1):
            n_connected += 1
            bad_segments.append(j)

    return {"n_vertices": n_vertices, "n_connected": n_connected,
            "bad_vertices": bad_vertices, "bad_segments": bad_segments}


def _all_free(G: np.ndarray, r1: int, r2: int, c1: int, c2: int) -> bool:
    h, w = G.shape
    ra, rb = sorted((_clamp(r1, 1, h), _clamp(r2, 1, h)))
    ca, cb = sorted((_clamp(c1, 1, w), _clamp(c2, 1, w)))
    block = G[ra - 1:rb, ca - 1:cb]
    return bool(np.all(block == 0))


def generate_continuous_route(route: np.ndarray, G: np.ndarray) -> np.ndarray:
    num = G.shape[0]
    route = [_clamp(v, 1, num) for v in np.asarray(route).astype(int).tolist()]
    dim = len(route)
    path: list[list[int]] = [[route[0], 1]]

    for j in range(1, dim):
        ra, ca = path[-1]
        rb, cb = route[j], j + 1
        seg = connect_segment(G, ra, ca, rb, cb)
        if seg is None:
            return np.empty((0, 2), dtype=int)
        path.extend(seg[1:])

    return np.asarray(path, dtype=float)


def generate_smooth_path(path: np.ndarray, G: np.ndarray) -> np.ndarray:
    if path is None or path.size == 0:
        return np.empty((0, 2), dtype=float)

    path1 = path.astype(float).tolist()
    i = 1
    long = len(path1)

    while i != long - 2:
        a1, b1 = path1[i - 1][0], path1[i - 1][1]
        a3, b3 = path1[i + 1][0], path1[i + 1][1]
        if a1 < a3:
            if _all_free(G, int(a1), int(a3), int(b1), int(b3)):
                del path1[i]
                i -= 1
        else:
            if _all_free(G, int(a3), int(a1), int(b1), int(b3)):
                del path1[i]
                i -= 1
        i += 1
        long = len(path1)

    return np.asarray(path1, dtype=float)
