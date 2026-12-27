from __future__ import annotations

import heapq

import numpy as np


_NEIGHBORS = [
    (-1, -1, np.sqrt(2)), (-1, 0, 1.0), (-1, 1, np.sqrt(2)),
    (0, -1, 1.0),                        (0, 1, 1.0),
    (1, -1, np.sqrt(2)),  (1, 0, 1.0),   (1, 1, np.sqrt(2)),
]


def _free(G: np.ndarray, r: int, c: int) -> bool:
    h, w = G.shape
    return 0 <= r < h and 0 <= c < w and G[r, c] == 0


def _octile(r: int, c: int, gr: int, gc: int) -> float:
    dr, dc = abs(r - gr), abs(c - gc)
    return (dr + dc) + (np.sqrt(2) - 2.0) * min(dr, dc)


def _reconstruct(prev: dict, goal: tuple[int, int]) -> list[tuple[int, int]]:
    path = [goal]
    while path[-1] in prev:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def _search(G: np.ndarray, astar: bool) -> list[tuple[int, int]]:
    num = G.shape[0]
    start, goal = (0, 0), (num - 1, num - 1)
    if not _free(G, *start) or not _free(G, *goal):
        return []

    open_heap: list[tuple[float, float, int, int]] = []
    counter = 0
    g_score = {start: 0.0}
    prev: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()

    h0 = _octile(*start, *goal) if astar else 0.0
    heapq.heappush(open_heap, (h0, 0.0, counter, start))

    while open_heap:
        _, g_cur, _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)
        if cur == goal:
            return _reconstruct(prev, goal)

        r, c = cur
        for dr, dc, cost in _NEIGHBORS:
            nr, nc = r + dr, c + dc
            if not _free(G, nr, nc) or (nr, nc) in closed:
                continue

            if dr != 0 and dc != 0:
                if not _free(G, r, nc) or not _free(G, nr, c):
                    continue
            ng = g_cur + cost
            if ng < g_score.get((nr, nc), np.inf):
                g_score[(nr, nc)] = ng
                prev[(nr, nc)] = cur
                h = _octile(nr, nc, *goal) if astar else 0.0
                counter += 1
                heapq.heappush(open_heap, (ng + h, ng, counter, (nr, nc)))

    return []


def dijkstra(G: np.ndarray) -> list[tuple[int, int]]:
    return _search(G, astar=False)


def astar(G: np.ndarray) -> list[tuple[int, int]]:
    return _search(G, astar=True)


def path_to_1based(path0: list[tuple[int, int]]) -> np.ndarray:
    if not path0:
        return np.empty((0, 2), dtype=float)
    return np.asarray([[r + 1, c + 1] for r, c in path0], dtype=float)


def path_length(path0: list[tuple[int, int]]) -> float:
    if len(path0) < 2:
        return 0.0
    pts = np.asarray(path0, dtype=float)
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
