from __future__ import annotations

import time

import numpy as np

from .fitness import fitness
from .route import generate_continuous_route, generate_smooth_path
from .algorithms import ALGORITHMS, ALG_ORDER
from .utils import flipud_map, round_pos


def plan_matrix(G_matrix: np.ndarray, pop: int = 50, max_gen: int = 100,
                alg_order=None, solver_map: dict | None = None,
                penalty_base: float | None = None) -> dict:
    if alg_order is None:
        alg_order = ALG_ORDER
    solvers = ALGORITHMS if solver_map is None else solver_map

    G = flipud_map(np.asarray(G_matrix, dtype=np.uint8))
    num = G.shape[0]
    x_min = 1
    x_max = num
    dimensions = G.shape[1] - 2

    def fobj(x: np.ndarray) -> float:
        return fitness(x, G, penalty_base)

    scores, curves, paths, times = {}, {}, {}, {}

    for alg in alg_order:
        solver = solvers[alg]
        t0 = time.perf_counter()
        score, pos, curve = solver(pop, max_gen, x_min, x_max,
                                    dimensions, fobj, G)
        times[alg] = time.perf_counter() - t0
        pos = round_pos(pos)
        route = np.concatenate(([1], pos, [num])).astype(int)
        path = generate_continuous_route(route, G)
        if path.size:
            path = generate_smooth_path(path, G)
            path = generate_smooth_path(path, G)
        scores[alg] = float(score)
        curves[alg] = [float(v) for v in curve]
        paths[alg] = path

    return {
        "G": G,
        "num": num,
        "scores": scores,
        "curves": curves,
        "paths": paths,
        "times": times,
    }
