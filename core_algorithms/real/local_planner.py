from __future__ import annotations

import sys
import time

import numpy as np

import local_fitness
import local_route
import pathplanner.fitness as _ref_fitness


_ref_fitness.fitness = local_fitness.fitness
_ref_fitness.local_search = local_fitness.local_search

from pathplanner.algorithms import ALGORITHMS, ALG_ORDER
from pathplanner.utils import flipud_map, round_pos

for _name in ("ga", "ssa", "pso", "de", "gwo", "agwo"):
    _mod = sys.modules[f"pathplanner.algorithms.{_name}"]
    if hasattr(_mod, "local_search"):
        _mod.local_search = local_fitness.local_search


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
        return local_fitness.fitness(x, G, penalty_base)

    scores, curves, paths, times = {}, {}, {}, {}
    for alg in alg_order:
        solver = solvers[alg]
        t0 = time.perf_counter()
        score, pos, curve = solver(pop, max_gen, x_min, x_max,
                                    dimensions, fobj, G)
        times[alg] = time.perf_counter() - t0
        pos = round_pos(pos)
        route = np.concatenate(([1], pos, [num])).astype(int)
        path = local_route.generate_continuous_route(route, G)
        if path.size:
            path = local_route.generate_smooth_path(path, G)
            path = local_route.generate_smooth_path(path, G)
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
