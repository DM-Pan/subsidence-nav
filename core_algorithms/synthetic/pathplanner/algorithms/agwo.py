from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def population_diversity(positions: np.ndarray) -> float:
    P = np.asarray(positions, dtype=float)
    if P.ndim != 2 or P.shape[0] < 2:
        return 0.0
    centroid = P.mean(axis=0)
    dists = np.linalg.norm(P - centroid, axis=1)
    return float(dists.mean())


GUIDE_SCHEDULES = ("linear", "constant_full", "constant_half", "off")


def _guide_weight(schedule: str, alpha: float) -> float:
    if schedule == "constant_full":
        return 1.0
    if schedule == "constant_half":
        return 0.5
    if schedule == "off":
        return 0.0
    return alpha


def _agwo_core(search_agents_no: int, max_iter: int, lb: float, ub: float,
               dim: int, fobj, G: np.ndarray,
               use_guide: bool = True, use_perturb: bool = True,
               use_neighbor: bool = True,
               use_local_search: bool = True,
               guide_schedule: str = "linear",
               neighbor_weight: float | None = None):
    alpha_pos = np.zeros(dim)
    alpha_score = np.inf

    positions = np.array([[pick_free_row(G, j + 2) for j in range(dim)]
                          for _ in range(search_agents_no)], dtype=float)

    convergence_curve = []
    it = 0

    while it < max_iter:
        for i in range(search_agents_no):
            positions[i, :] = np.clip(positions[i, :], lb, ub)
            current_fit = fobj(positions[i, :])
            if current_fit < alpha_score:
                alpha_score = current_fit
                alpha_pos = positions[i, :].copy()

        alpha = 1 - it / max_iter
        beta = 0.5 + 0.5 * np.sin(np.pi * it / max_iter)


        w_guide = _guide_weight(guide_schedule, alpha)
        w_neighbor = (1 - alpha) if neighbor_weight is None else neighbor_weight

        for i in range(search_agents_no):
            guide = (w_guide * (alpha_pos - positions[i, :])
                     if use_guide else 0.0)
            perturb = (beta * (rng.random(dim) * (ub - lb) + lb
                               - positions[i, :])
                       if use_perturb else 0.0)
            if use_neighbor:
                neighbor_idx = rng.permutation(search_agents_no)[:min(5, search_agents_no)]
                neighbor_avg = positions[neighbor_idx, :].mean(axis=0)
                neighbor = w_neighbor * (neighbor_avg - positions[i, :])
            else:
                neighbor = 0.0
            positions[i, :] = positions[i, :] + guide + perturb + neighbor

        if use_local_search:
            alpha_pos, alpha_score = local_search(alpha_pos, ub, G, alpha_score)
        else:
            alpha_score = fobj(alpha_pos)

        it += 1
        convergence_curve.append(alpha_score)

    return float(alpha_score), alpha_pos, convergence_curve, positions


def agwo(search_agents_no: int, max_iter: int, lb: float, ub: float, dim: int,
         fobj, G: np.ndarray):
    score, pos, curve, _ = _agwo_core(
        search_agents_no, max_iter, lb, ub, dim, fobj, G)
    return score, pos, curve


def agwo_run(search_agents_no: int, max_iter: int, lb: float, ub: float,
             dim: int, fobj, G: np.ndarray,
             use_guide: bool = True, use_perturb: bool = True,
             use_neighbor: bool = True,
             use_local_search: bool = True,
             guide_schedule: str = "linear",
             neighbor_weight: float | None = None):
    return _agwo_core(
        search_agents_no, max_iter, lb, ub, dim, fobj, G,
        use_guide=use_guide, use_perturb=use_perturb,
        use_neighbor=use_neighbor, use_local_search=use_local_search,
        guide_schedule=guide_schedule, neighbor_weight=neighbor_weight)


def make_agwo(use_guide: bool = True, use_perturb: bool = True,
              use_neighbor: bool = True,
              use_local_search: bool = True,
              guide_schedule: str = "linear",
              neighbor_weight: float | None = None):
    def solver(pop: int, max_iter: int, lb: float, ub: float, dim: int,
               fobj, G: np.ndarray):
        score, pos, curve, _ = _agwo_core(
            pop, max_iter, lb, ub, dim, fobj, G,
            use_guide=use_guide, use_perturb=use_perturb,
            use_neighbor=use_neighbor, use_local_search=use_local_search,
            guide_schedule=guide_schedule, neighbor_weight=neighbor_weight)
        return score, pos, curve
    return solver
