from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def gwo(search_agents_no: int, max_iter: int, lb: float, ub: float, dim: int,
        fobj, G: np.ndarray):
    alpha_pos = np.zeros(dim)
    alpha_score = np.inf
    beta_pos = np.zeros(dim)
    beta_score = np.inf
    delta_pos = np.zeros(dim)
    delta_score = np.inf

    positions = np.array([[pick_free_row(G, j + 2) for j in range(dim)]
                          for _ in range(search_agents_no)], dtype=float)

    convergence_curve = []
    it = 0

    while it < max_iter:

        for i in range(search_agents_no):
            positions[i, :] = np.clip(positions[i, :], lb, ub)
            fit = fobj(positions[i, :])

            if fit < alpha_score:
                alpha_score = fit
                alpha_pos = positions[i, :].copy()
            elif fit < beta_score:
                beta_score = fit
                beta_pos = positions[i, :].copy()
            elif fit < delta_score:
                delta_score = fit
                delta_pos = positions[i, :].copy()


        a = 2 - it * (2.0 / max_iter)

        for i in range(search_agents_no):
            for j in range(dim):
                r1 = rng.random()
                r2 = rng.random()
                a1 = 2 * a * r1 - a
                c1 = 2 * r2
                d_alpha = abs(c1 * alpha_pos[j] - positions[i, j])
                x1 = alpha_pos[j] - a1 * d_alpha

                r1 = rng.random()
                r2 = rng.random()
                a2 = 2 * a * r1 - a
                c2 = 2 * r2
                d_beta = abs(c2 * beta_pos[j] - positions[i, j])
                x2 = beta_pos[j] - a2 * d_beta

                r1 = rng.random()
                r2 = rng.random()
                a3 = 2 * a * r1 - a
                c3 = 2 * r2
                d_delta = abs(c3 * delta_pos[j] - positions[i, j])
                x3 = delta_pos[j] - a3 * d_delta

                positions[i, j] = (x1 + x2 + x3) / 3.0

        alpha_pos, alpha_score = local_search(alpha_pos, ub, G, alpha_score)

        it += 1
        convergence_curve.append(alpha_score)

    return float(alpha_score), alpha_pos, convergence_curve
