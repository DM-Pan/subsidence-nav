from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def de(n_pop: int, max_it: int, var_min: float, var_max: float, n_var: int,
       cost_function, G: np.ndarray):
    beta_min = 0.2
    beta_max = 0.8
    p_cr = 0.2


    positions = np.array([[pick_free_row(G, j + 2) for j in range(n_var)]
                          for _ in range(n_pop)], dtype=float)
    costs = np.array([cost_function(positions[i, :]) for i in range(n_pop)])

    best_pos = positions[np.argmin(costs), :].copy()
    best_cost = float(np.min(costs))

    best_cost_curve = []
    for _ in range(max_it):
        for i in range(n_pop):
            x = positions[i, :].copy()
            perm = rng.permutation(n_pop)
            perm = perm[perm != i]
            a, b, c = perm[0], perm[1], perm[2]

            beta = rng.uniform(beta_min, beta_max, size=n_var)
            y = positions[a, :] + beta * (positions[b, :] - positions[c, :])
            y = np.clip(y, var_min, var_max)

            z = np.zeros(n_var)
            j0 = rng.integers(1, n_var + 1)
            for j in range(n_var):
                if (j + 1) == j0 or rng.random() <= p_cr:
                    z[j] = y[j]
                else:
                    z[j] = x[j]

            new_cost = cost_function(z)
            if new_cost < costs[i]:
                positions[i, :] = z
                costs[i] = new_cost
                if costs[i] < best_cost:
                    best_cost = costs[i]
                    best_pos = positions[i, :].copy()

        best_pos, best_cost = local_search(best_pos, var_max, G, best_cost)
        best_cost_curve.append(best_cost)

    bestf = best_cost_curve[-1] if best_cost_curve else best_cost
    return float(bestf), best_pos, best_cost_curve
