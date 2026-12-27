from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def pso(n: int, iter_max: int, lb: float, ub: float, dim: int,
        y, G: np.ndarray):
    vmax = np.ones(dim) * (ub - lb) * 0.15
    no_p = n
    w = 0.8
    c1 = 1.2
    c2 = 1.2

    vel = np.zeros((no_p, dim))
    pbest_score = np.full(no_p, np.inf)
    pbest = np.zeros((no_p, dim))
    gbest = np.zeros(dim)
    cg_curve = []

    pos = np.array([[pick_free_row(G, j + 2) for j in range(dim)]
                    for _ in range(no_p)], dtype=float)
    gbest_score = np.inf

    for _ in range(iter_max):

        flag_ub = pos > ub
        flag_lb = pos < lb
        pos = pos * (~(flag_ub + flag_lb)) + ub * flag_ub + lb * flag_lb

        for i in range(no_p):
            fit = y(pos[i, :])
            if pbest_score[i] > fit:
                pbest_score[i] = fit
                pbest[i, :] = pos[i, :].copy()
            if gbest_score > fit:
                gbest_score = fit
                gbest = pos[i, :].copy()

        for i in range(no_p):
            for j in range(dim):
                vel[i, j] = (w * vel[i, j]
                             + c1 * rng.random() * (pbest[i, j] - pos[i, j])
                             + c2 * rng.random() * (gbest[j] - pos[i, j]))
                if vel[i, j] > vmax[j]:
                    vel[i, j] = vmax[j]
                if vel[i, j] < -vmax[j]:
                    vel[i, j] = -vmax[j]
                pos[i, j] = pos[i, j] + vel[i, j]

        gbest, gbest_score = local_search(gbest, ub, G, gbest_score)
        cg_curve.append(gbest_score)

    return float(gbest_score), gbest, cg_curve
