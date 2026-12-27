from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def _bounds_clip(s: np.ndarray, lb: float, ub: float) -> np.ndarray:
    s = np.asarray(s, dtype=float).copy()
    s[s < lb] = lb
    s[s > ub] = ub
    return s


def ssa(pop: int, max_iter: int, lb: float, ub: float, dim: int,
        fobj, G: np.ndarray):
    p_percent = 0.2
    p_num = int(round(pop * p_percent))

    x = np.array([[pick_free_row(G, j + 2) for j in range(dim)]
                  for _ in range(pop)], dtype=float)
    fit = np.array([fobj(x[i, :]) for i in range(pop)])

    p_fit = fit.copy()
    p_x = x.copy()
    f_min = float(np.min(fit))
    best_i = int(np.argmin(fit))
    best_x = x[best_i, :].copy()

    curve = []
    for t in range(1, max_iter + 1):
        sort_index = np.argsort(p_fit)
        f_max = float(np.max(p_fit))
        B = int(np.argmax(p_fit))
        worse = x[B, :].copy()

        r2 = rng.random()
        if r2 < 0.8:
            for i in range(p_num):
                r1 = rng.random()
                x[sort_index[i], :] = p_x[sort_index[i], :] * np.exp(-i / (r1 * max_iter))
                x[sort_index[i], :] = _bounds_clip(x[sort_index[i], :], lb, ub)
                fit[sort_index[i]] = fobj(x[sort_index[i], :])
        else:
            for i in range(p_num):
                x[sort_index[i], :] = p_x[sort_index[i], :] + rng.standard_normal() * np.ones(dim)
                x[sort_index[i], :] = _bounds_clip(x[sort_index[i], :], lb, ub)
                fit[sort_index[i]] = fobj(x[sort_index[i], :])

        f_mmin = float(np.min(fit))
        best_ii = int(np.argmin(fit))
        best_xx = x[best_ii, :].copy()

        for i in range(p_num, pop):
            A = np.floor(rng.random(dim) * 2) * 2 - 1
            if i > pop / 2:
                x[sort_index[i], :] = rng.standard_normal() * np.exp(
                    (worse - p_x[sort_index[i], :]) / i ** 2)
            else:
                denom = A @ A
                coef = A / denom if denom != 0 else A
                scalar = float(np.dot(np.abs(p_x[sort_index[i], :] - best_xx), coef))
                x[sort_index[i], :] = best_xx + scalar * np.ones(dim)
            x[sort_index[i], :] = _bounds_clip(x[sort_index[i], :], lb, ub)
            fit[sort_index[i]] = fobj(x[sort_index[i], :])

        perm = rng.permutation(pop)[:min(20, pop)]
        for j in perm:
            idx = sort_index[j]
            if p_fit[idx] > f_min:
                x[idx, :] = best_x + rng.standard_normal(dim) * np.abs(p_x[idx, :] - best_x)
            else:
                x[idx, :] = p_x[idx, :] + (2 * rng.random() - 1) * np.abs(
                    p_x[idx, :] - worse) / (p_fit[idx] - f_max + 1e-50)
            x[idx, :] = _bounds_clip(x[idx, :], lb, ub)
            fit[idx] = fobj(x[idx, :])

        for i in range(pop):
            if fit[i] < p_fit[i]:
                p_fit[i] = fit[i]
                p_x[i, :] = x[i, :]
            if p_fit[i] < f_min:
                f_min = p_fit[i]
                best_x = p_x[i, :].copy()

        best_x, f_min = local_search(best_x, ub, G, f_min)
        curve.append(f_min)

    return float(f_min), best_x, curve
