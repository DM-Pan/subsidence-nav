from __future__ import annotations

import numpy as np

from ..fitness import local_search
from ..utils import rng, pick_free_row


def _code(dim: int, bound: np.ndarray, G: np.ndarray) -> np.ndarray:
    while True:
        ret = np.empty(dim, dtype=float)
        for j in range(dim):
            ret[j] = pick_free_row(G, j + 2)
        if _test(bound, ret):
            return ret


def _test(bound: np.ndarray, code: np.ndarray) -> bool:
    for i in range(code.size):
        if code[i] < bound[i, 0] or code[i] > bound[i, 1]:
            return False
    return True


def _select2(individuals: np.ndarray, fitness: np.ndarray, sizepop: int) -> np.ndarray:
    fit = 1.0 / fitness
    sumfit = fit.sum()
    if sumfit <= 0 or not np.isfinite(sumfit):
        return individuals.copy()
    sumf = fit / sumfit
    index = []
    for _ in range(sizepop):
        pick = rng.random()
        while pick == 0:
            pick = rng.random()
        for j in range(sizepop):
            pick -= sumf[j]
            if pick < 0:
                index.append(j)
                break
    if not index:
        return individuals.copy()
    return individuals[index, :].copy()


def _cross(pcross: float, chrom: np.ndarray, sizepop: int,
           bound: np.ndarray) -> np.ndarray:
    dim = chrom.shape[1]
    for _ in range(sizepop):
        pick = rng.random(2)
        while np.prod(pick) == 0:
            pick = rng.random(2)
        index = np.ceil(pick * sizepop).astype(int) - 1
        index = np.clip(index, 0, sizepop - 1)
        pick = rng.random()
        while pick == 0:
            pick = rng.random()
        if pick > pcross:
            continue
        flag = 0
        while flag == 0:
            pick = rng.random()
            while pick == 0:
                pick = rng.random()
            pos = int(np.ceil(pick * dim)) - 1
            pos = max(pos, 0)
            pick = rng.random()
            v1 = chrom[index[0], pos]
            v2 = chrom[index[1], pos]
            chrom[index[0], pos] = pick * v2 + (1 - pick) * v1
            chrom[index[1], pos] = pick * v1 + (1 - pick) * v2
            flag1 = _test(bound, chrom[index[0], :])
            flag2 = _test(bound, chrom[index[1], :])
            flag = 1 if (flag1 and flag2) else 0
    return chrom


def _mutation(pmutation: float, chrom: np.ndarray, sizepop: int,
              gen: int, maxgen: int, bound: np.ndarray) -> np.ndarray:
    dim = chrom.shape[1]
    for _ in range(sizepop):
        pick = rng.random()
        while pick == 0:
            pick = rng.random()
        index = int(np.ceil(pick * sizepop)) - 1
        index = np.clip(index, 0, sizepop - 1)
        pick = rng.random()
        if pick > pmutation:
            continue
        flag = 0
        while flag == 0:
            pick = rng.random()
            while pick == 0:
                pick = rng.random()
            pos = int(np.ceil(pick * dim)) - 1
            if pos <= 0:
                pos = 0
            if pos >= bound.shape[0]:
                pos = bound.shape[0] - 1
            v = chrom[index, pos]
            v1 = v - bound[pos, 0]
            v2 = bound[pos, 1] - v
            pick = rng.random()
            if pick > 0.5:
                delta = v2 * (1 - pick ** ((1 - gen / maxgen) ** 2))
                chrom[index, pos] = v + delta
            else:
                delta = v1 * (1 - pick ** ((1 - gen / maxgen) ** 2))
                chrom[index, pos] = v - delta
            flag = 1 if _test(bound, chrom[index, :]) else 0
    return chrom


def ga(pop: int, max_iter: int, lb: float, ub: float, dim: int,
       fobj, G: np.ndarray):
    pc = 0.8
    pm = 0.05
    ub_v = np.full(dim, ub, dtype=float)
    lb_v = np.full(dim, lb, dtype=float)
    bound = np.column_stack([lb_v, ub_v])

    ga_pop = np.array([_code(dim, bound, G) for _ in range(pop)])
    fitness = np.array([fobj(ga_pop[i, :]) for i in range(pop)])

    best_index = int(np.argmin(fitness))
    zbest = ga_pop[best_index, :].copy()
    gbest = ga_pop.copy()
    fitness_gbest = fitness.copy()
    fitness_zbest = fitness[best_index]

    curve = []
    for gen in range(1, max_iter + 1):
        ga_pop = _select2(ga_pop, fitness, pop)
        ga_pop = _cross(pc, ga_pop, pop, bound)
        ga_pop = _mutation(pm, ga_pop, pop, gen, max_iter, bound)

        for j in range(pop):
            fitness[j] = fobj(ga_pop[j, :])
            if fitness[j] < fitness_gbest[j]:
                gbest[j, :] = ga_pop[j, :]
                fitness_gbest[j] = fitness[j]
            if fitness[j] < fitness_zbest:
                zbest = ga_pop[j, :].copy()
                fitness_zbest = fitness[j]

        zbest, fitness_zbest = local_search(zbest, ub, G, fitness_zbest)
        curve.append(fitness_zbest)

    return float(fitness_zbest), zbest, curve
