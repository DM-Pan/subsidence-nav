from __future__ import annotations

import numpy as np


SEED = 100
rng = np.random.default_rng(SEED)


def reset_seed(seed: int = SEED) -> None:
    global rng
    old_rng = rng
    rng = np.random.default_rng(seed)
    import sys
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        if getattr(mod, "rng", None) is old_rng:
            mod.rng = rng


def free_rows_in_column(G: np.ndarray, col_1based: int) -> np.ndarray:
    col = G[:, col_1based - 1]
    rows = np.where(col == 0)[0] + 1
    return rows


def pick_free_row(G: np.ndarray, col_1based: int) -> int:
    free = free_rows_in_column(G, col_1based)
    if free.size == 0:

        return 1
    idx = rng.integers(free.size)
    return int(free[idx])


def flipud_map(G: np.ndarray) -> np.ndarray:
    return np.flipud(G).copy()


def in_bounds(value: float, lb: float, ub: float) -> bool:
    return lb <= value <= ub


def round_half_up(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.sign(a) * np.floor(np.abs(a) + 0.5)


def round_pos(pos: np.ndarray) -> np.ndarray:
    return round_half_up(pos).astype(int)
