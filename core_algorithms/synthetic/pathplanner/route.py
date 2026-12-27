from __future__ import annotations

import numpy as np

from . import unified_rule


def generate_continuous_route(route: np.ndarray, G: np.ndarray) -> np.ndarray:
    return unified_rule.generate_continuous_route(route, G)


def generate_smooth_path(path: np.ndarray, G: np.ndarray) -> np.ndarray:
    return unified_rule.generate_smooth_path(path, G)
