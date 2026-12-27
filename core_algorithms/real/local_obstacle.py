from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import morphology


def clean_small_components(G: np.ndarray, min_area: int = 3) -> np.ndarray:
    arr = np.asarray(G)
    if min_area <= 0 or arr.sum() == 0:
        return arr.astype(np.uint8)
    labels, n = ndimage.label(arr)
    if n == 0:
        return arr.astype(np.uint8)
    sizes = np.bincount(labels.ravel())
    keep = (labels > 0) & (sizes[labels] >= min_area)
    return keep.astype(np.uint8)


def close_edges(edge: np.ndarray, k: int = 2) -> np.ndarray:
    arr = np.asarray(edge, dtype=bool)
    if k <= 0 or arr.sum() == 0:
        return arr
    return morphology.closing(
        arr, footprint=morphology.footprint_rectangle((k, k)))


def fill_holes(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool)
    padded = np.pad(arr, 1, mode="constant", constant_values=False)
    return ndimage.binary_fill_holes(padded)[1:-1, 1:-1]


def drop_border(mask: np.ndarray, width: int = 1) -> np.ndarray:
    arr = np.asarray(mask, dtype=bool).copy()
    if width <= 0:
        return arr
    arr[:width, :] = False
    arr[-width:, :] = False
    arr[:, :width] = False
    arr[:, -width:] = False
    return arr


def dark_near_edge(resized: np.ndarray, canny_edge: np.ndarray,
                    dark_t: float = 0.50) -> np.ndarray:
    gray = np.asarray(resized, dtype=float)
    dark = gray < dark_t
    edge_near = morphology.dilation(
        np.asarray(canny_edge, dtype=bool),
        footprint=morphology.footprint_rectangle((2, 2)))
    return dark & edge_near


def build_obstacle_grid(canny_edge: np.ndarray, resized: np.ndarray | None = None,
                        min_area: int = 8, close_k: int = 2, border: int = 1,
                        dark_t: float = 0.50, use_dark: bool = True,
                        use_opening: bool = True) -> np.ndarray:
    edge = close_edges(canny_edge, close_k)
    filled = fill_holes(edge)
    cleaned = clean_small_components(filled, min_area).astype(bool)
    out = drop_border(cleaned, border)
    if use_dark and resized is not None:
        out = out | dark_near_edge(resized, canny_edge, dark_t)
    if use_opening:
        out = morphology.opening(
            out, footprint=morphology.footprint_rectangle((2, 2)))
    out = drop_border(out, border)
    return out.astype(np.uint8)
