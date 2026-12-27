from __future__ import annotations

import os

import numpy as np
from scipy import ndimage

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def grid_mask_to_fullres(G_grid: np.ndarray, h_orig: int,
                         w_orig: int) -> np.ndarray:
    G = np.asarray(G_grid)
    num = G.shape[0]
    scale_r = h_orig / num
    scale_c = w_orig / num
    M = np.zeros((h_orig, w_orig), dtype=np.uint8)
    sr, sc = np.where(G == 1)
    for r, c in zip(sr, sc):
        r_start = max(0, int(round(r * scale_r)))
        r_end = min(h_orig, int(round((r + 1) * scale_r)))
        c_start = max(0, int(round(c * scale_c)))
        c_end = min(w_orig, int(round((c + 1) * scale_c)))
        M[r_start:r_end, c_start:c_end] = 1
    return M


def _path_to_pixel(path: np.ndarray, h_orig: int, w_orig: int,
                   num: int) -> np.ndarray:
    pts = np.asarray(path, dtype=float)
    if pts.size == 0:
        return pts
    px = np.empty_like(pts)
    px[:, 0] = (pts[:, 0] - 1) / num * h_orig
    px[:, 1] = (pts[:, 1] - 1) / num * w_orig
    return px


def _sample_segment(p1: np.ndarray, p2: np.ndarray,
                    step_px: float) -> int:
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return max(2, int(np.ceil(length / step_px)) + 1)


def recheck_fullres(path: np.ndarray, M: np.ndarray, h_orig: int,
                    w_orig: int, num: int,
                    step_px: float = 2.0) -> dict:
    if path is None or np.asarray(path).size == 0:
        return {"feasible": False, "n_bad_samples": 0, "n_samples": 0,
                "n_segments": 0}

    pts_px = _path_to_pixel(path, h_orig, w_orig, num)
    n_segments = pts_px.shape[0] - 1
    total_bad = 0
    total_samples = 0

    for i in range(n_segments):
        p1, p2 = pts_px[i], pts_px[i + 1]
        n = _sample_segment(p1, p2, step_px)
        total_samples += n
        for k in range(n):
            t = k / (n - 1) if n > 1 else 0.0
            r = p1[0] + (p2[0] - p1[0]) * t
            c = p1[1] + (p2[1] - p1[1]) * t
            ri, ci = int(round(r)), int(round(c))
            if ri < 0 or ri >= h_orig or ci < 0 or ci >= w_orig:
                total_bad += 1
                continue
            if M[ri, ci] == 1:
                total_bad += 1

    return {"feasible": total_bad == 0, "n_bad_samples": total_bad,
            "n_samples": total_samples, "n_segments": n_segments}


def min_clearance_px(path: np.ndarray, M: np.ndarray, h_orig: int,
                     w_orig: int, num: int,
                     step_px: float = 2.0) -> float:
    if path is None or np.asarray(path).size == 0:
        return float("inf")
    if M.sum() == 0:
        return float("inf")


    edt = ndimage.distance_transform_edt(M == 0)
    pts_px = _path_to_pixel(path, h_orig, w_orig, num)
    n_segments = pts_px.shape[0] - 1
    dists: list[float] = []

    for i in range(n_segments):
        p1, p2 = pts_px[i], pts_px[i + 1]
        n = _sample_segment(p1, p2, step_px)
        for k in range(n):
            t = k / (n - 1) if n > 1 else 0.0
            r = p1[0] + (p2[0] - p1[0]) * t
            c = p1[1] + (p2[1] - p1[1]) * t
            ri = min(max(int(round(r)), 0), h_orig - 1)
            ci = min(max(int(round(c)), 0), w_orig - 1)
            dists.append(float(edt[ri, ci]))

    return float(min(dists)) if dists else float("inf")


def evaluate_fullres(path: np.ndarray, G_grid: np.ndarray, h_orig: int,
                     w_orig: int, step_px: float = 2.0,
                     return_mask: bool = False) -> dict:
    M = grid_mask_to_fullres(G_grid, h_orig, w_orig)
    num = G_grid.shape[0]
    collision = recheck_fullres(path, M, h_orig, w_orig, num, step_px)
    clearance = min_clearance_px(path, M, h_orig, w_orig, num, step_px)
    out = {
        "feasible_fullres": collision["feasible"],
        "n_bad_fullres": collision["n_bad_samples"],
        "n_samples_fullres": collision["n_samples"],
        "min_clearance_px": clearance,
    }
    if return_mask:
        out["M"] = M
    return out


def dda_cells(p1: np.ndarray, p2: np.ndarray, num: int) -> list[tuple[int, int]]:
    r0, c0 = int(round(p1[0])) - 1, int(round(p1[1])) - 1
    r1, c1 = int(round(p2[0])) - 1, int(round(p2[1])) - 1
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    cells: list[tuple[int, int]] = []
    r, c = r0, c0
    while True:
        if 0 <= r < num and 0 <= c < num:
            cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells


def plot_fullres_overlay(img0: np.ndarray, M: np.ndarray, path: np.ndarray,
                          num: int, out_path: str, title: str = "",
                          path_color: str = "#ffeb3b") -> None:
    if plt is None:
        return
    h_orig, w_orig = M.shape
    M_orig = np.flipud(M)

    fig, ax = plt.subplots(figsize=(8, 8 * h_orig / w_orig))
    ax.imshow(img0)
    ax.imshow(np.ma.masked_where(M_orig == 0, M_orig),
              cmap="Reds", alpha=0.4)

    if path is not None and np.asarray(path).size > 0:
        pts = np.asarray(path, dtype=float)
        px = _path_to_pixel(pts, h_orig, w_orig, num)
        px[:, 0] = h_orig - px[:, 0]
        ax.plot(px[:, 1], px[:, 0], color=path_color, linewidth=2.0,
                marker=".", markersize=4)

    ax.set_title(title, fontsize=11)
    ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
