from __future__ import annotations

import numpy as np

from . import collision


TURN_ANGLE_DEG = 15.0


def _cell_blocked(r: float, c: float, G: np.ndarray) -> bool:
    h, w = G.shape
    r0 = int(round(r)) - 1
    c0 = int(round(c)) - 1
    if r0 < 0 or r0 >= h or c0 < 0 or c0 >= w:
        return True
    return bool(G[r0, c0] == 1)


def _segment_samples(p1: np.ndarray, p2: np.ndarray, step: float) -> int:
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    return max(2, int(np.ceil(length / step)) + 1)


def segment_free(p1: np.ndarray, p2: np.ndarray, G: np.ndarray,
                 step: float = 0.5) -> tuple[bool, int]:
    q1 = np.asarray(p1, dtype=float).ravel()
    q2 = np.asarray(p2, dtype=float).ravel()
    h, w = G.shape

    for r, c in (q1, q2):
        if not (1.0 <= r <= h and 1.0 <= c <= w):
            return False, 1

    obs = collision._obstacle_centers(G)
    if obs.size == 0:
        return True, 0

    x1, y1 = float(q1[1]), float(q1[0])
    x2, y2 = float(q2[1]), float(q2[0])
    lo_x, hi_x = (x1, x2) if x1 <= x2 else (x2, x1)
    lo_y, hi_y = (y1, y2) if y1 <= y2 else (y2, y1)
    eps = 1e-9

    mask = ((obs[:, 0] + 0.5 >= lo_x - eps) &
            (obs[:, 0] - 0.5 <= hi_x + eps) &
            (obs[:, 1] + 0.5 >= lo_y - eps) &
            (obs[:, 1] - 0.5 <= hi_y + eps))
    bad = 0
    for rx, ry in obs[mask]:
        if collision.segment_rectangle_hit(x1, y1, x2, y2,
                                           float(rx), float(ry), half=0.5):
            bad += 1
    return bad == 0, bad


def recheck_collision(path: np.ndarray, G: np.ndarray,
                      step: float = 0.5) -> dict:
    if path is None or path.size == 0:
        return {"feasible": False, "n_bad_samples": 0,
                "n_bad_segments": 0, "n_segments": 0}

    pts = np.asarray(path, dtype=float)
    n_segments = pts.shape[0] - 1
    total_bad = 0
    bad_segments = 0
    for i in range(n_segments):
        ok, bad = segment_free(pts[i], pts[i + 1], G, step)
        total_bad += bad
        if not ok:
            bad_segments += 1
    return {"feasible": total_bad == 0, "n_bad_samples": total_bad,
            "n_bad_segments": bad_segments, "n_segments": n_segments}


def _sampled_points(path: np.ndarray, step: float = 0.5) -> np.ndarray:
    pts = np.asarray(path, dtype=float)
    if pts.shape[0] <= 1:
        return pts
    samples = [pts[0]]
    for i in range(pts.shape[0] - 1):
        n = _segment_samples(pts[i], pts[i + 1], step)
        for k in range(1, n):
            t = k / (n - 1)
            samples.append(pts[i] + (pts[i + 1] - pts[i]) * t)
    return np.asarray(samples, dtype=float)


def min_clearance(path: np.ndarray, G: np.ndarray,
                  step: float = 0.5) -> float:
    if path is None or path.size == 0:
        return float("inf")
    obs_r0, obs_c0 = np.where(G == 1)
    if obs_r0.size == 0:
        return float("inf")

    obs = np.column_stack([obs_r0 + 1, obs_c0 + 1]).astype(float)
    pts = _sampled_points(path, step)
    dists = np.linalg.norm(pts[:, None, :] - obs[None, :, :], axis=2)
    return float(dists.min())


def min_clearance_boundary(path: np.ndarray, G: np.ndarray,
                           step: float = 0.1) -> float:
    if path is None or path.size == 0:
        return float("inf")
    obs = collision._obstacle_centers(G)
    if obs.size == 0:
        return float("inf")
    pts = _sampled_points(path, step)

    px = pts[:, 1]
    py = pts[:, 0]
    left = obs[:, 0] - 0.5
    right = obs[:, 0] + 0.5
    bottom = obs[:, 1] - 0.5
    top = obs[:, 1] + 0.5
    dx = np.maximum(np.maximum(left[None, :] - px[:, None], 0.0),
                    px[:, None] - right[None, :])
    dy = np.maximum(np.maximum(bottom[None, :] - py[:, None], 0.0),
                    py[:, None] - top[None, :])
    return float(np.hypot(dx, dy).min())


def path_geometry(path: np.ndarray) -> dict:
    if path is None or path.size == 0:
        return {"length": 0.0, "n_segments": 0, "n_turns": 0,
                "total_turn_deg": 0.0, "mean_segment": 0.0}

    pts = np.asarray(path, dtype=float)
    seg_vecs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(seg_vecs, axis=1)
    length = float(seg_lengths.sum())
    n_segments = int(seg_lengths.size)

    n_turns = 0
    total_turn_deg = 0.0
    cos_thr = np.cos(np.deg2rad(TURN_ANGLE_DEG))
    for i in range(1, seg_vecs.shape[0]):
        v1, v2 = seg_vecs[i - 1], seg_vecs[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angle_deg = float(np.rad2deg(np.arccos(cosang)))
        total_turn_deg += angle_deg
        if cosang < cos_thr:
            n_turns += 1

    mean_segment = float(length / n_segments) if n_segments else 0.0
    return {"length": length, "n_segments": n_segments, "n_turns": n_turns,
            "total_turn_deg": total_turn_deg, "mean_segment": mean_segment}


def evaluate_path(path: np.ndarray, G: np.ndarray,
                  step: float = 0.5) -> dict:
    collision = recheck_collision(path, G, step)
    geometry = path_geometry(path)
    clearance = min_clearance(path, G)
    clearance_b = min_clearance_boundary(path, G)
    return {
        "feasible": collision["feasible"],
        "n_bad_samples": collision["n_bad_samples"],
        "n_bad_segments": collision["n_bad_segments"],
        "n_segments": collision["n_segments"],
        "min_clearance": clearance,
        "min_clearance_boundary": clearance_b,
        "path_length": geometry["length"],
        "n_turns": geometry["n_turns"],
        "total_turn_deg": geometry["total_turn_deg"],
        "mean_segment": geometry["mean_segment"],
    }
