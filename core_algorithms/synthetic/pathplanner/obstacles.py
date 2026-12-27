from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PRECISION = 1e-8


@dataclass
class ObstacleCombo:
    combo_idx: int
    shape_type: str
    a: float
    step: int
    rotate_angle: float
    matrix: np.ndarray
    x_coords: np.ndarray
    y_coords: np.ndarray
    valid_diag_distance: float = 0.0
    total_valid_pixels: int = 0
    obstacle_count: int = 0
    obstacle_ratio: float = 0.0
    valid_min_x: float = 0.0
    valid_max_x: float = 0.0
    valid_min_y: float = 0.0
    valid_max_y: float = 0.0
    b: float = 0.0
    side_num: int = 0
    radius: float = 0.0
    contour_x: list = field(default_factory=list)
    contour_y: list = field(default_factory=list)


def _pixel_inside_ellipse(px: float, py: float, a: float, b: float,
                          cos_t: float, sin_t: float,
                          cx: float, cy: float, x_max: int, y_max: int) -> bool:
    if px < -PRECISION or px > x_max + PRECISION:
        return False
    if py < -PRECISION or py > y_max + PRECISION:
        return False
    dx = px - cx
    dy = py - cy
    x_rot = dx * cos_t + dy * sin_t
    y_rot = -dx * sin_t + dy * cos_t
    if (x_rot ** 2) / (a ** 2) + (y_rot ** 2) / (b ** 2) > 1 + PRECISION:
        return False
    return True


def _point_in_polygon(px: float, py: float, vx: np.ndarray, vy: np.ndarray) -> bool:
    n = vx.size
    inside = False
    for m in range(n):
        x1, y1 = vx[m], vy[m]
        x2, y2 = vx[(m + 1) % n], vy[(m + 1) % n]
        if ((py > y1 + PRECISION) != (py > y2 + PRECISION)):
            t = (py - y1) / (y2 - y1)
            x_intersect = x1 + t * (x2 - x1)
            if px < x_intersect - PRECISION:
                inside = not inside
    return inside


def _pixel_inside_polygon(px: float, py: float, vx: np.ndarray, vy: np.ndarray,
                          x_max: int, y_max: int) -> bool:
    if px < -PRECISION or px > x_max + PRECISION:
        return False
    if py < -PRECISION or py > y_max + PRECISION:
        return False
    return _point_in_polygon(px, py, vx, vy)


def _ellipse_contour(a: float, b: float, cos_t: float, sin_t: float,
                     cx: float, cy: float, y_max: int):
    t = np.linspace(0, 2 * math.pi, 200)
    cxp = cx + a * np.cos(t) * cos_t - b * np.sin(t) * sin_t
    orig_y = cy + a * np.cos(t) * sin_t + b * np.sin(t) * cos_t
    return cxp.tolist(), (y_max - orig_y).tolist()


def _polygon_contour(vx: np.ndarray, vy: np.ndarray, y_max: int):
    return (vx.tolist() + [vx[0]], (y_max - vy).tolist() + [y_max - vy[0]])


def generate_obstacles(shape_type: str,
                       ellipse_a=(8,), ellipse_b=4,
                       ellipse_step=(3,), ellipse_angle=(0,),
                       polygon_side=(4,), polygon_radius=(10,),
                       polygon_step=(2,), polygon_angle=(30,),
                       x_max: int = 30, y_max: int = 30,
                       cx: float = 15, cy: float = 15,
                       raster_rule: str = "all") -> list[ObstacleCombo]:
    shape_type = shape_type.lower()
    if shape_type == "ellipse":
        a_values = np.asarray(ellipse_a, dtype=float)
        b_values = np.asarray(ellipse_b, dtype=float)
        if b_values.ndim == 0 or b_values.size == 1:
            b_values = np.full(a_values.shape, float(b_values.reshape(-1)[0]))
        step_values = np.asarray(ellipse_step, dtype=int)
        angle_values = np.asarray(ellipse_angle, dtype=float)
        arrays = [a_values, b_values, step_values, angle_values]
    elif shape_type == "polygon":
        side_values = np.asarray(polygon_side, dtype=int)
        radius_values = np.asarray(polygon_radius, dtype=float)
        step_values = np.asarray(polygon_step, dtype=int)
        angle_values = np.asarray(polygon_angle, dtype=float)
        arrays = [side_values, radius_values, step_values, angle_values]
    else:
        raise ValueError("shape_type must be 'ellipse' or 'polygon'")

    lengths = [a.size for a in arrays]
    if not all(l == lengths[0] for l in lengths):
        raise ValueError("All parameter arrays must have the same length")
    num_combo = lengths[0]
    if num_combo == 0:
        raise ValueError("At least one parameter combination is required")

    x_coords = np.arange(0, x_max + 1)
    y_coords = np.arange(0, y_max + 1)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)
    rows, cols = x_grid.shape
    half = 0.5

    combos: list[ObstacleCombo] = []

    for idx in range(num_combo):
        if shape_type == "ellipse":
            a = float(a_values[idx])
            b = float(b_values[idx])
            step = int(step_values[idx])
            rotate = float(angle_values[idx])
            if b <= 0 or a <= 0 or step <= 0:
                raise ValueError("Ellipse semi-axes (a, b) and obstacle step must be positive")
            theta = rotate * math.pi / 180
            cos_t, sin_t = math.cos(theta), math.sin(theta)
        else:
            side_num = int(side_values[idx])
            radius = float(radius_values[idx])
            a = radius
            step = int(step_values[idx])
            rotate = float(angle_values[idx])
            if side_num < 3 or radius <= 0 or step <= 0:
                raise ValueError("Number of sides must be >= 3; radius and step must be positive")
            theta0 = rotate * math.pi / 180
            angles = theta0 + 2 * math.pi * np.arange(side_num) / side_num
            vx = cx + radius * np.cos(angles)
            vy = cy + radius * np.sin(angles)

        mask = (np.abs(np.mod(x_grid, step)) < PRECISION) & \
               (np.abs(np.mod(y_grid, step)) < PRECISION)

        if raster_rule not in ("all", "any", "center"):
            raise ValueError("raster_rule must be 'all', 'any', or 'center'")
        shape_region = np.zeros((rows, cols), dtype=bool)
        for i in range(rows):
            for j in range(cols):
                px0, py0 = x_grid[i, j], y_grid[i, j]
                corners = [
                    (px0 - half, py0 - half),
                    (px0 + half, py0 - half),
                    (px0 + half, py0 + half),
                    (px0 - half, py0 + half),
                ]
                if raster_rule == "center":
                    pts = [(px0, py0)]
                else:
                    pts = corners
                flags = []
                for px, py in pts:
                    if shape_type == "ellipse":
                        ok = _pixel_inside_ellipse(px, py, a, b,
                                                    cos_t, sin_t, cx, cy,
                                                    x_max, y_max)
                    else:
                        ok = _pixel_inside_polygon(px, py, vx, vy, x_max, y_max)
                    flags.append(ok)
                shape_region[i, j] = all(flags) if raster_rule == "all" else any(flags)

        matrix = (mask & shape_region).astype(np.uint8)

        valid_x = x_grid[shape_region]
        valid_y = y_grid[shape_region]
        if valid_x.size and valid_y.size:
            valid_min_x, valid_max_x = valid_x.min(), valid_x.max()
            valid_min_y, valid_max_y = valid_y.min(), valid_y.max()
            valid_diag = math.hypot(valid_max_x - valid_min_x,
                                     valid_max_y - valid_min_y)
            total_valid = int(shape_region.sum())
            obs_count = int(matrix.sum())
            obs_ratio = obs_count / total_valid * 100
        else:
            valid_min_x = valid_max_x = 0.0
            valid_min_y = valid_max_y = 0.0
            valid_diag = 0.0
            total_valid = 0
            obs_count = 0
            obs_ratio = 0.0

        if shape_type == "ellipse":
            contour_x, contour_y = _ellipse_contour(
                a, b, cos_t, sin_t, cx, cy, y_max)
            combo = ObstacleCombo(
                combo_idx=idx + 1, shape_type=shape_type, a=a, step=step,
                rotate_angle=rotate, matrix=matrix, x_coords=x_coords,
                y_coords=y_coords, valid_diag_distance=valid_diag,
                total_valid_pixels=total_valid, obstacle_count=obs_count,
                obstacle_ratio=obs_ratio, b=b,
                valid_min_x=valid_min_x, valid_max_x=valid_max_x,
                valid_min_y=valid_min_y, valid_max_y=valid_max_y,
                contour_x=contour_x, contour_y=contour_y)
        else:
            contour_x, contour_y = _polygon_contour(vx, vy, y_max)
            combo = ObstacleCombo(
                combo_idx=idx + 1, shape_type=shape_type, a=a, step=step,
                rotate_angle=rotate, matrix=matrix, x_coords=x_coords,
                y_coords=y_coords, valid_diag_distance=valid_diag,
                total_valid_pixels=total_valid, obstacle_count=obs_count,
                obstacle_ratio=obs_ratio, side_num=side_num, radius=radius,
                valid_min_x=valid_min_x, valid_max_x=valid_max_x,
                valid_min_y=valid_min_y, valid_max_y=valid_max_y,
                contour_x=contour_x, contour_y=contour_y)
        combos.append(combo)

    return combos
