from __future__ import annotations


ELLIPSE_BATCH: dict = {
    "ellipse_a": [8, 10, 12],
    "ellipse_b": [4, 5, 6],
    "ellipse_step": [3, 2, 2],
    "ellipse_angle": [0, 45, 0],
}


POLYGON_BATCH: dict = {
    "polygon_side": [4, 8, 6],
    "polygon_radius": [8, 10, 12],
    "polygon_step": [3, 2, 2],
    "polygon_angle": [0, 30, 0],
}


STANDARD_SCENARIOS: list[dict] = [
    {"label": "ellipse_8_4_3_0", "shape_type": "ellipse",
     "a": 8, "b": 4, "step": 3, "angle": 0},
    {"label": "ellipse_10_5_2_45", "shape_type": "ellipse",
     "a": 10, "b": 5, "step": 2, "angle": 45},
    {"label": "ellipse_12_6_2_0", "shape_type": "ellipse",
     "a": 12, "b": 6, "step": 2, "angle": 0},
    {"label": "polygon_8_4_3_0", "shape_type": "polygon",
     "side": 4, "radius": 8, "step": 3, "angle": 0},
    {"label": "polygon_10_8_2_30", "shape_type": "polygon",
     "side": 8, "radius": 10, "step": 2, "angle": 30},
    {"label": "polygon_12_6_2_0", "shape_type": "polygon",
     "side": 6, "radius": 12, "step": 2, "angle": 0},
]


def batch_params(shape_type: str) -> dict:
    kind = shape_type.lower()
    if kind == "ellipse":
        return dict(ELLIPSE_BATCH)
    if kind == "polygon":
        return dict(POLYGON_BATCH)
    raise ValueError("shape_type must be 'ellipse' or 'polygon'")


ANGLE_VALUES = [0, 15, 30, 45, 60, 75, 90]

ANGLE_FACTOR_ELLIPSE: dict = {
    "ellipse_a": [8] * len(ANGLE_VALUES),
    "ellipse_b": [4] * len(ANGLE_VALUES),
    "ellipse_step": [3] * len(ANGLE_VALUES),
    "ellipse_angle": list(ANGLE_VALUES),
}

ANGLE_FACTOR_POLYGON: dict = {
    "polygon_side": [4] * len(ANGLE_VALUES),
    "polygon_radius": [8] * len(ANGLE_VALUES),
    "polygon_step": [3] * len(ANGLE_VALUES),
    "polygon_angle": list(ANGLE_VALUES),
}


SIZE_VALUES = [6, 8, 10, 12]

SIZE_FACTOR_ELLIPSE: dict = {
    "ellipse_a": list(SIZE_VALUES),
    "ellipse_b": [v / 2.0 for v in SIZE_VALUES],
    "ellipse_step": [3] * len(SIZE_VALUES),
    "ellipse_angle": [0] * len(SIZE_VALUES),
}

SIZE_FACTOR_POLYGON: dict = {
    "polygon_side": [4] * len(SIZE_VALUES),
    "polygon_radius": list(SIZE_VALUES),
    "polygon_step": [3] * len(SIZE_VALUES),
    "polygon_angle": [0] * len(SIZE_VALUES),
}


def factor_params(shape_type: str, factor: str = "angle") -> dict:
    kind = shape_type.lower()
    if factor not in ("angle", "size"):
        raise ValueError(f"Unsupported factor {factor!r}; available factors: 'angle', 'size'")
    if kind == "ellipse":
        return dict(ANGLE_FACTOR_ELLIPSE if factor == "angle"
                    else SIZE_FACTOR_ELLIPSE)
    if kind == "polygon":
        return dict(ANGLE_FACTOR_POLYGON if factor == "angle"
                    else SIZE_FACTOR_POLYGON)
    raise ValueError("shape_type must be 'ellipse' or 'polygon'")
