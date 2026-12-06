"""Normalize model coordinates to canonical image pixel coordinates."""

from __future__ import annotations

from typing import Any, Iterable, List


VALID_COORDINATE_SPACES = {
    "pixel",
    "normalized_0_1",
    "normalized_0_999",
}


class CoordinateFormatError(ValueError):
    """Raised when model coordinates cannot be normalized safely."""


def _numbers(value: Any, expected: int) -> List[float]:
    if not isinstance(value, (list, tuple)) or len(value) < expected:
        raise CoordinateFormatError(f"坐标数量不足，需要 {expected} 个值")
    try:
        return [float(item) for item in value[:expected]]
    except (TypeError, ValueError) as exc:
        raise CoordinateFormatError("坐标包含非数值") from exc


def resolve_coordinate_space(
    *,
    declared: Any = None,
    configured: Any = None,
) -> str:
    declared_value = str(declared or "").strip().lower()
    if declared_value in VALID_COORDINATE_SPACES:
        return declared_value
    configured_value = str(configured or "").strip().lower()
    if configured_value in VALID_COORDINATE_SPACES:
        return configured_value
    raise CoordinateFormatError(
        "无法确定视觉坐标格式；请让模型返回 coordinate_space，"
        "或在模型配置中选择像素/0～1/0～999"
    )


def _scale_pair(x: float, y: float, width: int, height: int, space: str) -> tuple[float, float]:
    if width <= 0 or height <= 0:
        raise CoordinateFormatError("图像尺寸无效")
    if space == "pixel":
        if not (0.0 <= x <= width - 1 and 0.0 <= y <= height - 1):
            raise CoordinateFormatError(
                f"像素坐标超出图像范围: ({x}, {y}) / {width}x{height}"
            )
        return x, y
    if space == "normalized_0_1":
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise CoordinateFormatError(f"0～1 归一化坐标越界: ({x}, {y})")
        return x * (width - 1), y * (height - 1)
    if space == "normalized_0_999":
        if not (0.0 <= x <= 999.0 and 0.0 <= y <= 999.0):
            raise CoordinateFormatError(f"0～999 归一化坐标越界: ({x}, {y})")
        return x / 999.0 * (width - 1), y / 999.0 * (height - 1)
    raise CoordinateFormatError(f"不支持的坐标格式: {space}")


def normalize_point(
    value: Any,
    *,
    width: int,
    height: int,
    coordinate_space: str,
) -> List[int]:
    x, y = _numbers(value, 2)
    px, py = _scale_pair(x, y, width, height, coordinate_space)
    return [
        int(round(px)),
        int(round(py)),
    ]


def normalize_bbox(
    value: Any,
    *,
    width: int,
    height: int,
    coordinate_space: str,
) -> List[int]:
    x1, y1, x2, y2 = _numbers(value, 4)
    if coordinate_space == "pixel":
        # Bounding-box maxima are commonly emitted as exclusive image bounds,
        # so x2==width / y2==height is valid and maps to the last pixel.  Point
        # coordinates remain strict in ``normalize_point``.
        if not (0.0 <= x1 <= width - 1 and 0.0 <= y1 <= height - 1):
            raise CoordinateFormatError(
                f"像素检测框起点超出图像范围: ({x1}, {y1}) / {width}x{height}"
            )
        if not (0.0 <= x2 <= width and 0.0 <= y2 <= height):
            raise CoordinateFormatError(
                f"像素检测框终点超出图像范围: ({x2}, {y2}) / {width}x{height}"
            )
        px1, py1 = x1, y1
        px2, py2 = min(x2, width - 1), min(y2, height - 1)
    else:
        px1, py1 = _scale_pair(x1, y1, width, height, coordinate_space)
        px2, py2 = _scale_pair(x2, y2, width, height, coordinate_space)
    result = [
        int(round(px1)),
        int(round(py1)),
        int(round(px2)),
        int(round(py2)),
    ]
    if result[2] <= result[0] or result[3] <= result[1]:
        raise CoordinateFormatError("检测框转换后无有效面积")
    return result
