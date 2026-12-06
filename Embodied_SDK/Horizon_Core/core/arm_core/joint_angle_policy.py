"""Shared joint-angle policies for physical targets and periodic IK solutions."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple


JointLimit = Tuple[float, float]
ClipInfo = Tuple[int, float, float, float, float]
JOINT_LIMIT_NUMERIC_EPSILON_DEG = 1e-3


def finite_joint_angles(values: Iterable[float], expected_count: int = 6) -> List[float]:
    """Return validated finite joint angles without wrapping physical positions."""
    angles = [float(value) for value in values]
    if len(angles) != int(expected_count):
        raise ValueError(f"expected {expected_count} joint angles, got {len(angles)}")
    if not all(math.isfinite(value) for value in angles):
        raise ValueError("joint angles must all be finite numbers")
    return angles


def clamp_joint_targets(
    values: Iterable[float],
    limits: Optional[Sequence[Sequence[float]]],
    *,
    bypass: bool = False,
) -> Tuple[List[float], List[ClipInfo]]:
    """Clamp continuous physical targets to configured limits without angle wrapping."""
    angles = finite_joint_angles(values)
    if bypass:
        return angles, []
    if not isinstance(limits, (list, tuple)) or len(limits) < len(angles):
        raise ValueError("valid six-axis joint limits are required")

    clipped = list(angles)
    changes: List[ClipInfo] = []
    for index, angle in enumerate(angles):
        minimum = float(limits[index][0])
        maximum = float(limits[index][1])
        if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
            raise ValueError(f"invalid joint limit for J{index + 1}")
        target = min(max(angle, minimum), maximum)
        clipped[index] = target
        if target != angle:
            changes.append((index + 1, angle, target, minimum, maximum))
    return clipped, changes


def clamp_increment_target(
    current: float,
    delta: float,
    limit: Sequence[float],
) -> Tuple[float, Optional[ClipInfo]]:
    """Apply an increment to a physical joint and clamp the raw target."""
    current_value = float(current)
    delta_value = float(delta)
    if not math.isfinite(current_value) or not math.isfinite(delta_value):
        raise ValueError("current angle and delta must be finite")
    minimum = float(limit[0])
    maximum = float(limit[1])
    if not math.isfinite(minimum) or not math.isfinite(maximum) or minimum > maximum:
        raise ValueError("invalid joint limit")
    raw_target = current_value + delta_value
    target = min(max(raw_target, minimum), maximum)
    info = None
    if target != raw_target:
        info = (0, raw_target, target, minimum, maximum)
    return target, info


def project_periodic_angle_to_limit(
    angle: float,
    current: float,
    limit: Sequence[float],
) -> Optional[float]:
    """Choose the +/-360 equivalent inside a joint interval nearest to current."""
    value = float(angle)
    current_value = float(current)
    minimum = float(limit[0])
    maximum = float(limit[1])
    if not all(math.isfinite(v) for v in (value, current_value, minimum, maximum)):
        return None
    if minimum > maximum:
        return None

    # Analytical IK and motor/output conversions can leave tiny floating-point
    # residue at an exact configured boundary (for example 90.000037° for 90°).
    # Snap only numerical noise; this is not a physical limit allowance.
    epsilon = JOINT_LIMIT_NUMERIC_EPSILON_DEG
    if minimum - epsilon <= value <= minimum + epsilon:
        value = minimum
    elif maximum - epsilon <= value <= maximum + epsilon:
        value = maximum

    first_turn = math.ceil((minimum - value) / 360.0)
    last_turn = math.floor((maximum - value) / 360.0)
    if first_turn > last_turn:
        return None
    candidates = [value + 360.0 * turn for turn in range(first_turn, last_turn + 1)]
    candidates = [
        minimum if abs(candidate - minimum) <= epsilon
        else maximum if abs(candidate - maximum) <= epsilon
        else candidate
        for candidate in candidates
    ]
    return min(candidates, key=lambda candidate: abs(candidate - current_value))


def project_solution_to_limits(
    solution: Iterable[float],
    current: Iterable[float],
    limits: Optional[Sequence[Sequence[float]]],
) -> Optional[List[float]]:
    """Project an IK solution into configured intervals without clipping geometry."""
    candidate = [float(value) for value in solution]
    reference = [float(value) for value in current]
    if len(candidate) != len(reference) or not candidate:
        return None
    if not all(math.isfinite(value) for value in candidate + reference):
        return None

    if not isinstance(limits, (list, tuple)) or len(limits) < len(candidate):
        return [((value + 180.0) % 360.0) - 180.0 for value in candidate]

    projected: List[float] = []
    for index, value in enumerate(candidate):
        equivalent = project_periodic_angle_to_limit(value, reference[index], limits[index])
        if equivalent is None:
            return None
        projected.append(equivalent)
    return projected
