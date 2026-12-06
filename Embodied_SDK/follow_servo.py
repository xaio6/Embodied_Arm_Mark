"""Current 3.0 upper-computer planar visual-follow controller core.

This module mirrors ``VisionGraspWidget._apply_servo_from_pixel_coordinates``.
The GUI and embodied Web path call these same functions.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence

import numpy as np


def shortest_signed_joint_diff(target_deg: float, current_deg: float) -> float:
    """Return the shortest signed angular difference in degrees."""
    return float(((float(target_deg) - float(current_deg) + 180.0) % 360.0) - 180.0)


def resolve_planar_follow_target(
    current_pose: Sequence[float],
    target_world: Sequence[float],
    center_world: Optional[Sequence[float]],
    *,
    use_tcp_reference: bool = False,
    sign_x: float = 1.0,
    sign_y: float = 1.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    plane_mode: bool = True,
    free_orientation: Sequence[float] = (0.0, -90.0, 180.0),
    locked_z: Optional[float] = None,
    locked_orientation: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Resolve the upper-computer follow target from converted world points.

    In camera-centre mode the pixel displacement is applied relative to the
    current TCP pose.  Compensation therefore scales the displacement, never
    the absolute base coordinate.  Plane mode locks Z and orientation.
    """
    pose = [float(value) for value in current_pose[:6]]
    target = [float(value) for value in target_world[:3]]
    if len(pose) < 6 or len(target) < 3:
        raise ValueError("current_pose and target_world are incomplete")

    if use_tcp_reference or center_world is None:
        raw_x, raw_y, raw_z = target
    else:
        center = [float(value) for value in center_world[:3]]
        if len(center) < 3:
            raise ValueError("center_world is incomplete")
        raw_x = pose[0] + (target[0] - center[0]) * float(sign_x)
        raw_y = pose[1] + (target[1] - center[1]) * float(sign_y)
        raw_z = pose[2] + (target[2] - center[2])

    target_x = pose[0] + (raw_x - pose[0]) * float(scale_x) + float(offset_x)
    target_y = pose[1] + (raw_y - pose[1]) * float(scale_y) + float(offset_y)
    if plane_mode:
        target_z = pose[2] if locked_z is None else float(locked_z)
        if locked_orientation is not None and len(locked_orientation) >= 3:
            orientation = [float(value) for value in locked_orientation[:3]]
        else:
            orientation = pose[3:6]
    else:
        target_z = raw_z
        orientation = [float(value) for value in free_orientation[:3]]

    return {
        "raw_world": [raw_x, raw_y, raw_z],
        "target_position": [target_x, target_y, target_z],
        "target_orientation": orientation,
        "locked_z": target_z if plane_mode else None,
    }


def select_follow_solution_with_limit_tolerance(
    kinematics: Any,
    solutions: Any,
    current_angles: Sequence[float],
    *,
    tolerance_deg: Any = 1.0,
) -> Optional[Dict[str, Any]]:
    """Select the closest IK solution using the upper-computer limit policy."""
    if kinematics is None or solutions is None:
        return None
    standard = kinematics.select_closest_solution(solutions, current_angles)
    if standard is not None:
        return standard

    limits = list(getattr(kinematics, "joint_limits", ()) or ())
    current = [float(value) for value in current_angles]
    solution_list = list(solutions) if isinstance(solutions, list) else [solutions]
    if isinstance(tolerance_deg, (list, tuple)):
        tolerances = [max(0.0, float(value)) for value in tolerance_deg[:6]]
        tolerances.extend([0.0] * (6 - len(tolerances)))
    else:
        tolerances = [max(0.0, float(tolerance_deg))] * 6
    best = None
    best_distance = float("inf")

    for solution in solution_list:
        try:
            raw = [float(value) for value in list(solution)[:6]]
        except Exception:
            continue
        if len(raw) < 6 or len(limits) < 6 or not np.all(np.isfinite(raw)):
            continue

        projected = []
        valid = True
        for index, value in enumerate(raw):
            lower, upper = (float(limits[index][0]), float(limits[index][1]))
            tolerance = tolerances[index]
            candidates = [
                value + 360.0 * turns
                for turns in range(-2, 3)
                if lower - tolerance <= value + 360.0 * turns <= upper + tolerance
            ]
            if not candidates:
                valid = False
                break
            candidate = min(candidates, key=lambda item: abs(item - current[index]))
            projected.append(min(upper, max(lower, candidate)))
        if not valid:
            continue
        distance = sum((projected[index] - current[index]) ** 2 for index in range(6))
        if distance < best_distance:
            best_distance = distance
            best = {"original": solution, "normalized": projected}
    return best


def smooth_follow_joint_target(
    target_angles: Sequence[float],
    current_angles: Sequence[float],
    previous_angles: Optional[Sequence[float]],
    *,
    control_dt: float,
    was_in_deadzone: bool = False,
    deadzone_enter_deg: float = 0.18,
    deadzone_exit_deg: float = 0.28,
) -> Dict[str, Any]:
    """Apply the upper-computer first-order filter, slew limit and hysteresis."""
    dt = max(0.015, min(0.08, float(control_dt)))
    current = [float(value) for value in current_angles[:6]]
    target = [float(value) for value in target_angles[:6]]
    beta = float(max(0.12, min(0.55, dt / 0.12)))
    max_step = float(max(0.4, min(3.0, 60.0 * dt)))
    deltas = [
        shortest_signed_joint_diff(target[index], current[index])
        for index in range(6)
    ]
    largest_delta = max((abs(value) for value in deltas), default=0.0)
    vector_scale = min(1.0, max_step / largest_delta) if largest_delta > 1e-9 else 0.0
    command = [
        round(current[index] + beta * vector_scale * deltas[index], 12)
        for index in range(6)
    ]

    diffs = [
        abs(shortest_signed_joint_diff(command[index], current[index]))
        for index in range(6)
    ]
    max_joint_delta = max(diffs) if diffs else 0.0
    in_deadzone = bool(was_in_deadzone)
    if in_deadzone:
        if max_joint_delta > float(deadzone_exit_deg):
            in_deadzone = False
    elif max_joint_delta < float(deadzone_enter_deg):
        in_deadzone = True
    return {
        "command_joints": command,
        "beta": beta,
        "max_step_deg": max_step,
        "vector_scale": vector_scale,
        "max_joint_delta": max_joint_delta,
        "in_deadzone": in_deadzone,
        "control_dt": dt,
    }
