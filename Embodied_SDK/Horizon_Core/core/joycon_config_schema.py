"""Lossless Joy-Con configuration mapping shared by the widget and settings dialog."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional, Tuple


def _number(params: Dict[str, Any], key: str, default: float) -> float:
    value = params.get(key, default)
    return float(default if value is None else value)


def deep_merge_dict(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of base with patch applied while preserving unknown fields."""
    result = copy.deepcopy(base if isinstance(base, dict) else {})
    for key, value in (patch if isinstance(patch, dict) else {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge_dict(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def apply_joycon_config(controller, joycon_config: Dict[str, Any]) -> None:
    """Apply supported persisted fields to a controller without discarding runtime defaults."""
    config = joycon_config if isinstance(joycon_config, dict) else {}
    params = controller.params

    mappings = (
        ("basic_params", "stick_deadzone", "stick_deadzone"),
        ("cartesian_params", "position_step", "cartesian_position_step"),
        ("cartesian_params", "rotation_step", "cartesian_rotation_step"),
        ("cartesian_params", "max_speed", "cartesian_max_speed"),
        ("cartesian_params", "max_angular_speed", "cartesian_max_angular_speed"),
        ("cartesian_params", "drive_mode", "cartesian_drive_mode"),
        ("cartesian_params", "translation_frame", "cartesian_translation_frame"),
        ("cartesian_params", "command_hz", "cartesian_control_hz"),
        ("joint_params", "angle_step", "joint_angle_step"),
        ("joint_params", "max_speed", "joint_max_speed"),
        ("joint_params", "acceleration", "joint_acceleration"),
        ("joint_params", "deceleration", "joint_deceleration"),
        ("speed_control", "speed_levels", "speed_levels"),
        ("speed_control", "current_speed_index", "current_speed_index"),
        ("attitude_params", "rotation_gain", "attitude_rotation_gain"),
        ("attitude_params", "rotation_gain_mode2", "attitude_mode2_rotation_gain"),
        ("attitude_params", "mode2_selected", "attitude_mode2_selected"),
        ("attitude_params", "clutch_settle_frames", "attitude_clutch_settle_frames"),
        ("attitude_params", "joint_speed_gain_mode2", "attitude_mode2_joint_speed_gain"),
        ("attitude_params", "position_speed_mode2_mm_s", "attitude_mode2_position_speed_mm_s"),
        ("attitude_params", "position_speed_mm_s", "attitude_position_speed_mm_s"),
        ("attitude_params", "joint_max_speed", "attitude_joint_max_speed"),
        ("attitude_params", "joint_acceleration", "attitude_joint_acceleration"),
        ("attitude_params", "joint_deceleration", "attitude_joint_deceleration"),
    )
    for section_name, config_key, param_key in mappings:
        section = config.get(section_name, {})
        if isinstance(section, dict) and config_key in section:
            params[param_key] = copy.deepcopy(section[config_key])

    # Single-controller teleoperation owns these two physical mappings.  Do not
    # let an older saved SR/SL configuration silently override the UI diagram
    # and the runtime contract after an upgrade.
    params["attitude_clutch_button_right"] = "y"
    params["attitude_clutch_button_left"] = "up"

    cartesian = config.get("cartesian_params", {})
    if isinstance(cartesian, dict) and "tcp_offset_mm" in cartesian:
        offset = cartesian.get("tcp_offset_mm")
        if isinstance(offset, (list, tuple)) and len(offset) >= 3:
            params["cartesian_tcp_offset_mm"] = [float(offset[0]), float(offset[1]), float(offset[2])]

    joint_opt = config.get("joint_optimization", {})
    if isinstance(joint_opt, dict):
        if "use_direct_mode" in joint_opt:
            params["joint_use_direct_mode"] = bool(joint_opt["use_direct_mode"])
        if "direct_min_rpm" in joint_opt:
            params["joint_direct_min_rpm"] = float(joint_opt["direct_min_rpm"])
        # Legacy persisted key remains readable, but runtime has one canonical key.
        if "smooth_alpha" in joint_opt:
            params["joint_position_smooth_alpha"] = float(joint_opt["smooth_alpha"])
        elif "position_smooth_alpha" in joint_opt:
            params["joint_position_smooth_alpha"] = float(joint_opt["position_smooth_alpha"])

    workspace = config.get("workspace_limits", {})
    if isinstance(workspace, dict):
        for key in ("min_radius", "max_radius", "min_z", "max_z"):
            if key in workspace:
                controller.workspace_limits[key] = copy.deepcopy(workspace[key])


def build_joycon_config_patch(
    controller,
    *,
    attitude_defaults: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Build only the fields owned by Joy-Con UI/controller persistence."""
    params = controller.params
    patch: Dict[str, Any] = {
        "basic_params": {
            "stick_deadzone": params["stick_deadzone"],
        },
        "cartesian_params": {
            "position_step": params["cartesian_position_step"],
            "rotation_step": params["cartesian_rotation_step"],
            "max_speed": params["cartesian_max_speed"],
            "max_angular_speed": params["cartesian_max_angular_speed"],
            "drive_mode": str(params.get("cartesian_drive_mode", "position")),
            "translation_frame": str(params.get("cartesian_translation_frame", "base")),
            "command_hz": _number(params, "cartesian_control_hz", 90.0),
            "tcp_offset_mm": list(params.get("cartesian_tcp_offset_mm", [0.0, 0.0, 0.0])),
        },
        "joint_params": {
            "angle_step": params["joint_angle_step"],
            "max_speed": params["joint_max_speed"],
            "acceleration": params["joint_acceleration"],
            "deceleration": params["joint_deceleration"],
        },
        "joint_optimization": {
            "use_direct_mode": bool(params.get("joint_use_direct_mode", True)),
            "direct_min_rpm": _number(params, "joint_direct_min_rpm", 0.0),
            "smooth_alpha": _number(params, "joint_position_smooth_alpha", 0.5),
        },
        "speed_control": {
            "speed_levels": list(params["speed_levels"]),
            "current_speed_index": int(params["current_speed_index"]),
        },
        "attitude_params": {
            "rotation_gain": _number(params, "attitude_rotation_gain", 0.5),
            "rotation_gain_mode2": _number(
                params,
                "attitude_mode2_rotation_gain",
                _number(params, "attitude_rotation_gain", 0.5),
            ),
            "mode2_selected": bool(params.get("attitude_mode2_selected", True)),
            "clutch_button_right": "y",
            "clutch_button_left": "up",
            "clutch_settle_frames": int(params.get("attitude_clutch_settle_frames", 8) or 8),
            "joint_speed_gain_mode2": _number(params, "attitude_mode2_joint_speed_gain", 0.8),
            "position_speed_mode2_mm_s": _number(
                params,
                "attitude_mode2_position_speed_mm_s",
                _number(params, "attitude_position_speed_mm_s", 200.0),
            ),
            "position_speed_mm_s": _number(params, "attitude_position_speed_mm_s", 200.0),
            "joint_max_speed": _number(params, "attitude_joint_max_speed", 200.0),
            "joint_acceleration": _number(params, "attitude_joint_acceleration", 100.0),
            "joint_deceleration": _number(params, "attitude_joint_deceleration", 100.0),
        },
        "workspace_limits": dict(controller.workspace_limits),
    }
    if attitude_defaults is not None:
        patch["attitude_default_params"] = {
            "position_speed_mm_s": float(attitude_defaults[0]),
            "joint_max_speed": float(attitude_defaults[1]),
        }
    return patch


def save_joycon_config_lossless(
    config_manager,
    controller,
    *,
    attitude_defaults: Optional[Tuple[float, float]] = None,
) -> bool:
    """Merge UI-owned values into existing Joy-Con config, preserving every other field."""
    existing = config_manager.get_module_config("joycon_control") or {}
    merged = deep_merge_dict(
        existing,
        build_joycon_config_patch(controller, attitude_defaults=attitude_defaults),
    )
    return bool(config_manager.save_module_config("joycon_control", merged))
