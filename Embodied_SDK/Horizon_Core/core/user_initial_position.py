# -*- coding: utf-8 -*-
"""Runtime user-defined initial joint position."""

import json
import os
from datetime import datetime
from typing import Any, Dict, Iterable, List


DEFAULT_INITIAL_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
INITIAL_POSITION_FILENAME = "user_initial_position.json"


def resolve_initial_position_path() -> str:
    try:
        from Embodied_SDK.Horizon_Core.core.config_manager import resolve_config_dir

        config_dir = resolve_config_dir(prefer_project_when_not_frozen=False)
    except Exception:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        repo_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
        config_dir = os.path.join(repo_root, "config")
    return os.path.join(config_dir, INITIAL_POSITION_FILENAME)


def _normalize_arm_index(arm_index: Any) -> str:
    try:
        arm = int(arm_index)
    except Exception:
        arm = 1
    return "2" if arm == 2 else "1"


def normalize_joint_angles(values: Iterable[Any], fallback: Iterable[float] = None) -> List[float]:
    base = list(fallback) if fallback is not None else list(DEFAULT_INITIAL_JOINTS)
    result: List[float] = []
    for value in list(values or [])[:6]:
        try:
            result.append(float(value))
        except Exception:
            result.append(float(base[len(result)] if len(result) < len(base) else 0.0))
    while len(result) < 6:
        result.append(float(base[len(result)] if len(result) < len(base) else 0.0))
    return result[:6]


def _read_config() -> Dict[str, Any]:
    path = resolve_initial_position_path()
    try:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_initial_position(arm_index: Any = 1) -> List[float]:
    data = _read_config()
    arm_key = _normalize_arm_index(arm_index)
    arms = data.get("arms") if isinstance(data.get("arms"), dict) else {}
    arm_data = arms.get(arm_key) if isinstance(arms, dict) else None
    if isinstance(arm_data, dict) and "joint_angles" in arm_data:
        return normalize_joint_angles(arm_data.get("joint_angles"))
    if "joint_angles" in data:
        return normalize_joint_angles(data.get("joint_angles"))
    return list(DEFAULT_INITIAL_JOINTS)


def save_initial_position(joint_angles: Iterable[Any], arm_index: Any = 1) -> str:
    data = _read_config()
    if not isinstance(data.get("arms"), dict):
        data["arms"] = {}
    arm_key = _normalize_arm_index(arm_index)
    updated_at = datetime.now().isoformat(timespec="seconds")
    data["version"] = 1
    data["updated_at"] = updated_at
    data["arms"][arm_key] = {
        "joint_angles": normalize_joint_angles(joint_angles),
        "updated_at": updated_at,
    }
    path = resolve_initial_position_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    return path
