#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一的运动学配置加载与实例创建入口。
"""

from __future__ import annotations

import copy
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .kinematics import RobotKinematics


_KINEMATICS_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def invalidate_kinematics_caches() -> None:
    """
    清空运动学相关运行时缓存，确保后续读取反映最新配置文件。
    """
    global _KINEMATICS_CONFIG_CACHE
    _KINEMATICS_CONFIG_CACHE = None

    try:
        from Embodied_SDK.Horizon_Core.core.embodied_core import embodied_internal

        embodied_internal._joint_limits_cache = None
        embodied_internal._joint_limits_cache_src = ""
    except Exception:
        pass

    try:
        from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core.motor_controller_ucp_simple import ZDTMotorController

        ZDTMotorController._joint_limits_cache = None
        ZDTMotorController._joint_limits_cache_src = ""
        ZDTMotorController._motor_config_cache = None
    except Exception:
        pass


def _resolve_config_dir() -> str:
    """
    解析运行时配置目录。

    规则与项目其余模块保持一致：
    - 源码运行：优先项目内 ./config
    - 打包运行：优先 HORIZONARM_CONFIG_DIR，其次 HORIZON_DATA_DIR/config
    - 最后回退 ./config
    """
    try:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_dir))))

        if not getattr(sys, "frozen", False):
            return os.path.join(project_root, "config")

        env_dir = os.environ.get("HORIZONARM_CONFIG_DIR", "").strip()
        if env_dir and os.path.isdir(env_dir):
            return env_dir

        data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
        if data_root:
            candidate = os.path.join(data_root, "config")
            if os.path.isdir(candidate):
                return candidate
    except Exception:
        pass

    return os.path.join(os.getcwd(), "config")


def _safe_read_json(path: str) -> Dict[str, Any]:
    try:
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _normalize_number_list(values: Any) -> Optional[List[float]]:
    if not isinstance(values, list) or len(values) != 6:
        return None
    try:
        return [float(v) for v in values]
    except Exception:
        return None


def _normalize_joint_limits(values: Any) -> Optional[List[Tuple[float, float]]]:
    if isinstance(values, dict):
        limits: List[Tuple[float, float]] = []
        for i in range(1, 7):
            item = values.get(str(i))
            if not isinstance(item, list) or len(item) != 2:
                return None
            try:
                mn, mx = float(item[0]), float(item[1])
            except Exception:
                return None
            if mn > mx:
                mn, mx = mx, mn
            limits.append((mn, mx))
        return limits

    if isinstance(values, list) and len(values) == 6:
        limits = []
        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                return None
            try:
                mn, mx = float(item[0]), float(item[1])
            except Exception:
                return None
            if mn > mx:
                mn, mx = mx, mn
            limits.append((mn, mx))
        return limits

    return None


def _find_joint_limits_recursive(obj: Any) -> Optional[List[Tuple[float, float]]]:
    if isinstance(obj, dict):
        normalized = _normalize_joint_limits(obj.get("joint_limits"))
        if normalized:
            return normalized
        for value in obj.values():
            found = _find_joint_limits_recursive(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_joint_limits_recursive(value)
            if found:
                return found
    return None


def _extract_joint_limits_from_all_config(config: Dict[str, Any]) -> Optional[List[Tuple[float, float]]]:
    """
    从 all_parameter_config*.json 中提取关节限位。

    优先使用已知稳定路径 joycon_control.joint_limits，
    仅在旧配置结构下再回退递归搜索。
    """
    try:
        joycon_limits = (
            config.get("joycon_control", {}).get("joint_limits")
            if isinstance(config, dict)
            else None
        )
        normalized = _normalize_joint_limits(joycon_limits)
        if normalized:
            return normalized
    except Exception:
        pass

    return _find_joint_limits_recursive(config)


def load_kinematics_config(force_reload: bool = False) -> Dict[str, Any]:
    """
    统一读取运动学配置。

    返回字段：
    - d / a / alpha_deg
    - joint_offsets
    - joint_limits
    - angle_unit
    - enable_offset
    - has_complete_dh
    - dh_source / joint_limits_source
    """
    global _KINEMATICS_CONFIG_CACHE

    if force_reload:
        invalidate_kinematics_caches()

    if (not force_reload) and isinstance(_KINEMATICS_CONFIG_CACHE, dict):
        return copy.deepcopy(_KINEMATICS_CONFIG_CACHE)

    config_dir = _resolve_config_dir()
    dh_path = os.path.join(config_dir, "dh_parameters_config.json")
    all_paths = [
        os.path.join(config_dir, "all_parameter_config.json"),
        os.path.join(config_dir, "all_parameter_config-depth.json"),
    ]

    result: Dict[str, Any] = {
        "d": None,
        "a": None,
        "alpha_deg": None,
        "joint_offsets": [0.0] * 6,
        "joint_limits": [],
        "angle_unit": "deg",
        "enable_offset": False,
        "has_complete_dh": False,
        "dh_source": "",
        "joint_limits_source": "",
    }

    dh_cfg = _safe_read_json(dh_path)
    dh_params = dh_cfg.get("dh_parameters", {}) if isinstance(dh_cfg, dict) else {}
    if not isinstance(dh_params, dict):
        dh_params = {}

    d = _normalize_number_list(dh_params.get("d"))
    a = _normalize_number_list(dh_params.get("a"))
    alpha_deg = _normalize_number_list(dh_params.get("alpha_deg"))
    joint_offsets = _normalize_number_list(dh_cfg.get("joint_offsets"))
    joint_limits = _normalize_joint_limits(dh_cfg.get("joint_limits"))

    angle_unit = str(dh_cfg.get("angle_unit", "deg")).strip().lower()
    if angle_unit not in ("deg", "rad"):
        angle_unit = "deg"

    result["angle_unit"] = angle_unit
    result["enable_offset"] = bool(dh_cfg.get("enable_offset", False))

    if joint_offsets is not None:
        result["joint_offsets"] = joint_offsets

    if joint_limits:
        result["joint_limits"] = joint_limits
        result["joint_limits_source"] = dh_path

    if d is not None and a is not None and alpha_deg is not None:
        result["d"] = d
        result["a"] = a
        result["alpha_deg"] = alpha_deg
        result["has_complete_dh"] = True
        result["dh_source"] = dh_path

    if not result["joint_limits"]:
        for all_path in all_paths:
            all_cfg = _safe_read_json(all_path)
            fallback_limits = _extract_joint_limits_from_all_config(all_cfg)
            if fallback_limits:
                result["joint_limits"] = fallback_limits
                result["joint_limits_source"] = all_path
                break

    _KINEMATICS_CONFIG_CACHE = copy.deepcopy(result)
    return copy.deepcopy(result)


def create_configured_kinematics(force_reload: bool = True) -> RobotKinematics:
    """
    按统一配置创建 RobotKinematics。

    优先使用 dh_parameters_config.json；
    若 DH 参数缺失，则回退历史默认 DH，并尽量继续应用关节限位。
    """
    cfg = load_kinematics_config(force_reload=force_reload)
    joint_limits = cfg.get("joint_limits") or None

    if cfg.get("has_complete_dh"):
        alpha_deg = cfg.get("alpha_deg") or []
        alpha_rad = [float(np.deg2rad(v)) for v in alpha_deg]
        robot = RobotKinematics(
            d=cfg.get("d"),
            a=cfg.get("a"),
            alpha=alpha_rad,
            joint_limits=joint_limits,
            angle_unit=cfg.get("angle_unit", "deg"),
            joint_offsets=cfg.get("joint_offsets"),
        )

        if cfg.get("enable_offset") and isinstance(cfg.get("joint_offsets"), list):
            robot.set_angle_offset(cfg["joint_offsets"])
        return robot

    return create_default_kinematics(joint_limits=joint_limits)


def create_default_kinematics(
    *,
    joint_limits: Optional[List[Tuple[float, float]]] = None,
) -> RobotKinematics:
    """创建历史默认 DH 的运动学实例。"""
    return RobotKinematics(joint_limits=joint_limits)


def create_custom_dh_kinematics(
    d: List[float],
    a: List[float],
    alpha: List[float],
    *,
    force_reload: bool = True,
) -> RobotKinematics:
    """
    使用调用方指定的 DH 参数创建运动学，同时叠加统一配置中的 offset / joint_limits。
    """
    robot = RobotKinematics(d=d, a=a, alpha=alpha)
    return apply_configured_kinematics_options(robot, force_reload=force_reload)


def apply_configured_kinematics_options(
    robot: RobotKinematics,
    *,
    force_reload: bool = True,
) -> RobotKinematics:
    """
    将统一配置中的 offset / joint_limits 应用到已有运动学实例。

    适用于调用方需要自定义 d/a/alpha，但仍希望限位和偏移与统一配置保持一致。
    """
    cfg = load_kinematics_config(force_reload=force_reload)

    joint_limits = cfg.get("joint_limits") or []
    if isinstance(joint_limits, list) and len(joint_limits) == 6:
        robot.set_joint_limits(joint_limits)

    joint_offsets = cfg.get("joint_offsets") or []
    if cfg.get("enable_offset") and isinstance(joint_offsets, list) and len(joint_offsets) == 6:
        robot.set_angle_offset(joint_offsets)

    return robot
