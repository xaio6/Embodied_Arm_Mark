#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实机械臂内部辅助函数库
包含所有内部工具函数和全局状态管理，供embodied_func.py使用
"""

import sys
import os
import tempfile
import builtins
import cv2
import numpy as np
import math
import threading
from typing import List, Optional, Dict, Any, Tuple

from ..config_manager import resolve_calibration_config_path
from ..arm_core.kinematics_factory import (
    create_configured_kinematics,
    load_kinematics_config,
)


def _safe_print(*args, **kwargs) -> None:
    """GUI/线程环境下安全打印，避免 WinError 1 反向污染业务流程。"""
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass


print = _safe_print

# 全局变量
_real_motors = None  # 真实机械臂电机字典
_motor_reducer_ratios = {}  # 电机减速比
_motor_directions = {}  # 电机方向

# 全局运动参数
_motion_params = {
    "max_speed": 80,      # 最大速度 (RPM)
    "acceleration": 40,     # 加速度 (RPM/s)
    "deceleration": 40      # 减速度 (RPM/s)
}

# Web 快速观察动作读取的节奏参数。主 SDK 与 Web vendor SDK 必须暴露同一接口；
# EXE 会优先加载主 SDK，缺少该接口会让抓取准备阶段直接中断。
_fast_observation_timing = {
    "move_duration_sec": 0.75,
    "settle_sec": 0.12,
    "first_settle_sec": 0.2,
}

# 全局抓取参数
_grasp_params = {
    "yaw": 0.0,           # 抓取姿态Yaw角
    "pitch": 0.0,         # 抓取姿态Pitch角
    "roll": 180.0,        # 抓取姿态Roll角
    "use_dynamic_pose": False,  # 姿态控制模式：False=固定姿态，True=动态姿态
    "tcp_offset_x": 0.0,  # TCP修正X偏移量（毫米）
    "tcp_offset_y": 0.0,  # TCP修正Y偏移量（毫米）
    "tcp_offset_z": 0.0,  # TCP修正Z偏移量（毫米）
    "grasp_mode": "fixed",  # 抓取深度模式：fixed/depth
    "grasp_depth": 300.0,  # 抓取深度（毫米）
    "visual_profile": "default",  # 当前视觉配置档：default/depth
    "visual_camera_mode": "stereo",  # 当前视觉相机模式：mono/stereo/depth_camera
    "calibration_profile": "default",  # 当前标定档：default/depth
    "depth_camera_provider": "orbbec",  # 深度相机 provider
    "depth_camera_rgb_index": 1,  # Orbbec RGB UVC 索引
    "depth_sampling": "roi_median",  # 深度采样策略：center/roi_median
    "depth_invalid_fallback": "fixed",  # 深度无效时：fixed/fail
    # 安全开关：是否启用“关节限位审查”（默认开启）
    # - True：对 IK 选解/关节下发做限位检查，避免撞击/超限
    # - False：跳过限位检查（用于你调试验证“原来的方法”是否能抓）
    "enable_joint_limit_check": True,
    # 限位处理策略（用于 _check_and_normalize_joint_angles 等）：
    # - "clamp"(默认)：超限时可将单轴夹到边界内（但 IK 选解 select_best_solution 会丢弃一切依赖裁切的候选，避免“假解”运动）
    # - "strict"：超限直接判失败，不执行
    "joint_limit_policy": "clamp",
}

# 全局夹爪参数只保留空字典，兼容旧代码读取。
_claw_params = {}

def get_shared_grasp_ready_joints() -> List[float]:
    """
    与视觉抓取页「共享抓取位置」一致：读取 `vision_grasp.grasp_ready_position`。
    按 `_grasp_params["visual_profile"]` 选择 `all_parameter_config.json` 或 `-depth.json`。
    """
    default_pose = [0.0, 0.0, 0.0, 0.0, 90.0, 0.0]
    try:
        from Embodied_SDK.Horizon_Core.core.config_manager import ConfigManager, resolve_parameter_config_path

        prof = str(_grasp_params.get("visual_profile") or "default").strip().lower()
        path = resolve_parameter_config_path("depth" if prof == "depth" else "default")
        cm = ConfigManager(path)
        val = cm.get_config_value("vision_grasp", "grasp_ready_position", None)
        if isinstance(val, (list, tuple)) and len(val) >= 6:
            return [float(val[i]) for i in range(6)]
    except Exception:
        pass
    return list(default_pose)


def get_place_release_joint_target() -> List[float]:
    """
    仅作多模态选点失败时的兜底：共享抓取准备位 + 固定小增量（不再读配置文件）。
    正常「放回桌面」应走 v_r_o（obj=桌面空旷卸放点）的 place_empty 像素链。
    """
    base = list(get_shared_grasp_ready_joints())
    delta = [0.0, -8.0, -12.0, 0.0, 18.0, 0.0]
    out: List[float] = []
    for i in range(6):
        try:
            out.append(float(base[i]) + float(delta[i]))
        except (TypeError, ValueError, IndexError):
            out.append(float(base[i]) if i < len(base) else 0.0)
    return out


# 全局夹爪控制器
_claw_controller = None

# 全局摄像头管理变量
_current_camera_frame = None
_current_depth_frame = None
_current_camera_intrinsics = None
_current_camera_source = None
_current_camera_timestamp = None
_camera_id = 0
_last_grasp_conversion_report = {}
_last_motion_execution_report = {}
_UNSET = object()

# 全局紧急停止标志
_emergency_stop_flag = False

# 全局运动中止：与「软件急停」分离。用户关闭对话/停止具身/终止流式任务时置位，
# v_r_o 主动搜索等长循环只认此标志与急停，避免 _return_to_initial_and_stop 临时清急停后扫描又继续转。
_global_motion_abort_event = threading.Event()


def request_global_motion_abort() -> None:
    """请求中止当前及后续由具身触发的长运动链（含 v_r_o 主动搜索视点循环）。"""
    try:
        _global_motion_abort_event.set()
    except Exception:
        pass


def clear_global_motion_abort() -> None:
    """新一轮用户任务开始前清除（与 clear 急停配套调用）。"""
    try:
        _global_motion_abort_event.clear()
    except Exception:
        pass


def is_global_motion_abort_requested() -> bool:
    try:
        return bool(_global_motion_abort_event.is_set())
    except Exception:
        return False


# -------------------- 关节限位（来自配置） --------------------
_joint_limits_cache: Optional[List[Tuple[float, float]]] = None
_joint_limits_cache_src: str = ""

def _get_config_dir() -> str:
    """
    获取配置目录：
    - 源码运行：优先项目内 ./config
    - 打包运行：优先 HORIZONARM_CONFIG_DIR，其次 HORIZON_DATA_DIR/config，最后回退 ./config
    """
    import sys as _sys
    try:
        if not getattr(_sys, "frozen", False):
            # 当前文件: <root>/Embodied_SDK/Horizon_Core/core/embodied_core/embodied_internal.py
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            )
            return os.path.join(project_root, "config")
        cfg_dir = os.environ.get("HORIZONARM_CONFIG_DIR", "").strip()
        if cfg_dir and os.path.isdir(cfg_dir):
            return cfg_dir
        data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
        if data_root:
            cand = os.path.join(data_root, "config")
            if os.path.isdir(cand):
                return cand
    except Exception:
        pass
    return os.path.join(os.getcwd(), "config")

def _load_joint_limits(force_reload: bool = False) -> List[Tuple[float, float]]:
    """
    从配置加载关节限位（单位：度，输出端角度）：
    优先读取 dh_parameters_config.json；找不到则回退 all_parameter_config.json 中任意可用的 joint_limits。
    """
    global _joint_limits_cache, _joint_limits_cache_src
    if (not force_reload) and isinstance(_joint_limits_cache, list) and len(_joint_limits_cache) == 6:
        return _joint_limits_cache

    cfg = load_kinematics_config(force_reload=force_reload)
    found = cfg.get("joint_limits") or []
    if isinstance(found, list) and len(found) == 6:
        _joint_limits_cache = found
        _joint_limits_cache_src = str(cfg.get("joint_limits_source", "") or "")
        return found

    # 最后兜底：返回空表示“未能加载”，上层可选择不检查
    _joint_limits_cache = []
    _joint_limits_cache_src = ""
    return []

def _check_joint_limits(angles: List[float], margin_deg: float = 0.0) -> bool:
    """检查关节角度是否满足配置限位（可选安全裕度）。"""
    # 允许通过开关临时关闭限位审查（用于排查问题/兼容旧行为）
    if not _is_joint_limit_check_enabled():
        return True
    try:
        limits = _load_joint_limits()
        if not limits or len(limits) != 6:
            return True
        m = float(margin_deg or 0.0)
        for i in range(6):
            a = float(angles[i])
            mn, mx = limits[i]
            mn2, mx2 = mn + m, mx - m
            if mn2 > mx2:
                mn2, mx2 = mn, mx
            if a < mn2 or a > mx2:
                return False
        return True
    except Exception:
        return True

def _get_current_joint_angles_output() -> Optional[List[float]]:
    """获取当前 6 轴输出端角度（度）。"""
    try:
        if not _real_motors:
            return None
        out = []
        for i in range(6):
            out.append(float(_get_motor_position(i + 1)))
        return out
    except Exception:
        return None

def _project_angle_into_interval(angle: float, mn: float, mx: float, ref: Optional[float] = None) -> Optional[float]:
    """
    将角度通过 ±360 的等价变换投影到 [mn, mx] 内。
    - 若 ref 给出，则选择最接近 ref 的那个等价值（用于连续性）。
    """
    try:
        a0 = float(angle)
        lo, hi = float(mn), float(mx)
        if lo > hi:
            lo, hi = hi, lo
        candidates = []
        for k in (-2, -1, 0, 1, 2):
            c = a0 + 360.0 * float(k)
            if lo <= c <= hi:
                candidates.append(c)
        if not candidates:
            return None
        if ref is None:
            # 默认选离区间中心最近的，避免偏向端点
            mid = (lo + hi) * 0.5
            return min(candidates, key=lambda x: abs(x - mid))
        r = float(ref)
        return min(candidates, key=lambda x: abs(x - r))
    except Exception:
        return None

def _check_and_normalize_joint_angles(
    angles: List[float],
    *,
    reference_angles: Optional[List[float]] = None,
    margin_deg: float = 0.0,
    strict: bool = True,
) -> Tuple[bool, List[float], str]:
    """
    关节限位检查 + 归一化：
    - 尝试用 ±360 映射把每轴角度投影到限位区间（并尽量贴近 reference_angles）
    - strict=True：若任一轴无法投影到限位，则返回失败
    """
    # 允许通过开关临时关闭限位审查（用于排查问题/兼容旧行为）
    if not _is_joint_limit_check_enabled():
        try:
            return True, [float(x) for x in angles[:6]], "joint_limit_check_disabled"
        except Exception:
            return True, list(angles) if isinstance(angles, list) else [], "joint_limit_check_disabled"
    try:
        if not isinstance(angles, list) or len(angles) < 6:
            return False, list(angles) if isinstance(angles, list) else [], "角度列表长度不足6"
        limits = _load_joint_limits()
        if not limits or len(limits) != 6:
            # 没有配置限位：不做检查
            return True, [float(x) for x in angles[:6]], "未加载到关节限位配置，已跳过"

        ref = reference_angles
        if (ref is None) or (not isinstance(ref, list)) or len(ref) < 6:
            ref = _get_current_joint_angles_output()
        if (ref is None) or (not isinstance(ref, list)) or len(ref) < 6:
            ref = [0.0] * 6

        m = float(margin_deg or 0.0)
        eps = 0.5  # 小容差，避免浮点误差导致“贴边就失败”
        normalized: List[float] = []
        bad = []      # strict 模式：记录超限
        clamped = []  # clamp 模式：记录被夹紧的轴
        policy = _get_joint_limit_policy()
        for i in range(6):
            a = float(angles[i])
            mn, mx = limits[i]
            mn2, mx2 = mn + m, mx - m
            if mn2 > mx2:
                mn2, mx2 = mn, mx
            v = _project_angle_into_interval(a, mn2 - eps, mx2 + eps, ref=float(ref[i]))
            if v is None:
                if (policy == "clamp") and (not strict):
                    # clamp：选择一个与 ref 最接近的等价值（±360），再夹到边界内
                    try:
                        r = float(ref[i])
                    except Exception:
                        r = 0.0
                    best = None
                    best_score = float("inf")
                    for k in (-2, -1, 0, 1, 2):
                        cand = float(a) + 360.0 * float(k)
                        cand_clamped = max(mn2, min(mx2, cand))
                        score = abs(cand_clamped - r)
                        if score < best_score:
                            best_score = score
                            best = cand_clamped
                    if best is None:
                        best = max(mn2, min(mx2, float(a)))
                    normalized.append(float(best))
                    clamped.append((i + 1, float(a), float(best), float(mn2), float(mx2)))
                else:
                    bad.append((i + 1, a, mn2, mx2))
                    normalized.append(a)
            else:
                normalized.append(float(v))

        if bad and strict:
            msg = "; ".join([f"J{j}:{a:.2f}° 不在[{mn:.2f},{mx:.2f}]内" for j, a, mn, mx in bad])
            return False, normalized, msg

        if clamped:
            try:
                msg = "; ".join([f"J{j}:{a:.1f}→{b:.1f}" for j, a, b, _, _ in clamped])
            except Exception:
                msg = "clamped"
            return True, normalized, f"clamp:{msg}"

        # 通过（或者非 strict）
        return True, normalized, f"src={_joint_limits_cache_src or 'unknown'}"
    except Exception as e:
        return False, [float(x) for x in angles[:6]] if isinstance(angles, list) else [], f"限位检查异常: {e}"

# 线程局部变量：标记当前线程是否在执行空闲动作（用于减少终端打印）
_idle_thread_local = threading.local()

def _is_y_board(motors_dict=None) -> bool:
    """判断是否全为Y版驱动板。强制返回True，统一使用Y板逻辑。"""
    # 🔧 修改：强制返回 True，统一使用 Y 板控制逻辑
    # 原因：系统已全部更换为 Y 板，移除 X 板兼容代码
    return True

def _set_real_motors(motors, reducer_ratios=None, directions=None):
    """
    设置真实机械臂电机
    
    Args:
        motors: 电机实例字典 {motor_id: motor_instance}
        reducer_ratios: 减速比字典 {motor_id: ratio}
        directions: 方向字典 {motor_id: direction} (1=正向, -1=反向)
    """
    global _real_motors, _motor_reducer_ratios, _motor_directions
    global _last_public_motor_count, _last_real_motor_connected
    _real_motors = motors or {}
    _motor_reducer_ratios = reducer_ratios or {}
    _motor_directions = directions or {}
    
    if _real_motors:
        # 对外不展示夹爪内部电机（7号），避免上位机提示泄露
        try:
            public_count = len([mid for mid in _real_motors.keys() if int(mid) != 7])
        except Exception:
            public_count = len(_real_motors)
        # 只在“连接状态变化/数量变化”时打印一次，避免重复刷屏
        try:
            changed = (not bool(_last_real_motor_connected)) or (_last_public_motor_count != public_count)
        except Exception:
            changed = True
        _last_real_motor_connected = True
        _last_public_motor_count = public_count
        if changed:
            print(f"✅ 真实机械臂已连接 {public_count} 个电机")
    else:
        # 同理：只在状态变化时打印
        try:
            changed = bool(_last_real_motor_connected)
        except Exception:
            changed = True
        _last_real_motor_connected = False
        _last_public_motor_count = 0
        if changed:
            print("⚠️ 真实机械臂未连接")

def _param_value_equal(a, b) -> bool:
    """比较配置值是否实质相同（浮点带容差）。"""
    if isinstance(a, bool) and isinstance(b, bool):
        return a == b
    try:
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) < 1e-4
    except (TypeError, ValueError):
        pass
    return a == b


def _set_motion_params(max_speed=100, acceleration=50, deceleration=50):
    """
    设置真实机械臂运动参数
    
    Args:
        max_speed: 最大速度 (RPM)
        acceleration: 加速度 (RPM/s)
        deceleration: 减速度 (RPM/s)
    """
    global _motion_params
    new_ms = int(max_speed)
    new_acc = int(acceleration)
    new_dec = int(deceleration)
    old = dict(_motion_params)
    changed = (
        int(old.get("max_speed", -1)) != new_ms
        or int(old.get("acceleration", -1)) != new_acc
        or int(old.get("deceleration", -1)) != new_dec
    )
    _motion_params = {
        "max_speed": new_ms,
        "acceleration": new_acc,
        "deceleration": new_dec,
    }
    if changed:
        print(f"⚙️ 运动参数已更新: 速度={new_ms}RPM, 加速度={new_acc}RPM/s, 减速度={new_dec}RPM/s")

def _get_motion_params():
    """
    获取当前运动参数
    
    Returns:
        dict: 运动参数字典
    """
    global _motion_params
    return _motion_params.copy()


def get_fast_observation_motion_timing() -> Dict[str, Any]:
    """返回快速观察等待动作的当前节奏参数。"""
    global _fast_observation_timing
    return dict(_fast_observation_timing or {})


def _set_grasp_params(**kwargs):
    """
    设置抓取参数
    
    Args:
        yaw: 抓取姿态Yaw角
        pitch: 抓取姿态Pitch角
        roll: 抓取姿态Roll角
        use_dynamic_pose: 姿态控制模式（False=固定姿态，True=动态姿态）
        tcp_offset_x: TCP修正X偏移量（毫米）
        tcp_offset_y: TCP修正Y偏移量（毫米）
        tcp_offset_z: TCP修正Z偏移量（毫米）
        grasp_depth: 抓取深度（毫米）
    """
    global _grasp_params
    changed: list = []
    for key, value in kwargs.items():
        if key not in _grasp_params:
            continue
        old = _grasp_params[key]
        if _param_value_equal(old, value):
            continue
        _grasp_params[key] = value
        changed.append((key, old, value))
    if not changed:
        return
    label_map = {
        "yaw": "Yaw",
        "pitch": "Pitch",
        "roll": "Roll",
        "use_dynamic_pose": "动态姿态",
        "tcp_offset_x": "TCP_X",
        "tcp_offset_y": "TCP_Y",
        "tcp_offset_z": "TCP_Z",
        "grasp_mode": "深度模式",
        "grasp_depth": "抓取深度",
        "visual_profile": "视觉档",
        "visual_camera_mode": "相机模式",
        "calibration_profile": "标定档",
        "depth_camera_provider": "深度相机",
        "depth_camera_rgb_index": "RGB索引",
        "depth_sampling": "深度采样",
        "depth_invalid_fallback": "深度无效策略",
        "enable_joint_limit_check": "关节限位审查",
        "joint_limit_policy": "限位策略",
    }
    parts: list = []
    for key, old, new in changed:
        lab = label_map.get(key, key)
        if key == "use_dynamic_pose":
            parts.append(f"{lab}={'开' if new else '关'}")
        else:
            parts.append(f"{lab} {old!r}→{new!r}")
    print("🎯 抓取参数已更新: " + "; ".join(parts))

def _get_grasp_params():
    """
    获取抓取参数
    
    Returns:
        dict: 抓取参数字典
    """
    global _grasp_params
    return _grasp_params.copy()


def _set_last_grasp_conversion_report(report: Optional[Dict[str, Any]]) -> None:
    """记录最近一次像素到世界坐标转换诊断，供上层失败解释复用。"""
    global _last_grasp_conversion_report
    _last_grasp_conversion_report = dict(report or {})


def _get_last_grasp_conversion_report() -> Dict[str, Any]:
    global _last_grasp_conversion_report
    return dict(_last_grasp_conversion_report or {})


def _set_last_motion_execution_report(report: Optional[Dict[str, Any]]) -> None:
    """记录最近一次底层运动执行诊断，供上层失败解释与UI日志复用。"""
    global _last_motion_execution_report
    _last_motion_execution_report = dict(report or {})


def _get_last_motion_execution_report() -> Dict[str, Any]:
    global _last_motion_execution_report
    return dict(_last_motion_execution_report or {})

def _is_joint_limit_check_enabled() -> bool:
    """关节限位审查开关（默认 True）。"""
    try:
        return bool(_grasp_params.get("enable_joint_limit_check", True))
    except Exception:
        return True

def _get_joint_limit_policy() -> str:
    """返回限位处理策略：'clamp' 或 'strict'（默认 clamp）。"""
    try:
        v = str(_grasp_params.get("joint_limit_policy", "clamp") or "clamp").strip().lower()
        return v if v in ("clamp", "strict") else "clamp"
    except Exception:
        return "clamp"

def _set_claw_params(**kwargs):
    """已废弃的兼容入口；夹爪不接受上位机参数配置。"""
    return

def _get_claw_params():
    """
    获取夹爪参数
    
    Returns:
        dict: 夹爪参数字典
    """
    global _claw_params
    return _claw_params.copy()

def _set_claw_controller(claw_controller):
    """
    设置夹爪控制器实例
    
    Args:
        claw_controller: 夹爪控制器实例或None
    """
    global _claw_controller
    previous_controller = _claw_controller
    _claw_controller = claw_controller
    if previous_controller is not _claw_controller:
        if _claw_controller:
            print("✅ 夹爪控制器已连接")
        else:
            print("⚠️ 夹爪控制器已断开")

def _get_claw_controller():
    """
    获取夹爪控制器实例
    
    Returns:
        object: 夹爪控制器实例，未连接返回None
    """
    global _claw_controller
    return _claw_controller

def _get_actual_angle(input_angle, motor_id):
    """根据减速比和方向设置计算实际发送给电机的角度"""
    # 获取对应电机的减速比和方向
    reducer_ratio = _motor_reducer_ratios.get(motor_id, 16.0)  # 默认16:1减速比
    direction = _motor_directions.get(motor_id, 1)  # 默认正向
    
    # 用户输入的是输出端角度，需要乘以减速比得到电机端角度，再应用方向修正
    motor_angle = input_angle * reducer_ratio * direction
    
    return motor_angle

def _get_real_motors():
    """获取真实机械臂电机字典"""
    global _real_motors
    return _real_motors

def _safe_get_motor_status(motor_id: int, operation_type: str = "position") -> any:
    """
    安全地获取电机状态，统一处理CAN通信冲突
    
    Args:
        motor_id: 电机ID
        operation_type: 操作类型 ("position", "in_position", "status")
        
    Returns:
        any: 根据操作类型返回相应的值，失败返回None
    """
    global _real_motors
    
    if not _real_motors or motor_id not in _real_motors:
        return None
    
    motor = _real_motors[motor_id]
    max_retries = 3
    
    for retry in range(max_retries):
        try:
            if operation_type == "position":
                return motor.get_position()
            elif operation_type == "in_position":
                return motor.is_in_position()
            elif operation_type == "status":
                # status 比较特殊，如果不是ZDT可能没有这个方法，暂时保留或使用通用状态
                if hasattr(motor, 'read_parameters'):
                    return motor.read_parameters.get_motor_status()
                return None
            else:
                return None
                
        except Exception as e:
            error_msg = str(e)
            
            # 🆕 特别处理功能码不匹配的情况
            if "功能码不匹配" in error_msg and "0xFF" in error_msg:
                # 如果收到0xFF，说明可能是同步运动命令的延迟响应
                if retry < max_retries - 1:
                    import time
                    # 对于0xFF冲突，使用更长的延迟
                    delay = 0.2 * (retry + 1)  # 200ms, 400ms, 600ms
                    time.sleep(delay)
                    continue
                else:
                    print(f"⚠️ 电机{motor_id} 多机同步命令冲突 ({operation_type}): 可能同步运动尚未完成")
                    return None
            elif "功能码不匹配" in error_msg:
                # 其他功能码冲突
                if retry < max_retries - 1:
                    import time
                    delay = 0.05 * (retry + 1)  # 50ms, 100ms, 150ms
                    time.sleep(delay)
                    continue
                else:
                    print(f"⚠️ 电机{motor_id} CAN通信冲突 ({operation_type}): {error_msg}")
                    return None
            else:
                # 其他类型错误
                if retry < max_retries - 1:
                    import time
                    delay = 0.02 * (retry + 1)  # 20ms, 40ms, 60ms
                    time.sleep(delay)
                    continue  
                else:
                    print(f"⚠️ 电机{motor_id} {operation_type}操作失败: {error_msg}")
                    return None
    
    return None

def _get_motor_reducer_ratios():
    """获取电机减速比字典"""
    global _motor_reducer_ratios
    return _motor_reducer_ratios

def _get_motor_directions():
    """获取电机方向字典"""
    global _motor_directions
    return _motor_directions

def _build_target_transform(position: List[float], orientation: List[float]) -> np.ndarray:
    """
    构建目标变换矩阵
    
    Args:
        position: 位置 [x, y, z] (毫米)
        orientation: 姿态 [yaw, pitch, roll] (度) - ZYX欧拉角顺序
        
    Returns:
        4x4变换矩阵
    """
    T = np.eye(4)
    
    # 设置位置 (毫米)
    T[:3, 3] = position
    
    # 设置姿态（从欧拉角转换为旋转矩阵）
    if orientation is not None and len(orientation) == 3:
        # 转换为弧度，注意参数顺序：[yaw, pitch, roll] -> [roll, pitch, yaw]
        yaw, pitch, roll = np.deg2rad(orientation)
        
        # 构建旋转矩阵 (ZYX顺序)
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])
        
        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])
        
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])
        
        # 组合旋转矩阵 (ZYX顺序: 先Z轴，再Y轴，最后X轴)
        R = Rz @ Ry @ Rx
        T[:3, :3] = R
    
    return T 

def _calculate_movement_timeout(
    motor_ids: list,
    target_angles: list,
    base_timeout: float = 10.0,
    max_speed_rpm: float = None,
) -> float:
    """
    根据角度变化量计算合理的超时时间
    
    Args:
        motor_ids: 电机ID列表
        target_angles: 目标角度列表
        base_timeout: 基础超时时间
        
    Returns:
        float: 计算出的超时时间
    """
    max_angle_change = 0.0
    max_motor_angle_change = 0.0
    
    # 🆕 逐个获取电机位置，避免并发冲突
    for i, motor_id in enumerate(motor_ids):
        if i < len(target_angles):
            try:
                current_pos = _get_motor_position(motor_id)
                target_angle = target_angles[i]
                angle_change = abs(target_angle - current_pos)
                max_angle_change = max(max_angle_change, angle_change)
                reducer_ratio = max(
                    0.1,
                    float(_motor_reducer_ratios.get(motor_id, 16.0) or 16.0),
                )
                max_motor_angle_change = max(
                    max_motor_angle_change,
                    angle_change * reducer_ratio,
                )
                
                # 🆕 添加小延迟，避免CAN总线冲突
                import time
                time.sleep(0.01)
                
            except Exception as e:
                # 如果获取失败，使用一个保守的估计值
                max_angle_change = max(max_angle_change, 90.0)  # 假设最大90度变化
                reducer_ratio = max(
                    0.1,
                    float(_motor_reducer_ratios.get(motor_id, 16.0) or 16.0),
                )
                max_motor_angle_change = max(
                    max_motor_angle_change,
                    90.0 * reducer_ratio,
                )
    
    # 根据最大角度变化量计算超时时间
    # 假设电机速度约为 30°/秒，为安全起见增加50%余量
    calculated_timeout = max_angle_change / 20.0 * 1.5  # 20°/秒，1.5倍安全系数

    # RPM 是电机端速度；使用现有减速比换算最长电机行程。
    try:
        speed_rpm = float(max_speed_rpm or 0.0)
        if speed_rpm > 0.0 and max_motor_angle_change > 0.0:
            cruise_time = max_motor_angle_change / (speed_rpm * 6.0)
            calculated_timeout = max(calculated_timeout, cruise_time * 1.35 + 3.0)
    except (TypeError, ValueError, ZeroDivisionError):
        pass
    
    # 保留基础下限；大行程低速轴可延长等待，但仍限制故障等待上限。
    timeout = max(base_timeout, min(calculated_timeout, 60.0))
    
    # 只在超时时间较长时才显示分析信息
    if timeout > 15.0:
        print(f"📊 预计耗时: {timeout:.1f}秒 (角度变化{max_angle_change:.0f}°)")
    return timeout

def _wait_for_motors_to_position(motor_ids: list, timeout: float = 10.0, check_interval: float = 0.1) -> bool:
    """
    等待指定电机到位
    
    Args:
        motor_ids: 电机ID列表
        timeout: 超时时间 (秒)
        check_interval: 检查间隔 (秒)
        
    Returns:
        bool: 是否所有电机都到位
    """
    global _real_motors
    
    if not _real_motors:
        return False
    
    import time
    
    # 🆕 添加初始延迟，确保同步命令处理完毕再开始检测
    time.sleep(0.2)  # 200ms初始延迟
    
    start_time = time.time()
    check_count = 0
    last_progress_time = start_time
    
    # 只在超时时间较长时才显示等待信息
    if timeout > 15.0:
        print(f"⏳ 等待电机到位 (预计{timeout:.0f}秒)")
    
    while time.time() - start_time < timeout:
        all_in_position = True
        check_count += 1
        current_time = time.time()
        
        # 只在长时间运动时显示进度（每2秒一次）
        if timeout > 15.0 and current_time - last_progress_time >= 2.0:
            elapsed = current_time - start_time
            print(f"⏳ 等待中... {elapsed:.0f}s/{timeout:.0f}s")
            last_progress_time = current_time
        
        position_status = []
        # 🆕 逐个检查电机状态，避免并发冲突
        for motor_id in motor_ids:
            if motor_id in _real_motors:
                try:
                    # 使用安全的状态获取函数
                    is_in_pos = _safe_get_motor_status(motor_id, "in_position")
                    if is_in_pos is None:
                        is_in_pos = False
                        
                    if not is_in_pos:
                        all_in_position = False
                        
                    # 🆕 添加小延迟，避免CAN总线冲突
                    time.sleep(0.01)  
                        
                except Exception as e:
                    all_in_position = False
                    # 继续检查其他电机
        
        if all_in_position:
            elapsed = time.time() - start_time
            # 只在耗时较长时显示用时信息
            if elapsed > 3.0:
                print(f"✅ 电机已到位 (用时: {elapsed:.1f}秒)")
            return True
        
        time.sleep(check_interval)
    
    # 超时时，显示详细的位置信息
    print(f"⚠️ 等待超时 ({timeout:.1f}秒)")
    return False

def _get_motor_position(motor_id: int) -> float:
    """
    获取指定电机的当前位置
    
    Args:
        motor_id: 电机ID
        
    Returns:
        float: 电机当前位置（度），获取失败返回0.0
    """
    global _real_motors
    
    if not _real_motors or motor_id not in _real_motors:
        return 0.0
    
    try:
        # 🆕 使用安全的状态获取函数
        motor_position = _safe_get_motor_status(motor_id, "position")
        
        if motor_position is None:
            return 0.0
            
        # 转换为输出端位置
        reducer_ratio = _motor_reducer_ratios.get(motor_id, 16.0)
        direction = _motor_directions.get(motor_id, 1)
        
        # 反向计算：电机端位置 -> 输出端位置
        output_position = (motor_position / direction) / reducer_ratio
        
        return output_position
    except Exception as e:
        print(f"⚠️ 获取电机{motor_id}位置异常: {e}")
        return 

def _check_target_reached(motor_ids: list, target_angles: list, tolerance: float = 2.0) -> bool:
    """
    检查电机是否到达目标角度
    
    Args:
        motor_ids: 电机ID列表
        target_angles: 目标角度列表（输出端角度）
        tolerance: 允许误差（度）
        
    Returns:
        bool: 是否所有电机都到达目标位置
    """
    if len(motor_ids) != len(target_angles):
        return False
    
    for motor_id, target_angle in zip(motor_ids, target_angles):
        current_position = _get_motor_position(motor_id)
        error = abs(current_position - target_angle)
        
        if error > tolerance:
            print(f"⚠️ 电机{motor_id}: 当前位置{current_position:.2f}°, 目标{target_angle:.2f}°, 误差{error:.2f}°")
            return False
    
    return True 

def _set_current_camera_frame(frame):
    """
    设置当前摄像头帧（由GUI调用）
    
    Args:
        frame: OpenCV图像帧
    """
    global _current_camera_frame
    _current_camera_frame = frame


def _set_current_depth_frame(depth_frame):
    """
    设置当前深度帧（由 GUI / 深度相机线程调用）

    Args:
        depth_frame: 深度图 numpy.ndarray，单位通常为毫米；无数据时可传 None
    """
    global _current_depth_frame
    _current_depth_frame = depth_frame


def _get_current_depth_frame():
    """
    获取当前深度帧

    Returns:
        numpy.ndarray: 当前深度图，未设置返回 None
    """
    global _current_depth_frame
    return _current_depth_frame


def _set_current_camera_intrinsics(intrinsics):
    """
    设置当前相机内参（可为 dataclass / dict）
    """
    global _current_camera_intrinsics
    _current_camera_intrinsics = intrinsics


def _get_current_camera_intrinsics():
    """
    获取当前相机内参
    """
    global _current_camera_intrinsics
    return _current_camera_intrinsics


def _set_current_camera_source(source):
    """
    设置当前相机数据来源标记，如 opencv / orbbec
    """
    global _current_camera_source
    _current_camera_source = source


def _get_current_camera_source():
    """
    获取当前相机数据来源标记
    """
    global _current_camera_source
    return _current_camera_source


def _set_current_camera_timestamp(timestamp):
    """
    设置当前观测时间戳
    """
    global _current_camera_timestamp
    _current_camera_timestamp = timestamp


def _get_current_camera_timestamp():
    """
    获取当前观测时间戳
    """
    global _current_camera_timestamp
    return _current_camera_timestamp


def _set_current_camera_observation(
    *,
    frame=_UNSET,
    depth_frame=_UNSET,
    intrinsics=_UNSET,
    source=_UNSET,
    timestamp=_UNSET,
):
    """
    一次性更新当前相机观测数据，避免 GUI 层分散写入。
    """
    if frame is not _UNSET:
        _set_current_camera_frame(frame)
    if depth_frame is not _UNSET:
        _set_current_depth_frame(depth_frame)
    if intrinsics is not _UNSET:
        _set_current_camera_intrinsics(intrinsics)
    if source is not _UNSET:
        _set_current_camera_source(source)
    if timestamp is not _UNSET:
        _set_current_camera_timestamp(timestamp)


def _get_current_camera_observation() -> Dict[str, Any]:
    """
    获取当前完整相机观测（RGB / Depth / 内参 / 来源 / 时间戳）。
    """
    return {
        "frame": _get_current_camera_frame(),
        "depth_frame": _get_current_depth_frame(),
        "intrinsics": _get_current_camera_intrinsics(),
        "source": _get_current_camera_source(),
        "timestamp": _get_current_camera_timestamp(),
    }

def _get_current_camera_frame():
    """
    获取当前摄像头帧
    
    Returns:
        numpy.ndarray: 当前帧图像，未设置返回None
    """
    global _current_camera_frame
    return _current_camera_frame

def _set_camera_id(camera_id):
    """
    设置摄像头ID（由GUI调用）
    
    Args:
        camera_id: 摄像头设备ID
    """
    global _camera_id
    _camera_id = camera_id

def _get_camera_id():
    """
    获取摄像头ID
    
    Returns:
        int: 摄像头设备ID
    """
    global _camera_id
    return _camera_id 

def _save_frame_to_temp_file(frame):
    """
    将帧保存为临时图片文件
    
    Args:
        frame: OpenCV图像帧
        
    Returns:
        str: 临时文件路径，失败返回None
    """
    try:
        # 创建临时文件
        temp_fd, temp_path = tempfile.mkstemp(suffix='.jpg', prefix='vision_analysis_')
        os.close(temp_fd)  # 关闭文件描述符，让OpenCV来写入
        
        # 保存图像
        success = cv2.imwrite(temp_path, frame)
        if success:
            return temp_path
        else:
            # 如果保存失败，删除临时文件
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            return None
            
    except Exception as e:
        print(f"❌ 保存临时图片失败: {e}")
        return None


def _resolve_calibration_profile(grasp_mode: Optional[str] = None) -> str:
    grasp_mode_text = str(grasp_mode or _grasp_params.get("grasp_mode", "fixed") or "fixed").strip().lower()
    return "depth" if grasp_mode_text == "depth" else "default"


def _load_calibration_params(grasp_mode: Optional[str] = None):
    """按当前抓取模式加载标定参数。"""
    try:
        import json

        profile = _resolve_calibration_profile(grasp_mode)
        candidate_paths = [resolve_calibration_config_path(profile)]
        if profile != "default":
            candidate_paths.append(resolve_calibration_config_path("default"))

        last_error = None
        for config_path in candidate_paths:
            try:
                if not os.path.exists(config_path):
                    continue
                with open(config_path, "r", encoding="utf-8") as f:
                    calibration_params = json.load(f)
                return calibration_params
            except Exception as exc:
                last_error = exc
                continue

        if last_error is not None:
            raise last_error
        raise FileNotFoundError("未找到可用的标定参数文件")
    except Exception:
        return None


def _get_calibration_params():
    """
    获取相机标定参数
    
    Returns:
        dict: 标定参数字典，失败返回None
    """
    return _load_calibration_params()


def _convert_pixel_to_world_coords(pixel_x, pixel_y, calibration_params, current_pose, tcp_x=0.0, tcp_y=0.0, tcp_z=0.0):
    result = _convert_pixel_to_world_coords_ex(
        pixel_x,
        pixel_y,
        calibration_params,
        current_pose,
        tcp_x=tcp_x,
        tcp_y=tcp_y,
        tcp_z=tcp_z,
    )
    if not result:
        return None
    world_coords = result.get("world_coords")
    return tuple(world_coords) if world_coords else None


def _normalize_depth_intrinsics(intrinsics: Any) -> Optional[Dict[str, float]]:
    """统一读取深度内参字段。"""
    if intrinsics is None:
        return None
    fields = ("fx_depth", "fy_depth", "cx_depth", "cy_depth")
    try:
        if isinstance(intrinsics, dict):
            if all(k in intrinsics for k in fields):
                return {k: float(intrinsics[k]) for k in fields}
            if all(k in intrinsics for k in ("fx", "fy", "cx", "cy")):
                return {
                    "fx_depth": float(intrinsics["fx"]),
                    "fy_depth": float(intrinsics["fy"]),
                    "cx_depth": float(intrinsics["cx"]),
                    "cy_depth": float(intrinsics["cy"]),
                }
            return None
        return {k: float(getattr(intrinsics, k)) for k in fields}
    except Exception:
        return None


def _sample_depth_mm_from_frame(
    depth_frame: Any,
    pixel_x: float,
    pixel_y: float,
    *,
    rgb_shape: Optional[Tuple[int, int]] = None,
    sampling: str = "roi_median",
) -> Optional[float]:
    """从深度图中按像素位置采样深度值（毫米）。"""
    if not isinstance(depth_frame, np.ndarray) or depth_frame.ndim != 2:
        return None
    h, w = depth_frame.shape[:2]
    if h <= 0 or w <= 0:
        return None

    u = float(pixel_x)
    v = float(pixel_y)
    if rgb_shape and len(rgb_shape) >= 2:
        rgb_h = max(1, int(rgb_shape[0]))
        rgb_w = max(1, int(rgb_shape[1]))
        u = u * float(w) / float(rgb_w)
        v = v * float(h) / float(rgb_h)

    cx = max(0, min(int(round(u)), w - 1))
    cy = max(0, min(int(round(v)), h - 1))
    sampling = str(sampling or "roi_median").strip().lower()
    if sampling == "center":
        value = float(depth_frame[cy, cx])
        return value if value > 0 and np.isfinite(value) else None

    half_w = max(1, int(w * 0.01))
    half_h = max(1, int(h * 0.01))
    roi = depth_frame[max(0, cy - half_h):min(h, cy + half_h + 1), max(0, cx - half_w):min(w, cx + half_w + 1)]
    if roi.size == 0:
        return None
    valid = roi[(roi > 0) & np.isfinite(roi)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def _capture_depth_camera_observation(
    *,
    provider: str = "orbbec",
    rgb_camera_index: int = 1,
) -> Optional[Dict[str, Any]]:
    """按需采一帧深度相机观测。"""
    try:
        from Embodied_SDK.Horizon_Core.core.vision.depth_camera import create_depth_camera
    except Exception as e:
        print(f"❌ 无法导入深度相机模块: {e}")
        return None

    camera = None
    try:
        camera = create_depth_camera(str(provider or "orbbec"), rgb_camera_index=int(rgb_camera_index))
        if camera is None or not camera.connect():
            print(f"❌ 无法连接深度相机 provider={provider}")
            return None
        packet = camera.read() if hasattr(camera, "read") else None
        if packet is not None:
            frame = getattr(packet, "rgb", None)
            depth_frame = getattr(packet, "depth", None)
            timestamp = getattr(packet, "timestamp", None)
        else:
            frame = camera.read_rgb()
            depth_frame = camera.read_depth()
            timestamp = None
        if frame is None or depth_frame is None:
            return None
        intrinsics = camera.get_intrinsics() if hasattr(camera, "get_intrinsics") else None
        return {
            "frame": frame.copy() if hasattr(frame, "copy") else frame,
            "depth_frame": depth_frame.copy() if hasattr(depth_frame, "copy") else depth_frame,
            "intrinsics": intrinsics,
            "source": str(provider or "depth_camera"),
            "timestamp": timestamp,
        }
    except Exception as e:
        print(f"❌ 深度相机采样失败: {e}")
        return None
    finally:
        try:
            if camera is not None:
                camera.disconnect()
        except Exception:
            pass


def _resolve_depth_observation_for_grasp() -> Optional[Dict[str, Any]]:
    """获取当前抓取应使用的深度观测。优先当前缓存，其次临时采样。"""
    grasp_params = _get_grasp_params()
    observation = _get_current_camera_observation() or {}
    if (
        isinstance(observation, dict)
        and observation.get("depth_frame") is not None
        and observation.get("intrinsics") is not None
    ):
        return observation
    if str(os.environ.get("HORIZON_FAST_DISABLE_DEPTH_CAMERA_CAPTURE", "")).strip().lower() in {"1", "true", "yes", "on"}:
        print("WebUI owns the depth camera; skip private depth-camera capture for grasp.")
        return None
    return _capture_depth_camera_observation(
        provider=str(grasp_params.get("depth_camera_provider", "orbbec") or "orbbec"),
        rgb_camera_index=int(grasp_params.get("depth_camera_rgb_index", 1) or 1),
    )


def _convert_pixel_to_world_coords_ex(
    pixel_x,
    pixel_y,
    calibration_params,
    current_pose,
    tcp_x=0.0,
    tcp_y=0.0,
    tcp_z=0.0,
    *,
    depth_frame: Any = None,
    intrinsics: Any = None,
    rgb_shape: Optional[Tuple[int, int]] = None,
    grasp_mode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    将像素坐标转换为世界坐标系坐标
    参考vision_grasp_widget.py的convert_coordinates方法
    
    Args:
        pixel_x: 像素x坐标
        pixel_y: 像素y坐标  
        calibration_params: 标定参数字典
        current_pose: 当前机械臂末端位姿
        tcp_x: TCP修正X偏移量，毫米
        tcp_y: TCP修正Y偏移量，毫米
        tcp_z: TCP修正Z偏移量，毫米
        
    Returns:
        tuple: (世界x, 世界y, 世界z) 毫米坐标，失败返回None
    """
    try:
        global _grasp_params
        grasp_mode_text = str(grasp_mode or _grasp_params.get("grasp_mode", "fixed") or "fixed").strip().lower()
        _set_last_grasp_conversion_report(
            {
                "success": False,
                "status": "running",
                "grasp_mode": grasp_mode_text,
            }
        )
        # 获取单相机参数
        one_config = calibration_params.get("one", {})
        if not one_config:
            print("❌ 未找到单相机标定参数")
            _set_last_grasp_conversion_report(
                {
                    "success": False,
                    "status": "failed",
                    "code": "missing_single_camera_config",
                    "reason": "未找到单相机标定参数",
                    "grasp_mode": grasp_mode_text,
                }
            )
            return None
        
        # 获取相机内参
        camera_matrix_data = one_config.get("camera_matrix", [])
        if not camera_matrix_data:
            print("❌ 未找到相机矩阵参数")
            _set_last_grasp_conversion_report(
                {
                    "success": False,
                    "status": "failed",
                    "code": "missing_camera_matrix",
                    "reason": "未找到相机矩阵参数",
                    "grasp_mode": grasp_mode_text,
                }
            )
            return None
        
        camera_matrix = np.array(camera_matrix_data, dtype=np.float64)
        grasp_depth_mm = float(_grasp_params.get("grasp_depth", 300.0) or 300.0)
        depth_mode_used = "fixed"
        depth_info = f"固定深度: {grasp_depth_mm:.1f}mm"
        sampled_depth_mm: Optional[float] = None

        if grasp_mode_text == "depth":
            observation = None
            if depth_frame is not None and intrinsics is not None:
                observation = {
                    "depth_frame": depth_frame,
                    "intrinsics": intrinsics,
                    "frame": None,
                }
            else:
                observation = _resolve_depth_observation_for_grasp()
            if observation:
                depth_frame = observation.get("depth_frame")
                intrinsics = observation.get("intrinsics")
                if rgb_shape is None:
                    try:
                        frame = observation.get("frame")
                        if frame is not None:
                            rgb_shape = tuple(frame.shape[:2])
                    except Exception:
                        rgb_shape = None
                sampled_depth_mm = _sample_depth_mm_from_frame(
                    depth_frame,
                    pixel_x,
                    pixel_y,
                    rgb_shape=rgb_shape,
                    sampling=str(_grasp_params.get("depth_sampling", "roi_median") or "roi_median"),
                )
            if sampled_depth_mm is not None and sampled_depth_mm > 0:
                Z_mm = float(sampled_depth_mm)
                depth_mode_used = "depth"
                depth_info = f"真实深度: {Z_mm:.1f}mm"
            else:
                fallback_mode = str(_grasp_params.get("depth_invalid_fallback", "fixed") or "fixed").strip().lower()
                if fallback_mode == "fail":
                    print("❌ 深度模式启用，但当前像素无有效深度且禁止回退")
                    _set_last_grasp_conversion_report(
                        {
                            "success": False,
                            "status": "failed",
                            "code": "depth_invalid_no_fallback",
                            "reason": "真实深度模式下当前像素无有效深度，且策略禁止回退固定深度",
                            "grasp_mode": grasp_mode_text,
                            "depth_mode_used": "depth_invalid",
                            "depth_info": "真实深度无效，且禁止回退固定深度",
                            "sampled_depth_mm": None,
                            "fallback_mode": fallback_mode,
                        }
                    )
                    return None
                Z_mm = grasp_depth_mm
                depth_mode_used = "depth_fallback_fixed"
                depth_info = f"真实深度无效，回退固定深度: {Z_mm:.1f}mm"
        else:
            Z_mm = grasp_depth_mm

        # 打印一次本次转换使用的深度（节流避免刷屏）
        try:
            import time as _t
            last_t = getattr(_convert_pixel_to_world_coords, "_last_depth_log_t", 0.0)
            if _t.time() - float(last_t) > 2.0:
                print(f"📏 [Embodied] 像素->世界坐标转换使用深度: {depth_info}")
                setattr(_convert_pixel_to_world_coords, "_last_depth_log_t", _t.time())
        except Exception:
            pass
        
        # 计算相机坐标（毫米）
        if grasp_mode_text == "depth":
            depth_intr = _normalize_depth_intrinsics(intrinsics)
        else:
            depth_intr = None
        if depth_intr is not None and isinstance(depth_frame, np.ndarray) and depth_frame.ndim == 2:
            dh, dw = depth_frame.shape[:2]
            u_depth = float(pixel_x)
            v_depth = float(pixel_y)
            if rgb_shape and len(rgb_shape) >= 2:
                rgb_h = max(1, int(rgb_shape[0]))
                rgb_w = max(1, int(rgb_shape[1]))
                u_depth = u_depth * float(dw) / float(rgb_w)
                v_depth = v_depth * float(dh) / float(rgb_h)
            fx = depth_intr["fx_depth"]
            fy = depth_intr["fy_depth"]
            cx = depth_intr["cx_depth"]
            cy = depth_intr["cy_depth"]
            X_mm = (u_depth - cx) * Z_mm / fx
            Y_mm = (v_depth - cy) * Z_mm / fy
        else:
            fx = camera_matrix[0, 0]
            fy = camera_matrix[1, 1]
            cx = camera_matrix[0, 2]
            cy = camera_matrix[1, 2]
            X_mm = (pixel_x - cx) * Z_mm / fx
            Y_mm = (pixel_y - cy) * Z_mm / fy
        
        # 相机坐标（齐次，毫米单位）
        P_camera_homogeneous = np.array([X_mm, Y_mm, Z_mm, 1.0], dtype=np.float64).reshape(4, 1)
        
        # 获取手眼标定矩阵
        RT_camera2end = np.array(calibration_params.get("eyeinhand", {}).get("RT_camera2end", []), dtype=np.float64)
        if RT_camera2end.size == 0:
            print("❌ 未找到手眼标定参数")
            _set_last_grasp_conversion_report(
                {
                    "success": False,
                    "status": "failed",
                    "code": "missing_eye_in_hand",
                    "reason": "未找到手眼标定参数",
                    "grasp_mode": grasp_mode_text,
                    "depth_mode_used": depth_mode_used,
                    "depth_info": depth_info,
                    "sampled_depth_mm": float(sampled_depth_mm) if sampled_depth_mm is not None else None,
                }
            )
            return None
            
        RT_camera2end = RT_camera2end.reshape(4, 4)
        RT_camera2end[0:3, 3] = RT_camera2end[0:3, 3] * 1000.0   # 转成毫米
        
        # 相机坐标 -> 末端坐标（毫米）
        P_end_homogeneous = RT_camera2end @ P_camera_homogeneous
        
        # 获取当前机械臂末端位姿
        # current_pose = _get_current_arm_pose()
        
        # 末端到基底
        RT_end2base = _pose_to_homogeneous_matrix(current_pose)
        
        # 末端坐标转基底坐标
        P_base_homogeneous = RT_end2base @ P_end_homogeneous
        
        # 坐标系转换调整 - 统一使用毫米作为单位
        x_base_mm = P_base_homogeneous[0, 0]  # 毫米单位
        y_base_mm = P_base_homogeneous[1, 0]  
        z_base_mm = P_base_homogeneous[2, 0]   # Z轴取反
        
        # 应用TCP修正 - 在基底坐标系中应用偏移量
        tcp_corrected_x = x_base_mm + tcp_x  # 基底坐标系X轴偏移
        tcp_corrected_y = y_base_mm + tcp_y  # 基底坐标系Y轴偏移
        tcp_corrected_z = z_base_mm + tcp_z  # 基底坐标系Z轴偏移
        
        report = {
            "success": True,
            "status": "success",
            "grasp_mode": grasp_mode_text,
            "depth_mode_used": depth_mode_used,
            "depth_info": depth_info,
            "sampled_depth_mm": float(sampled_depth_mm) if sampled_depth_mm is not None else None,
            "fallback_mode": str(_grasp_params.get("depth_invalid_fallback", "fixed") or "fixed"),
        }
        _set_last_grasp_conversion_report(report)
        return {
            "world_coords": (tcp_corrected_x, tcp_corrected_y, tcp_corrected_z),
            "camera_coords_mm": (float(X_mm), float(Y_mm), float(Z_mm)),
            "depth_mm": float(Z_mm),
            "depth_mode_used": depth_mode_used,
            "depth_info": depth_info,
            "sampled_depth_mm": float(sampled_depth_mm) if sampled_depth_mm is not None else None,
        }
        
    except Exception as e:
        print(f"❌ 像素坐标转换失败: {e}")
        _set_last_grasp_conversion_report(
            {
                "success": False,
                "status": "failed",
                "code": "convert_exception",
                "reason": str(e),
                "grasp_mode": str(grasp_mode or _grasp_params.get("grasp_mode", "fixed") or "fixed"),
            }
        )
        return None


def _get_current_arm_pose():
    """
    获取当前机械臂末端位姿
    
    Returns:
        list: [x, y, z, yaw, pitch, roll] 位姿，失败返回None
    """
    global _real_motors
    if not _real_motors:
        print("❌ 机械臂未连接")
        return None
        
    try:
        # 获取当前所有关节角度
        current_joint_angles = []
        for i in range(6):
            motor_id = i + 1
            if motor_id in _real_motors:
                motor = _real_motors[motor_id]
                # 读取当前位置（使用通用接口）
                position = motor.get_position()
                # 考虑减速比和方向，转换为输出端角度
                ratio = _motor_reducer_ratios.get(motor_id, 1.0)
                direction = _motor_directions.get(motor_id, 1.0)
                output_position = (position * direction) / ratio
                current_joint_angles.append(output_position)
            else:
                current_joint_angles.append(0.0)
        
        # 使用正运动学计算当前末端位姿
        try:
            kinematics = create_configured_kinematics()

            # 计算正运动学
            transform_matrix = kinematics.forward_kinematics(current_joint_angles)
            
            # 从变换矩阵提取位置和姿态
            position = transform_matrix[:3, 3]  # 位置 (mm)
            rotation_matrix = transform_matrix[:3, :3]  # 旋转矩阵
            
            # 将旋转矩阵转换为欧拉角 (ZYX顺序)
            euler_angles = _rotation_matrix_to_euler(rotation_matrix)
            
            # 构建位姿 [x(mm), y(mm), z(mm), yaw(deg), pitch(deg), roll(deg)]
            current_pose = [
                position[0], position[1], position[2],  # 位置
                euler_angles[0], euler_angles[1], euler_angles[2]  # 姿态
            ]
            
            return current_pose
            
        except Exception as e:
            print(f"❌ 正运动学计算失败: {e}")
            return None
            
    except Exception as e:
        print(f"❌ 获取机械臂位姿失败: {e}")
        return None


def _pose_to_homogeneous_matrix(pose):
    """
    将位姿转换为齐次变换矩阵（统一使用毫米单位）
    
    Args:
        pose: [x, y, z, yaw, pitch, roll] 位姿
        
    Returns:
        numpy.ndarray: 4x4齐次变换矩阵
    """
    x, y, z, yaw, pitch, roll = pose
    
    # 位置保持毫米单位
    x_mm, y_mm, z_mm = x, y, z
    
    # 角度转换为弧度
    yaw_rad = np.deg2rad(yaw)
    pitch_rad = np.deg2rad(pitch)
    roll_rad = np.deg2rad(roll)
    
    # 构建旋转矩阵 (ZYX顺序)
    cos_yaw, sin_yaw = np.cos(yaw_rad), np.sin(yaw_rad)
    cos_pitch, sin_pitch = np.cos(pitch_rad), np.sin(pitch_rad)
    cos_roll, sin_roll = np.cos(roll_rad), np.sin(roll_rad)
    
    R_z = np.array([[cos_yaw, -sin_yaw, 0],
                    [sin_yaw, cos_yaw, 0],
                    [0, 0, 1]])
    
    R_y = np.array([[cos_pitch, 0, sin_pitch],
                    [0, 1, 0],
                    [-sin_pitch, 0, cos_pitch]])
    
    R_x = np.array([[1, 0, 0],
                    [0, cos_roll, -sin_roll],
                    [0, sin_roll, cos_roll]])
    
    R = R_z @ R_y @ R_x
    
    # 构建齐次变换矩阵（位置使用毫米）
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = [x_mm, y_mm, z_mm]
    
    return T


def _rotation_matrix_to_euler(R):
    """
    将旋转矩阵转换为欧拉角 (ZYX顺序)
    
    Args:
        R: 3x3旋转矩阵
        
    Returns:
        list: [yaw, pitch, roll] 欧拉角（度）
    """
    # ZYX欧拉角提取
    sy = np.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    
    singular = sy < 1e-6
    
    if not singular:
        x = np.arctan2(R[2, 1], R[2, 2])  # Roll
        y = np.arctan2(-R[2, 0], sy)      # Pitch
        z = np.arctan2(R[1, 0], R[0, 0])  # Yaw
    else:
        x = np.arctan2(-R[1, 2], R[1, 1])  # Roll
        y = np.arctan2(-R[2, 0], sy)       # Pitch
        z = 0                              # Yaw
    
    # 转换为度
    return [np.rad2deg(z), np.rad2deg(y), np.rad2deg(x)]  # [yaw, pitch, roll]


def _extract_json_from_response(response: str) -> str:
    """
    从AI回复中提取JSON部分（与hierarchical_decision_system保持一致）
    
    Args:
        response: AI的原始回复
        
    Returns:
        str: 提取的JSON字符串
    """
    text = str(response or "").strip()
    if not text:
        return ""

    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start_idx = -1
    start_ch = ""
    for idx, ch in enumerate(text):
        if ch in "{[":
            start_idx = idx
            start_ch = ch
            break
    if start_idx == -1:
        return text

    open_to_close = {"{": "}", "[": "]"}
    stack = [open_to_close[start_ch]]
    in_string = False
    escape = False
    for idx in range(start_idx + 1, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch in "{[":
            stack.append(open_to_close[ch])
            continue
        if ch in "}]":
            if stack and ch == stack[-1]:
                stack.pop()
                if not stack:
                    return text[start_idx : idx + 1]
            else:
                break

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_start < obj_end:
        return text[obj_start : obj_end + 1]
    return text


def is_valid_solution(angles: List[float]) -> bool:
    """
    检查解是否有效：必须满足配置的关节限位（防止超限撞击）
    
    Args:
        angles: 关节角度列表
        
    Returns:
        bool: 解是否有效
    """
    if not isinstance(angles, list) or len(angles) < 6:
        return False

    ok = _check_joint_limits(angles[:6], margin_deg=0.0)
    if ok:
        return True
    return False


def select_best_solution(solutions: List, reference_angles: Optional[List[float]] = None) -> Optional[List[float]]:
    """
    选择最优的逆运动学解：
    - 必须满足配置的关节限位；可用 ±360 等价投影落回限位区间的候选才有效
    - **拒绝**任何依赖「硬掐到限位边界」（detail 以 clamp: 开头）的候选：裁切后 TCP 不再对应原目标，不得执行
    - 在合格候选里选最接近 reference_angles（默认当前关节角）的解，保证连续性
    
    Args:
        solutions: 逆运动学解列表
        
    Returns:
        Optional[List[float]]: 最优解，如果无有效解则返回None
    """
    if not solutions:
        return None

    ref = reference_angles
    if (ref is None) or (not isinstance(ref, list)) or len(ref) < 6:
        ref = _get_current_joint_angles_output()
    if (ref is None) or (not isinstance(ref, list)) or len(ref) < 6:
        ref = [0.0] * 6

    best = None
    best_dist = float("inf")
    best_detail = ""
    skipped_clamp = 0

    for sol in solutions:
        if sol is None:
            continue
        try:
            if isinstance(sol, np.ndarray):
                cand = sol.tolist()
            else:
                cand = list(sol)
        except Exception:
            continue
        if len(cand) < 6:
            continue

        ok, normalized, detail = _check_and_normalize_joint_angles(
            cand[:6],
            reference_angles=ref,
            margin_deg=0.0,
            strict=(_get_joint_limit_policy() == "strict"),
        )
        if not ok:
            continue
        # 视觉/深度给出的位姿与臂形不兼容时，IK 常落在限位外；裁切后已不是真实逆解，禁止当作抓取目标
        if isinstance(detail, str) and detail.startswith("clamp:"):
            skipped_clamp += 1
            continue

        # 距离：与 reference 的 L2（已投影到限位，不再额外 wrap）
        try:
            d2 = 0.0
            for i in range(6):
                diff = float(normalized[i]) - float(ref[i])
                d2 += diff * diff
        except Exception:
            d2 = 0.0

        if d2 < best_dist:
            best_dist = d2
            best = normalized
            best_detail = detail

    if best is None:
        if skipped_clamp > 0:
            print(
                f"❌ 逆运动学：已拒绝 {skipped_clamp} 个「依赖限位裁切」的候选（裁切后 TCP 不再对应原目标）。"
                "若仍无可用解，说明检测落点与当前臂形/限位无连续可行逆解；可关动态姿态、改抓取参数或换规划。"
            )
        else:
            print("❌ 未找到满足关节限位的逆运动学解")
        return None

    try:
        print(f"🎯 选择最优解（限位已校验，未使用裁切凑解）: dist={best_dist:.2f}, {best_detail}")
    except Exception:
        pass
    return best


def set_emergency_stop_flag(flag: bool = True):
    """
    设置全局紧急停止标志
    
    Args:
        flag: 停止标志，True表示紧急停止，False表示恢复正常
    """
    global _emergency_stop_flag
    _emergency_stop_flag = flag
    # 解除急停视为新一轮可执行运动：同步清除「运动中止」，避免上一轮流式任务残留 abort 卡死后续 v_r_o 扫描
    if not flag:
        clear_global_motion_abort()


def is_emergency_stop_active() -> bool:
    """
    检查是否处于紧急停止状态
    
    Returns:
        bool: True表示紧急停止激活，False表示正常状态
    """
    global _emergency_stop_flag
    return _emergency_stop_flag


def set_idle_silent_mode(enabled: bool = True):
    """
    设置当前线程的空闲动作静默模式（减少终端打印）
    只影响调用此函数的线程，不影响其他线程（如正常指令执行）
    
    Args:
        enabled: True=启用静默模式，False=禁用
    """
    _idle_thread_local.is_idle = bool(enabled)


def is_idle_silent_mode() -> bool:
    """
    检查当前线程是否处于空闲动作静默模式
    
    Returns:
        bool: 当前线程是否处于静默模式
    """
    return getattr(_idle_thread_local, 'is_idle', False)


def check_emergency_stop():
    """
    检查紧急停止状态，如果激活则抛出异常
    
    Raises:
        Exception: 如果紧急停止激活
    """
    if is_emergency_stop_active():
        raise Exception("🛑 检测到紧急停止，终止当前操作")


def _return_to_initial_and_stop(reason: str = "操作失败") -> None:
    """
    机械臂回到用户定义的初始位置并设置紧急停止标志，阻止后续任务执行
    
    Args:
        reason: 停止的原因描述
    """
    print(f"🏠 {reason}，机械臂将回到初始位置")
    if is_emergency_stop_active():
        print("⏹️ 全局急停已激活，跳过自动回抓取准备位（避免与用户停止抢总线）")
        return
    if is_global_motion_abort_requested():
        print("⏹️ 已请求全局运动中止，跳过自动回抓取准备位")
        return

    # 临时清除紧急停止标志，允许机械臂回到初始位置
    try:
        set_emergency_stop_flag(False)
        print("🔄 临时清除紧急停止标志，允许机械臂回到安全位置")
    except Exception as clear_error:
        print(f"⚠️ 清除紧急停止标志失败: {clear_error}")
    
    # 让机械臂回到用户定义的初始位置
    try:
        # 导入c_a_j函数
        from . import embodied_func
        from Embodied_SDK.Horizon_Core.core.user_initial_position import load_initial_position

        initial_position = load_initial_position(1)
        success = embodied_func.c_a_j(initial_position)
        if success:
            print("✅ 机械臂已回到初始位置")
        else:
            print("⚠️ 机械臂回到初始位置失败")
    except Exception as return_error:
        print(f"❌ 机械臂回到初始位置异常: {return_error}")
    
    # 是否需要重新设置紧急停止标志：
    # - 运动失败类问题（可能存在机械/通信/到位异常）应更保守：阻止后续动作
    # - 识别失败/未找到目标等“非运动安全问题”，允许继续对话与待机（按用户交互预期）
    need_stop = False
    try:
        r = str(reason or "")
        if ("机械臂运动失败" in r) or ("未连接真实机械臂" in r):
            need_stop = True
    except Exception:
        need_stop = True

    if need_stop:
        # 运动失败/未连接等安全风险：阻断后续任务
        try:
            set_emergency_stop_flag(True)
            print("🛑 已设置紧急停止标志（安全原因），后续动作将不会执行")
        except Exception as flag_error:
            print(f"⚠️ 设置紧急停止标志失败: {flag_error}")
    else:
        # 非运动安全问题：允许继续对话/待机
        try:
            set_emergency_stop_flag(False)
        except Exception:
            pass


def _calculate_object_rotation_pca(frame: np.ndarray, bbox: List[int], object_desc: str) -> float:
    """
    使用PCA方法计算物体的旋转角度
    
    Args:
        frame: 摄像头图像帧
        bbox: 边界框坐标 [x1, y1, x2, y2]
        object_desc: 物体描述（用于调试信息）
        
    Returns:
        float: 物体的短边角度（度），已转换为顺时针为正的系统标准
    """
    try:
        
        # 提取bbox坐标
        x1, y1, x2, y2 = bbox
        
        # 确保坐标有效
        height, width = frame.shape[:2]
        x1 = max(0, min(x1, width))
        y1 = max(0, min(y1, height))
        x2 = max(0, min(x2, width))
        y2 = max(0, min(y2, height))
        
        print(f"📏 裁剪区域: ({x1}, {y1}) -> ({x2}, {y2})")
        
        # 步骤1: 裁剪图像到ROI区域
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            print("❌ ROI区域为空")
            return 0.0
        
        # 步骤2: 物体分割（二值化）
        # 转换为灰度图
        if len(roi.shape) == 3:
            roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        else:
            roi_gray = roi.copy()
        
        # 使用自适应阈值或Otsu阈值进行二值化
        try:
            # 尝试使用Otsu自动阈值
            _, binary_mask = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        except:
            # 备用方案：使用固定阈值
            _, binary_mask = cv2.threshold(roi_gray, 128, 255, cv2.THRESH_BINARY)
        
        # 形态学操作，去除噪声
        kernel = np.ones((3, 3), np.uint8)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        
        
        # 步骤3: 提取物体像素坐标
        # 找到所有白色像素点的坐标
        white_pixels = cv2.findNonZero(binary_mask)
        
        if white_pixels is None or len(white_pixels) < 10:
            print("❌ 物体像素点数量不足，使用默认角度 0°")
            return 0.0
        
        # 转换为适合PCA的格式: (N, 2)
        points = white_pixels.reshape(-1, 2).astype(np.float32)
        
        # 步骤4: 执行PCA
        try:
            # OpenCV的PCACompute函数只返回mean和eigenvectors两个值
            mean_out, eigenvectors = cv2.PCACompute(points, None)
            
            # 检查PCA结果的有效性
            if eigenvectors is None or len(eigenvectors) == 0:
                print("❌ PCA计算结果无效")
                return 0.0
            
        except Exception as pca_error:
            print(f"❌ PCA计算出错: {pca_error}")
            return 0.0
        
        # 步骤5: 计算主方向角度
        # 第一个特征向量指向主方向（长轴方向）
        main_direction = eigenvectors[0]  # 主方向向量
        
        # 🔧 修复方向一致性问题：
        # PCA返回的特征向量方向是任意的，我们需要统一方向约定
        # 规则：让向量总是指向右半平面（x >= 0），确保角度计算的一致性
        if main_direction[0] < 0:
            main_direction = -main_direction  # 翻转向量方向
            print(f"🔄 翻转向量方向: ({main_direction[0]:.3f}, {main_direction[1]:.3f})")
        
        # 计算该向量与水平轴的夹角（数学标准：逆时针为正）
        angle_rad = math.atan2(main_direction[1], main_direction[0])
        angle_deg = math.degrees(angle_rad)
        

        
        # 步骤6: 转换为短边角度
        # 短边与长轴垂直，所以短边角度 = 长轴角度 + 90°
        short_edge_angle = angle_deg + 90.0
        
        
        # 角度规范化到 [-90, 90] 范围
        while short_edge_angle > 90:
            short_edge_angle -= 180
            print(f"🔄 角度规范化: -{180}° → {short_edge_angle:.1f}°")
        while short_edge_angle < -90:
            short_edge_angle += 180
            print(f"🔄 角度规范化: +{180}° → {short_edge_angle:.1f}°")
        
        
        # 步骤7: 转换为系统标准（顺时针为正）
        final_angle = short_edge_angle
        
        print(f"✅ 最终角度: {final_angle:.1f}° (系统标准，顺时针为正)")
        
        return final_angle
        
    except Exception as e:
        print(f"❌ PCA角度计算失败: {e}")
        # 发生错误时返回默认角度
        return 0.0 
