#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
具身内部共享运动执行器。

职责边界：
- 服务 `MotionSDK`、`VisualGraspSDK` 等对外 SDK；
- 同时服务 `embodied_func.py`、world model 等具身内部执行链路；
- 只负责“真实底层如何下发”，不负责对外 API 命名与用户交互语义。
"""

from __future__ import annotations

import builtins
import json
import os
import time
from typing import List, Optional, Dict, Any

from . import embodied_internal


def _find_preset_actions_path() -> str:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.environ.get("HORIZON_PRESET_ACTIONS_PATH", ""),
        os.path.join(os.getcwd(), "config", "embodied_config", "preset_actions.json"),
        os.path.join(current_dir, "..", "..", "..", "..", "config", "embodied_config", "preset_actions.json"),
    ]
    probe = current_dir
    for _ in range(10):
        candidates.append(os.path.join(probe, "config", "embodied_config", "preset_actions.json"))
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    for path in candidates:
        if not path:
            continue
        resolved = os.path.abspath(path)
        if os.path.exists(resolved):
            return resolved
    return os.path.abspath(candidates[2])


def _safe_print(*args, **kwargs) -> None:
    """GUI/重定向 stdout 下 print 可能 OSError WinError 1，不可让日志反噬运动逻辑。"""
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass


print = _safe_print

try:
    from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import DriverManager

    _driver_manager = DriverManager
except Exception:
    _driver_manager = None

def _set_last_motion_execution_report(report: Optional[Dict[str, Any]]) -> None:
    try:
        setter = getattr(embodied_internal, "_set_last_motion_execution_report", None)
        if callable(setter):
            setter(report)
    except Exception:
        pass


def _get_last_motion_execution_report() -> Dict[str, Any]:
    try:
        getter = getattr(embodied_internal, "_get_last_motion_execution_report", None)
        if callable(getter):
            return dict(getter() or {})
    except Exception:
        pass
    return {}


def _clamp_gesture_pose_to_runtime_limits(joint_angles: List[float]) -> List[float]:
    """Clamp a small relative gesture against the currently loaded six-axis limits."""
    pose = [float(value) for value in list(joint_angles or [])[:6]]
    if len(pose) < 6:
        return pose
    try:
        limits = embodied_internal._load_joint_limits()
        if not isinstance(limits, list) or len(limits) != 6:
            return pose
        return [
            max(float(limits[index][0]), min(float(limits[index][1]), pose[index]))
            for index in range(6)
        ]
    except Exception:
        return pose


def _record_motion_failure(
    *,
    action: str,
    stage: str,
    error: str,
    exception: Optional[Exception] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    report: Dict[str, Any] = {
        "success": False,
        "action": str(action or ""),
        "stage": str(stage or ""),
        "error": str(error or "").strip(),
    }
    if exception is not None:
        report["exception_type"] = type(exception).__name__
        report["exception_message"] = str(exception)
    if isinstance(extra, dict) and extra:
        report.update(extra)
    _set_last_motion_execution_report(report)


def _check_joint_move_preconditions(joint_angles: List[float]) -> Optional[List[float]]:
    """执行急停与关节限位检查，返回规范化后的角度。"""
    try:
        embodied_internal.check_emergency_stop()
    except Exception as e:
        print(f"🛑 {e}")
        return None

    normalized_angles = list(joint_angles)
    try:
        if hasattr(embodied_internal, "_is_joint_limit_check_enabled") and (not embodied_internal._is_joint_limit_check_enabled()):
            pass
        elif hasattr(embodied_internal, "_check_and_normalize_joint_angles"):
            ok, normalized, detail = embodied_internal._check_and_normalize_joint_angles(
                normalized_angles,
                reference_angles=None,
                margin_deg=0.0,
                strict=(getattr(embodied_internal, "_get_joint_limit_policy", lambda: "strict")() == "strict"),
            )
            if not ok:
                if not embodied_internal.is_idle_silent_mode():
                    print(f"⛔ 关节角度超出配置限位，已拒绝下发: {detail}")
                return None
            normalized_angles = normalized
        elif hasattr(embodied_internal, "_check_joint_limits"):
            if not embodied_internal._check_joint_limits(normalized_angles, margin_deg=0.0):
                if not embodied_internal.is_idle_silent_mode():
                    print("⛔ 关节角度超出配置限位，已拒绝下发")
                return None
    except Exception:
        # 保持与旧链路兼容：限位检查异常时不直接中断，由驱动侧和到位检测兜底。
        pass

    real_motors = embodied_internal._get_real_motors()
    if not real_motors:
        if not embodied_internal.is_idle_silent_mode():
            print("❌ 未连接真实机械臂，无法执行关节控制")
        return None

    return normalized_angles


_LEGACY_TUTORIAL_GRASP_HOME = (0.0, 0.0, 0.0, 0.0, 90.0, 0.0)


def _rewrite_legacy_tutorial_grasp_home_joints(joint_angles: List[float]) -> List[float]:
    """
    大模型常套用教程里的 [0,0,0,0,90,0] 当作「抓取准备位」。
    与视觉抓取页共享配置不一致时，在真正下发前改写成当前 `grasp_ready_position`。
    """
    if not joint_angles or len(joint_angles) < 6:
        return joint_angles
    try:
        ja = [float(joint_angles[i]) for i in range(6)]
    except Exception:
        return joint_angles
    for i in range(6):
        if abs(ja[i] - _LEGACY_TUTORIAL_GRASP_HOME[i]) > 0.05:
            return joint_angles
    try:
        return list(embodied_internal.get_shared_grasp_ready_joints())
    except Exception:
        return joint_angles


def dispatch_joint_move(joint_angles: List[float], duration: float = None, *, wait_for_completion: bool = True) -> bool:
    """
    共享关节下发入口。

    说明：
    - 对外 SDK 与具身内部都复用同一套底层实现；
    - 外部业务层应通过 `MotionSDK` / `VisualGraspSDK` 间接使用，而不是直接 import 本模块。
    """
    _set_last_motion_execution_report(
        {
            "success": False,
            "action": "dispatch_joint_move",
            "stage": "start",
            "joint_angles": list(joint_angles or []),
            "duration": duration,
        }
    )
    try:
        joint_angles = _rewrite_legacy_tutorial_grasp_home_joints(list(joint_angles or []))
    except Exception:
        pass
    normalized_angles = _check_joint_move_preconditions(joint_angles)
    if normalized_angles is None:
        _record_motion_failure(
            action="dispatch_joint_move",
            stage="preconditions",
            error="关节运动前置检查未通过",
            extra={"joint_angles": list(joint_angles or []), "duration": duration},
        )
        return False

    real_motors = embodied_internal._get_real_motors()
    is_silent = embodied_internal.is_idle_silent_mode()
    if not real_motors:
        _record_motion_failure(
            action="dispatch_joint_move",
            stage="get_real_motors",
            error="未连接真实机械臂，无法执行关节控制",
            extra={"joint_angles": list(normalized_angles or []), "duration": duration},
        )

    try:
        if not is_silent:
            print(f"🎯 关节控制: {normalized_angles}")

        success_count = 0
        active_motor_ids = []

        motion_params = embodied_internal._get_motion_params()
        max_speed = motion_params["max_speed"]
        acceleration = motion_params["acceleration"]
        deceleration = motion_params["deceleration"]

        if duration is not None and duration > 0:
            if duration > 3.0:
                max_speed = int(max_speed * 0.6)
                acceleration = int(acceleration * 0.6)
                deceleration = int(deceleration * 0.6)
            elif duration < 1.5:
                max_speed = int(max_speed * 1.5)
                acceleration = int(acceleration * 1.6)
                deceleration = int(deceleration * 1.6)

        if embodied_internal._is_y_board(real_motors) and _driver_manager is not None:
            commands = []
            builder = _driver_manager.get_builder()
            try:
                try:
                    ratios = embodied_internal._get_motor_reducer_ratios() or {}
                except Exception:
                    ratios = {}
                try:
                    current_out = [embodied_internal._get_motor_position(i + 1) for i in range(6)]
                except Exception:
                    current_out = None

                weights = []
                max_delta_deg = 0.0
                for i, target_angle in enumerate(normalized_angles[:6]):
                    motor_id = i + 1
                    ratio = float(ratios.get(motor_id, 16.0) or 16.0)
                    ratio = max(0.1, ratio)
                    try:
                        if isinstance(current_out, list) and len(current_out) >= 6:
                            current_angle = float(current_out[i])
                        else:
                            current_angle = 0.0
                        delta = abs(float(target_angle) - current_angle)
                    except Exception:
                        delta = abs(float(target_angle))
                    max_delta_deg = max(max_delta_deg, float(delta))
                    weights.append(max(0.0, ratio * max(0.0, delta)))
                max_weight = max(weights) if weights else 0.0

                try:
                    soft_zone = 8.0
                    if max_delta_deg <= 0.0:
                        global_scale = 0.0
                    else:
                        x = min(1.0, max_delta_deg / soft_zone)
                        global_scale = float(x ** 0.8)
                except Exception:
                    global_scale = 1.0

                if not is_silent:
                    try:
                        last_t = getattr(dispatch_joint_move, "_last_scaled_log_t", 0.0)
                        if time.time() - float(last_t) > 2.0:
                            per_joint = []
                            for i in range(6):
                                weight = weights[i] if i < len(weights) else 0.0
                                if max_weight > 1e-6:
                                    scale = min(1.0, weight / max_weight)
                                else:
                                    scale = 0.0
                                per_joint.append(max(5, int(round(float(max_speed) * float(scale) * float(global_scale)))))
                            print(f"🧩 [Executor] Y42按减速比×Δ角缩放RPM: base={max_speed}RPM -> per_joint={per_joint}")
                            setattr(dispatch_joint_move, "_last_scaled_log_t", time.time())
                    except Exception:
                        pass

                for i, target_angle in enumerate(normalized_angles):
                    motor_id = i + 1
                    if motor_id in real_motors:
                        active_motor_ids.append(motor_id)
                        actual_angle = embodied_internal._get_actual_angle(target_angle, motor_id)
                        if builder:
                            try:
                                weight = weights[i] if i < len(weights) else 0.0
                                if max_weight > 1e-6:
                                    scale = min(1.0, weight / max_weight)
                                else:
                                    scale = 0.0
                            except Exception:
                                scale = 1.0
                            min_rpm = 5
                            min_acc = 20
                            joint_max_speed = max(int(round(float(max_speed) * float(scale) * float(global_scale))), min_rpm)
                            joint_acc = max(int(round(float(acceleration) * float(scale) * float(global_scale))), min_acc)

                            try:
                                output_cap_deg_s = 90.0
                                ratio_cap = float(ratios.get(motor_id, 16.0) or 16.0)
                                ratio_cap = max(0.1, ratio_cap)
                                rpm_cap = int(round(float(output_cap_deg_s) * float(ratio_cap) / 6.0))
                                if rpm_cap > 0:
                                    joint_max_speed = max(min_rpm, min(int(joint_max_speed), int(rpm_cap)))
                            except Exception:
                                pass

                            try:
                                func_body = builder.position_mode_trapezoid(
                                    position=actual_angle,
                                    max_speed=joint_max_speed,
                                    acceleration=joint_acc,
                                    deceleration=deceleration,
                                    is_absolute=True,
                                    multi_sync=False,
                                )
                            except Exception as trap_error:
                                _record_motion_failure(
                                    action="dispatch_joint_move",
                                    stage="position_mode_trapezoid",
                                    error=f"构建梯形速度位置命令失败: motor_id={motor_id}",
                                    exception=trap_error,
                                    extra={
                                        "motor_id": motor_id,
                                        "target_joint_angle": float(target_angle),
                                        "target_motor_angle": float(actual_angle),
                                        "duration": duration,
                                    },
                                )
                                raise
                            try:
                                sub_cmd = builder.build_single_command_bytes(motor_id, func_body)
                            except Exception as build_error:
                                _record_motion_failure(
                                    action="dispatch_joint_move",
                                    stage="build_single_command_bytes",
                                    error=f"封装单电机命令失败: motor_id={motor_id}",
                                    exception=build_error,
                                    extra={
                                        "motor_id": motor_id,
                                        "target_joint_angle": float(target_angle),
                                        "target_motor_angle": float(actual_angle),
                                        "duration": duration,
                                    },
                                )
                                raise
                            commands.append(sub_cmd)
                            success_count += 1

                if success_count == 0:
                    if not is_silent:
                        print("❌ 没有电机成功设置运动参数")
                    return False

                first_motor = list(real_motors.values())[0]
                y42_multi_failed = False
                try:
                    first_motor.multi_motor_command(commands, expected_ack_motor_id=1, wait_ack=False, mode="control")
                except Exception as multi_error:
                    _record_motion_failure(
                        action="dispatch_joint_move",
                        stage="multi_motor_command",
                        error="Y42 多电机聚合命令下发失败",
                        exception=multi_error,
                        extra={
                            "command_count": len(commands),
                            "active_motor_ids": list(active_motor_ids or []),
                            "duration": duration,
                        },
                    )
                    y42_multi_failed = True
                    if not is_silent:
                        print(f"⚠️ Y板多电机命令下发失败，回退单发: {multi_error}")

                if y42_multi_failed:
                    success_count = 0
                    active_motor_ids.clear()
                    for i, target_angle in enumerate(normalized_angles):
                        motor_id = i + 1
                        if motor_id in real_motors:
                            motor = real_motors[motor_id]
                            active_motor_ids.append(motor_id)
                            actual_angle = embodied_internal._get_actual_angle(target_angle, motor_id)
                            try:
                                motor.move_to_position(
                                    position=actual_angle,
                                    max_speed=max_speed,
                                    acceleration=acceleration,
                                    deceleration=deceleration,
                                    is_absolute=True,
                                    multi_sync=False,
                                )
                                success_count += 1
                            except Exception as e:
                                _record_motion_failure(
                                    action="dispatch_joint_move",
                                    stage="move_to_position",
                                    error=f"单电机回退下发失败: motor_id={motor_id}",
                                    exception=e,
                                    extra={
                                        "motor_id": motor_id,
                                        "target_joint_angle": float(target_angle),
                                        "target_motor_angle": float(actual_angle),
                                        "duration": duration,
                                    },
                                )
                                if not is_silent:
                                    print(f"❌ 电机 {motor_id} 设置失败: {e}")
                                continue
                else:
                    if not is_silent:
                        print(f"⚡ Y板多电机命令一次性下发 {success_count} 条")

            except Exception as y_err:
                # 仅覆盖「构建聚合命令等」阶段异常；multi_motor 已单独处理，避免 print 等误触发回退
                if not is_silent:
                    print(f"⚠️ Y板聚合路径异常，回退单发: {y_err}")
                success_count = 0
                active_motor_ids.clear()
                for i, target_angle in enumerate(normalized_angles):
                    motor_id = i + 1
                    if motor_id in real_motors:
                        motor = real_motors[motor_id]
                        active_motor_ids.append(motor_id)
                        actual_angle = embodied_internal._get_actual_angle(target_angle, motor_id)
                        try:
                            motor.move_to_position(
                                position=actual_angle,
                                max_speed=max_speed,
                                acceleration=acceleration,
                                deceleration=deceleration,
                                is_absolute=True,
                                multi_sync=False,
                            )
                            success_count += 1
                        except Exception as e:
                            _record_motion_failure(
                                action="dispatch_joint_move",
                                stage="move_to_position",
                                error=f"单电机回退下发失败: motor_id={motor_id}",
                                exception=e,
                                extra={
                                    "motor_id": motor_id,
                                    "target_joint_angle": float(target_angle),
                                    "target_motor_angle": float(actual_angle),
                                    "duration": duration,
                                },
                            )
                            if not is_silent:
                                print(f"❌ 电机 {motor_id} 设置失败: {e}")
                            continue
        else:
            first_motor = None
            commands = []
            for i, target_angle in enumerate(normalized_angles):
                motor_id = i + 1
                if motor_id not in real_motors:
                    continue
                motor = real_motors[motor_id]
                if first_motor is None:
                    first_motor = motor
                active_motor_ids.append(motor_id)
                actual_angle = embodied_internal._get_actual_angle(target_angle, motor_id)
                try:
                    try:
                        func_body = motor.command_builder.position_mode_trapezoid(
                            position=actual_angle,
                            max_speed=max_speed,
                            acceleration=acceleration,
                            deceleration=deceleration,
                            is_absolute=True,
                            multi_sync=False,
                        )
                    except Exception as trap_error:
                        _record_motion_failure(
                            action="dispatch_joint_move",
                            stage="position_mode_trapezoid",
                            error=f"构建梯形速度位置命令失败: motor_id={motor_id}",
                            exception=trap_error,
                            extra={
                                "motor_id": motor_id,
                                "target_joint_angle": float(target_angle),
                                "target_motor_angle": float(actual_angle),
                                "duration": duration,
                            },
                        )
                        raise
                    commands.append(bytes([motor_id]) + func_body)
                    success_count += 1
                    if not is_silent:
                        print(f"✅(Y42已构建) 电机{motor_id}: {target_angle:.1f}° → {actual_angle:.1f}°")
                except Exception as e:
                    if not is_silent:
                        print(f"❌ 电机 {motor_id} 构建命令失败: {e}")
                    continue

            if success_count > 0 and first_motor is not None and commands:
                try:
                    first_motor.multi_motor_command(commands, expected_ack_motor_id=1, wait_ack=False, mode="control")
                    if not is_silent:
                        print("⚡ Y42 多机同步已触发")
                except Exception as e:
                    if not is_silent:
                        print(f"⚠️ Y42 多机同步发送失败: {e}")

        if success_count == 0:
            last_report = _get_last_motion_execution_report()
            if not last_report:
                _record_motion_failure(
                    action="dispatch_joint_move",
                    stage="no_motor_command_succeeded",
                    error="没有电机成功设置运动参数",
                    extra={"joint_angles": list(normalized_angles or []), "duration": duration},
                )
            if not is_silent:
                print("❌ 没有电机成功设置运动参数")
            return False

        if not is_silent:
            print(f"⚡ 已启动 {success_count} 个电机的运动")

        if not wait_for_completion:
            _set_last_motion_execution_report(
                {
                    "success": True,
                    "action": "dispatch_joint_move",
                    "stage": "servo_dispatched",
                    "active_motor_ids": list(active_motor_ids or []),
                    "joint_angles": list(normalized_angles or []),
                    "duration": duration,
                    "wait_for_completion": False,
                }
            )
            return True

        base_timeout = (duration + 3.0) if duration else 15.0
        calculated_timeout = embodied_internal._calculate_movement_timeout(
            active_motor_ids,
            normalized_angles[: len(active_motor_ids)],
            base_timeout,
            max_speed_rpm=max_speed,
        )
        # Low-speed profiles need proportionally more settling time. Keep the
        # existing position tolerance unchanged; only avoid declaring failure
        # while a slow joint is still moving toward the requested target.
        try:
            speed_scale = min(1.0, max(0.2, float(max_speed) / 120.0))
            calculated_timeout = max(float(calculated_timeout), float(base_timeout) / speed_scale)
        except Exception:
            pass

        time.sleep(0.1)

        try:
            wait_ok = embodied_internal._wait_for_motors_to_position(active_motor_ids, timeout=calculated_timeout, check_interval=0.1)
        except Exception as wait_error:
            _record_motion_failure(
                action="dispatch_joint_move",
                stage="wait_for_motors_to_position",
                error="等待电机到位时发生异常",
                exception=wait_error,
                extra={
                    "active_motor_ids": list(active_motor_ids or []),
                    "timeout": calculated_timeout,
                    "joint_angles": list(normalized_angles or []),
                },
            )
            raise

        if wait_ok:
            _set_last_motion_execution_report(
                {
                    "success": True,
                    "action": "dispatch_joint_move",
                    "stage": "completed",
                    "active_motor_ids": list(active_motor_ids or []),
                    "joint_angles": list(normalized_angles or []),
                    "duration": duration,
                    "timeout": calculated_timeout,
                }
            )
            if not is_silent:
                print("✅ 动作完成")
            return True

        if not is_silent:
            print("⚠️ 超时检查各电机状态:")
        all_close_enough = True
        tolerance = 3.0
        for motor_id in active_motor_ids:
            current_pos = embodied_internal._get_motor_position(motor_id)
            target_angle = normalized_angles[motor_id - 1]
            error = abs(current_pos - target_angle)
            if error <= tolerance:
                continue
            if not is_silent:
                print(f"❌ 电机{motor_id}: 误差{error:.1f}°")
            all_close_enough = False

        if all_close_enough:
            _set_last_motion_execution_report(
                {
                    "success": True,
                    "action": "dispatch_joint_move",
                    "stage": "completed_with_tolerance",
                    "active_motor_ids": list(active_motor_ids or []),
                    "joint_angles": list(normalized_angles or []),
                    "duration": duration,
                    "timeout": calculated_timeout,
                }
            )
            if not is_silent:
                print("✅ 动作完成 (容忍误差内)")
            return True

        deviations = []
        for motor_id in active_motor_ids:
            try:
                current_pos = embodied_internal._get_motor_position(motor_id)
                target_angle = normalized_angles[motor_id - 1]
                deviations.append(
                    {
                        "motor_id": motor_id,
                        "current_joint_angle": float(current_pos),
                        "target_joint_angle": float(target_angle),
                        "abs_error_deg": float(abs(current_pos - target_angle)),
                    }
                )
            except Exception:
                continue
        _record_motion_failure(
            action="dispatch_joint_move",
            stage="position_not_reached",
            error="部分电机未在超时时间内到位",
            extra={
                "active_motor_ids": list(active_motor_ids or []),
                "joint_angles": list(normalized_angles or []),
                "duration": duration,
                "timeout": calculated_timeout,
                "deviations": deviations,
            },
        )
        if not is_silent:
            print("❌ 部分电机未到位")
        return False
    except Exception as e:
        existing_report = _get_last_motion_execution_report()
        if not existing_report or existing_report.get("success", False):
            _record_motion_failure(
                action="dispatch_joint_move",
                stage="dispatch_joint_move_exception",
                error="关节控制失败",
                exception=e,
                extra={"joint_angles": list(normalized_angles or []), "duration": duration},
            )
        print(f"❌ 关节控制失败: {e}")
        return False


def dispatch_claw_action(action: int, retry_times: int = 2) -> bool:
    """共享夹爪下发入口，直接操作底层夹爪控制器。"""
    try:
        embodied_internal.check_emergency_stop()
    except Exception as e:
        print(f"🛑 {e}")
        return False

    claw_controller = embodied_internal._get_claw_controller()
    if not claw_controller:
        print("❌ 夹爪未连接，无法执行抓取动作")
        return False

    try:
        if not claw_controller.is_connected():
            print("❌ 夹爪连接已断开")
            return False
    except Exception as e:
        print(f"❌ 检查夹爪连接状态失败: {e}")
        return False

    if action not in (0, 1):
        print(f"❌ 无效的夹爪动作参数: {action}，应为0（闭合）或1（张开）")
        return False

    for attempt in range(retry_times + 1):
        try:
            if attempt > 0:
                print(f"🔄 夹爪{'闭合' if action == 0 else '张开'}失败，正在重试 ({attempt}/{retry_times})...")
                try:
                    if hasattr(claw_controller, "_release_stall_protection"):
                        claw_controller._release_stall_protection()
                except Exception:
                    pass
                time.sleep(0.5)

            if action == 1:
                claw_controller.open()
                time.sleep(0.05)
                return True

            if hasattr(claw_controller, "clamp"):
                claw_controller.clamp()
            else:
                claw_controller.close()
            time.sleep(1.2)

            return True
        except (OSError, TimeoutError) as e:
            print(f"❌ 夹爪通信错误: {e}")
            if attempt < retry_times:
                time.sleep(0.5)
                continue
            return False
        except Exception as e:
            err_s = str(e)
            print(f"❌ 夹爪控制失败: {type(e).__name__}: {e}")
            if "0x3002" in err_s or "3002" in err_s:
                print(
                    "💡 提示: err_code=0x3002 表示夹爪电机侧未就绪或执行异常，"
                    "与机械臂 6 轴不同路。请查夹爪供电与 USB/CAN、是否在臂运动时总线被占满，并在上位机对夹爪单独使能/复位后重试。"
                )
            if attempt < retry_times:
                time.sleep(0.5)
                continue
            return False

    print(f"❌ 夹爪{'闭合' if action == 0 else '张开'}失败，已达到最大重试次数")
    return False


def dispatch_preset_action(action_name: str, speed: str = "normal") -> bool:
    """共享预设动作执行入口，解析动作后直接走底层关节下发。"""
    _set_last_motion_execution_report(
        {
            "success": False,
            "action": "dispatch_preset_action",
            "stage": "start",
            "preset_action": str(action_name or ""),
            "speed": str(speed or "normal"),
        }
    )
    try:
        embodied_internal.check_emergency_stop()
    except Exception as e:
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="emergency_stop",
            error="预设动作因急停被阻止",
            exception=e,
            extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
        )
        print(f"🛑 {e}")
        return False

    real_motors = embodied_internal._get_real_motors()
    if not real_motors:
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="get_real_motors",
            error="未连接真实机械臂，无法执行预设动作",
            extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
        )
        print("❌ 未连接真实机械臂，无法执行预设动作")
        return False

    try:
        print(f"🎭 执行预设动作: {action_name} (速度: {speed})")
        json_path = _find_preset_actions_path()
        if not os.path.exists(json_path):
            _record_motion_failure(
                action="dispatch_preset_action",
                stage="preset_file_missing",
                error=f"预设动作文件不存在: {json_path}",
                extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
            )
            print(f"❌ 预设动作文件不存在: {json_path}")
            return False

        with open(json_path, "r", encoding="utf-8") as f:
            preset_actions = json.load(f)

        if action_name not in preset_actions:
            _record_motion_failure(
                action="dispatch_preset_action",
                stage="unknown_preset_action",
                error=f"未知的预设动作: {action_name}",
                extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
            )
            print(f"❌ 未知的预设动作: {action_name}")
            print(f"可用动作: {list(preset_actions.keys())}")
            return False

        action_params = preset_actions[action_name]
        runtime_grasp_presets = {"抓取准备位", "视觉抓取位", "共享抓取位"}
        if str(action_name) in runtime_grasp_presets:
            joints = embodied_internal.get_shared_grasp_ready_joints()
            duration = float(action_params.get("duration", 2.0))
        else:
            joints = action_params["joints"]
            duration = action_params["duration"]

        if speed == "slow":
            duration *= 1.5
        elif speed == "fast":
            duration *= 0.7

        if isinstance(joints[0], list):
            print(f"📋 复合动作参数: {len(joints)}个子动作, 总持续时间={duration:.1f}秒")
            sub_duration = duration / len(joints)
            success_count = 0
            for i, joint_sequence in enumerate(joints):
                try:
                    embodied_internal.check_emergency_stop()
                except Exception as e:
                    print(f"🛑 {e} - 复合动作中断")
                    return False

                print(f"🎯 执行子动作 {i + 1}/{len(joints)}: {joint_sequence}")
                if dispatch_joint_move(joint_sequence, sub_duration):
                    success_count += 1
                    print(f"✅ 子动作 {i + 1} 完成")
                else:
                    last_report = _get_last_motion_execution_report()
                    _record_motion_failure(
                        action="dispatch_preset_action",
                        stage="preset_sub_action_failed",
                        error=f"复合预设子动作执行失败: {i + 1}/{len(joints)}",
                        extra={
                            "preset_action": str(action_name or ""),
                            "speed": str(speed or "normal"),
                            "sub_action_index": i + 1,
                            "sub_action_total": len(joints),
                            "sub_duration": sub_duration,
                            "joint_sequence": list(joint_sequence or []),
                            "motion_report": last_report,
                        },
                    )
                    print(f"❌ 子动作 {i + 1} 失败")

            success_rate = success_count / len(joints)
            if success_rate >= 0.5:
                _set_last_motion_execution_report(
                    {
                        "success": True,
                        "action": "dispatch_preset_action",
                        "stage": "completed",
                        "preset_action": str(action_name or ""),
                        "speed": str(speed or "normal"),
                        "success_rate": float(success_rate),
                        "sub_action_total": len(joints),
                    }
                )
                print(f"✅ 复合动作完成 (成功率: {success_rate:.1%})")
                return True
            _record_motion_failure(
                action="dispatch_preset_action",
                stage="preset_composite_failed",
                error=f"复合预设动作成功率不足: {success_rate:.1%}",
                extra={
                    "preset_action": str(action_name or ""),
                    "speed": str(speed or "normal"),
                    "success_rate": float(success_rate),
                    "sub_action_total": len(joints),
                },
            )
            print(f"❌ 复合动作失败 (成功率: {success_rate:.1%})")
            return False

        print(f"📋 动作参数: 关节角度={joints}, 持续时间={duration:.1f}秒")
        ok = dispatch_joint_move(joints, duration)
        if ok:
            _set_last_motion_execution_report(
                {
                    "success": True,
                    "action": "dispatch_preset_action",
                    "stage": "completed",
                    "preset_action": str(action_name or ""),
                    "speed": str(speed or "normal"),
                    "duration": duration,
                    "joint_sequence": list(joints or []),
                }
            )
            return True
        last_report = _get_last_motion_execution_report()
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="preset_single_move_failed",
            error="预设动作对应的关节运动执行失败",
            extra={
                "preset_action": str(action_name or ""),
                "speed": str(speed or "normal"),
                "duration": duration,
                "joint_sequence": list(joints or []),
                "motion_report": last_report,
            },
        )
        return False
    except json.JSONDecodeError as e:
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="preset_json_decode",
            error="预设动作文件解析失败",
            exception=e,
            extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
        )
        print(f"❌ JSON文件解析错误: {e}")
        return False
    except FileNotFoundError:
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="preset_file_not_found",
            error=f"预设动作文件未找到: {json_path}",
            extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
        )
        print(f"❌ 预设动作文件未找到: {json_path}")
        return False
    except Exception as e:
        _record_motion_failure(
            action="dispatch_preset_action",
            stage="dispatch_preset_action_exception",
            error="预设动作执行失败",
            exception=e,
            extra={"preset_action": str(action_name or ""), "speed": str(speed or "normal")},
        )
        print(f"❌ 预设动作执行失败: {e}")
        return False
