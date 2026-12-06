#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
关节模式（原 姿态模式2 / ATTITUDE Mode2）- 简单关节控制模式

控制逻辑：
- 旋转：IMU直接映射到关节（多轴同步运动）
  - yaw（左右转） => J1跟随转动
  - pitch（俯仰） => J5跟随转动  
  - roll（横滚） => J6跟随转动
  说明：IMU的YPR值直接映射关节运动，多轴同步（例如手柄斜着走，多个关节同时动）
  
- 平移：固定世界坐标轴运动（第三人称控制）+ 逆解
  - 摇杆前后 => 世界X轴平移；摇杆左右 => 世界Y轴平移
  - ZR/R => 世界坐标系Z轴上下运动
  
- HOME：短按=重置姿态基准；长按=回安全位
"""

from __future__ import annotations

import time
import threading
from typing import Optional, Tuple

import numpy as np


def _wrap_deg(a: float) -> float:
    """角度归一化到 [-180, 180)"""
    a = float(a)
    while a >= 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return float(a)

def _wrap_rad(a: float) -> float:
    """角度归一化到 [-pi, pi)"""
    try:
        a = float(a)
    except Exception:
        a = 0.0
    return float(np.arctan2(np.sin(a), np.cos(a)))


class JoyConAttitudeMode2:
    def __init__(self, controller, *, preferred_side: Optional[str] = None) -> None:
        self.controller = controller
        self.preferred_side = preferred_side
        self.imu_paused: bool = False

        # HOME 短/长按
        self._home_press_t: Optional[float] = None
        self._home_long_handled = False
        self._home_pressed = False
        self._home_cooldown_until = 0.0
        self._clutch_pressed = False
        self._clutch_ready = False
        self._clutch_settle_frames = 0
        self._clutch_last_error = ""
        self._clutch_last_error_log_t = 0.0
        
        # 状态变量
        self._last_log_t = 0.0
        self._last_log_sig = None  # 用于日志去重（避免重复刷屏）
        
        # 姿态基准（用于重置）
        self._yaw_base_rad = None
        self._pitch_base_rad = None
        self._roll_base_rad = None
        # Mode2：用于“IMU对齐映射”的增量低通（deg），抑制静止抖动
        self._d_rpy_lpf_deg: Optional[np.ndarray] = None

        # 关节基准（避免用 current_joint + delta 造成"追着跑/越跑越远"）
        self._j1_base_deg = None
        self._j5_base_deg = None
        self._j6_base_deg = None
        
        # 位置累加（世界坐标系）
        self._position_world_mm = None  # [x, y, z] 世界坐标累加值
        # Mode2 平移速度低通（世界坐标系 mm/s）：用于“松手不急刹”，减少僵硬感
        self._trans_vel_world_mm_s: Optional[np.ndarray] = None
        # Mode2 平移是否“刚刚在动”：用于松手时给 speed 模式下发软停，避免电机沿上一帧速度继续爬行
        self._trans_was_active: bool = False
        self._translation_reanchor_pending: bool = False
        # Mode2 平移结束后的“姿态回追”软跟随窗口：避免 J1/J5/J6 弹射到 IMU 映射位置
        self._reacquire_until_t: float = 0.0

        # Mode2 实时对齐补偿：用于检测并补偿"快速运动后丢步"问题
        # - 每帧比较"当前关节角度"和"IMU目标角度"的误差
        # - 如果手柄静止（IMU变化很小）但误差超过阈值，渐进补偿回去
        self._last_imu_change_deg: Optional[np.ndarray] = None  # 上一帧的 IMU 变化量（用于检测静止）
        self._alignment_error_accum_deg: Optional[np.ndarray] = None  # 对齐误差累积（用于渐进补偿）

        # gyro+accel 姿态估算状态（用于抑制"抢控制/抖动"）
        self._imu_est_last_t: Optional[float] = None
        self._imu_est_lpf_roll_prev: Optional[float] = None
        self._imu_est_lpf_pitch_prev: Optional[float] = None
        self._imu_est_yaw_integrated: float = 0.0
        # Joint mode drives J1 from yaw angular velocity. This avoids using
        # drift-prone integrated heading as a permanent position target.
        self._latest_yaw_rate_dps: float = 0.0
        self._j1_rate_target_deg: Optional[float] = None
        self._j1_yaw_rate_was_active: bool = False
        self._gyro_rate_windows = {
            "left": {"x": [], "y": [], "z": []},
            "right": {"x": [], "y": [], "z": []},
        }
        self._stable_rpy_windows = {"left": [], "right": []}
        self._accel_reject_last_log_t: float = 0.0
        self._latest_rpy_rad_by_side = {"left": None, "right": None}
        self._latest_imu_quality_by_side = {
            "left": {"accel_trusted": False, "gyro_norm_dps": float("inf")},
            "right": {"accel_trusted": False, "gyro_norm_dps": float("inf")},
        }
        self._clutch_rpy_samples = []
        self._clutch_sample_side = "right"
        self._clutch_first_output_pending = False

    def _select_active(self, left_status: dict, right_status: dict) -> Tuple[str, dict]:
        try:
            pref = str(self.preferred_side or "").strip().lower()
            if pref in ("left", "right"):
                st = left_status if pref == "left" else right_status
                return pref, st
        except Exception:
            pass
        try:
            if bool((right_status or {}).get("_present", True)):
                return "right", right_status
        except Exception:
            pass
        return "left", left_status

    def _log(self, msg: str) -> None:
        try:
            ctrl = self.controller
            if hasattr(ctrl, "_log_joycon"):
                ctrl._log_joycon(msg)
            elif hasattr(ctrl, "_log"):
                ctrl._log(msg)
        except Exception:
            pass

    def _read_imu_rpy_rad(self, status: dict, side: str) -> Optional[np.ndarray]:
        """读取并处理 IMU 数据，返回 [roll, pitch, yaw] (rad)"""
        try:
            # 使用 gyro+accel 估算（与 Mode1 的 est 分支一致）
            raw = (status or {}).get("_raw") or {}

            def _vec3(x):
                if isinstance(x, dict):
                    return float(x.get("x", 0.0)), float(x.get("y", 0.0)), float(x.get("z", 0.0))
                if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 3:
                    return float(x[0]), float(x[1]), float(x[2])
                return 0.0, 0.0, 0.0

            # 取 gyro/accel
            try:
                gsrc = (status or {}).get("gyro", None)
            except Exception:
                gsrc = None
            if gsrc is None and isinstance(raw, dict):
                gsrc = raw.get("gyro", None)

            try:
                asrc = (status or {}).get("accel", None)
            except Exception:
                asrc = None
            if asrc is None and isinstance(raw, dict):
                asrc = raw.get("accel", None)

            gx, gy, gz = _vec3(gsrc)
            ax, ay, az = _vec3(asrc)

            try:
                gm = float(max(abs(gx), abs(gy), abs(gz)))
            except Exception:
                gm = 0.0
            try:
                am = float(max(abs(ax), abs(ay), abs(az)))
            except Exception:
                am = 0.0
            has_vec_imu = bool(np.isfinite(gm) and np.isfinite(am) and ((abs(gx) + abs(gy) + abs(gz) + abs(ax) + abs(ay) + abs(az)) > 1e-9))

            rpy_raw = None
            yaw_rate_dps = 0.0
            accel_trusted = False
            accel_norm_g = 0.0
            gyro_norm_dps = 0.0

            if has_vec_imu:
                # gyro 单位判断
                ctrl = self.controller
                params = getattr(ctrl, "params", {}) or {}
                try:
                    raw_thr = float(params.get("attitude_gyro_raw_threshold", 300.0) or 300.0)
                except Exception:
                    raw_thr = 300.0
                try:
                    raw_to_dps = float(params.get("attitude_gyro_raw_to_dps", 0.06103) or 0.06103)
                except Exception:
                    raw_to_dps = 0.06103
                m = float(max(abs(gx), abs(gy), abs(gz)))
                gyro_unit = str((status or {}).get("_gyro_unit", "") or "").strip().lower()
                if gyro_unit == "raw":
                    gx_rs = (gx * raw_to_dps) * (np.pi / 180.0)
                    gy_rs = (gy * raw_to_dps) * (np.pi / 180.0)
                    gz_rs = (gz * raw_to_dps) * (np.pi / 180.0)
                elif gyro_unit in ("deg_s", "dps", "deg/s"):
                    gx_rs = gx * (np.pi / 180.0)
                    gy_rs = gy * (np.pi / 180.0)
                    gz_rs = gz * (np.pi / 180.0)
                elif gyro_unit in ("rad_s", "rad/s"):
                    gx_rs, gy_rs, gz_rs = float(gx), float(gy), float(gz)
                elif np.isfinite(m) and m > raw_thr:
                    gx_rs = (gx * raw_to_dps) * (np.pi / 180.0)
                    gy_rs = (gy * raw_to_dps) * (np.pi / 180.0)
                    gz_rs = (gz * raw_to_dps) * (np.pi / 180.0)
                elif np.isfinite(m) and m > 20.0:
                    gx_rs = gx * (np.pi / 180.0)
                    gy_rs = gy * (np.pi / 180.0)
                    gz_rs = gz * (np.pi / 180.0)
                else:
                    gx_rs, gy_rs, gz_rs = float(gx), float(gy), float(gz)

                # 抑制静止噪声
                try:
                    deadband_dps = float(params.get("attitude_gyro_deadband_dps", 0.6) or 0.6)
                except Exception:
                    deadband_dps = 0.6
                deadband_dps = float(max(0.0, min(20.0, deadband_dps)))
                try:
                    max_dps = float(params.get("attitude_gyro_max_dps", 220.0) or 220.0)
                except Exception:
                    max_dps = 220.0
                max_dps = float(max(10.0, min(2000.0, max_dps)))

                def _clip_gyro(rs: float) -> float:
                    try:
                        dps = float(rs) * (180.0 / np.pi)
                    except Exception:
                        dps = 0.0
                    dps = float(np.clip(dps, -float(max_dps), float(max_dps)))
                    return float(dps) * (np.pi / 180.0)

                gx_rs = _clip_gyro(gx_rs)
                gy_rs = _clip_gyro(gy_rs)
                gz_rs = _clip_gyro(gz_rs)

                # 五点中值滤波先去掉 pyjoycon 偶发的单帧尖峰，再做死区。
                # 顺序不能反，否则尖峰会直接进入 yaw 积分并永久留下角度误差。
                side_key = "left" if str(side).strip().lower() == "left" else "right"
                windows = self._gyro_rate_windows.setdefault(
                    side_key, {"x": [], "y": [], "z": []}
                )

                def _median_rate(axis: str, value: float) -> float:
                    window = windows.setdefault(axis, [])
                    window.append(float(value))
                    if len(window) > 5:
                        del window[:-5]
                    filtered = float(np.median(np.asarray(window, dtype=float)))
                    dps = filtered * (180.0 / np.pi)
                    return 0.0 if abs(dps) < deadband_dps else filtered

                gx_rs = _median_rate("x", gx_rs)
                gy_rs = _median_rate("y", gy_rs)
                gz_rs = _median_rate("z", gz_rs)
                gyro_norm_dps = float(np.linalg.norm([gx_rs, gy_rs, gz_rs]) * (180.0 / np.pi))

                # accel 单位判断
                try:
                    accel_raw_to_g = float(params.get("attitude_accel_raw_to_g", (4.0 / 0x4000)) or (4.0 / 0x4000))
                except Exception:
                    accel_raw_to_g = (4.0 / 0x4000)
                am = float(max(abs(ax), abs(ay), abs(az)))
                if np.isfinite(am) and am > 20.0:
                    ax_g = ax * accel_raw_to_g
                    ay_g = ay * accel_raw_to_g
                    az_g = az * accel_raw_to_g
                else:
                    ax_g, ay_g, az_g = float(ax), float(ay), float(az)

                accel_norm_g = float(np.linalg.norm([ax_g, ay_g, az_g]))
                try:
                    accel_min_g = float(params.get("attitude_mode2_accel_trust_min_g", 0.82))
                    accel_max_g = float(params.get("attitude_mode2_accel_trust_max_g", 1.18))
                except Exception:
                    accel_min_g, accel_max_g = 0.82, 1.18
                accel_trusted = bool(
                    np.isfinite(accel_norm_g)
                    and float(accel_min_g) <= accel_norm_g <= float(accel_max_g)
                )

                now = time.time()
                if self._imu_est_last_t is None:
                    dt = 0.01
                else:
                    dt = float(now - float(self._imu_est_last_t))
                dt = float(min(0.05, max(0.005, dt)))
                self._imu_est_last_t = now

                # 加速度计 * pi
                ax2 = ax_g * np.pi
                ay2 = ay_g * np.pi
                az2 = az_g * np.pi

                # Accelerometer provides the long-term gravity reference, while
                # gyro integration carries short, fast motion. Linear acceleration
                # must not be mistaken for a 40-degree Roll/Pitch change.
                roll_acc = float(np.arctan2(ay2, -az2))
                pitch_acc = float(np.arctan2(ax2, np.sqrt(ay2 * ay2 + az2 * az2)))

                try:
                    accel_correction_alpha = float(params.get("attitude_mode2_accel_correction_alpha", 0.08))
                except Exception:
                    accel_correction_alpha = 0.08
                accel_correction_alpha = float(max(0.0, min(0.35, accel_correction_alpha)))

                if self._imu_est_lpf_roll_prev is None:
                    if not accel_trusted:
                        return None
                    self._imu_est_lpf_roll_prev = float(roll_acc)
                if self._imu_est_lpf_pitch_prev is None:
                    if not accel_trusted:
                        return None
                    self._imu_est_lpf_pitch_prev = float(pitch_acc)

                roll_pred = _wrap_rad(float(self._imu_est_lpf_roll_prev) - float(gx_rs) * dt)
                pitch_pred = _wrap_rad(float(self._imu_est_lpf_pitch_prev) + float(gy_rs) * dt)
                if accel_trusted:
                    roll = _wrap_rad(roll_pred + accel_correction_alpha * _wrap_rad(roll_acc - roll_pred))
                    pitch = _wrap_rad(pitch_pred + accel_correction_alpha * _wrap_rad(pitch_acc - pitch_pred))
                else:
                    roll = float(roll_pred)
                    pitch = float(pitch_pred)
                    if (now - float(self._accel_reject_last_log_t or 0.0)) >= 1.0:
                        self._accel_reject_last_log_t = float(now)
                        self._log(f"⚠️ IMU动态加速度已拒绝：|a|={accel_norm_g:.2f}g，仅使用陀螺预测R/P")
                self._imu_est_lpf_roll_prev = float(roll)
                self._imu_est_lpf_pitch_prev = float(pitch)

                # Yaw：使用gyro积分（无法从加速度计获得绝对yaw）
                # 注意：yaw会有长期漂移，需要定期用HOME短按重置
                self._imu_est_yaw_integrated = _wrap_rad(float(self._imu_est_yaw_integrated) + float(gz_rs) * dt)
                yaw = -float(self._imu_est_yaw_integrated)
                yaw = _wrap_rad(yaw)
                yaw_rate_dps = -float(np.degrees(gz_rs))

                rpy_raw = np.array([_wrap_rad(float(roll)), _wrap_rad(float(pitch)), _wrap_rad(float(yaw))], dtype=float)

            if rpy_raw is None:
                # 回退：使用 raw roll/pitch/yaw
                try:
                    if isinstance(raw, dict) and ("roll" in raw) and ("pitch" in raw) and ("yaw" in raw):
                        r = float(raw.get("roll", 0.0))
                        p = float(raw.get("pitch", 0.0))
                        y = float(raw.get("yaw", 0.0))
                        rpy_raw = np.array([r, p, y], dtype=float)
                except Exception:
                    rpy_raw = None

            if rpy_raw is None:
                return None
            
            # 应用配置参数
            ctrl = self.controller
            params = getattr(ctrl, "params", {}) or {}
            
            # roll 偏移
            roll_offset_deg = float(params.get("attitude_roll_offset_deg", -90.0) or -90.0)
            roll = float(rpy_raw[0]) + float(np.radians(roll_offset_deg))
            
            # pitch 增益（Mode2 独立）：为了“1:1等比例映射”，默认应为 1.0
            # 注意：不要复用 attitude_pitch_gain（Mode1 可能为了手感设置成 1.5），否则 Mode2 会失去 1:1
            pitch_gain = float(params.get("attitude_mode2_pitch_gain", 1.0) or 1.0)
            pitch = -float(rpy_raw[1]) * float(pitch_gain)
            yaw = float(rpy_raw[2])
            
            # 左手柄翻转
            if str(side).strip().lower() == "left":
                left_flip_roll = bool(params.get("attitude_left_flip_roll", True))
                left_flip_pitch = bool(params.get("attitude_left_flip_pitch", True))
                # Mode2：为保证“右/左手柄手感一致”，左手柄 yaw 默认翻转（可用配置覆盖）
                left_flip_yaw = bool(params.get("attitude_left_flip_yaw", True))
                
                if left_flip_roll:
                    roll = -roll
                if left_flip_pitch:
                    pitch = -pitch
                if left_flip_yaw:
                    yaw = -yaw
                    yaw_rate_dps = -yaw_rate_dps

            self._latest_yaw_rate_dps = float(yaw_rate_dps)
            output_rpy = np.array([_wrap_rad(roll), _wrap_rad(pitch), _wrap_rad(yaw)], dtype=float)
            side_key = "left" if str(side).strip().lower() == "left" else "right"
            self._latest_rpy_rad_by_side[side_key] = output_rpy.copy()
            self._latest_imu_quality_by_side[side_key] = {
                "accel_trusted": bool(accel_trusted),
                "gyro_norm_dps": float(gyro_norm_dps),
            }

            # HOME uses recent stable fused samples instead of one button-release
            # frame. This prevents finger motion or HID spikes becoming the zero.
            if accel_trusted and gyro_norm_dps <= 10.0:
                side_key = "left" if str(side).strip().lower() == "left" else "right"
                stable = self._stable_rpy_windows.setdefault(side_key, [])
                stable.append((float(time.monotonic()), output_rpy.copy()))
                if len(stable) > 30:
                    del stable[:-30]

            return output_rpy
        except Exception:
            self._latest_yaw_rate_dps = 0.0
            return None

    def get_latest_relative_rpy_deg(self, side: str):
        """Return the last control-thread RPY snapshot without advancing filters."""
        side_key = "left" if str(side).strip().lower() == "left" else "right"
        rpy = self._latest_rpy_rad_by_side.get(side_key)
        if rpy is None or any(
            value is None
            for value in (self._roll_base_rad, self._pitch_base_rad, self._yaw_base_rad)
        ):
            return None
        try:
            values = np.asarray(rpy, dtype=float).reshape(3)
            return [
                _wrap_deg(float(np.degrees(values[0] - float(self._roll_base_rad)))),
                _wrap_deg(float(np.degrees(values[1] - float(self._pitch_base_rad)))),
                _wrap_deg(float(np.degrees(values[2] - float(self._yaw_base_rad)))),
            ]
        except Exception:
            return None

    def reset_state(self) -> None:
        """重置所有状态"""
        self._home_press_t = None
        self._home_long_handled = False
        self._home_pressed = False
        self._home_cooldown_until = 0.0
        self._clutch_pressed = False
        self._clutch_ready = False
        self._clutch_settle_frames = 0
        self._clutch_last_error = ""
        self._clutch_last_error_log_t = 0.0
        self._last_log_t = 0.0
        
        # 清除基准
        self._yaw_base_rad = None
        self._pitch_base_rad = None
        self._roll_base_rad = None
        self._d_rpy_lpf_deg = None
        self._j1_base_deg = None
        self._j5_base_deg = None
        self._j6_base_deg = None
        self._position_world_mm = None
        self._trans_vel_world_mm_s = None
        self._trans_was_active = False
        self._translation_reanchor_pending = False

        # IMU 估算状态清零
        self._imu_est_last_t = None
        self._imu_est_lpf_roll_prev = None
        self._imu_est_lpf_pitch_prev = None
        self._imu_est_yaw_integrated = 0.0
        self._latest_yaw_rate_dps = 0.0
        self._j1_rate_target_deg = None
        self._j1_yaw_rate_was_active = False
        self._gyro_rate_windows = {
            "left": {"x": [], "y": [], "z": []},
            "right": {"x": [], "y": [], "z": []},
        }
        self._stable_rpy_windows = {"left": [], "right": []}
        self._accel_reject_last_log_t = 0.0
        self._latest_rpy_rad_by_side = {"left": None, "right": None}
        self._latest_imu_quality_by_side = {
            "left": {"accel_trusted": False, "gyro_norm_dps": float("inf")},
            "right": {"accel_trusted": False, "gyro_norm_dps": float("inf")},
        }
        self._clutch_rpy_samples = []
        self._clutch_sample_side = "right"
        self._clutch_first_output_pending = False

    def zero_imu(self, status: dict, side: str, reference_rpy=None) -> None:
        """
        短按 HOME/⭕️：IMU 清零（以当前手柄姿态作为 0 点）。
        约定：
        - 不移动机械臂
        - 不重置 position_world_mm（避免平移目标被打断）
        - 同步关节基准 + IMU 基准，确保“当前手柄姿态 ↔ 当前机械臂姿态”立刻对齐
        - 重置滤波/积分状态，避免清零后余波造成反向慢爬
        """
        ctrl = self.controller
        try:
            s = str(side or "").strip().lower()
        except Exception:
            s = "right"
        if s not in ("left", "right"):
            s = "right"

        # Prefer the recent stable fused pose over the single HOME-release
        # sample, which can contain finger motion or a HID acceleration spike.
        stable_reference = None
        stable_count = 0
        try:
            if reference_rpy is not None:
                stable_reference = np.asarray(reference_rpy, dtype=float).reshape(3).copy()
                stable_count = 1
        except Exception:
            stable_reference = None
            stable_count = 0
        try:
            now_mono = float(time.monotonic())
            if stable_reference is None:
                recent = [
                    np.asarray(value, dtype=float).reshape(3)
                    for stamp, value in self._stable_rpy_windows.get(s, [])
                    if (now_mono - float(stamp)) <= 0.45
                ]
                stable_count = len(recent)
                if stable_count >= 5:
                    anchor = recent[-1]
                    unwrapped = np.asarray(
                        [anchor + np.asarray([_wrap_rad(float(v[i] - anchor[i])) for i in range(3)]) for v in recent],
                        dtype=float,
                    )
                    stable_reference = np.asarray(
                        [_wrap_rad(float(x)) for x in np.median(unwrapped, axis=0)],
                        dtype=float,
                    )
        except Exception:
            if reference_rpy is None:
                stable_reference = None
                stable_count = 0

        # Preserve the fused Roll/Pitch state. Clearing it here would make the
        # very next accelerometer sample authoritative again.
        try:
            self._imu_est_last_t = None
            self._imu_est_yaw_integrated = 0.0
        except Exception:
            pass

        if reference_rpy is not None:
            rpy = np.asarray(reference_rpy, dtype=float).reshape(3).copy()
        else:
            try:
                rpy = self._read_imu_rpy_rad(status or {}, s)
            except Exception:
                rpy = None
        if rpy is None:
            return
        try:
            reference = stable_reference if stable_reference is not None else rpy
            self._roll_base_rad = float(reference[0])
            self._pitch_base_rad = float(reference[1])
            self._yaw_base_rad = float(rpy[2])
            self._latest_rpy_rad_by_side[s] = np.asarray(reference, dtype=float).reshape(3).copy()
        except Exception:
            return

        # 关键：短按清零时，关节基准也要重对齐到“当前机械臂角度”。
        # 否则会出现“IMU 已清零但目标角跳回旧基准”的乱转现象。
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass
        try:
            joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
            if len(joints) >= 6:
                self._j1_base_deg = float(joints[0])
                self._j5_base_deg = float(joints[4])
                self._j6_base_deg = float(joints[5])
                self._j1_rate_target_deg = float(joints[0])
                self._j1_yaw_rate_was_active = False
        except Exception:
            pass

        # 清掉增量滤波/静止检测状态：确保“清零后立刻稳定”
        try:
            self._d_rpy_lpf_deg = np.zeros(3, dtype=float)
        except Exception:
            self._d_rpy_lpf_deg = None
        try:
            self._last_imu_change_deg = None
            self._alignment_error_accum_deg = None
        except Exception:
            pass

        # 再次确保估计状态与“新基准”一致，避免清零后首帧反向回摆
        try:
            self._imu_est_last_t = None
        except Exception:
            pass

        # 清掉回追窗口与平移残留速度，避免短按后还被旧状态牵引
        try:
            self._reacquire_until_t = 0.0
            self._trans_vel_world_mm_s = np.zeros(3, dtype=float)
            self._trans_was_active = False
            self._translation_reanchor_pending = False
        except Exception:
            pass

        try:
            source = f"稳定窗口{stable_count}帧" if stable_reference is not None else "当前融合姿态"
            self._log(f"🧭 IMU已清零（短按HOME/⭕️，基准={source}）")
        except Exception:
            pass

    def on_enable(self, status: dict) -> None:
        """模式启用时初始化"""
        ctrl = self.controller
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        # 读取当前 TCP 作为位置基准
        try:
            current_joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
            T_cur = ctrl.kinematics.forward_kinematics(current_joints)
            R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
            flange_cur = np.array(T_cur[:3, 3], dtype=float).reshape(3)
            try:
                tcp_offset_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
            except Exception:
                tcp_offset_mm = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)
            tcp_cur = (flange_cur + (R_cur @ tcp_offset_mm)).astype(float)
            self._position_world_mm = tcp_cur.copy()
            if len(current_joints) >= 6:
                self._j1_base_deg = float(current_joints[0])
                self._j5_base_deg = float(current_joints[4])
                self._j6_base_deg = float(current_joints[5])
        except Exception:
            self._position_world_mm = np.array([300.0, 0.0, 200.0], dtype=float)
            self._j1_base_deg = None
            self._j5_base_deg = None
            self._j6_base_deg = None
        
        # 读取当前 IMU 作为姿态基准
        side = "right"
        if hasattr(self, "preferred_side") and self.preferred_side:
            side = str(self.preferred_side).strip().lower()
        
        try:
            rpy = self._read_imu_rpy_rad(status, side)
            if rpy is not None:
                # 关键修复：基准必须是“原始 rad”，不能乘 gain。
                # gain 只应作用在“输出到关节”的映射比例上；如果基准乘了 gain，会导致后续差分永远偏，
                # 表现为你说的“1:1 映射也对不齐”。
                self._roll_base_rad = float(rpy[0])
                self._pitch_base_rad = float(rpy[1])
                self._yaw_base_rad = float(rpy[2])
                try:
                    self._d_rpy_lpf_deg = np.zeros(3, dtype=float)
                except Exception:
                    pass
        except Exception:
            self._roll_base_rad = None
            self._pitch_base_rad = None
            self._yaw_base_rad = None
        
        self._log("🎮 关节模式（简单关节控制）已启用")

    def has_input(self, left_status: dict, right_status: dict) -> bool:
        """持续输出模式"""
        try:
            if bool(self._home_pressed):
                return False
            if float(time.time()) < float(self._home_cooldown_until or 0.0):
                return False
        except Exception:
            pass
        side, st = self._select_active(left_status, right_status)
        
        # 检查手柄是否在线
        try:
            if not bool((st or {}).get("_present", True)):
                return False
        except Exception:
            pass
        
        # Y/↑ only gates IMU joint motion. Stick and shoulder-button
        # translation remain available without holding the clutch.
        if bool(self._clutch_pressed) and bool(self._clutch_ready):
            return True
        try:
            translation_pressed = self._translation_controls_active(st, side)
            release_active = bool(
                getattr(self.controller, "_cartesian_speed_release_state", None)
                or getattr(self.controller, "_cartesian_position_release_state", None)
            )
            return bool(translation_pressed or self._trans_was_active or release_active)
        except Exception:
            return bool(self._trans_was_active)

    def _translation_controls_active(self, status: dict, side: str) -> bool:
        """Return whether stick or Z shoulder controls currently request translation."""
        velocity = self._base_cartesian_translation_velocity(status or {}, side)
        return bool(float(np.linalg.norm(velocity)) > 1e-6)

    def _translation_increment_to_world(
        self,
        joints: list[float],
        forward_mm: float,
        lateral_mm: float,
        vertical_mm: float,
    ) -> np.ndarray:
        """Map physical translation to base XYZ: forward=-TCP Z, lateral=+TCP Y, vertical=base Z."""
        try:
            transform = self.controller.kinematics.forward_kinematics(joints)
            rotation = np.asarray(transform[:3, :3], dtype=float).reshape(3, 3)
            if not np.all(np.isfinite(rotation)):
                raise ValueError("non-finite TCP rotation")
            # Mark-pro tool convention confirmed on hardware: the physical tool
            # forward direction is TCP -Z. Shoulder-button lift remains base +Z.
            tcp_planar_world = (
                -rotation[:, 2] * float(forward_mm)
                + rotation[:, 1] * float(lateral_mm)
            )
            return np.asarray(tcp_planar_world, dtype=float).reshape(3) + np.array(
                [0.0, 0.0, float(vertical_mm)],
                dtype=float,
            )
        except Exception:
            # Keep translation usable during startup or in a kinematics-free
            # diagnostic instance. Real control normally always has FK.
            return np.array(
                [float(forward_mm), float(lateral_mm), float(vertical_mm)],
                dtype=float,
            )

    def _base_cartesian_translation_velocity(self, status: dict, side: str) -> np.ndarray:
        """Map one Joy-Con to the same base-frame translation used by basic Cartesian control."""
        ctrl = self.controller
        params = getattr(ctrl, "params", {}) or {}
        side = str(side or "right").strip().lower()
        if side not in ("left", "right"):
            side = "right"
        stick = (status or {}).get("analog_stick") or {}
        buttons = (status or {}).get("buttons") or {}

        def _center(axis: str) -> float:
            getter = getattr(ctrl, "_get_stick_center", None)
            if callable(getter):
                try:
                    return float(getter(side, axis))
                except Exception:
                    pass
            return 2048.0

        mapper = getattr(ctrl, "_map_cartesian_stick_unit", None)
        if not callable(mapper):
            mapper = getattr(ctrl, "_map_stick_unit", None)

        def _unit(axis: str) -> float:
            raw = int(stick.get(axis, round(_center(axis))))
            if callable(mapper):
                try:
                    return float(mapper(raw, center=_center(axis)))
                except TypeError:
                    return float(mapper(raw))
            return float(np.clip((float(raw) - _center(axis)) / 2048.0, -1.0, 1.0))

        # The right Joy-Con stick is mounted vertically mirrored relative to the
        # left stick used by basic Cartesian control. Correct the hardware mirror
        # so physical forward has the same +X meaning on both controllers.
        default_forward_sign = -1.0 if side == "right" else 1.0
        try:
            forward_sign = float(params.get(f"attitude_mode2_stick_forward_sign_{side}", default_forward_sign))
        except Exception:
            forward_sign = default_forward_sign
        try:
            lateral_sign = float(params.get(f"attitude_mode2_stick_lateral_sign_{side}", -1.0))
        except Exception:
            lateral_sign = -1.0
        forward_sign = 1.0 if forward_sign >= 0.0 else -1.0
        lateral_sign = 1.0 if lateral_sign >= 0.0 else -1.0

        forward_unit = forward_sign * _unit("vertical")
        lateral_unit = lateral_sign * _unit("horizontal")
        try:
            speed = float(
                params.get(
                    "attitude_mode2_position_speed_mm_s",
                    params.get("attitude_position_speed_mm_s", 200.0),
                )
                or 200.0
            )
        except Exception:
            speed = 200.0
        speed = float(max(0.0, min(2000.0, speed)))
        up_key = "r" if side == "right" else "l"
        down_key = "zr" if side == "right" else "zl"
        vertical_speed = 0.0
        if bool(buttons.get(up_key, False)):
            vertical_speed = speed
        elif bool(buttons.get(down_key, False)):
            vertical_speed = -speed
        return np.asarray(
            [forward_unit * speed, lateral_unit * speed, vertical_speed],
            dtype=float,
        )

    def _step_base_cartesian_translation(self, status: dict, side: str, dt: float) -> bool:
        """Run translation through the basic Cartesian DLS/output/release chain."""
        ctrl = self.controller
        requested_velocity = self._base_cartesian_translation_velocity(status, side)
        velocity = self._translation_increment_to_world(
            list(getattr(ctrl, "current_joint_angles", [0.0] * 6)),
            forward_mm=float(requested_velocity[0]),
            lateral_mm=float(requested_velocity[1]),
            vertical_mm=float(requested_velocity[2]),
        )
        input_active = bool(float(np.linalg.norm(velocity)) > 1e-6)
        drive_mode = str(getattr(ctrl, "params", {}).get("cartesian_drive_mode", "position")).strip().lower()

        if input_active:
            if not bool(self._trans_was_active):
                reset_shape = getattr(ctrl, "_reset_cartesian_input_shape", None)
                if callable(reset_shape):
                    reset_shape()
                reset_anchor = getattr(ctrl, "_reset_cartesian_command_anchor", None)
                if callable(reset_anchor):
                    reset_anchor()
            cancel_release = getattr(ctrl, "_cancel_cartesian_release", None)
            if callable(cancel_release):
                cancel_release()
            shaped = velocity
            shaper = getattr(ctrl, "_shape_cartesian_input_twist", None)
            if callable(shaper):
                shaped, _angular = shaper(velocity, np.zeros(3, dtype=float), float(dt))
            shaped = np.asarray(shaped, dtype=float).reshape(3)
            try:
                speed_cap = float(
                    getattr(ctrl, "params", {}).get(
                        "attitude_mode2_position_speed_mm_s",
                        getattr(ctrl, "params", {}).get("attitude_position_speed_mm_s", 200.0),
                    )
                    or 200.0
                )
            except Exception:
                speed_cap = 200.0
            speed_cap = float(max(0.0, min(2000.0, speed_cap)))
            norm = float(np.linalg.norm(shaped))
            if speed_cap > 0.0 and norm > speed_cap:
                shaped *= speed_cap / norm
            ctrl._cartesian_last_input_twist = {
                "linear_velocity_mm_s": shaped.tolist(),
                "angular_velocity_deg_s": [0.0, 0.0, 0.0],
            }
            increments = (shaped * float(dt)).tolist()
            base_executor = getattr(ctrl, "_execute_cartesian_increment", None)
            if callable(base_executor):
                sent = bool(
                    base_executor(
                        *increments,
                        0.0,
                        0.0,
                        0.0,
                        control_dt_s=float(dt),
                        persistent_target=True,
                    )
                )
            else:
                sent = bool(
                    ctrl._execute_high_rate_cartesian_increment(
                        *increments,
                        0.0,
                        0.0,
                        0.0,
                    )
                )
            if sent:
                self._trans_vel_world_mm_s = shaped.copy()
                self._trans_was_active = True
            return True

        if bool(self._trans_was_active):
            begin_release = getattr(
                ctrl,
                "_begin_cartesian_speed_release" if drive_mode == "speed" else "_begin_cartesian_position_release",
                None,
            )
            if callable(begin_release):
                begin_release()
            self._trans_was_active = False
            self._trans_vel_world_mm_s = np.zeros(3, dtype=float)

        release_state = getattr(
            ctrl,
            "_cartesian_speed_release_state" if drive_mode == "speed" else "_cartesian_position_release_state",
            None,
        )
        if release_state is not None:
            step_release = getattr(
                ctrl,
                "_step_cartesian_speed_release" if drive_mode == "speed" else "_step_cartesian_position_release",
                None,
            )
            still_releasing = bool(step_release(float(dt))) if callable(step_release) else False
            if not still_releasing:
                self._anchor_position_to_current_feedback()
                self._translation_reanchor_pending = False
                try:
                    self._reacquire_until_t = float(time.time()) + float(
                        getattr(ctrl, "params", {}).get("attitude_mode2_reacquire_time_s", 0.55) or 0.55
                    )
                except Exception:
                    self._reacquire_until_t = 0.0
            return True
        return False

    def _anchor_position_to_current_feedback(self) -> bool:
        """Re-anchor the Cartesian target to the actual feedback TCP pose."""
        ctrl = self.controller
        try:
            joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
            kinematics = getattr(ctrl, "kinematics", None)
            if len(joints) < 6 or kinematics is None:
                return False
            transform = kinematics.forward_kinematics(joints)
            rotation = np.asarray(transform[:3, :3], dtype=float).reshape(3, 3)
            flange_mm = np.asarray(transform[:3, 3], dtype=float).reshape(3)
            try:
                tcp_offset_mm = np.asarray(
                    getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]),
                    dtype=float,
                ).reshape(3)
            except Exception:
                tcp_offset_mm = np.asarray([0.0, 0.0, 114.25], dtype=float)
            tcp_mm = flange_mm + rotation @ tcp_offset_mm
            if not np.all(np.isfinite(tcp_mm)):
                return False
            self._position_world_mm = tcp_mm.astype(float)
            return True
        except Exception:
            return False

    def step(self, left_status: dict, right_status: dict) -> None:
        """主控制循环"""
        ctrl = self.controller
        imu_control_active = bool(self._clutch_pressed) and bool(self._clutch_ready)

        # 同步关节角度
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        side, st = self._select_active(left_status, right_status)
        
        # 检查手柄是否在线
        try:
            if not bool((st or {}).get("_present", True)):
                return
        except Exception:
            pass
        
        # HOME 由 controller 主循环调用 process_home_button() 统一处理。
        # 这里仅做“冻结输出”判定，避免 HOME 按住/冷却期间继续下发。
        try:
            if bool(self._home_pressed):
                return
            if float(time.time()) < float(self._home_cooldown_until or 0.0):
                return
        except Exception:
            pass

        # 获取参数
        params = getattr(ctrl, "params", {}) or {}
        try:
            hz = float(params.get("attitude_mode2_command_hz", params.get("control_hz", 50.0)) or 50.0)
        except Exception:
            hz = 50.0
        hz = 50.0 if (not np.isfinite(hz) or hz <= 1.0) else hz
        dt = float(1.0 / float(hz))

        # ====== 方案A：让“手柄停下也必须到位”更可靠 ======
        # 关键点：对齐追随依赖反馈角度；若反馈缓存过大或最小转速为0，容易出现“看起来停了但没到位”。这里做两点强化：
        # - 降低反馈缓存 TTL（更接近真实角度）
        # - 给姿态模式2直通位置模式一个很小的最小转速（避免静摩擦导致卡在半路）
        try:
            if int(getattr(ctrl, "_att_mode_variant", 1) or 1) == 2:
                # 反馈更实时（只在姿态模式2使用）
                try:
                    ttl = float(params.get("feedback_cache_ttl_s", 0.12) or 0.12)
                except Exception:
                    ttl = 0.12
                params["feedback_cache_ttl_s"] = float(min(ttl, 0.08))

                # 小误差也能继续追（避免“停在半路不追”）
                try:
                    mr = float(params.get("attitude_mode2_joint_direct_min_rpm", 0.0) or 0.0)
                except Exception:
                    mr = 0.0
                if mr < 6.0:
                    params["attitude_mode2_joint_direct_min_rpm"] = 6.0
        except Exception:
            pass

        # 获取当前关节角度
        current_joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
        if len(current_joints) < 6:
            current_joints = [0.0] * 6

        # Translation owns this frame and uses the exact same Cartesian input,
        # DLS output, and release pipeline as the basic controller.  Do this
        # before IMU joint targets are calculated so two command types never
        # fight each other in one control cycle.
        try:
            if self._step_base_cartesian_translation(st or {}, side, dt):
                return
        except Exception as exc:
            self._log(f"❌ 基础笛卡尔平移链路异常: {exc}")
            return

        # A speed-mode soft stop may still move slightly after the clutch edge.
        # Refresh the TCP immediately before the first later translation command.
        try:
            translation_requested = self._translation_controls_active(st or {}, side)
        except Exception:
            translation_requested = False
        if bool(self._translation_reanchor_pending) and bool(translation_requested):
            if self._anchor_position_to_current_feedback():
                self._translation_reanchor_pending = False
        
        # 初始化 TCP 目标
        if self._position_world_mm is None:
            try:
                T_cur = ctrl.kinematics.forward_kinematics(current_joints)
                R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
                flange_cur = np.array(T_cur[:3, 3], dtype=float).reshape(3)
                try:
                    tcp_offset_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
                except Exception:
                    tcp_offset_mm = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)
                tcp_cur = (flange_cur + (R_cur @ tcp_offset_mm)).astype(float)
                self._position_world_mm = tcp_cur.copy()
            except Exception:
                self._position_world_mm = np.array([300.0, 0.0, 200.0], dtype=float)
        translation_active = False
        translation_target_mm = np.array(self._position_world_mm, dtype=float).reshape(3).copy()

        # ============ 1. 读取 IMU 并 1:1 绝对映射到关节（对齐映射）============
        # 关键改动：不再使用"基准+增量"，而是直接将 IMU 角度 1:1 映射到关节角度
        # 这样手柄转90度，机械臂也转90度，做到"到点即停、转动即动"
        
        # 初始化关节基准（仅用于对齐时记录偏移）
        if self._j1_base_deg is None:
            self._j1_base_deg = float(current_joints[0])
        if self._j5_base_deg is None:
            self._j5_base_deg = float(current_joints[4])
        if self._j6_base_deg is None:
            self._j6_base_deg = float(current_joints[5])
        if self._j1_rate_target_deg is None:
            self._j1_rate_target_deg = float(current_joints[0])

        target_j1_deg = float(current_joints[0])
        target_j5_deg = float(current_joints[4])
        target_j6_deg = float(current_joints[5])
        imu_debug_delta_deg = None

        if imu_control_active and not bool(self.imu_paused):
            rpy = self._read_imu_rpy_rad(st or {}, side)
            if rpy is not None:
                # 增益：严格作为“映射比例”（UI 的 模式2旋转速度滑块写入 attitude_mode2_rotation_gain）
                # 说明：为了保证 1:1 等比例映射，gain=1.0 时必须做到“手柄1° -> 机械臂1°”。
                # 不要叠加 speed_multiplier（+/- 速度档），否则 UI 调整会看起来“不生效/不线性”。
                gain_value = params.get("attitude_mode2_rotation_gain", params.get("attitude_rotation_gain", 1.0))
                gain = float(1.0 if gain_value is None else gain_value)
                gain = float(max(0.0, min(10.0, gain)))
                
                roll_rad = float(rpy[0])
                pitch_rad = float(rpy[1])
                yaw_rad = float(rpy[2])
                
                # 初始化 IMU 基准（对齐时的手柄姿态）
                if self._roll_base_rad is None:
                    self._roll_base_rad = roll_rad
                    self._pitch_base_rad = pitch_rad
                    self._yaw_base_rad = yaw_rad
                
                # 计算 IMU 相对于基准的变化（rad）
                d_roll_rad = _wrap_rad(float(roll_rad - self._roll_base_rad))
                d_pitch_rad = _wrap_rad(float(pitch_rad - self._pitch_base_rad))
                d_yaw_rad = _wrap_rad(float(yaw_rad - self._yaw_base_rad))
                if bool(self._clutch_first_output_pending):
                    # The first command after clutch alignment must be exactly the
                    # current joint pose, regardless of any estimator correction
                    # that happened between the final sample and this frame.
                    self._roll_base_rad = float(roll_rad)
                    self._pitch_base_rad = float(pitch_rad)
                    self._yaw_base_rad = float(yaw_rad)
                    self._j5_base_deg = float(current_joints[4])
                    self._j6_base_deg = float(current_joints[5])
                    d_roll_rad = d_pitch_rad = d_yaw_rad = 0.0
                    self._d_rpy_lpf_deg = np.zeros(3, dtype=float)
                    self._clutch_first_output_pending = False
                imu_debug_delta_deg = (
                    float(np.degrees(d_roll_rad)),
                    float(np.degrees(d_pitch_rad)),
                    float(np.degrees(d_yaw_rad)),
                )

                # ============ 低通滤波：先滤波再做死区 ============
                # 目的：手柄放桌上时，IMU细微抖动不要驱动关节“抖动”
                try:
                    d_deg_raw = np.array(
                        [
                            _wrap_deg(float(np.degrees(d_roll_rad))),
                            _wrap_deg(float(np.degrees(d_pitch_rad))),
                            _wrap_deg(float(np.degrees(d_yaw_rad))),
                        ],
                        dtype=float,
                    ).reshape(3)
                except Exception:
                    d_deg_raw = np.zeros(3, dtype=float)

                # Mode2 严格 1:1（默认开启）：不做二次低通/死区，避免“回不去原位”的偏差累积。
                # 如需更稳可关闭 strict_1to1 并调低通/死区参数。
                strict_1to1 = bool(params.get("attitude_mode2_strict_1to1", True))
                if strict_1to1:
                    self._d_rpy_lpf_deg = np.array(d_deg_raw, dtype=float).reshape(3).copy()
                else:
                    try:
                        alpha = float(params.get("attitude_mode2_rpy_lpf_alpha", 0.25) or 0.25)
                    except Exception:
                        alpha = 0.25
                    alpha = float(max(0.0, min(1.0, alpha)))
                    if self._d_rpy_lpf_deg is None or (not np.all(np.isfinite(np.array(self._d_rpy_lpf_deg, dtype=float).reshape(3)))):
                        self._d_rpy_lpf_deg = np.array(d_deg_raw, dtype=float).reshape(3).copy()
                    else:
                        prev = np.array(self._d_rpy_lpf_deg, dtype=float).reshape(3)
                        self._d_rpy_lpf_deg = (alpha * np.array(d_deg_raw, dtype=float).reshape(3) + (1.0 - alpha) * prev).astype(float)

                    d_deg = np.array(self._d_rpy_lpf_deg, dtype=float).reshape(3).copy()
                    d_roll_rad = float(np.deg2rad(d_deg[0]))
                    d_pitch_rad = float(np.deg2rad(d_deg[1]))
                    d_yaw_rad = float(np.deg2rad(d_deg[2]))

                    try:
                        deadzone_deg = float(params.get("attitude_mode2_motion_deadzone_deg", params.get("attitude_motion_deadzone_deg", 0.8)) or 0.8)
                    except Exception:
                        deadzone_deg = 0.8
                    deadzone_deg = float(max(0.0, min(5.0, deadzone_deg)))
                    if abs(float(np.degrees(d_roll_rad))) < deadzone_deg:
                        d_roll_rad = 0.0
                    if abs(float(np.degrees(d_pitch_rad))) < deadzone_deg:
                        d_pitch_rad = 0.0
                    if abs(float(np.degrees(d_yaw_rad))) < deadzone_deg:
                        d_yaw_rad = 0.0

                # 关键修复：不要在这里对 left 再做二次翻转。
                # left 的翻转应统一由 _read_imu_rpy_rad() 中的 attitude_left_flip_* 控制，
                # 否则会出现“左手柄某轴能动但方向/基准错、甚至看起来不响应”的叠加问题。
                # 三轴都进入死区：把滤波器状态也拉回 0，确保“到点即停”
                try:
                    if (d_roll_rad == 0.0) and (d_pitch_rad == 0.0) and (d_yaw_rad == 0.0):
                        self._d_rpy_lpf_deg = np.zeros(3, dtype=float)
                except Exception:
                    pass
                
                # ============ 关键：方向对齐（按“手柄侧 + 机械臂编号”可独立配置） ============
                # 目标：无论 UI 怎么换绑（右控Arm2/左控Arm1），每个组合方向都能对齐。
                try:
                    arm_idx = int(getattr(ctrl, "_arm_index_for_config", 1) or 1)
                except Exception:
                    arm_idx = 1
                try:
                    s = str(side).strip().lower()
                except Exception:
                    s = "right"
                if s not in ("left", "right"):
                    s = "right"

                def _get_sign(k: str, default: float) -> float:
                    try:
                        v = float(params.get(k, default))
                    except Exception:
                        v = float(default)
                    if not np.isfinite(v) or abs(v) < 1e-9:
                        v = float(default)
                    return float(1.0 if v > 0 else -1.0)

                yaw_sign = _get_sign(f"attitude_mode2_yaw_sign_{s}", 1.0)
                pitch_sign = _get_sign(f"attitude_mode2_pitch_sign_{s}", 1.0)
                roll_sign = _get_sign(f"attitude_mode2_roll_sign_{s}", 1.0)

                if int(arm_idx) == 2:
                    yaw_sign *= _get_sign("attitude_mode2_arm2_yaw_sign_mult", 1.0)
                    pitch_sign *= _get_sign("attitude_mode2_arm2_pitch_sign_mult", 1.0)
                    roll_sign *= _get_sign("attitude_mode2_arm2_roll_sign_mult", 1.0)

                # Yaw -> J1 uses angular velocity. Joy-Con has no absolute yaw
                # reference, so integrated yaw must not become a J1 position.
                try:
                    yaw_deadband_dps = float(params.get("attitude_mode2_yaw_rate_deadband_dps", 2.5) or 2.5)
                except Exception:
                    yaw_deadband_dps = 2.5
                yaw_deadband_dps = float(max(0.0, min(30.0, yaw_deadband_dps)))
                try:
                    yaw_rate_gain = float(params.get("attitude_mode2_yaw_rate_gain", 1.0) or 1.0)
                except Exception:
                    yaw_rate_gain = 1.0
                try:
                    yaw_rate_max_value = params.get("attitude_mode2_yaw_rate_max_deg_s", 75.0)
                    yaw_rate_max_dps = float(75.0 if yaw_rate_max_value is None else yaw_rate_max_value)
                except Exception:
                    yaw_rate_max_dps = 75.0
                yaw_rate_max_dps = float(max(0.0, min(180.0, yaw_rate_max_dps)))
                raw_yaw_rate_dps = float(getattr(self, "_latest_yaw_rate_dps", 0.0) or 0.0)
                if (not np.isfinite(raw_yaw_rate_dps)) or abs(raw_yaw_rate_dps) < yaw_deadband_dps:
                    commanded_yaw_rate_dps = 0.0
                else:
                    commanded_yaw_rate_dps = float(np.clip(
                        float(yaw_sign) * raw_yaw_rate_dps * yaw_rate_gain * gain,
                        -yaw_rate_max_dps,
                        yaw_rate_max_dps,
                    ))

                if abs(commanded_yaw_rate_dps) <= 1e-9:
                    # Re-anchor every stationary frame. Drift can no longer
                    # accumulate into continued J1 motion.
                    self._j1_rate_target_deg = float(current_joints[0])
                    target_j1_deg = float(current_joints[0])
                    self._j1_yaw_rate_was_active = False
                else:
                    try:
                        max_lead_deg = float(params.get("attitude_mode2_yaw_rate_max_lead_deg", 3.0) or 3.0)
                    except Exception:
                        max_lead_deg = 3.0
                    max_lead_deg = float(max(0.25, min(15.0, max_lead_deg)))
                    proposed = float(self._j1_rate_target_deg) + commanded_yaw_rate_dps * dt
                    target_j1_deg = float(np.clip(
                        proposed,
                        float(current_joints[0]) - max_lead_deg,
                        float(current_joints[0]) + max_lead_deg,
                    ))
                    self._j1_rate_target_deg = float(target_j1_deg)
                    self._j1_yaw_rate_was_active = True
                target_j5_deg = float(self._j5_base_deg) + float(pitch_sign) * float(np.degrees(d_pitch_rad)) * gain
                target_j6_deg = float(self._j6_base_deg) + float(roll_sign) * float(np.degrees(d_roll_rad)) * gain
                
                # 关节限位：必须使用控制器真实 joint_limits（例如 J5=±90°）
                # 否则一旦超限，电机会持续拒绝下发，导致你看到“IMU/摇杆都失效”。
                try:
                    if hasattr(ctrl, "_clamp_angle_to_limits"):
                        target_j1_deg = float(ctrl._clamp_angle_to_limits(0, float(target_j1_deg)))
                        target_j5_deg = float(ctrl._clamp_angle_to_limits(4, float(target_j5_deg)))
                        target_j6_deg = float(ctrl._clamp_angle_to_limits(5, float(target_j6_deg)))
                    elif hasattr(ctrl, "joint_limits") and ctrl.joint_limits:
                        def _clip(idx: int, a: float) -> float:
                            try:
                                mn, mx = ctrl.joint_limits[int(idx)]
                                return float(np.clip(float(a), float(mn), float(mx)))
                            except Exception:
                                return float(a)
                        target_j1_deg = _clip(0, target_j1_deg)
                        target_j5_deg = _clip(4, target_j5_deg)
                        target_j6_deg = _clip(5, target_j6_deg)
                except Exception:
                    pass

                # Keep the velocity integrator aligned with the clamped target,
                # otherwise J1 can wind up beyond a joint limit and respond late
                # when the user reverses direction.
                self._j1_rate_target_deg = float(target_j1_deg)

                # 若 pitch 完全没反应：很常见原因是 J5 被限位 clamp 住了。
                # 这里做节流提示，便于现场快速定位“是输入没变”还是“被限位卡住”。
                try:
                    before_j5 = float(self._j5_base_deg) + float(pitch_sign) * float(np.degrees(d_pitch_rad)) * gain
                    if abs(float(before_j5) - float(target_j5_deg)) >= 1e-3:
                        now2 = time.time()
                        last_t = float(getattr(self, "_j5_clamp_last_log_t", 0.0) or 0.0)
                        if (now2 - last_t) >= 1.0:
                            setattr(self, "_j5_clamp_last_log_t", float(now2))
                            try:
                                self._log(f"⚠️ Mode2 J5 被限位限制：raw={before_j5:+.1f}° -> clamp={target_j5_deg:+.1f}°（检查 pitch 方向/限位）")
                            except Exception:
                                pass
                except Exception:
                    pass

                # 注：已移除“实时对齐补偿”。
                # 原因：该补偿会在 IMU 静止阈值附近反复介入，与正常跟随产生“抢控制”，表现为急刹/急停。
                # “手柄停下必须到位”的诉求通过统一输出链路（每帧持续下发目标 + 平移用 IK，不走笛卡尔增量）来保证。

        # ============ 2. 摇杆/按键平移（与旋转分离）============
        # 你确认“平移时 IMU 本帧跳过”是可接受的，因此这里恢复为：有平移输入就走笛卡尔增量并 return。
        # 关键修复点仍保留：松手时必须对 speed 模式做软停，否则会出现“松手还在飘/反向飘”。
        try:
            stick = (st.get("analog_stick") or {}) if isinstance(st, dict) else {}
            btn = (st.get("buttons") or {}) if isinstance(st, dict) else {}

            # ===== 平移：固定世界坐标轴（第三人称）=====
            # - 摇杆前后：世界 X 轴平移
            # - 摇杆左右：世界 Y 轴平移
            # - 按键上下：世界 Z 轴平移（不随末端旋转）

            # 期望速度(mm/s)：先算，再做低通，最后积分成 dx/dy/dz
            dx = dy = dz = 0.0
            try:
                if hasattr(ctrl, "_map_stick_unit"):
                    ux = float(ctrl._map_stick_unit(int(stick.get("vertical", 2048))))
                    # 横向：正方向与末端 right_world 对齐（不要额外取反，否则会出现“推左=往右/两臂都反”）
                    uy = float(ctrl._map_stick_unit(int(stick.get("horizontal", 2048))))
                else:
                    ux = (float(stick.get("vertical", 2048)) - 2048.0) / 2048.0
                    uy = (float(stick.get("horizontal", 2048)) - 2048.0) / 2048.0
            except Exception:
                ux = uy = 0.0


            # 速度：使用 UI 的“模式2平移速度”滑块写入的参数（attitude_mode2_position_speed_mm_s）
            # 不复用 cartesian_max_speed，也不叠加 speed_multiplier，避免 UI 看起来“不生效”。
            try:
                v = float(params.get("attitude_mode2_position_speed_mm_s", params.get("attitude_position_speed_mm_s", 200.0)) or 200.0)
            except Exception:
                v = 200.0
            v = float(max(0.0, min(2000.0, v)))
            # Z：按键（右手柄 R/ZR；左手柄 L/ZL）
            up_key = "r" if side == "right" else "l"
            dn_key = "zr" if side == "right" else "zl"
            vz = 0.0
            if bool(btn.get(up_key, False)):
                vz = float(v)
            elif bool(btn.get(dn_key, False)):
                vz = -float(v)

            # 期望速度（mm/s，世界坐标）= 世界X*ux + 世界Y*uy + 世界Z*vz
            try:
                vel_des = np.array([float(ux) * float(v), float(uy) * float(v), float(vz)], dtype=float).reshape(3)
            except Exception:
                vel_des = np.array([float(ux) * float(v), float(uy) * float(v), float(vz)], dtype=float).reshape(3)

            # 低通（让松手有“滑行/软刹车”，不再急停）
            try:
                a = float(params.get("attitude_mode2_cartesian_vel_lpf_alpha", 0.25) or 0.25)
            except Exception:
                a = 0.25
            a = float(max(0.02, min(1.0, a)))
            # 关键修复：
            # - Joy-Con 摇杆松手后理应“到位即停”，否则在笛卡尔 speed 模式下会保持上一帧速度继续爬行/漂移。
            # - 同时，如果只靠 EMA 低通，会出现“你拉回摇杆想停，但滤波还在追上一帧方向”导致的反向漂移错觉。
            input_zero = (abs(float(ux)) < 1e-9) and (abs(float(uy)) < 1e-9) and (abs(float(vz)) < 1e-9)
            if input_zero:
                self._trans_vel_world_mm_s = np.zeros(3, dtype=float)
            else:
                if self._trans_vel_world_mm_s is None or (not np.all(np.isfinite(np.array(self._trans_vel_world_mm_s, dtype=float).reshape(3)))):
                    self._trans_vel_world_mm_s = vel_des.copy()
                else:
                    prev = np.array(self._trans_vel_world_mm_s, dtype=float).reshape(3)
                    self._trans_vel_world_mm_s = (a * vel_des + (1.0 - a) * prev).astype(float)

            # 停车阈值：避免极小速度造成“爬行”
            try:
                stop_mm_s = float(params.get("attitude_mode2_cartesian_stop_mm_s", 2.0) or 2.0)
            except Exception:
                stop_mm_s = 2.0
            stop_mm_s = float(max(0.0, min(50.0, stop_mm_s)))
            v_now = np.array(self._trans_vel_world_mm_s, dtype=float).reshape(3)
            if float(np.linalg.norm(vel_des)) < stop_mm_s and float(np.linalg.norm(v_now)) < stop_mm_s:
                self._trans_vel_world_mm_s = np.zeros(3, dtype=float)
                v_now = np.zeros(3, dtype=float)

            # 积分得到位移（mm）
            dx = float(v_now[0]) * float(dt)
            dy = float(v_now[1]) * float(dt)
            dz = float(v_now[2]) * float(dt)

            # 平移与 IMU 旋转在同一帧融合：平移沿当前末端方向，随后只下发一次关节目标。
            translation_active = (abs(dx) > 1e-6) or (abs(dy) > 1e-6) or (abs(dz) > 1e-6)
            translation_target_mm = np.array(self._position_world_mm, dtype=float).reshape(3).copy()
            if translation_active:
                translation_target_mm += self._translation_increment_to_world(
                    current_joints,
                    forward_mm=dx,
                    lateral_mm=dy,
                    vertical_mm=dz,
                )
                self._trans_was_active = True
            else:
                # 松手/进死区：若底层是笛卡尔 speed 模式，必须显式下发 speed=0 软停
                try:
                    if bool(getattr(self, "_trans_was_active", False)):
                        mode = str(params.get("cartesian_drive_mode", "position")).strip().lower()
                        if (mode == "speed") and hasattr(ctrl, "_cartesian_speed_soft_stop"):
                            ctrl._cartesian_speed_soft_stop()
                        self._trans_was_active = False
                        # 松开摇杆不重置 IMU 基准，避免姿态控制被打断。
                except Exception:
                    pass
        except Exception as e:
            self._log(f"❌ 平移输入异常: {e}")

        # ============ 3. 混合控制：旋转关节 + 平移 IK ============
        try:
            # 先设置旋转关节
            target_joints = [float(x) for x in current_joints]
            # 平移结束后的短窗口：对 J1/J5/J6 做限速回追，避免弹射
            try:
                now_r = float(time.time())
            except Exception:
                now_r = 0.0
            if now_r < float(getattr(self, "_reacquire_until_t", 0.0) or 0.0):
                try:
                    v_deg_s = float(params.get("attitude_mode2_reacquire_deg_per_s", 45.0) or 45.0)
                except Exception:
                    v_deg_s = 45.0
                v_deg_s = float(max(5.0, min(360.0, v_deg_s)))
                max_step = float(v_deg_s) * float(dt)

                def _limit(cur: float, tgt: float) -> float:
                    try:
                        d = float(tgt) - float(cur)
                    except Exception:
                        d = 0.0
                    if d > max_step:
                        return float(cur) + max_step
                    if d < -max_step:
                        return float(cur) - max_step
                    return float(tgt)

                target_joints[0] = _limit(float(current_joints[0]), float(target_j1_deg))
                target_joints[4] = _limit(float(current_joints[4]), float(target_j5_deg))
                target_joints[5] = _limit(float(current_joints[5]), float(target_j6_deg))
            else:
                target_joints[0] = target_j1_deg
                target_joints[4] = target_j5_deg
                target_joints[5] = target_j6_deg

            
            # 平移与姿态使用同一帧 IK，避免两套运动命令抢控制权。
            if translation_active:
                # 用本帧目标旋转关节做FK
                T_rot = ctrl.kinematics.forward_kinematics(target_joints)
                R_use = np.array(T_rot[:3, :3], dtype=float).reshape(3, 3)

                # IK 目标（flange）
                try:
                    tcp_offset_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
                except Exception:
                    tcp_offset_mm = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)
                target_tcp_mm = np.array(translation_target_mm, dtype=float).reshape(3)
                target_flange_mm = (target_tcp_mm - (R_use @ tcp_offset_mm)).astype(float)

                T = np.eye(4, dtype=float)
                T[:3, :3] = R_use
                T[:3, 3] = target_flange_mm

                try:
                    sols = ctrl.kinematics.inverse_kinematics(
                        T,
                        return_all=True,
                        seed=getattr(ctrl, "current_joint_angles", None),
                    )
                except TypeError:
                    sols = ctrl.kinematics.inverse_kinematics(T, return_all=True)
                
                # ============ 自定义选解：允许"反向运动"避免卡在限位 ============
                # 策略：如果当前关节接近/超过硬限位，允许选择"往回走"的解，不允许继续往超限方向走。
                chosen = None
                try:
                    # 先尝试标准选解（优先满足硬限位）
                    sel = None
                    try:
                        if hasattr(ctrl, "_select_closest_solution_with_hard_limits"):
                            sel = ctrl._select_closest_solution_with_hard_limits(sols, list(current_joints))
                        else:
                            sel = ctrl.kinematics.select_closest_solution(sols, list(current_joints))
                    except Exception:
                        sel = None

                    if sel and isinstance(sel, dict) and ("normalized" in sel):
                        chosen = sel.get("normalized")
                except Exception:
                    pass

                # 如果标准选解失败（所有解都超限），尝试"允许反向运动"的选解
                # No permissive reverse/limit-bypassing fallback: an unreachable
                # combined pose must not generate a motor command.
                if False and chosen is None:
                    try:
                        # 获取硬限位窗口
                        def _get_hard_limits(idx: int) -> tuple[float, float]:
                            try:
                                if hasattr(ctrl, "_get_hard_joint_limits"):
                                    return ctrl._get_hard_joint_limits(idx)
                            except Exception:
                                pass
                            try:
                                mn, mx = ctrl.joint_limits[int(idx)]
                                margin = float(ctrl.params.get("joint_hard_limit_margin_deg", 5.0) or 5.0)
                                return float(mn) + margin, float(mx) - margin
                            except Exception:
                                return -1e9, 1e9

                        # 检查每个解：是否允许（在限位内，或允许反向运动）
                        valid_sols = []
                        for s in sols or []:
                            try:
                                s_list = s.tolist() if hasattr(s, "tolist") else list(s)
                            except Exception:
                                s_list = s
                            if (not s_list) or (len(s_list) < 6):
                                continue
                            try:
                                norm = ctrl.kinematics.normalize_joint_angles(list(s_list))
                            except Exception:
                                norm = list(s_list)

                            # 检查是否允许：在硬限位内，或允许反向运动
                            allowed = True
                            for j_idx in range(6):
                                try:
                                    cur_ang = float(current_joints[j_idx])
                                    new_ang = float(norm[j_idx])
                                    mn, mx = _get_hard_limits(j_idx)
                                    eps = float(ctrl.params.get("joint_hard_limit_eps_deg", 0.2) or 0.2)

                                    # 如果新角度在硬限位内，允许
                                    if float(mn) - eps <= new_ang <= float(mx) + eps:
                                        continue

                                    # 如果新角度超限，检查是否"反向运动"（往回走）
                                    # 当前角度接近上限：只允许 new_ang < cur_ang（往回走）
                                    if cur_ang >= float(mx) - eps:
                                        if new_ang >= cur_ang:
                                            allowed = False
                                            break
                                    # 当前角度接近下限：只允许 new_ang > cur_ang（往回走）
                                    elif cur_ang <= float(mn) + eps:
                                        if new_ang <= cur_ang:
                                            allowed = False
                                            break
                                    # 当前角度在中间但新角度超限：不允许
                                    else:
                                        allowed = False
                                        break
                                except Exception:
                                    continue

                            if allowed:
                                valid_sols.append(norm)

                        # 从允许的解中选最优（对 J1/J5/J6 更高权重）
                        if valid_sols:
                            best_sol = None
                            best_cost = float("inf")
                            for norm in valid_sols:
                                try:
                                    cost = 0.0
                                    # 旋转关节：强约束
                                    cost += 10.0 * (float(norm[0]) - float(target_j1_deg)) ** 2
                                    cost += 10.0 * (float(norm[4]) - float(target_j5_deg)) ** 2
                                    cost += 10.0 * (float(norm[5]) - float(target_j6_deg)) ** 2
                                    # 其余关节：跟随当前
                                    cost += 1.0 * (float(norm[1]) - float(current_joints[1])) ** 2
                                    cost += 1.0 * (float(norm[2]) - float(current_joints[2])) ** 2
                                    cost += 1.0 * (float(norm[3]) - float(current_joints[3])) ** 2
                                except Exception:
                                    continue
                                if cost < best_cost:
                                    best_cost = cost
                                    best_sol = norm
                            chosen = best_sol
                    except Exception:
                        pass

                # 如果还是没选到，降级到"手工选解"（不考虑限位，至少让机械臂能动）
                if False and chosen is None:
                    try:
                        best_sol = None
                        best_cost = float("inf")
                        for s in sols or []:
                            try:
                                s_list = s.tolist() if hasattr(s, "tolist") else list(s)
                            except Exception:
                                s_list = s
                            if (not s_list) or (len(s_list) < 6):
                                continue
                            try:
                                norm = ctrl.kinematics.normalize_joint_angles(list(s_list))
                            except Exception:
                                norm = list(s_list)
                            try:
                                cost = 0.0
                                # 旋转关节：强约束
                                cost += 10.0 * (float(norm[0]) - float(target_j1_deg)) ** 2
                                cost += 10.0 * (float(norm[4]) - float(target_j5_deg)) ** 2
                                cost += 10.0 * (float(norm[5]) - float(target_j6_deg)) ** 2
                                # 其余关节：跟随当前
                                cost += 1.0 * (float(norm[1]) - float(current_joints[1])) ** 2
                                cost += 1.0 * (float(norm[2]) - float(current_joints[2])) ** 2
                                cost += 1.0 * (float(norm[3]) - float(current_joints[3])) ** 2
                            except Exception:
                                continue
                            if cost < best_cost:
                                best_cost = cost
                                best_sol = norm
                        chosen = best_sol
                    except Exception:
                        pass

                if chosen is not None and len(chosen) >= 6:
                    target_joints = [float(x) for x in chosen[:6]]
                    # 保留完整 IK 解；求解后再覆盖 J1/J5/J6 会破坏笛卡尔目标，直线会走偏。
                    self._position_world_mm = np.array(translation_target_mm, dtype=float).reshape(3).copy()
        except Exception as e:
            self._log(f"❌ IK 求解异常: {e}")
            # 异常时只用旋转控制
            target_joints[0] = target_j1_deg
            target_joints[4] = target_j5_deg
            target_joints[5] = target_j6_deg

        # 注：移除"最终对齐补偿检查"，避免与正常IMU控制"抢控制"导致急刹急停。
        # 对齐补偿已在IMU映射阶段完成，这里不再重复补偿。

        # ============ 下发关节命令 ============
        try:
            ctrl._move_to_joint_angles([float(x) for x in target_joints], use_direct_mode=True)
            
            # 日志节流 + 去重（显示IMU→关节的映射关系）
            now = time.time()
            try:
                log_interval_s = float(params.get("attitude_mode2_log_interval_s", 1.2) or 1.2)
            except Exception:
                log_interval_s = 1.2
            log_interval_s = float(max(0.3, min(5.0, log_interval_s)))

            # 变化阈值：小于阈值的重复值不打印
            try:
                ch_deg = float(params.get("attitude_mode2_log_change_deg", 0.5) or 0.5)
            except Exception:
                ch_deg = 0.5
            ch_deg = float(max(0.05, min(10.0, ch_deg)))
            try:
                ch_mm = float(params.get("attitude_mode2_log_change_mm", 5.0) or 5.0)
            except Exception:
                ch_mm = 5.0
            ch_mm = float(max(0.5, min(100.0, ch_mm)))

            if (now - self._last_log_t) >= log_interval_s:
                self._last_log_t = now
                # 计算IMU相对变化（用于调试1:1映射）
                try:
                    if imu_debug_delta_deg is not None:
                        d_roll, d_pitch, d_yaw = imu_debug_delta_deg
                        try:
                            sig = (
                                round(float(d_yaw) / float(ch_deg)) if ch_deg > 0 else round(float(d_yaw), 1),
                                round(float(d_pitch) / float(ch_deg)) if ch_deg > 0 else round(float(d_pitch), 1),
                                round(float(d_roll) / float(ch_deg)) if ch_deg > 0 else round(float(d_roll), 1),
                                round(float(target_joints[0]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[0]), 1),
                                round(float(target_joints[4]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[4]), 1),
                                round(float(target_joints[5]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[5]), 1),
                                round(float(self._position_world_mm[0]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[0])),
                                round(float(self._position_world_mm[1]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[1])),
                                round(float(self._position_world_mm[2]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[2])),
                            )
                        except Exception:
                            sig = None
                        if (sig is None) or (sig != getattr(self, "_last_log_sig", None)):
                            self._last_log_sig = sig
                            self._log(
                                f"✅ IMU→关节: Y速率={float(getattr(self, '_latest_yaw_rate_dps', 0.0)):.1f}°/s→J1={target_joints[0]:.1f}° | "
                                f"P={d_pitch:.1f}°→J5={target_joints[4]:.1f}° | "
                                f"R={d_roll:.1f}°→J6={target_joints[5]:.1f}° | "
                                f"Pos=[{self._position_world_mm[0]:.0f},{self._position_world_mm[1]:.0f},{self._position_world_mm[2]:.0f}]"
                            )
                    else:
                        try:
                            sig = (
                                round(float(target_joints[0]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[0]), 1),
                                round(float(target_joints[4]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[4]), 1),
                                round(float(target_joints[5]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[5]), 1),
                                round(float(self._position_world_mm[0]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[0])),
                                round(float(self._position_world_mm[1]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[1])),
                                round(float(self._position_world_mm[2]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[2])),
                            )
                        except Exception:
                            sig = None
                        if (sig is None) or (sig != getattr(self, "_last_log_sig", None)):
                            self._last_log_sig = sig
                            self._log(
                                f"✅ J=[{','.join(f'{x:.1f}' for x in target_joints)}] "
                                f"Pos=[{self._position_world_mm[0]:.1f},{self._position_world_mm[1]:.1f},{self._position_world_mm[2]:.1f}]"
                            )
                except Exception:
                    try:
                        sig = (
                            round(float(target_joints[0]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[0]), 1),
                            round(float(target_joints[4]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[4]), 1),
                            round(float(target_joints[5]) / float(ch_deg)) if ch_deg > 0 else round(float(target_joints[5]), 1),
                            round(float(self._position_world_mm[0]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[0])),
                            round(float(self._position_world_mm[1]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[1])),
                            round(float(self._position_world_mm[2]) / float(ch_mm)) if ch_mm > 0 else round(float(self._position_world_mm[2])),
                        )
                    except Exception:
                        sig = None
                    if (sig is None) or (sig != getattr(self, "_last_log_sig", None)):
                        self._last_log_sig = sig
                        self._log(
                            f"✅ J=[{','.join(f'{x:.1f}' for x in target_joints)}] "
                            f"Pos=[{self._position_world_mm[0]:.1f},{self._position_world_mm[1]:.1f},{self._position_world_mm[2]:.1f}]"
                        )
        except Exception as e:
            self._log(f"❌ 下发失败: {e}")

    def process_home_button(self, left_status: dict, right_status: dict) -> None:
        """处理HOME按键（与controller主循环兼容）"""
        # 关键修复：
        # - 不要仅依赖 _select_active(preferred_side) 选中的那一侧，否则在 UI 换绑/切换过程中，
        #   “右HOME/左CAPTURE”可能被忽略，表现为短按无效。
        # - 这里同时探测两侧按键，再根据 preferred_side 优先选择来源。
        try:
            btn_r = (right_status or {}).get("buttons") or {}
        except Exception:
            btn_r = {}
        try:
            btn_l = (left_status or {}).get("buttons") or {}
        except Exception:
            btn_l = {}

        try:
            pref = str(self.preferred_side or "").strip().lower()
        except Exception:
            pref = ""
        if pref not in ("left", "right"):
            pref = ""

        pressed_r = bool(btn_r.get("home", False))
        pressed_l = bool(btn_l.get("capture", False))

        if pref == "right":
            side, st = "right", (right_status or {})
            pressed = bool(pressed_r)
        elif pref == "left":
            side, st = "left", (left_status or {})
            pressed = bool(pressed_l)
        else:
            # 无偏好：谁按了用谁（优先右HOME，其次左CAPTURE）
            if pressed_r:
                side, st, pressed = "right", (right_status or {}), True
            elif pressed_l:
                side, st, pressed = "left", (left_status or {}), True
            else:
                side, st, pressed = self._select_active(left_status, right_status)
                try:
                    btn = (st or {}).get("buttons") or {}
                    pressed = bool(btn.get("home", False)) if side == "right" else bool(btn.get("capture", False))
                except Exception:
                    pressed = False

        now = time.time()

        # 记录姿态模式 HOME 事件时间戳（与 Mode1 一致，供其它过滤器识别）
        try:
            if pressed or (self._home_press_t is not None):
                setattr(self.controller, "_last_att_home_event_t", float(now))
        except Exception:
            pass

        # HOME 按住期间冻结输出
        try:
            self._home_pressed = bool(pressed)
        except Exception:
            self._home_pressed = False

        # 触发按下沿
        if pressed and self._home_press_t is None:
            self._home_press_t = float(now)
            self._home_long_handled = False
            return

        # 长按：回安全位 + 重置基准
        try:
            long_s = float(getattr(self.controller, "params", {}).get("attitude_home_long_press_s", 1.0) or 1.0)
        except Exception:
            long_s = 1.0
        long_s = float(max(0.6, min(3.0, long_s)))

        if pressed and (self._home_press_t is not None) and (not bool(self._home_long_handled)):
            if (float(now) - float(self._home_press_t)) >= float(long_s):
                self._home_long_handled = True
                self._log("🏠 HOME 长按：回安全位 + 重置基准")

                # 关键修复：长按动作放到后台线程执行，避免阻塞双臂另一只控制器的控制循环
                def _do_long_action():
                    try:
                        if hasattr(self.controller, "move_to_joycon_start_pose"):
                            self.controller.move_to_joycon_start_pose(force=True, wait=True)
                        elif hasattr(self.controller, "restore_safe_position"):
                            self.controller.restore_safe_position()
                    except Exception as e:
                        try:
                            self._log(f"❌ 回安全位失败: {e}")
                        except Exception:
                            pass
                    # 回安全位后重置基准（不依赖 step）
                    try:
                        self.reset_state()
                        self.on_enable(st)
                    except Exception:
                        pass
                    try:
                        cd = float(getattr(self.controller, "params", {}).get("attitude_home_cooldown_s", 0.35) or 0.35)
                    except Exception:
                        cd = 0.35
                    # 冷却：避免释放瞬间噪声立刻抢控制
                    try:
                        self._home_cooldown_until = float(time.time()) + float(max(0.0, cd))
                    except Exception:
                        pass

                try:
                    threading.Thread(target=_do_long_action, daemon=True).start()
                except Exception:
                    # 兜底：不启动线程也不要阻塞主循环
                    pass
            return

        # 释放沿：判定短按
        if (not pressed) and (self._home_press_t is not None):
            dur = float(now) - float(self._home_press_t)
            self._home_press_t = None
            if (dur < float(long_s)) and (not bool(self._home_long_handled)):
                try:
                    # 短按：IMU 清零（以当前姿态为 0 点），不移动机械臂
                    self.zero_imu(st, side)
                except Exception:
                    pass
                try:
                    cd = float(getattr(self.controller, "params", {}).get("attitude_home_cooldown_s", 0.25) or 0.25)
                except Exception:
                    cd = 0.25
                self._home_cooldown_until = float(now) + float(max(0.0, cd))
            self._home_long_handled = False

    def toggle_imu_pause(self, status: dict) -> None:
        """X键：切换 IMU 暂停/恢复"""
        self.imu_paused = (not bool(self.imu_paused))
        if self.imu_paused:
            self._log("⏸️ IMU已暂停：摇晃手柄不会影响关节姿态（平移仍可用）")
        else:
            # 恢复时清空IMU估算状态
            try:
                self._imu_est_last_t = None
                self._imu_est_lpf_roll_prev = None
                self._imu_est_lpf_pitch_prev = None
            except Exception:
                pass
            self._log("▶️ IMU已恢复：手柄姿态将继续影响关节角度")

    def process_clutch_button(self, left_status: dict, right_status: dict) -> None:
        """Freeze while held; on release, align IMU, joints and TCP to actual feedback."""
        side, status = self._select_active(left_status, right_status)
        params = getattr(self.controller, "params", {}) or {}
        default_button = "y" if side == "right" else "up"
        button = str(params.get(f"attitude_clutch_button_{side}", default_button) or "").strip().lower()
        try:
            pressed = bool(button) and bool((status or {}).get("buttons", {}).get(button, False))
        except Exception:
            pressed = False
        if not pressed:
            if bool(self._clutch_pressed):
                translation_active = self._translation_controls_active(status or {}, side)
                self.hold_on_release(stop_motors=not translation_active)
                if translation_active:
                    self._log("🫳 离合已松开：IMU 已停止，平移继续")
                else:
                    self._log("🫳 离合已松开：IMU 已停止，机械臂平滑停稳")
            self._clutch_pressed = False
            self._clutch_ready = False
            self._clutch_settle_frames = 0
            self._clutch_last_error = ""
            self._clutch_rpy_samples = []
            self._clutch_first_output_pending = False
            return

        if not bool(self._clutch_pressed):
            self._clutch_pressed = True
            self._clutch_ready = False
            self._clutch_settle_frames = 0
            self._clutch_last_error = ""
            self._clutch_sample_side = side
            self._clutch_rpy_samples = []
            self._stable_rpy_windows[side] = []
            self._clutch_first_output_pending = False
            translation_active = self._translation_controls_active(status or {}, side)
            self.hold_on_release(stop_motors=not translation_active)
            suffix = "，平移继续" if translation_active else ""
            self._log(f"🫳 离合已按住（{side.upper()} {button.upper()}）：正在对齐，保持按住后才接管 IMU{suffix}")
            return
        if bool(self._clutch_ready):
            return

        self._clutch_settle_frames += 1
        if not bool(self.imu_paused):
            # 对齐等待期间预热陀螺中值窗口；最终清零会清掉 yaw 积分，
            # 但保留已识别出的稳定角速度，避免接管首帧被尖峰带跑。
            try:
                sample = self._read_imu_rpy_rad(status or {}, side)
                quality = self._latest_imu_quality_by_side.get(side, {}) or {}
                stable = bool(quality.get("accel_trusted", False)) and float(
                    quality.get("gyro_norm_dps", float("inf"))
                ) <= 10.0
                if sample is not None and stable:
                    self._clutch_rpy_samples.append(
                        np.asarray(sample, dtype=float).reshape(3).copy()
                    )
                    if len(self._clutch_rpy_samples) > 30:
                        del self._clutch_rpy_samples[:-30]
                else:
                    self._clutch_rpy_samples = []
                self._clutch_settle_frames = len(self._clutch_rpy_samples)
            except Exception:
                self._clutch_rpy_samples = []
                self._clutch_settle_frames = 0
        required = max(1, int(params.get("attitude_clutch_settle_frames", 8) or 8))
        if self._clutch_settle_frames < required:
            return
        ctrl = self.controller
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                try:
                    ctrl._sync_joint_angles_from_feedback_cached()
                except Exception as exc:
                    self._clutch_last_error = f"feedback_sync_warning:{type(exc).__name__}:{exc}"
            if not self._anchor_position_to_current_feedback():
                self._clutch_last_error = "fk_warning:unable_to_anchor_tcp"
            if not bool(self.imu_paused):
                if len(self._clutch_rpy_samples) < required:
                    self._clutch_last_error = "imu_alignment_failed:no_valid_rpy"
                    now = time.monotonic()
                    if now - float(self._clutch_last_error_log_t or 0.0) >= 1.0:
                        self._clutch_last_error_log_t = now
                        self._log("⚠️ 离合无法对齐：当前没有有效 IMU 姿态数据")
                    return
                samples = np.asarray(
                    self._clutch_rpy_samples[-required:], dtype=float
                ).reshape(-1, 3)
                anchor = samples[-1]
                unwrapped = np.asarray(
                    [
                        anchor
                        + np.asarray(
                            [_wrap_rad(float(value[i] - anchor[i])) for i in range(3)],
                            dtype=float,
                        )
                        for value in samples
                    ],
                    dtype=float,
                )
                reference = np.asarray(
                    [_wrap_rad(float(value)) for value in np.median(unwrapped, axis=0)],
                    dtype=float,
                )
                # `reference` is an output-space RPY value (it already includes
                # mounting offset/sign transforms).  It must never be written
                # back into the raw complementary-filter state.
                self._roll_base_rad = float(reference[0])
                self._pitch_base_rad = float(reference[1])
                self._yaw_base_rad = float(reference[2])
                self._d_rpy_lpf_deg = np.zeros(3, dtype=float)
                joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
                if len(joints) >= 6:
                    self._j1_base_deg = float(joints[0])
                    self._j5_base_deg = float(joints[4])
                    self._j6_base_deg = float(joints[5])
                    self._j1_rate_target_deg = float(joints[0])
                    self._j1_yaw_rate_was_active = False
                if any(value is None for value in (self._roll_base_rad, self._pitch_base_rad, self._yaw_base_rad)):
                    self._clutch_last_error = "imu_alignment_failed:reference_not_set"
                    return
            self._clutch_ready = True
            self._clutch_first_output_pending = True
            self._clutch_last_error = ""
            self._log("🫳 离合已对齐：保持按住即可开始体感控制")
        except Exception as exc:
            self._clutch_last_error = f"alignment_exception:{type(exc).__name__}:{exc}"
            self._clutch_ready = False
            now = time.monotonic()
            if now - float(self._clutch_last_error_log_t or 0.0) >= 1.0:
                self._clutch_last_error_log_t = now
                self._log(f"⚠️ 离合对齐失败：{type(exc).__name__}: {exc}")

    def hold_on_release(self, *, stop_motors: bool = True) -> None:
        """Re-anchor targets and request a smooth speed-mode stop when needed."""
        ctrl = self.controller
        # Mode2 uses synchronized speed-follow commands. Its zero-speed ramp is
        # the normal jog release path; motor.stop() is reserved for emergencies.
        if bool(stop_motors):
            try:
                if hasattr(ctrl, "_attitude_mode2_speed_soft_stop"):
                    ctrl._attitude_mode2_speed_soft_stop()
            except Exception:
                pass
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        # IMU-only joint motion changes the actual TCP while the cached
        # Cartesian target stays unchanged. Anchor every clutch edge to feedback.
        self._anchor_position_to_current_feedback()

        try:
            joints = list(getattr(ctrl, "current_joint_angles", [0.0] * 6))
            self._j1_rate_target_deg = float(joints[0]) if joints else None
        except Exception:
            self._j1_rate_target_deg = None
        self._latest_yaw_rate_dps = 0.0
        self._j1_yaw_rate_was_active = False
        if bool(stop_motors):
            self._trans_vel_world_mm_s = np.zeros(3, dtype=float)
            self._trans_was_active = False
            self._translation_reanchor_pending = True

        # 不再下发新的位置命令；下一次按住离合时会从真实反馈重新锚定。
