#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
姿态模式1（ATTITUDE Mode1）- 参考笛卡尔定点版

控制逻辑（参考笛卡尔定点版）：
- 旋转：IMU gyro增量 × dt → 累积到目标姿态矩阵 → 固定TCP绕点旋转
- 平移：摇杆 → 世界坐标系增量 → 累加到TCP目标
- ZR/R：世界坐标系Z轴平移
- 核心：使用gyro增量控制，避免追绝对姿态导致的超调/抖动
"""

from __future__ import annotations

import time
import threading
from typing import Optional, Tuple, Dict, List

import numpy as np


def _wrap_deg(x: float) -> float:
    """wrap 到 [-180, 180)"""
    x = float(x)
    while x >= 180.0:
        x -= 360.0
    while x < -180.0:
        x += 360.0
    return x


def _wrap_rad(x: float) -> float:
    """wrap 到 [-pi, pi)"""
    x = float(x)
    while x >= np.pi:
        x -= 2.0 * np.pi
    while x < -np.pi:
        x += 2.0 * np.pi
    return x


def _euler_zyx_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """
    ZYX：R = Rz(yaw) * Ry(pitch) * Rx(roll)，输入单位 rad
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    return (rz @ ry @ rx).astype(float)


def _rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 旋转向量（轴角），单位 rad，3D"""
    R = np.array(R, dtype=float).reshape(3, 3)
    tr = float(np.trace(R))
    c = (tr - 1.0) * 0.5
    c = float(np.clip(c, -1.0, 1.0))
    angle = float(np.arccos(c))
    if angle < 1e-9:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    s = float(np.sin(angle))
    if abs(s) < 1e-9:
        axis = np.array([R[0, 0] + 1.0, R[1, 1] + 1.0, R[2, 2] + 1.0], dtype=float)
        n = float(np.linalg.norm(axis))
        if n < 1e-9:
            axis = np.array([1.0, 0.0, 0.0], dtype=float)
        else:
            axis = axis / n
        return axis * angle
    wx = (R[2, 1] - R[1, 2]) / (2.0 * s)
    wy = (R[0, 2] - R[2, 0]) / (2.0 * s)
    wz = (R[1, 0] - R[0, 1]) / (2.0 * s)
    axis = np.array([wx, wy, wz], dtype=float)
    return axis * angle


def _pose_to_T_mm(pose_m_rad: List[float]) -> np.ndarray:
    """
    pose=[x,y,z,roll,pitch,yaw] (m + rad) -> T (mm)
    """
    x_m, y_m, z_m, roll, pitch, yaw = [float(v) for v in pose_m_rad[:6]]
    R = _euler_zyx_to_rot(roll, pitch, yaw)
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = np.array([x_m, y_m, z_m], dtype=float) * 1000.0
    return T


class JoyConAttitudeMode:
    _SAFE_JOINT_ANGLES = [0.0, -30.0, 30.0, 0.0, 50.0, 0.0]

    def __init__(self, controller, *, preferred_side: Optional[str] = None) -> None:
        self.controller = controller
        # 固定使用某一侧手柄（"left"/"right"），用于双臂姿态模式：右控Arm1、左控Arm2
        self.preferred_side: Optional[str] = str(preferred_side) if preferred_side else None

        # 第一人称模式的“位置状态”（m）
        self.position_m: Optional[np.ndarray] = None
        self._init_position_m: Optional[np.ndarray] = None

        # 将“当前 IMU 输出（经 roll_offset/pitch_gain 处理后）”对齐到末端 FK 姿态的偏置（rad）
        self._rpy_offset_rad = np.array([0.0, 0.0, 0.0], dtype=float)  # [roll,pitch,yaw]

        # HOME 按键短/长按
        self._home_press_t: Optional[float] = None
        self._home_long_handled = False

        # IMU 暂停（X键）：暂停后“冻结姿态”，摇晃手柄不再影响机械臂，但摇杆平移仍可用
        self.imu_paused: bool = False
        self._frozen_rpy_rad: Optional[np.ndarray] = None  # [roll,pitch,yaw] rad（已包含 roll_offset/pitch_gain + rpy_offset）

        # 低频日志节流
        self._last_debug_t: float = 0.0
        # IK 连续失败计数：用于自动“自愈”回可解区域，避免用户必须再按一次 HOME 才恢复
        self._ik_fail_count: int = 0
        # workspace clamp 日志节流
        self._ws_clamp_last_log_t: float = 0.0
        # 姿态抖动抑制：IMU 姿态低通 + 死区（防止静止噪声导致“帕金森抖动”）
        self._rpy_lpf_rad: Optional[np.ndarray] = None
        self._rpy_last_for_input_rad: Optional[np.ndarray] = None

        # 【替换姿态控制核心】使用 IMU gyro 增量累积的“目标姿态”，而不是直接追绝对 rpy
        # - 目标 TCP 锁点（mm）：只由平移输入改变
        # - 目标姿态：由 gyro×dt 的增量累积改变
        self._target_R: Optional[np.ndarray] = None  # 3x3
        self._smoothed_joints_deg: Optional[np.ndarray] = None  # 6

        # 与“IMU笛卡尔定点版”一致的参数与状态（不依赖 UI 页）
        self.filter_alpha: float = 0.35
        self.max_rotation_step_deg: float = 1.2
        # 旋转输入死区（用于 has_input/rot_active 判定）。过小会导致静止噪声也被视为输入，从而松手不触发 hold。
        try:
            self.motion_deadzone_deg = float(getattr(controller, "params", {}).get("attitude_motion_deadzone_deg", 0.08) or 0.08)
        except Exception:
            self.motion_deadzone_deg = 0.08
        self.max_angular_speed_deg_s: float = 30.0
        self.joint_smooth_alpha: float = 0.6
        self._imu_dangle_deg: Optional[float] = None

        # 轴重映射 + 方向（默认保持你当时测试用的 remap=[1,2,0]）
        self.axis_remap: List[int] = [0, 1, 2]
        self.roll_direction: float = 1.0
        # 手柄朝上，末端向下”，这里将俯仰方向取反
        self.pitch_direction: float = -1.0
        self.yaw_direction: float = 1.0
        # 目标 TCP（mm）：对齐/启用时锁定，之后只允许平移修改
        self._fixed_tcp_target_mm: Optional[np.ndarray] = None
        # TCP 锚点（mm）：用于“旋转时固定点不追噪”。无平移时可在静止阶段同步到当前 FK TCP。
        self._tcp_anchor_mm: Optional[np.ndarray] = None
        self._tcp_err_mm: Optional[float] = None
        self._last_rotvec_deg = np.array([0.0, 0.0, 0.0], dtype=float)
        self.rotation_gain: float = 1.0
        # gyro 抖动抑制（不改变大动作比例）：一阶低通 + 静止去抖（避免每帧急停/再启动造成卡顿）
        self._gyro_lpf_dps: Optional[np.ndarray] = None
        self._still_frames: int = 0
        self._stopped_once: bool = False
        # 低频微动抑制：只做“阈值过滤”，不做连续零偏估计（避免停一下动一下往复）

        # HOME 键“控制锁”：
        # - HOME 按住期间：冻结姿态模式控制（不处理 IMU/摇杆），避免长按时手抖导致机械臂抢控制/乱动
        # - HOME 短按/长按动作完成后：增加一个短暂 cooldown，避免动作/对齐刚完成时的噪声立刻触发 IK 下发
        self._home_pressed: bool = False
        self._home_cooldown_until: float = 0.0
        # 按住式离合：冻结机械臂输出，松开时以当前手柄/机械臂状态重新建立相对基准。
        self._clutch_pressed: bool = False
        self._clutch_ready: bool = False
        self._clutch_settle_frames: int = 0

        # pyjoycon 分支：若没有 roll/pitch/yaw，则用 gyro+accel 做姿态估计
        self._imu_est_rpy_raw: Optional[np.ndarray] = None  # raw rpy(rad)，未做 roll_offset/pitch_gain/对齐
        self._imu_est_last_t: Optional[float] = None
        self._imu_est_lpf_roll_prev: Optional[float] = None
        self._imu_est_lpf_pitch_prev: Optional[float] = None
        self._imu_est_yaw_integrated: float = 0.0
        self._last_imu_source: str = "raw"

    def _effective_directions(self, side: str) -> Tuple[float, float, float]:
        """
        获取“按手柄侧”生效的方向因子。

        说明：
        - Nintendo 左/右 Joy-Con 的 IMU 坐标系存在镜像差异，导致同样的“俯仰/滚转”手势在两侧读数方向可能相反。
        - 这里对 left 做默认翻转（roll/pitch），以让双臂模式下左右手柄手感一致。
        - 如需现场微调，可在 params 中配置：
          - attitude_left_flip_roll  (默认 True)
          - attitude_left_flip_pitch (默认 True)
          - attitude_left_flip_yaw   (默认 False)
        """
        rr = float(self.roll_direction)
        pp = float(self.pitch_direction)
        yy = float(self.yaw_direction)
        try:
            s = str(side or "").strip().lower()
        except Exception:
            s = ""
        if s == "left":
            p = getattr(self.controller, "params", {}) or {}
            try:
                flip_r = bool(p.get("attitude_left_flip_roll", True))
            except Exception:
                flip_r = True
            try:
                flip_p = bool(p.get("attitude_left_flip_pitch", True))
            except Exception:
                flip_p = True
            try:
                flip_y = bool(p.get("attitude_left_flip_yaw", False))
            except Exception:
                flip_y = False
            if flip_r:
                rr = -rr
            if flip_p:
                pp = -pp
            if flip_y:
                yy = -yy
        return rr, pp, yy

    def _snap_targets_to_current_fk(self) -> None:
        """
        将姿态模式内部目标“吸附到当前 FK/反馈”，用于消除暂停/切换瞬间的抢控制与追旧目标。
        - 目标 TCP = 当前真实 TCP
        - 目标姿态 = 当前真实姿态
        - 平滑关节角 = 当前真实关节角（避免下一帧因为平滑/落后而补偿抖动）
        """
        ctrl = self.controller

        # 先同步一次反馈，减少 current_joint_angles 的“指令覆盖”导致的假反馈
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        # 读取当前 FK
        T_cur = None
        try:
            if getattr(ctrl, "kinematics", None) is not None and getattr(ctrl, "current_joint_angles", None) is not None:
                T_cur = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
        except Exception:
            T_cur = None
        if T_cur is None:
            return

        try:
            R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
            flange_pos = np.array(T_cur[:3, 3], dtype=float).reshape(3)
        except Exception:
            return

        try:
            tcp_offset_vec_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
        except Exception:
            tcp_offset_vec_mm = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)

        try:
            tcp_pos_mm = (flange_pos + (R_cur @ tcp_offset_vec_mm)).astype(float)
        except Exception:
            tcp_pos_mm = flange_pos.astype(float)

        # 吸附目标
        try:
            self._target_R = np.array(R_cur, dtype=float).reshape(3, 3).copy()
        except Exception:
            pass
        try:
            self._fixed_tcp_target_mm = np.array(tcp_pos_mm, dtype=float).reshape(3).copy()
            self._tcp_anchor_mm = np.array(tcp_pos_mm, dtype=float).reshape(3).copy()
            self.position_m = (np.array(tcp_pos_mm, dtype=float).reshape(3) / 1000.0).astype(float)
            self._init_position_m = np.array(self.position_m, dtype=float).reshape(3).copy()
        except Exception:
            pass
        try:
            self._smoothed_joints_deg = np.array(list(ctrl.current_joint_angles), dtype=float).reshape(6).copy()
        except Exception:
            self._smoothed_joints_deg = None

        # 清空滤波/去抖/失败计数，避免继承旧状态导致“停一下又自己补一下”
        try:
            self._gyro_lpf_dps = None
            self._still_frames = 0
            self._stopped_once = False
            self._ik_fail_count = 0
            self._last_rotvec_deg = np.array([0.0, 0.0, 0.0], dtype=float)
        except Exception:
            pass

    def hold_on_release(self) -> None:
        """
        松手瞬间的“跟手停”：
        - 吸附内部目标到当前反馈（避免下一次输入时跳变）
        - 立刻下发 stop（由 controller 统一实现），避免机械臂继续走完上一帧目标导致“松手还跑一大段”
        说明：这是姿态模式专用的 stop 逻辑，不切换到 cartesian speed_mode=0 的软停路径。
        """
        try:
            self._snap_targets_to_current_fk()
        except Exception:
            pass
        try:
            if hasattr(self.controller, "_immediate_stop_all_motors"):
                self.controller._immediate_stop_all_motors()
        except Exception:
            pass
        try:
            self._still_frames = 0
            self._stopped_once = True
        except Exception:
            pass

    def process_clutch_button(self, left_status: dict, right_status: dict) -> None:
        """Handle the hold-to-reanchor clutch without sharing HOME/pause semantics."""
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
                self.hold_on_release()
                self._log("🫳 离合已松开：机械臂已锁住")
            self._clutch_pressed = False
            self._clutch_ready = False
            self._clutch_settle_frames = 0
            return

        if not bool(self._clutch_pressed):
            self._clutch_pressed = True
            self._clutch_ready = False
            self._clutch_settle_frames = 0
            self.hold_on_release()
            self._log(f"🫳 离合已按住（{side.upper()} {button.upper()}）：正在对齐，保持按住后才接管")
            return
        if bool(self._clutch_ready):
            return

        self._clutch_settle_frames += 1
        required = max(1, int(params.get("attitude_clutch_settle_frames", 8) or 8))
        if self._clutch_settle_frames < required:
            return
        try:
            self._snap_targets_to_current_fk()
            if bool(self.imu_paused) or bool(self.reset_imu_alignment(status or {})):
                self._clutch_ready = True
                self._log("🫳 离合已对齐：保持按住即可开始体感控制")
        except Exception:
            self._clutch_ready = False

    def reset_state(self) -> None:
        """退出/重进姿态模式时清空内部状态，避免继承上一次的目标导致“弹射”."""
        self.position_m = None
        self._init_position_m = None
        self._rpy_offset_rad = np.array([0.0, 0.0, 0.0], dtype=float)
        self._home_press_t = None
        self._home_long_handled = False
        self.imu_paused = False
        self._frozen_rpy_rad = None
        self._last_debug_t = 0.0
        self._ik_fail_count = 0
        self._ws_clamp_last_log_t = 0.0
        self._rpy_lpf_rad = None
        self._rpy_last_for_input_rad = None
        self._home_pressed = False
        self._home_cooldown_until = 0.0
        self._clutch_pressed = False
        self._clutch_ready = False
        self._clutch_settle_frames = 0
        self._imu_est_rpy_raw = None
        self._imu_est_last_t = None
        self._imu_est_lpf_roll_prev = None
        self._imu_est_lpf_pitch_prev = None
        self._imu_est_yaw_integrated = 0.0
        self._last_imu_source = "raw"
        self._R_align = None
        self._R_prev = None
        self._R_filtered = None
        self._R_now_for_next_frame = None
        self._target_R = None
        self._smoothed_joints_deg = None
        self._fixed_tcp_target_mm = None
        self._tcp_anchor_mm = None
        self._tcp_err_mm = None
        self._last_rotvec_deg = np.array([0.0, 0.0, 0.0], dtype=float)
        self._initial_imu_rpy = None
        self._imu_dangle_deg = None
        self._gyro_lpf_dps = None
        self._still_frames = 0
        self._stopped_once = False

    def reset_imu_alignment(self, right_status: dict) -> bool:
        """
        仅重置 IMU 姿态对齐（不改变 position_m），用于 HOME 短按“清零姿态”.
        - 使用对齐矩阵（_R_align）对齐 IMU 姿态到当前 FK 姿态
        - 自动解除暂停，初始化滤波/目标姿态/TCP锁点
        """
        ctrl = self.controller
        self.imu_paused = False
        self._frozen_rpy_rad = None
        # 先用反馈同步一次，避免“安全预位姿(未等待)覆盖 current_joint_angles”导致锁点跳变
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        try:
            # 读 IMU 绝对姿态（经 roll_offset/pitch_gain，未经 axis_remap/direction）
            imu0_raw = self._read_imu_rpy_rad_processed(right_status or {}, apply_alignment=False)
            if imu0_raw is None:
                self._log("⚠️ 姿态模式：未获取到 IMU roll/pitch/yaw（无法重置姿态）")
                self._R_align = None
                self._target_R = None
                return False
            
            # 轴重映射
            try:
                imu0_remapped = np.array([
                    float(imu0_raw[int(self.axis_remap[0])]),
                    float(imu0_raw[int(self.axis_remap[1])]),
                    float(imu0_raw[int(self.axis_remap[2])])
                ], dtype=float)
            except Exception:
                imu0_remapped = imu0_raw.copy()
            
            # 应用方向反转（左/右手柄可能需要不同符号）
            try:
                pref_side = str(self.preferred_side or "right").strip().lower()
            except Exception:
                pref_side = "right"
            rr, pp, yy = self._effective_directions(pref_side)
            imu0 = np.array([
                float(imu0_remapped[0]) * float(rr),
                float(imu0_remapped[1]) * float(pp),
                float(imu0_remapped[2]) * float(yy),
            ], dtype=float)
            
            # FK 旋转矩阵（对齐基准）- 优先用 rotation_matrix，否则用 forward_kinematics
            try:
                pose0_fk = ctrl.kinematics.get_end_effector_pose(list(ctrl.current_joint_angles))
                R_fk = np.array(pose0_fk.get("rotation_matrix", np.eye(3)), dtype=float).reshape(3, 3)
            except Exception:
                try:
                    T0 = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
                    R_fk = np.array(T0[:3, :3], dtype=float).reshape(3, 3)
                except Exception:
                    R_fk = np.eye(3, dtype=float)
            
            # 计算对齐矩阵：R_align @ R_imu0 = R_fk  => R_align = R_fk @ R_imu0^T
            R_imu0 = _euler_zyx_to_rot(float(imu0[0]), float(imu0[1]), float(imu0[2]))
            self._R_align = (R_fk @ R_imu0.T).astype(float)
            
            # 初始化滤波/目标姿态为对齐后的当前姿态
            R0_aligned = (self._R_align @ R_imu0).astype(float)
            self._R_prev = R0_aligned.copy()
            self._target_R = R_fk.copy()
            self._R_filtered = None
            self._smoothed_joints_deg = None
            # 旋转/停机去抖状态清零（避免继承上一次滤波导致“刚对齐就飘/卡”）
            self._gyro_lpf_dps = None
            self._still_frames = 0
            self._stopped_once = False
            
            # 记录初始 IMU（用于诊断累积偏差）
            self._initial_imu_rpy = imu0.copy()
            
            # 重置 TCP 锁点为当前 TCP（与定点版 realign Line 423-437 一致）
            tcp_offset_vec_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
            T_cur = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
            if T_cur is not None:
                R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
                flange_pos = np.array(T_cur[:3, 3], dtype=float).reshape(3)
                tcp_pos_mm = (flange_pos + (R_cur @ tcp_offset_vec_mm)).astype(float)
                self._fixed_tcp_target_mm = tcp_pos_mm.copy()
                self._tcp_anchor_mm = tcp_pos_mm.copy()
                self.position_m = (tcp_pos_mm / 1000.0).astype(float)
                self._init_position_m = self.position_m.copy()
            
            # 清空 IK fail 计数
            self._ik_fail_count = 0
        except Exception:
            self._R_align = None
            self._target_R = None
            return False
        return True

    # ---------------- IMU ----------------
    def _log(self, msg: str) -> None:
        try:
            if hasattr(self.controller, "_log"):
                self.controller._log(str(msg))
                return
        except Exception:
            pass
        try:
            print(str(msg))
        except Exception:
            pass

    def _slerp_rotation(self, R1: np.ndarray, R2: np.ndarray, t: float) -> np.ndarray:
        """
        SLERP（球面线性插值）：平滑旋转矩阵（与定点版完全一致）
        R1: 起始旋转矩阵 (3x3)
        R2: 目标旋转矩阵 (3x3)
        t: 插值参数 [0, 1]，0=完全R1，1=完全R2
        返回：插值后的旋转矩阵 (3x3)
        """
        try:
            R1 = np.array(R1, dtype=float).reshape(3, 3)
            R2 = np.array(R2, dtype=float).reshape(3, 3)
            t = float(np.clip(t, 0.0, 1.0))
            
            # 计算相对旋转：dR = R2 @ R1.T
            dR = (R2 @ R1.T).astype(float)
            
            # 转换为旋转向量（轴角表示）
            rotvec = _rot_to_rotvec(dR)
            angle = float(np.linalg.norm(rotvec))
            
            # 插值角度
            if angle < 1e-6:
                # 几乎没有旋转，直接返回R1
                return R1.copy()
            
            axis = (rotvec / angle).astype(float)
            angle_interp = t * angle
            
            # 罗德里格斯公式：R = I + sin(θ)*K + (1-cos(θ))*K²
            K = np.array([
                [0, -axis[2], axis[1]],
                [axis[2], 0, -axis[0]],
                [-axis[1], axis[0], 0]
            ], dtype=float)
            
            dR_interp = (np.eye(3) + 
                        np.sin(angle_interp) * K + 
                        (1 - np.cos(angle_interp)) * (K @ K)).astype(float)
            
            # 应用到R1：R_result = dR_interp @ R1
            R_result = (dR_interp @ R1).astype(float)
            return R_result
        except Exception:
            # 失败时返回R2（不滤波）
            return np.array(R2, dtype=float).reshape(3, 3)

    def _read_imu_rpy_rad_processed(self, status: dict, *, apply_alignment: bool = True) -> Optional[np.ndarray]:
        """
        读取 IMU 姿态（rad），并执行额外处理：
        - roll += roll_offset（默认 -pi/2）
        - pitch = -pitch * pitch_gain（默认 1.0，实现1:1控制）
        - 可选：叠加 _rpy_offset_rad（FK 姿态对齐偏置）
        返回顺序：[roll, pitch, yaw]（rad）
        """
        rpy_raw: Optional[np.ndarray] = None
        try:
            raw = (status or {}).get("_raw") or {}
            if isinstance(raw, dict) and ("roll" in raw) and ("pitch" in raw) and ("yaw" in raw):
                r = float(raw.get("roll", 0.0))
                p = float(raw.get("pitch", 0.0))
                y = float(raw.get("yaw", 0.0))
                rpy_raw = np.array([r, p, y], dtype=float)
                self._last_imu_source = "raw"
        except Exception:
            rpy_raw = None

        if rpy_raw is None:
            # pyjoycon / 无 roll-pitch-yaw 时：用 gyro+accel 估算
            try:
                def _vec3(x):
                    if isinstance(x, dict):
                        return float(x.get("x", 0.0)), float(x.get("y", 0.0)), float(x.get("z", 0.0))
                    if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 3:
                        return float(x[0]), float(x[1]), float(x[2])
                    return 0.0, 0.0, 0.0

                gsrc = None
                try:
                    gsrc = (status or {}).get("gyro", None)
                except Exception:
                    gsrc = None
                if gsrc is None and isinstance(raw, dict):
                    gsrc = raw.get("gyro", None)

                asrc = None
                try:
                    asrc = (status or {}).get("accel", None)
                except Exception:
                    asrc = None
                if asrc is None and isinstance(raw, dict):
                    asrc = raw.get("accel", None)

                gx, gy, gz = _vec3(gsrc)
                ax, ay, az = _vec3(asrc)

                # gyro 单位判断：raw / dps / rad/s
                try:
                    raw_thr = float(self.controller.params.get("attitude_gyro_raw_threshold", 300.0) or 300.0)
                except Exception:
                    raw_thr = 300.0
                try:
                    raw_to_dps = float(self.controller.params.get("attitude_gyro_raw_to_dps", 0.06103) or 0.06103)
                except Exception:
                    raw_to_dps = 0.06103
                m = float(max(abs(gx), abs(gy), abs(gz)))
                if np.isfinite(m) and m > raw_thr:
                    gx_rs = (gx * raw_to_dps) * (np.pi / 180.0)
                    gy_rs = (gy * raw_to_dps) * (np.pi / 180.0)
                    gz_rs = (gz * raw_to_dps) * (np.pi / 180.0)
                elif np.isfinite(m) and m > 20.0:
                    gx_rs = gx * (np.pi / 180.0)
                    gy_rs = gy * (np.pi / 180.0)
                    gz_rs = gz * (np.pi / 180.0)
                else:
                    gx_rs, gy_rs, gz_rs = float(gx), float(gy), float(gz)

                # accel 单位判断：raw / g
                try:
                    accel_raw_to_g = float(self.controller.params.get("attitude_accel_raw_to_g", (4.0 / 0x4000)) or (4.0 / 0x4000))
                except Exception:
                    accel_raw_to_g = (4.0 / 0x4000)
                am = float(max(abs(ax), abs(ay), abs(az)))
                if np.isfinite(am) and am > 20.0:
                    ax_g = ax * accel_raw_to_g
                    ay_g = ay * accel_raw_to_g
                    az_g = az * accel_raw_to_g
                else:
                    ax_g, ay_g, az_g = float(ax), float(ay), float(az)

                now = time.time()
                if self._imu_est_last_t is None:
                    dt = 0.01
                else:
                    dt = float(now - float(self._imu_est_last_t))
                dt = float(min(0.05, max(0.005, dt)))
                self._imu_est_last_t = now

                # 加速度计数据处理（与盒子版一致：*pi）
                ax2 = ax_g * np.pi
                ay2 = ay_g * np.pi
                az2 = az_g * np.pi

                roll_acc = float(np.arctan2(ay2, -az2))
                pitch_acc = float(np.arctan2(ax2, np.sqrt(ay2 * ay2 + az2 * az2)))

                roll_gyro = -float(gx_rs) * dt
                pitch_gyro = float(gy_rs) * dt

                try:
                    alpha = float(self.controller.params.get("attitude_imu_comp_alpha", 0.55) or 0.55)
                except Exception:
                    alpha = 0.55
                alpha = float(min(1.0, max(0.0, alpha)))

                roll = alpha * roll_gyro + (1.0 - alpha) * roll_acc
                pitch = alpha * pitch_gyro + (1.0 - alpha) * pitch_acc

                try:
                    lpf_alpha = float(self.controller.params.get("attitude_imu_lpf_alpha", 0.08) or 0.08)
                except Exception:
                    lpf_alpha = 0.08
                lpf_alpha = float(min(1.0, max(0.0, lpf_alpha)))
                if self._imu_est_lpf_roll_prev is None:
                    self._imu_est_lpf_roll_prev = float(roll)
                if self._imu_est_lpf_pitch_prev is None:
                    self._imu_est_lpf_pitch_prev = float(pitch)
                roll = lpf_alpha * float(roll) + (1.0 - lpf_alpha) * float(self._imu_est_lpf_roll_prev)
                pitch = lpf_alpha * float(pitch) + (1.0 - lpf_alpha) * float(self._imu_est_lpf_pitch_prev)
                self._imu_est_lpf_roll_prev = float(roll)
                self._imu_est_lpf_pitch_prev = float(pitch)

                self._imu_est_yaw_integrated = float(self._imu_est_yaw_integrated) + float(gz_rs) * dt
                yaw = -float(self._imu_est_yaw_integrated)
                yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))

                rpy_raw = np.array([_wrap_rad(roll), _wrap_rad(pitch), _wrap_rad(yaw)], dtype=float)
                self._imu_est_rpy_raw = rpy_raw.copy()
                self._last_imu_source = "est"
            except Exception:
                rpy_raw = None

        if rpy_raw is None:
            return None

        # roll_offset（deg）-> rad
        try:
            roll_offset_deg = float(self.controller.params.get("attitude_roll_offset_deg", -90.0) or -90.0)
        except Exception:
            roll_offset_deg = -90.0
        roll = float(rpy_raw[0]) + float(np.deg2rad(roll_offset_deg))

        try:
            pitch_gain = float(self.controller.params.get("attitude_pitch_gain", 1.0) or 1.0)
        except Exception:
            pitch_gain = 1.0
        pitch = -float(rpy_raw[1]) * float(pitch_gain)
        yaw = float(rpy_raw[2])

        # 对齐偏置（FK 姿态对齐）
        if bool(apply_alignment):
            try:
                roll += float(self._rpy_offset_rad[0])
                pitch += float(self._rpy_offset_rad[1])
                yaw += float(self._rpy_offset_rad[2])
            except Exception:
                pass

        return np.array([_wrap_rad(roll), _wrap_rad(pitch), _wrap_rad(yaw)], dtype=float)

    def _read_gyro_rad_s(self, status: dict) -> Tuple[float, float, float]:
        gx, gy, gz = _read_gyro_from_status(status or {})
        return _convert_gyro_to_rad_s(self.controller, float(gx), float(gy), float(gz))

    def _should_filter_rpy(self) -> bool:
        try:
            if str(getattr(self, "_last_imu_source", "raw")) == "est":
                return True
            return bool(self.controller.params.get("attitude_filter_raw_rpy", False))
        except Exception:
            return False

    def _filter_rpy(self, rpy_rad: np.ndarray) -> np.ndarray:
        """
        姿态抖动抑制（对 roll/pitch/yaw 三轴都生效）：
        - EMA 低通：rpy = prev + alpha * wrap(cur - prev)
        - 死区：小于 deadband 的变化视为 0（避免静止噪声导致 IK 下发）
        - 单帧限幅：限制每轴每帧最大变化（进一步抑制尖峰）
        参数（controller.params）：
        - attitude_rpy_lpf_alpha: 默认 0.22（越小越稳、越大越灵敏）
        - attitude_rpy_deadband_deg: 默认 0.25（度）
        - attitude_max_step_deg: 复用已有默认 4.0（度）
        """
        try:
            alpha = float(self.controller.params.get("attitude_rpy_lpf_alpha", 0.22) or 0.22)
        except Exception:
            alpha = 0.22
        if (not np.isfinite(alpha)) or alpha < 0.0:
            alpha = 0.0
        if alpha > 1.0:
            alpha = 1.0

        try:
            deadband_deg = float(self.controller.params.get("attitude_rpy_deadband_deg", 0.25) or 0.25)
        except Exception:
            deadband_deg = 0.25
        deadband_rad = float(np.deg2rad(max(0.0, deadband_deg)))

        try:
            max_step_deg = float(self.controller.params.get("attitude_max_step_deg", 4.0) or 4.0)
        except Exception:
            max_step_deg = 4.0
        max_step_rad = float(np.deg2rad(max(0.1, max_step_deg)))

        cur = np.array([float(rpy_rad[0]), float(rpy_rad[1]), float(rpy_rad[2])], dtype=float)
        if self._rpy_lpf_rad is None or (not np.all(np.isfinite(self._rpy_lpf_rad))):
            self._rpy_lpf_rad = cur.copy()
            return cur

        prev = np.array(self._rpy_lpf_rad, dtype=float).reshape(3)
        out = prev.copy()
        for k in range(3):
            d = _wrap_rad(float(cur[k]) - float(prev[k]))
            # 死区
            if abs(d) < deadband_rad:
                d = 0.0
            # 单帧限幅
            if d > max_step_rad:
                d = max_step_rad
            elif d < -max_step_rad:
                d = -max_step_rad
            out[k] = _wrap_rad(float(prev[k]) + float(alpha) * float(d))

        self._rpy_lpf_rad = out.copy()
        return out

    def on_enable(self, status: dict) -> None:
        """
        启用姿态模式时调用：
        - position 初始化为当前 FK 末端位置（mm -> m）
        - 把“当前 IMU 姿态（经 roll_offset/pitch_gain 处理）”对齐到当前 FK 姿态（yaw,pitch,roll）
        """
        ctrl = self.controller
        # 先用反馈同步一次，避免“安全预位姿(未等待)覆盖 current_joint_angles”导致启用瞬间目标跳变/大漂移
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass
        # 位置：以 TCP 点为基准初始化（复用基础笛卡尔固定 TCP 的定义：FK(flange)+R*tcp_offset）
        # 注意：TCP 偏移固定为 Z=114.25mm（见 JoyConArmController._CARTESIAN_TCP_OFFSET_XYZ_MM）。
        try:
            tcp_offset_vec_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
        except Exception:
            tcp_offset_vec_mm = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)
        T_cur = None
        try:
            if getattr(ctrl, "kinematics", None) is not None and getattr(ctrl, "current_joint_angles", None) is not None:
                T_cur = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
        except Exception:
            T_cur = None
        if T_cur is not None:
            try:
                R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
                flange_pos = np.array(T_cur[:3, 3], dtype=float).reshape(3)
                tcp_pos_mm = (flange_pos + (R_cur @ tcp_offset_vec_mm)).astype(float)
                self.position_m = (tcp_pos_mm / 1000.0).astype(float)
                self._fixed_tcp_target_mm = np.array(tcp_pos_mm, dtype=float).reshape(3).copy()
                self._tcp_anchor_mm = np.array(tcp_pos_mm, dtype=float).reshape(3).copy()
            except Exception:
                self.position_m = (np.array(ctrl.current_position, dtype=float).reshape(3) / 1000.0).astype(float)
        else:
            # 兜底：使用 controller.current_position（不再做额外 tcp 偏移叠加，避免把软限位参数误当成 tcp_offset）
            try:
                self.position_m = (np.array(ctrl.current_position, dtype=float).reshape(3) / 1000.0).astype(float)
            except Exception:
                self.position_m = np.array([0.0, 0.0, 0.0], dtype=float)
        self._init_position_m = self.position_m.copy()
        try:
            if self._fixed_tcp_target_mm is None:
                self._fixed_tcp_target_mm = (np.array(self.position_m, dtype=float).reshape(3) * 1000.0).astype(float)
        except Exception:
            self._fixed_tcp_target_mm = None

        # 初始化增量姿态目标为当前 FK 姿态（与 HOME 重置一致）
        try:
            ypr_deg = np.array(ctrl.current_orientation, dtype=float).reshape(3)
            yaw0 = float(np.deg2rad(ypr_deg[0]))
            pitch0 = float(np.deg2rad(ypr_deg[1]))
            roll0 = float(np.deg2rad(ypr_deg[2]))
            self._target_R = _euler_zyx_to_rot(roll0, pitch0, yaw0).astype(float)
        except Exception:
            self._target_R = None
        self._smoothed_joints_deg = None

        # “清零/对齐 IMU”（不做陀螺偏置重校准，只做姿态对齐）
        ok = self.reset_imu_alignment(status or {})
        if not ok:
            self._log("⚠️ 姿态模式：IMU姿态对齐失败（仍可使用摇杆平移）")
        else:
            self._log("🧭 IMU已清零/对齐（HOME短按=清零姿态，长按=回安全位+清零姿态）")

    def toggle_imu_pause(self, status: dict) -> None:
        """X键：切换 IMU 暂停/恢复（仅姿态模式）。"""
        self.imu_paused = (not bool(self.imu_paused))
        if self.imu_paused:
            # 关键：暂停瞬间把内部目标吸附到当前 FK，避免继续追“上一帧的目标姿态/关节平滑状态”
            # 否则会表现为暂停后仍在补偿乱动/与平移抢控制。
            try:
                self._snap_targets_to_current_fk()
            except Exception:
                pass
            # 暂停时做一次软性“清场”：立刻停一下，避免残余追踪/惯性继续走
            try:
                if hasattr(self.controller, "_immediate_stop_all_motors"):
                    self.controller._immediate_stop_all_motors()
            except Exception:
                pass
            # 冻结当前姿态
            rpy = self._read_imu_rpy_rad_processed(status or {})
            if rpy is not None:
                self._frozen_rpy_rad = np.array([float(rpy[0]), float(rpy[1]), float(rpy[2])], dtype=float)
            if self._frozen_rpy_rad is None:
                # 兜底：用 FK 姿态
                try:
                    ypr_deg = np.array(self.controller.current_orientation, dtype=float).reshape(3)
                    self._frozen_rpy_rad = np.array(
                        [np.deg2rad(float(ypr_deg[2])), np.deg2rad(float(ypr_deg[1])), np.deg2rad(float(ypr_deg[0]))],
                        dtype=float,
                    )
                except Exception:
                    self._frozen_rpy_rad = np.array([0.0, 0.0, 0.0], dtype=float)
            self._log("⏸️ IMU已暂停：摇晃手柄不会影响机械臂（摇杆平移仍可用）")
        else:
            # 恢复时清空陀螺相关滤波/去抖，避免恢复瞬间 dt/滤波状态继承导致突发微动
            try:
                self._gyro_lpf_dps = None
                self._still_frames = 0
                self._stopped_once = False
                self._last_rotvec_deg = np.array([0.0, 0.0, 0.0], dtype=float)
                self._imu_est_last_t = None
            except Exception:
                pass
            self._log("▶️ IMU已恢复：手柄姿态将继续影响末端姿态/方向")

    def _fk_rpy_rad(self) -> np.ndarray:
        """用 FK 姿态兜底（controller.current_orientation 是 [yaw,pitch,roll] deg）。"""
        try:
            ypr_deg = np.array(self.controller.current_orientation, dtype=float).reshape(3)
            return np.array(
                [np.deg2rad(float(ypr_deg[2])), np.deg2rad(float(ypr_deg[1])), np.deg2rad(float(ypr_deg[0]))],
                dtype=float,
            )
        except Exception:
            return np.array([0.0, 0.0, 0.0], dtype=float)

    def calibrate_gyro_bias(self, *, seconds: float = 1.0) -> bool:
        """
        输出详细“校准信息”（对齐参考项目的可观测性）。
        说明：hidapi reader 在 connect() 时已做过 gyro_offset 校准并内置应用；
        这里不重复修改底层 offset，只做输出与健康检查。
        """
        seconds = float(seconds)
        if not np.isfinite(seconds) or seconds <= 0.0:
            seconds = 1.0

        try:
            rs = self.controller.joycon.get_right_status()
        except Exception:
            rs = None

        if not rs:
            self._log("⚠️ IMU校准：未读取到右手柄状态")
            return False

        imu = self._read_imu_rpy_rad_processed(rs)
        raw = (rs or {}).get("_raw") or {}
        go = None
        try:
            if isinstance(raw, dict) and ("gyro_offset" in raw):
                go = raw.get("gyro_offset")
        except Exception:
            go = None

        try:
            gain = float(self.controller.params.get("attitude_rotation_gain", 1.0) or 1.0)
        except Exception:
            gain = 0.5
        try:
            pitch_gain = float(self.controller.params.get("attitude_pitch_gain", 1.0) or 1.0)
        except Exception:
            pitch_gain = 1.0
        try:
            roll_off_deg = float(self.controller.params.get("attitude_roll_offset_deg", -90.0) or -90.0)
        except Exception:
            roll_off_deg = -90.0

        self._log(
            f"🧭 IMU校准信息：src={'hidapi' if isinstance(raw, dict) and ('roll' in raw) else 'unknown'} | "
            f"roll_offset={roll_off_deg:+.1f}deg pitch_gain={pitch_gain:.2f} rot_gain={gain:.2f}"
        )
        if go is not None:
            try:
                a = np.array(go, dtype=float).reshape(3)
                self._log(f"🧭 IMU gyro_offset(rad/s)={a.tolist()}")
            except Exception:
                self._log(f"🧭 IMU gyro_offset={go}")
        if imu is not None:
            self._log(
                f"🧭 IMU rpy(deg)=({np.degrees(imu[0]):+.1f},{np.degrees(imu[1]):+.1f},{np.degrees(imu[2]):+.1f}) "
                f"rpy_offset(deg)=({np.degrees(self._rpy_offset_rad[0]):+.1f},{np.degrees(self._rpy_offset_rad[1]):+.1f},{np.degrees(self._rpy_offset_rad[2]):+.1f})"
            )
        return True

    def _select_active(self, left_status: dict, right_status: dict) -> Tuple[str, dict]:
        """
        姿态模式支持单手柄：
        - 优先右手柄（有 HOME/A/B/Y/右摇杆）
        - 若右不存在，则用左手柄（capture 作为 HOME 等效、左摇杆+L/ZL 平移）
        """
        # 双臂姿态模式：允许固定侧
        try:
            pref = str(self.preferred_side or "").strip().lower()
            if pref in ("left", "right"):
                st = left_status if pref == "left" else right_status
                try:
                    if bool((st or {}).get("_present", True)):
                        return pref, st
                except Exception:
                    return pref, st
        except Exception:
            pass

        # 单臂姿态模式：优先右手柄
        try:
            if bool((right_status or {}).get("_present", True)):
                return "right", right_status
        except Exception:
            pass
        return "left", left_status

    # ---------------- HOME short/long ----------------
    def process_home_button(self, left_status: dict, right_status: dict) -> None:
        # 关键修复：同时探测两侧按键，避免 preferred_side 变化/换绑期间把 HOME/CAPTURE 忽略掉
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
            if pressed_r:
                side, st, pressed = "right", (right_status or {}), True
            elif pressed_l:
                side, st, pressed = "left", (left_status or {}), True
            else:
                side, st = self._select_active(left_status, right_status)
                try:
                    btn = st.get("buttons") or {}
                    pressed = bool(btn.get("home", False)) if side == "right" else bool(btn.get("capture", False))
                except Exception:
                    pressed = False

        now = time.time()
        # 记录“姿态模式 HOME 事件”时间戳（仅在按住/释放阶段更新）：
        # - 用于 GUI 的全局空格急停过滤器识别 HOME->Space 的第三方映射误触发
        try:
            if pressed or (self._home_press_t is not None):
                setattr(self.controller, "_last_att_home_event_t", float(now))
        except Exception:
            pass

        # HOME 按住锁定控制：长按期间不允许 IMU/摇杆继续下发
        try:
            self._home_pressed = bool(pressed)
        except Exception:
            self._home_pressed = False

        if pressed and self._home_press_t is None:
            self._home_press_t = now
            self._home_long_handled = False
            return

        if pressed and self._home_press_t is not None and (not self._home_long_handled):
            if (now - float(self._home_press_t)) >= 1.0:
                self._home_long_handled = True
                # 长按(1s)：机械臂回安全位姿 + IMU清零
                # 关键修复：后台线程执行，避免阻塞双臂另一只控制器
                def _do_long_action():
                    try:
                        self.controller.move_to_joycon_start_pose(force=True, wait=True)
                    except Exception:
                        pass
                    try:
                        self.on_enable(st)
                    except Exception:
                        pass
                    try:
                        cd = float(getattr(self.controller, "params", {}).get("attitude_home_cooldown_s", 0.35) or 0.35)
                    except Exception:
                        cd = 0.35
                    try:
                        self._home_cooldown_until = float(time.time()) + float(max(0.0, cd))
                    except Exception:
                        pass

                try:
                    threading.Thread(target=_do_long_action, daemon=True).start()
                except Exception:
                    pass
            return

        if (not pressed) and (self._home_press_t is not None):
            dur = now - float(self._home_press_t)
            self._home_press_t = None
            if (dur < 1.0) and (not self._home_long_handled):
                # 短按：仅重置 IMU 姿态对齐（不重置 position_m，不移动机械臂）
                try:
                    ok = self.reset_imu_alignment(st)
                    if ok:
                        # 对外语义：短按=IMU清零（以当前姿态为 0 点，且保持 TCP 不跳变）
                        self._log("🧭 IMU已清零（短按HOME/⭕️）")
                except Exception:
                    pass
                # 短按后也给一个短 cooldown（主要覆盖释放瞬间手抖）
                try:
                    cd = float(getattr(self.controller, "params", {}).get("attitude_home_cooldown_s", 0.25) or 0.25)
                except Exception:
                    cd = 0.25
                self._home_cooldown_until = float(now) + float(max(0.0, cd))
            self._home_long_handled = False

    # ---------------- main loop ----------------
    def has_input(self, left_status: dict, right_status: dict) -> bool:
        # HOME 键按住或 cooldown 期间：冻结姿态模式输入，避免抢控制
        try:
            if bool(self._home_pressed):
                return False
            if float(time.time()) < float(getattr(self, "_home_cooldown_until", 0.0) or 0.0):
                return False
        except Exception:
            pass
        if (not bool(self._clutch_pressed)) or (not bool(self._clutch_ready)):
            return False
        # 参考实现：stick/按键/IMU 任意有变化都认为有输入
        side, st = self._select_active(left_status, right_status)
        # 关键：如果本帧手柄状态无效（_present=False，通常是读数丢帧/未连接），
        # 则绝对不要把它当作输入源；否则会出现“断续帧触发 hold/snap -> 轨迹被改写”的抢控制感。
        try:
            if not bool((st or {}).get("_present", True)):
                return False
        except Exception:
            pass
        # 关键修复：姿态模式的“摇杆输入判定”必须与基础笛卡尔一致。
        # - 基础笛卡尔使用 JoyConArmController._map_stick_unit()（应用 stick_deadzone=700 + 非线性曲线）
        # - 旧实现用 0.12 的归一化阈值，和 _map_stick_unit 的 deadzone(700原始值≈0.34) 不一致，
        #   会导致“has_input=True 但 step 里 ux/uy=0”的门控抖动，表现为路径偏、偶发横跳。
        try:
            stick = st.get("analog_stick") or {}
            ctrl = self.controller
            if hasattr(ctrl, "_map_stick_unit"):
                ux = float(ctrl._map_stick_unit(int(stick.get("vertical", 2048))))
                uy = -float(ctrl._map_stick_unit(int(stick.get("horizontal", 2048))))
                if abs(ux) > 1e-9 or abs(uy) > 1e-9:
                    return True
        except Exception:
            pass
        try:
            rb = st.get("buttons") or {}
            if side == "right":
                if bool(rb.get("r", False)) or bool(rb.get("zr", False)) or bool(rb.get("right_stick", False)):
                    return True
            else:
                if bool(rb.get("l", False)) or bool(rb.get("zl", False)) or bool(rb.get("left_stick", False)):
                    return True
        except Exception:
            pass
        # IMU：判断“是否有有效旋转输入”
        # 关键：用 dps 域的 deadband/max_dps（不破坏大动作 1:1），再转成本帧增量，避免噪声触发频繁启停。
        # 注意：IMU 暂停只影响旋转输入；平移仍可用（上面已判定摇杆/按键）。
        try:
            if bool(self.imu_paused):
                return False
        except Exception:
            pass
        try:
            ctrl = self.controller
            try:
                hz = float(getattr(ctrl, "params", {}).get("control_hz", 50.0) or 50.0)
            except Exception:
                hz = 50.0
            hz = 50.0 if (not np.isfinite(hz) or hz <= 1.0) else hz
            dt = float(1.0 / float(hz))

            gx_rs, gy_rs, gz_rs = self._read_gyro_rad_s(st)
            try:
                pitch_gain = float(getattr(ctrl, "params", {}).get("attitude_pitch_gain", 1.0) or 1.0)
            except Exception:
                pitch_gain = 1.0
            # roll=-gx, pitch=+gy, yaw=-gz -> dps
            gyro_dps = np.degrees(np.array([-float(gx_rs), float(gy_rs), -float(gz_rs)], dtype=float).reshape(3)).astype(float)
            gyro_dps[1] = float(gyro_dps[1]) * float(pitch_gain)

            try:
                deadband_dps = float(getattr(ctrl, "params", {}).get("attitude_gyro_deadband_dps", 0.6) or 0.6)
            except Exception:
                deadband_dps = 0.6
            try:
                max_dps = float(getattr(ctrl, "params", {}).get("attitude_gyro_max_dps", 220.0) or 220.0)
            except Exception:
                max_dps = 220.0
            deadband_dps = float(max(0.0, deadband_dps))
            max_dps = float(max(1.0, max_dps))
            gyro_dps = np.clip(gyro_dps, -max_dps, max_dps).astype(float)
            if deadband_dps > 0.0:
                gyro_dps = np.where(np.abs(gyro_dps) < deadband_dps, 0.0, gyro_dps).astype(float)

            drot_deg = gyro_dps * float(dt)
            # 姿态模式总体增益（保持原语义：attitude_rotation_gain 作用在最终增量上）
            try:
                self.rotation_gain = float(getattr(ctrl, "params", {}).get("attitude_rotation_gain", self.rotation_gain) or self.rotation_gain)
            except Exception:
                pass
            drot_deg = (float(self.rotation_gain) * drot_deg).astype(float)
            # 单帧最大增量（姿态模式独立参数，避免误用 cartesian_max_angular_speed 导致卡顿）
            try:
                max_step_deg = float(getattr(ctrl, "params", {}).get("attitude_max_step_deg", 4.0) or 4.0)
            except Exception:
                max_step_deg = 4.0
            max_step_deg = float(max(0.05, max_step_deg))
            drot_deg = np.clip(drot_deg, -max_step_deg, max_step_deg).astype(float)
            drot_raw = np.deg2rad(drot_deg).astype(float)
            rr, pp, yy = self._effective_directions(side)
            try:
                drot_remap = np.array(
                    [
                        float(drot_raw[int(self.axis_remap[0])]) * float(rr),
                        float(drot_raw[int(self.axis_remap[1])]) * float(pp),
                        float(drot_raw[int(self.axis_remap[2])]) * float(yy),
                    ],
                    dtype=float,
                ).reshape(3)
            except Exception:
                drot_remap = drot_raw.copy()

            drot_mag_deg = float(np.linalg.norm(np.degrees(drot_remap)))
            try:
                md = float(getattr(ctrl, "params", {}).get("attitude_motion_deadzone_deg", self.motion_deadzone_deg) or self.motion_deadzone_deg)
            except Exception:
                md = float(self.motion_deadzone_deg)
            md = float(max(0.0, md))
            self.motion_deadzone_deg = md
            if np.isfinite(drot_mag_deg) and drot_mag_deg >= float(md):
                return True
        except Exception:
            pass
        return False

    def step(self, left_status: dict, right_status: dict) -> None:
        ctrl = self.controller
        if not ctrl.kinematics:
            return
        if (not bool(self._clutch_pressed)) or (not bool(self._clutch_ready)):
            return
        # 与“笛卡尔定点版”一致：优先用反馈同步当前关节角，减少指令状态漂移导致的 IK 微抖
        try:
            if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                ctrl._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass
        # HOME 键按住或 cooldown 期间：冻结姿态模式控制（不更新 position_m、不下发 IK）
        try:
            if bool(self._home_pressed):
                return
            if float(time.time()) < float(getattr(self, "_home_cooldown_until", 0.0) or 0.0):
                return
        except Exception:
            pass

        # 选择当前手柄（双臂模式可固定左右）
        side, st = self._select_active(left_status, right_status)
        rr, pp, yy = self._effective_directions(side)
        # 关键：本帧手柄状态无效时，直接跳过，避免用“空状态/脏状态”改写内部目标（TCP锚点/目标姿态等）。
        try:
            if not bool((st or {}).get("_present", True)):
                return
        except Exception:
            pass
        imu_dangle_deg: Optional[float] = None

        # 【定点版 step Line 496-575：每帧读 IMU + 对齐 + SLERP 滤波】
        # 仅用于诊断/静止角度统计；控制核心是 gyro 增量。
        # 注意：当 X 暂停 IMU 时，不应因为读不到 IMU 绝对姿态而影响平移控制。
        if (not bool(self.imu_paused)):
            try:
                # 读 IMU 绝对姿态（经 roll_offset/pitch_gain，未经 axis_remap/direction）
                imu_raw = self._read_imu_rpy_rad_processed(st, apply_alignment=False)
                if imu_raw is not None and (self._R_align is not None):
                    # 轴重映射
                    try:
                        imu_remapped = np.array([
                            float(imu_raw[int(self.axis_remap[0])]),
                            float(imu_raw[int(self.axis_remap[1])]),
                            float(imu_raw[int(self.axis_remap[2])])
                        ], dtype=float)
                    except Exception:
                        imu_remapped = imu_raw.copy()

                    # 应用方向反转（左/右手柄可能需要不同符号）
                    imu = np.array([
                        float(imu_remapped[0]) * float(rr),
                        float(imu_remapped[1]) * float(pp),
                        float(imu_remapped[2]) * float(yy),
                    ], dtype=float)

                    # 用旋转矩阵对齐：R_aligned = R_align @ R_imu
                    R_imu = _euler_zyx_to_rot(float(imu[0]), float(imu[1]), float(imu[2]))
                    R_raw = (self._R_align @ R_imu).astype(float)

                    # SLERP滤波：平滑IMU噪声
                    if self._R_filtered is None:
                        R_now = R_raw.copy()
                        self._R_filtered = R_raw.copy()
                    else:
                        R_now = self._slerp_rotation(self._R_filtered, R_raw, self.filter_alpha)
                        self._R_filtered = R_now.copy()

                    self._R_now_for_next_frame = R_now

                    # 本帧 IMU 绝对姿态变化角（用于静止检测/日志），单位：deg
                    try:
                        if self._R_prev is not None:
                            dR_imu = (np.array(R_now, dtype=float).reshape(3, 3) @ np.array(self._R_prev, dtype=float).reshape(3, 3).T).astype(float)
                            rv = _rot_to_rotvec(dR_imu)
                            imu_dangle_deg = float(np.degrees(float(np.linalg.norm(rv))))
                            self._imu_dangle_deg = imu_dangle_deg
                    except Exception:
                        pass

                    # 更新 prev（用于下一帧的 dangle 统计；不影响控制）
                    self._R_prev = R_now.copy()
            except Exception:
                pass

        # 初始化目标姿态（防止第一次 step 时 None）
        if self._target_R is None or (not np.all(np.isfinite(np.array(self._target_R, dtype=float).reshape(3, 3)))):
            try:
                self.on_enable(st)
            except Exception:
                pass

        # 初始化 position（防止第一次 step 时 None 导致“不动”）
        if self.position_m is None:
            try:
                self.on_enable(st)
            except Exception:
                pass
            if self.position_m is None:
                return

        # dt：固定控制频率（与定点版一致），避免帧率波动导致“速度忽快忽慢”
        try:
            hz = float(getattr(ctrl, "params", {}).get("control_hz", 50.0) or 50.0)
        except Exception:
            hz = 50.0
        hz = 50.0 if (not np.isfinite(hz) or hz <= 1.0) else hz
        dt = float(1.0 / float(hz))

        # 速度倍率（与基础控制一致）
        try:
            speed_mult = float(ctrl._get_current_speed_multiplier())
        except Exception:
            speed_mult = 1.0

        # === 基础笛卡尔同款：每帧用“当前FK的真实TCP”作为基准点 ===
        # 这样不会出现“偏了又拉回旧锁点”的补偿感；纯旋转时目标点≈当前点。
        tcp_offset = None
        T_cur = None
        R_cur = None
        flange_pos = None
        tcp_cur = None
        try:
            tcp_offset = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
        except Exception:
            tcp_offset = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)
        try:
            T_cur = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
            if T_cur is None:
                return
            R_cur = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
            flange_pos = np.array(T_cur[:3, 3], dtype=float).reshape(3)
            tcp_cur = (flange_pos + (R_cur @ tcp_offset)).astype(float)
        except Exception:
            return

        # 平移：按世界坐标系解释（用户要求：R/ZR 必须垂直上下，不随末端朝向倾斜）
        # 注意：这里得到世界系下的增量 [dx,dy,dz]（单位：mm），直接累计到 target_tcp
        dx = dy = dz = 0.0
        try:
            stick = (st.get("analog_stick") or {}) if isinstance(st, dict) else {}
            btn = (st.get("buttons") or {}) if isinstance(st, dict) else {}
            if hasattr(ctrl, "_map_stick_unit"):
                ux = float(ctrl._map_stick_unit(int(stick.get("vertical", 2048))))
                uy = -float(ctrl._map_stick_unit(int(stick.get("horizontal", 2048))))
            else:
                ux = (float(stick.get("vertical", 2048)) - 2048.0) / 2048.0
                uy = -(float(stick.get("horizontal", 2048)) - 2048.0) / 2048.0
            # 关键修复：这里不再额外套一层 attitude_translation_stick_deadzone。
            # 原因：基础笛卡尔只有一套死区（stick_deadzone=700 + _map_stick_unit），
            # 额外阈值会造成与 has_input 判定不一致，引发“门控抖动/路径偏”。

            # 姿态模式平移速度：独立参数（不受基础“速度倍率/笛卡尔max_speed”影响）
            try:
                v = float(getattr(ctrl, "params", {}).get("attitude_position_speed_mm_s", 200.0) or 200.0)
            except Exception:
                v = 200.0

            dx = float(ux) * float(v) * float(dt)
            dy = float(uy) * float(v) * float(dt)

            up_key = "r" if side == "right" else "l"
            dn_key = "zr" if side == "right" else "zl"
            dn_stick_key = "right_stick" if side == "right" else "left_stick"
            if bool(btn.get(up_key, False)):
                dz = float(v) * float(dt)
            elif bool(btn.get(dn_key, False)) or bool(btn.get(dn_stick_key, False)):
                dz = -float(v) * float(dt)
        except Exception:
            dx = dy = dz = 0.0

        # ==========================
        # 关键修复：IMU 暂停时，平移完全复用“基础笛卡尔”的世界坐标系平移链路
        # - 直接走 controller._execute_cartesian_increment(dx,dy,dz,0,0,0)
        # - 这样 IK/选解/限位/下发逻辑与基础笛卡尔一致，不会被姿态模式的锚点/自愈重置/吸附改写影响
        # ==========================
        try:
            if bool(self.imu_paused) and float(np.linalg.norm(np.array([dx, dy, dz], dtype=float))) > 1e-9:
                if hasattr(ctrl, "_execute_cartesian_increment"):
                    ctrl._execute_cartesian_increment(float(dx), float(dy), float(dz), 0.0, 0.0, 0.0)
                # 平移已由基础笛卡尔完成，本帧不再走姿态模式内部的 TCP 锚点/IK 链路
                return
        except Exception:
            pass

        # 目标姿态：使用 gyro×dt 的“增量旋转”累积到 _target_R
        # - IMU暂停时冻结姿态：不更新 _target_R
        rot_active = False
        trans_active = float(np.linalg.norm(np.array([dx, dy, dz], dtype=float))) > 1e-9
        R_candidate: Optional[np.ndarray] = None
        try:
            # IMU 暂停：强制本帧旋转增量为 0（平移仍可用）
            if bool(self.imu_paused):
                self._last_rotvec_deg = np.array([0.0, 0.0, 0.0], dtype=float)
            elif (self._target_R is not None):
                gx_rs, gy_rs, gz_rs = self._read_gyro_rad_s(st)

                # 与姿态模式参数一致：pitch_gain 作用在俯仰灵敏度（默认1.0实现1:1控制）
                try:
                    pitch_gain = float(self.controller.params.get("attitude_pitch_gain", 1.0) or 1.0)
                except Exception:
                    pitch_gain = 1.0
                
                # gyro -> dps（先做抖动抑制，再积分成每帧增量；不改变大动作比例）
                # 与定点版一致：roll=-gx, pitch=+gy, yaw=-gz
                gyro_dps = np.degrees(np.array([-float(gx_rs), float(gy_rs), -float(gz_rs)], dtype=float).reshape(3)).astype(float)
                gyro_dps[1] = float(gyro_dps[1]) * float(pitch_gain)

                # 不使用连续滤波（默认关闭）。如确需启用，可把 attitude_gyro_lpf_alpha 配置为 <1.0
                try:
                    gyro_lpf_alpha = float(getattr(ctrl, "params", {}).get("attitude_gyro_lpf_alpha", 1.0) or 1.0)
                except Exception:
                    gyro_lpf_alpha = 1.0
                gyro_lpf_alpha = float(max(0.0, min(1.0, gyro_lpf_alpha)))
                if gyro_lpf_alpha >= 0.999:
                    # 关闭低通
                    self._gyro_lpf_dps = None
                else:
                    gyro_lpf_alpha = float(max(0.05, gyro_lpf_alpha))
                    if self._gyro_lpf_dps is None:
                        self._gyro_lpf_dps = np.array(gyro_dps, dtype=float).reshape(3).copy()
                    else:
                        self._gyro_lpf_dps = (gyro_lpf_alpha * np.array(gyro_dps, dtype=float).reshape(3) + (1.0 - gyro_lpf_alpha) * np.array(self._gyro_lpf_dps, dtype=float).reshape(3)).astype(float)
                    gyro_dps = np.array(self._gyro_lpf_dps, dtype=float).reshape(3).copy()

                # dps 域 deadband / max（controller.params 里已有该参数）
                try:
                    deadband_dps = float(getattr(ctrl, "params", {}).get("attitude_gyro_deadband_dps", 0.6) or 0.6)
                except Exception:
                    deadband_dps = 0.6
                try:
                    max_dps = float(getattr(ctrl, "params", {}).get("attitude_gyro_max_dps", 220.0) or 220.0)
                except Exception:
                    max_dps = 220.0
                deadband_dps = float(max(0.0, deadband_dps))
                max_dps = float(max(1.0, max_dps))
                gyro_dps = np.clip(gyro_dps, -max_dps, max_dps).astype(float)
                # 低频微动抑制：只做阈值过滤（用户要求）
                if deadband_dps > 0.0:
                    gyro_dps = np.where(np.abs(gyro_dps) < deadband_dps, 0.0, gyro_dps).astype(float)

                # 每帧增量（deg）
                drot_deg_pre = (gyro_dps * float(dt)).astype(float)
                # 进一步过滤“零点几度/帧”的微小抖动（不做连续滤波，只按阈值砍掉）
                try:
                    drot_deadband_deg = float(getattr(ctrl, "params", {}).get("attitude_drot_deadband_deg", 0.03) or 0.03)
                except Exception:
                    drot_deadband_deg = 0.03
                drot_deadband_deg = float(max(0.0, min(1.0, drot_deadband_deg)))
                if drot_deadband_deg > 0.0:
                    if float(np.linalg.norm(np.array(drot_deg_pre, dtype=float).reshape(3))) < float(drot_deadband_deg):
                        drot_deg_pre = np.array([0.0, 0.0, 0.0], dtype=float)

                # 轴重映射 + 方向（与定点版一致）
                drot_raw = np.deg2rad(drot_deg_pre).astype(float)
                try:
                    drot_remap = np.array(
                        [
                            float(drot_raw[int(self.axis_remap[0])]) * float(rr),
                            float(drot_raw[int(self.axis_remap[1])]) * float(pp),
                            float(drot_raw[int(self.axis_remap[2])]) * float(yy),
                        ],
                        dtype=float,
                    ).reshape(3)
                except Exception:
                    drot_remap = drot_raw.copy()

                # 总体灵敏度（复用 attitude_rotation_gain；并同步到 self.rotation_gain 以便统一）
                try:
                    self.rotation_gain = float(getattr(ctrl, "params", {}).get("attitude_rotation_gain", self.rotation_gain) or self.rotation_gain)
                except Exception:
                    pass
                drot_remap = (float(self.rotation_gain) * drot_remap).astype(float)

                # 单帧最大增量（姿态模式独立参数；避免 cartesian_max_angular_speed 太小导致卡顿/不跟手）
                try:
                    max_step_deg = float(getattr(ctrl, "params", {}).get("attitude_max_step_deg", 4.0) or 4.0)
                except Exception:
                    max_step_deg = 4.0
                max_step_deg = float(max(0.05, max_step_deg))
                step_limit_rad = float(np.deg2rad(max_step_deg))
                drot_remap = np.clip(drot_remap, -step_limit_rad, step_limit_rad).astype(float)

                # 【静止死区】与定点版一致：当 IMU 增量极小时，不下发；并立刻停止电机，避免“停了还在追”
                drot_deg = np.degrees(drot_remap).astype(float)
                drot_mag_deg = float(np.linalg.norm(drot_deg))
                self._last_rotvec_deg = np.array([float(drot_deg[0]), float(drot_deg[1]), float(drot_deg[2])], dtype=float)

                try:
                    md = float(getattr(ctrl, "params", {}).get("attitude_motion_deadzone_deg", self.motion_deadzone_deg) or self.motion_deadzone_deg)
                except Exception:
                    md = float(self.motion_deadzone_deg)
                md = float(max(0.0, md))
                self.motion_deadzone_deg = md
                rot_active = bool(np.isfinite(drot_mag_deg) and (drot_mag_deg >= float(md)))

                # 无旋转/无平移：静止去抖（避免噪声触发每帧急停造成卡顿/抖）
                if (not rot_active) and (not trans_active):
                    try:
                        need = int(getattr(ctrl, "params", {}).get("attitude_stop_hold_frames", 3) or 3)
                    except Exception:
                        need = 3
                    need = int(max(1, min(10, need)))
                    self._still_frames = int(self._still_frames) + 1
                    if int(self._still_frames) >= need:
                        # 严格世界锁点：静止时不要把锁点/锚点“写回 tcp_cur”，否则会跟着反馈噪声/跟随误差漂移，表现为“末端锁不住”
                        # 只停一次，避免重复 stop 造成抖动
                        if not bool(self._stopped_once):
                            try:
                                if hasattr(ctrl, "_immediate_stop_all_motors"):
                                    ctrl._immediate_stop_all_motors()
                            except Exception:
                                pass
                            self._stopped_once = True
                        try:
                            self._smoothed_joints_deg = np.array(list(ctrl.current_joint_angles), dtype=float).reshape(6).copy()
                        except Exception:
                            self._smoothed_joints_deg = None
                        return
                    # 未达到稳定静止帧数：不要 return（避免变向/过零时出现“刹一下”的停顿感）
                else:
                    self._still_frames = 0
                    self._stopped_once = False

                if rot_active:
                    # 执行跟随保护：当真实关节明显落后于已下发目标时，自动“降速/限幅”，防止高速时 TCP 飘到定不住
                    # 原因：日志里出现 tcp_cmd≈tcp_tgt 但 tcp_act 偏差很大，说明是执行跟不上（不是 IK 算错）。
                    try:
                        lead_limit = float(getattr(ctrl, "params", {}).get("attitude_max_command_lead_deg", getattr(ctrl, "params", {}).get("max_command_lead_deg", 2.0)) or 2.0)
                    except Exception:
                        lead_limit = 2.0
                    lead_limit = float(max(0.5, min(20.0, lead_limit)))
                    try:
                        if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                            ctrl._sync_joint_angles_from_feedback_cached()
                    except Exception:
                        pass
                    try:
                        if self._smoothed_joints_deg is not None:
                            fb = np.array(list(ctrl.current_joint_angles), dtype=float).reshape(6)
                            cmd = np.array(self._smoothed_joints_deg, dtype=float).reshape(6)
                            lead = float(np.max(np.abs(cmd - fb)))
                            if np.isfinite(lead) and lead > lead_limit:
                                # 超前越多，限幅越强（最低保留 20%）
                                scale = float(max(0.2, min(1.0, lead_limit / max(1e-6, lead))))
                                drot_remap = (float(scale) * np.array(drot_remap, dtype=float).reshape(3)).astype(float)
                    except Exception:
                        pass
                    # Mode1使用世界坐标系旋转（与Mode2的末端坐标系旋转区分）
                    world_rotation = _euler_zyx_to_rot(float(drot_remap[0]), float(drot_remap[1]), float(drot_remap[2]))
                    # 关键：不要在 IK 之前就提交 _target_R（否则 IK 失败时姿态仍然被累积，进入连续 FAIL）
                    R_candidate = (world_rotation @ np.array(self._target_R, dtype=float).reshape(3, 3)).astype(float)
        except Exception:
            pass

        # 平移：将 [dx,dy,dz] 视为世界坐标系增量，直接累计到 target_tcp（满足“垂直上下抓取”手感）
        try:
            # 关键：旋转时固定点不追 tcp_cur 的反馈噪声（否则会“追噪抖”）。
            # - 有平移：只改变锚点（新点成为新固定点）
            # - 无平移：锚点保持不变（严格世界锁点，不同步到 tcp_cur）
            if self._tcp_anchor_mm is None:
                if self._fixed_tcp_target_mm is not None:
                    self._tcp_anchor_mm = np.array(self._fixed_tcp_target_mm, dtype=float).reshape(3).copy()
                else:
                    self._tcp_anchor_mm = np.array(tcp_cur, dtype=float).reshape(3).copy()
            target_tcp = np.array(self._tcp_anchor_mm, dtype=float).reshape(3).copy()
            
            # 【关键改动】参考笛卡尔定点版Line789-807：将摇杆增量视为TCP坐标系，旋到世界系
            d_tcp_local = np.array([float(dx), float(dy), float(dz)], dtype=float).reshape(3)
            if float(np.linalg.norm(d_tcp_local)) > 1e-9:
                # 使用目标姿态矩阵旋转到世界系
                if self._target_R is not None:
                    d_tcp_world = (np.array(self._target_R, dtype=float).reshape(3, 3) @ d_tcp_local).astype(float)
                else:
                    # 兜底：使用当前FK姿态
                    d_tcp_world = (np.array(R_cur, dtype=float).reshape(3, 3) @ d_tcp_local).astype(float)
                target_tcp = (target_tcp + d_tcp_world).astype(float)
                self._tcp_anchor_mm = np.array(target_tcp, dtype=float).reshape(3).copy()

            # Z 软限位（避免末端戳桌面）——对 TCP 点生效
            try:
                # 以基座坐标系的 TCP Z 为准（mm）。默认仅保留离桌面 5mm 的安全距离。
                z_min_mm = float(getattr(ctrl, "params", {}).get("attitude_min_z_mm", 5.0) or 5.0)
            except Exception:
                z_min_mm = 5.0
            if float(target_tcp[2]) < float(z_min_mm):
                target_tcp[2] = float(z_min_mm)

            # 工作空间贴边（mm）
            try:
                if hasattr(ctrl, "_clamp_to_workspace"):
                    target_tcp2, _clamped = ctrl._clamp_to_workspace(np.array(target_tcp, dtype=float).reshape(3))
                    target_tcp = np.array(target_tcp2, dtype=float).reshape(3)
            except Exception:
                pass
            # clamp 后同步锚点，避免下一帧反复 clamp 引起抖动
            try:
                self._tcp_anchor_mm = np.array(target_tcp, dtype=float).reshape(3).copy()
            except Exception:
                pass

            self._fixed_tcp_target_mm = np.array(target_tcp, dtype=float).reshape(3).copy()
            self.position_m = (np.array(target_tcp, dtype=float).reshape(3) / 1000.0).astype(float)
        except Exception:
            pass

        # HOME：复位 position（短按已在 process_home_button 调用 on_enable）
        # 这里不做 HOME 边缘检测，避免与主线程逻辑冲突

        # 组 pose 并 IK
        # 目标 TCP 固定为 position_m（m），IK 目标需要换算到 flange：flange = tcp - R*tcp_offset
        target_tcp_mm = np.array(self._fixed_tcp_target_mm, dtype=float).reshape(3) if self._fixed_tcp_target_mm is not None else (np.array(self.position_m, dtype=float).reshape(3) * 1000.0)
        # TCP 偏移：复用 JoyConArmController 的固定 TCP 偏移（默认 Z=114.25mm）
        try:
            tcp_offset = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)
        except Exception:
            tcp_offset = np.array([0.0, 0.0, 114.25], dtype=float).reshape(3)

        if self._target_R is None:
            # 兜底：若未初始化目标姿态，则用当前 FK 姿态
            try:
                T_cur = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
                if T_cur is not None:
                    self._target_R = np.array(T_cur[:3, :3], dtype=float).reshape(3, 3)
            except Exception:
                pass
        # IK 先用候选姿态试算；只有 IK 成功才“落地”提交到 _target_R
        if R_candidate is not None:
            R_use = np.array(R_candidate, dtype=float).reshape(3, 3)
        else:
            R_use = np.array(self._target_R, dtype=float).reshape(3, 3) if self._target_R is not None else np.eye(3, dtype=float)
        target_flange_mm = (target_tcp_mm - (R_use @ tcp_offset)).astype(float)
        T = np.eye(4, dtype=float)
        T[:3, :3] = R_use
        T[:3, 3] = target_flange_mm
        try:
            roll, pitch, yaw = _rot_to_euler_zyx(R_use)
        except Exception:
            roll, pitch, yaw = 0.0, 0.0, 0.0
        # 日志里输出 TCP 的 xyz（用户关注“末端点是否固定”），而不是 flange
        pose = [float(target_tcp_mm[0] / 1000.0), float(target_tcp_mm[1] / 1000.0), float(target_tcp_mm[2] / 1000.0), roll, pitch, yaw]

        ok = True
        target_deg = None
        try:
            try:
                sols = ctrl.kinematics.inverse_kinematics(
                    T,
                    return_all=True,
                    seed=getattr(ctrl, "current_joint_angles", None),
                )
            except TypeError:
                sols = ctrl.kinematics.inverse_kinematics(T, return_all=True)
            # 与笛卡尔一致：优先选“满足硬限位窗口”的解，保证到边界时能选到“回去”的合理解
            if hasattr(ctrl, "_select_closest_solution_with_hard_limits"):
                sel = ctrl._select_closest_solution_with_hard_limits(sols, ctrl.current_joint_angles)
            else:
                sel = ctrl.kinematics.select_closest_solution(sols, ctrl.current_joint_angles)
            if not sel:
                ok = False
            else:
                target_deg = [float(x) for x in sel["normalized"]]
            if not np.all(np.isfinite(np.array(target_deg, dtype=float))):
                ok = False
        except Exception as e:
            ok = False
            # 控制循环里不刷屏，低频打印
            now = time.time()
            if now - float(self._last_debug_t) >= 0.8:
                self._last_debug_t = now
                self._log(f"⚠️ 姿态模式 IK失败: {type(e).__name__}: {e}")


        if ok and target_deg is not None:
            # IK 成功：提交本帧姿态
            try:
                if R_candidate is not None:
                    self._target_R = np.array(R_candidate, dtype=float).reshape(3, 3).copy()
            except Exception:
                pass
            # 下发关节角（保留姿态模式的速度/加速度设置；仅替换“目标生成/IK”逻辑）
            try:
                try:
                    alpha = float(self.joint_smooth_alpha)
                except Exception:
                    alpha = 1.0
                if (not np.isfinite(alpha)):
                    alpha = 1.0
                alpha = float(max(0.0, min(1.0, alpha)))

                chosen_j = np.array(target_deg, dtype=float).reshape(6)
                if self._smoothed_joints_deg is None:
                    cmd_j = chosen_j
                else:
                    cmd_j = (alpha * chosen_j + (1.0 - alpha) * np.array(self._smoothed_joints_deg, dtype=float).reshape(6)).astype(float)
                self._smoothed_joints_deg = np.array(cmd_j, dtype=float).reshape(6).copy()

                # FK 验证：若平滑导致 TCP 偏差变大，则本帧回退为不平滑（直接用 IK 解），优先保证绕点
                # 同时检测TCP漂移，如果漂移过大，强制同步TCP锚点到当前FK，避免累积误差
                try:
                    T_verify = ctrl.kinematics.forward_kinematics(self._smoothed_joints_deg.tolist())
                    if T_verify is not None and self._fixed_tcp_target_mm is not None:
                        flange_verify = np.array(T_verify[:3, 3], dtype=float).reshape(3)
                        R_verify = np.array(T_verify[:3, :3], dtype=float).reshape(3, 3)
                        tcp_verify = (flange_verify + (R_verify @ tcp_offset)).astype(float)
                        tcp_drift = float(np.linalg.norm(tcp_verify - np.array(self._fixed_tcp_target_mm, dtype=float).reshape(3)))
                        self._tcp_err_mm = tcp_drift
                        
                        # 如果平滑导致TCP偏差过大，回退为不平滑
                        if tcp_drift > 1.0:
                            self._smoothed_joints_deg = chosen_j.copy()
                        
                        # 关键修复：如果TCP漂移过大（>2mm），强制同步TCP锚点到当前FK，避免高速旋转时累积误差
                        try:
                            drift_threshold = float(getattr(ctrl, "params", {}).get("attitude_tcp_drift_threshold_mm", 2.0) or 2.0)
                        except Exception:
                            drift_threshold = 2.0
                        drift_threshold = float(max(0.5, min(10.0, drift_threshold)))
                        
                        if tcp_drift > drift_threshold:
                            # 强制同步TCP锚点到当前FK，避免累积误差导致漂移
                            self._fixed_tcp_target_mm = np.array(tcp_verify, dtype=float).reshape(3).copy()
                            self._tcp_anchor_mm = np.array(tcp_verify, dtype=float).reshape(3).copy()
                            self.position_m = (np.array(tcp_verify, dtype=float).reshape(3) / 1000.0).astype(float)
                except Exception:
                    pass

                # 对齐基础笛卡尔：直通限速位置模式（每轴按本帧增量同步RPM），中间轨迹更接近“全程绕点不飘”
                ctrl._move_to_joint_angles([float(x) for x in self._smoothed_joints_deg.tolist()], use_direct_mode=True)
            except Exception:
                pass
            # 成功：清空 IK fail 计数
            self._ik_fail_count = 0
        else:
            # 失败：只累计计数并保持当前目标不变（IK失败不改写 position）
            # 原来的“连续失败就重置目标到当前末端”会把轨迹中途改写，造成你看到的直线平移突然拐弯/回跳。
            try:
                self._ik_fail_count = int(self._ik_fail_count) + 1
            except Exception:
                self._ik_fail_count = 1
            # IK 失败时不下发任何关节指令；由下一帧输入/回到可解区域后自动恢复

        # 低频输出“可见的控制反馈”（参考脚本每 N 帧打印）
        now = time.time()
        if now - float(self._last_debug_t) >= 0.8:
            self._last_debug_t = now
            # 终端输出：目标TCP/实际TCP/三轴差值（mm）+ 最终值，便于直观看“有没有飘”
            tcp_tgt_mm = None
            tcp_act_mm = None  # 实际(反馈)TCP
            tcp_cmd_mm = None  # 指令(即将/已下发)TCP
            tcp_d_mm = None
            tcp_err_act = None
            try:
                if self._fixed_tcp_target_mm is not None:
                    tcp_tgt_mm = np.array(self._fixed_tcp_target_mm, dtype=float).reshape(3)
                else:
                    tcp_tgt_mm = (np.array(pose, dtype=float).reshape(3) * 1000.0).astype(float)
                tcp_offset_vec_mm = np.array(getattr(ctrl, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 114.25]), dtype=float).reshape(3)

                # 1) 实际TCP：优先用反馈同步后的关节角 FK（避免 current_joint_angles 被下发指令覆盖导致 d(mm)=0 假象）
                try:
                    if hasattr(ctrl, "_sync_joint_angles_from_feedback_cached"):
                        ctrl._sync_joint_angles_from_feedback_cached()
                except Exception:
                    pass
                T_fb = None
                try:
                    T_fb = ctrl.kinematics.forward_kinematics(list(ctrl.current_joint_angles))
                except Exception:
                    T_fb = None
                if T_fb is not None:
                    R_fb = np.array(T_fb[:3, :3], dtype=float).reshape(3, 3)
                    flange_fb = np.array(T_fb[:3, 3], dtype=float).reshape(3)
                    tcp_act_mm = (flange_fb + (R_fb @ tcp_offset_vec_mm)).astype(float)

                # 2) 指令TCP：用“本帧准备下发”的关节角 FK（用于对比执行跟随误差）
                try:
                    if self._smoothed_joints_deg is not None:
                        T_cmd = ctrl.kinematics.forward_kinematics(np.array(self._smoothed_joints_deg, dtype=float).reshape(6).tolist())
                        if T_cmd is not None:
                            R_cmd = np.array(T_cmd[:3, :3], dtype=float).reshape(3, 3)
                            flange_cmd = np.array(T_cmd[:3, 3], dtype=float).reshape(3)
                            tcp_cmd_mm = (flange_cmd + (R_cmd @ tcp_offset_vec_mm)).astype(float)
                except Exception:
                    tcp_cmd_mm = None

                if tcp_act_mm is not None:
                    tcp_d_mm = (tcp_act_mm - tcp_tgt_mm).astype(float)
                    tcp_err_act = float(np.linalg.norm(tcp_d_mm))
            except Exception:
                tcp_tgt_mm = None
                tcp_act_mm = None
                tcp_cmd_mm = None
                tcp_d_mm = None
                tcp_err_act = None
            self._log(
                f"🎯 姿态模式 pose(m,deg)=({pose[0]:+.3f},{pose[1]:+.3f},{pose[2]:+.3f} | "
                f"{np.degrees(roll):+.1f},{np.degrees(pitch):+.1f},{np.degrees(yaw):+.1f}) "
                f"drot=({self._last_rotvec_deg[0]:+.2f},{self._last_rotvec_deg[1]:+.2f},{self._last_rotvec_deg[2]:+.2f})deg "
                f"tcp_err={('--' if self._tcp_err_mm is None else f'{self._tcp_err_mm:.2f}mm')} "
                f"tcp_err_act={('--' if tcp_err_act is None else f'{tcp_err_act:.2f}mm')} "
                f"tcp_tgt(mm)={('--' if tcp_tgt_mm is None else f'({tcp_tgt_mm[0]:+.1f},{tcp_tgt_mm[1]:+.1f},{tcp_tgt_mm[2]:+.1f})')} "
                f"tcp_act(mm)={('--' if tcp_act_mm is None else f'({tcp_act_mm[0]:+.1f},{tcp_act_mm[1]:+.1f},{tcp_act_mm[2]:+.1f})')} "
                f"tcp_cmd(mm)={('--' if tcp_cmd_mm is None else f'({tcp_cmd_mm[0]:+.1f},{tcp_cmd_mm[1]:+.1f},{tcp_cmd_mm[2]:+.1f})')} "
                f"d(mm)={('--' if tcp_d_mm is None else f'({tcp_d_mm[0]:+.2f},{tcp_d_mm[1]:+.2f},{tcp_d_mm[2]:+.2f})')} "
                f"IK={'OK' if ok else 'FAIL'}"
            )
        
        # 【关键】更新 _R_prev 供下一帧使用（必须在所有控制逻辑执行完后）
        if hasattr(self, '_R_now_for_next_frame') and self._R_now_for_next_frame is not None:
            self._R_prev = np.array(self._R_now_for_next_frame, dtype=float).reshape(3, 3)


def _rot_to_euler_zyx(R: np.ndarray) -> Tuple[float, float, float]:
    """
    R = Rz(yaw)*Ry(pitch)*Rx(roll)  ->  (roll,pitch,yaw)，单位 rad
    与定点版 _rpy_from_R 完全一致（ZYX 提取）
    """
    R = np.array(R, dtype=float).reshape(3, 3)
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        rx = float(np.arctan2(R[2, 1], R[2, 2]))
        ry = float(np.arctan2(-R[2, 0], sy))
        rz = float(np.arctan2(R[1, 0], R[0, 0]))
    else:
        rx = float(np.arctan2(-R[1, 2], R[1, 1]))
        ry = float(np.arctan2(-R[2, 0], sy))
        rz = 0.0
    # [yaw, pitch, roll] = [rz, ry, rx] -> 返回 [roll, pitch, yaw]
    return _wrap_rad(rx), _wrap_rad(ry), _wrap_rad(rz)


def _vec3_from_status(x) -> Tuple[float, float, float]:
    if isinstance(x, dict):
        return float(x.get("x", 0.0)), float(x.get("y", 0.0)), float(x.get("z", 0.0))
    if isinstance(x, (list, tuple, np.ndarray)) and len(x) >= 3:
        return float(x[0]), float(x[1]), float(x[2])
    return 0.0, 0.0, 0.0


def _read_gyro_from_status(status: dict) -> Tuple[float, float, float]:
    raw = (status or {}).get("_raw") or {}
    gsrc = (status or {}).get("gyro", None)
    if gsrc is None and isinstance(raw, dict):
        gsrc = raw.get("gyro", None)
    return _vec3_from_status(gsrc)


def _convert_gyro_to_rad_s(controller, gx: float, gy: float, gz: float) -> Tuple[float, float, float]:
    # gyro 单位判断：raw / dps / rad/s（与姿态模式现有阈值策略保持一致）
    try:
        raw_thr = float(getattr(controller, "params", {}).get("attitude_gyro_raw_threshold", 300.0) or 300.0)
    except Exception:
        raw_thr = 300.0
    try:
        raw_to_dps = float(getattr(controller, "params", {}).get("attitude_gyro_raw_to_dps", 0.06103) or 0.06103)
    except Exception:
        raw_to_dps = 0.06103
    gm = float(max(abs(gx), abs(gy), abs(gz)))
    if np.isfinite(gm) and gm > float(raw_thr):
        gx_rs = (gx * raw_to_dps) * (np.pi / 180.0)
        gy_rs = (gy * raw_to_dps) * (np.pi / 180.0)
        gz_rs = (gz * raw_to_dps) * (np.pi / 180.0)
    elif np.isfinite(gm) and gm > 20.0:
        gx_rs = gx * (np.pi / 180.0)
        gy_rs = gy * (np.pi / 180.0)
        gz_rs = gz * (np.pi / 180.0)
    else:
        gx_rs, gy_rs, gz_rs = float(gx), float(gy), float(gz)
    return float(gx_rs), float(gy_rs), float(gz_rs)
