#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Joy-Con 机械臂控制器
实现混合模式控制（笛卡尔模式 + 关节模式）
"""

import sys
import os
import time
import threading
import math
import numpy as np
from typing import Dict, List, Optional, Sequence, Tuple, Callable, Any
from enum import Enum

# 添加项目路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from .joycon_map import JoyConMap
from .gamesir_xinput_map import GameSirXInputMap
from .joycon_attitude_mode import JoyConAttitudeMode
from .joycon_attitude_mode2 import JoyConAttitudeMode2
from .joycon_cartesian_servo import JoyconCartesianServo
from .joycon_test_logger import JoyconTestLogger


def _normalize_feedback_pose_vector(value) -> Optional[List[float]]:
    """Return a finite XYZ/RPY vector or None when feedback has no valid pose."""
    if value is None:
        return None
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if array.size < 3:
        return None
    vector = array[:3]
    if not np.all(np.isfinite(vector)):
        return None
    return [float(item) for item in vector]


class ControlMode(Enum):
    """控制模式枚举"""
    CARTESIAN = "笛卡尔模式"  # 世界坐标系控制（平移和旋转都在世界坐标系）
    JOINT = "关节模式"        # 控制各关节角度
    ATTITUDE = "姿态模式"     # IMU 仅控制末端姿态（Yaw/Pitch/Roll），末端位置由右摇杆与R/ZR控制


class JoyConArmController:
    """Joy-Con机械臂控制器"""

    _CARTESIAN_POSITION_RELEASE_S = 0.12
    _CARTESIAN_SPEED_STOP_TARGET_S = 0.10
    _CARTESIAN_SPEED_STOP_ACCEL_MIN_RPM_S = 2400
    _CARTESIAN_SPEED_STOP_ACCEL_MAX_RPM_S = 6000

    # 基础手柄控制（笛卡尔模式）旋转用 TCP 偏移（mm）
    # 若 DH 已在 d6 等参数中补偿夹爪距离，则 FK 输出已是 TCP，此处应为 [0,0,0]
    # 否则填 flange 到 TCP 的偏移；可通过 params['cartesian_tcp_offset_mm'] 覆盖
    _CARTESIAN_TCP_OFFSET_XYZ_MM = np.array([0.0, 0.0, 0.0], dtype=float)
    
    def __init__(self, arm_index: int = 1):
        """初始化控制器"""
        # Joy-Con控制器
        self.joycon = JoyConMap()

        # 当前控制器绑定的“机械臂索引”（仅用于方向/减速比等配置读取，不影响外部UI的 active_arm_index）
        # 约定：1=机械臂1，2=机械臂2
        try:
            ai = int(arm_index)
        except Exception:
            ai = 1
        self._arm_index_for_config = 2 if ai == 2 else 1
        
        # 机械臂相关（后续通过set_arm方法设置）
        self.motors = None
        self.motor_config_manager = None
        self.kinematics = None
        self.mujoco_controller = None
        
        # 夹爪控制器（后续通过set_claw_controller方法设置）
        self.claw_controller = None

        # 双臂姿态绑定：右/左手柄当前绑定的机械臂索引（1 或 2）
        # - 仅在 ATTITUDE + 双臂模式下使用，用于决定 HOME / 夹爪 / IMU 暂停等功能落到哪只臂。
        self._dual_right_arm_index: int = 1
        self._dual_left_arm_index: int = 2
        
        # 控制模式
        self.control_mode = ControlMode.CARTESIAN
        
        # 当前状态
        self.current_joint_angles = [0.0] * 6  # 当前关节角度
        self.current_position = np.array([0.0, 0.0, 0.0])  # 当前末端位置 [x, y, z]
        self.current_orientation = np.array([0.0, 0.0, 0.0])  # 当前末端姿态 [yaw, pitch, roll]
        
        # 控制参数
        self.params = {
            # 摇杆死区（左摇杆静止时最大偏差约500，设为600更安全）
            'stick_deadzone': 700,
            
            # 笛卡尔模式参数
            'cartesian_position_step': 0.5,      # mm/步（减小步长，更平滑跟手）
            'cartesian_rotation_step': 0.5,      # 度/步（减小步长）
            'cartesian_max_speed': 200.0,        # mm/s
            'cartesian_max_angular_speed': 12.0, # 度/s（保持5:1比例，原30→降到12）
            # 参照示教器手感：使用“速度式 jog”（stick → 速度 → dt 积分），避免“一个点一个点”的顿挫
            # True: dx/droll 等由 (stick_unit × max_speed × dt) 得到；速度倍率直接作用在 max_speed 上
            # False: 保持旧的 step 点动模式
            'cartesian_velocity_jog': True,

            # === 笛卡尔输出方式 ===
            # - "position": 原有方式：每帧 IK -> 直通限速位置点（容易出现“速度折线/点感”）
            # - "speed":   连续方式：每帧 IK -> 转为各轴速度（Y42聚合速度模式），速度更连续
            'cartesian_drive_mode': "speed",
            # Translation axes are interpreted in the base frame by default.
            # Users may explicitly select "tcp" without changing joint mapping.
            'cartesian_translation_frame': "base",
            # speed 模式参数（输出端 -> 电机端 rpm 计算后再限幅）
            'cartesian_speed_gain': 0.7,          # 速度增益（越大越跟手，但越容易抖/忙）
            'cartesian_speed_min_rpm': 10.0,      # 小步进保底 rpm（避免粘滞）
            'cartesian_speed_accel_rpm_s': 1200,  # 速度模式加速度（RPM/s）
            'cartesian_speed_lp_alpha': 0.35,     # 速度低通 α（0~1，越小越平滑）
            # 基础笛卡尔输入按真实控制周期做时间型平滑，避免40/90Hz切换改变手感。
            'cartesian_input_attack_tau_s': 0.10,
            # 位置模式松手立即停止生成新路点，避免最后一帧速度继续积分。
            'cartesian_position_release_s': 0.0,

            # === 笛卡尔摇杆"减抖/去割裂"（不改变原控制方式：仍是每帧 IK + 下发位置点）===
            # 目的：减少 IK 目标微抖/跳解导致的"点点点"和抖动，同时尽量不增加明显延迟。
            # - cartesian_joint_smooth_alpha: 关节目标 EMA 平滑系数，1.0=不平滑（完全原始），越小越顺但越"肉"
            # - cartesian_joint_max_step_deg: 单帧每轴最大允许变化（deg）。用于抑制 IK 偶发跳解；0=不限制
            'cartesian_joint_smooth_alpha': 1.0,    # 关闭平滑（保持直线运动的准确性）
            'cartesian_joint_max_step_deg': 0.0,    # 关闭限幅（避免破坏直线轨迹）

            # === 笛卡尔位置模式专用平滑 ===
            # 关节空间插值会偏离笛卡尔直线；为保证平移直线+绕点旋转精准，默认 alpha=1.0 直跟 IK
            'cartesian_position_smooth_alpha': 1.0,
            'cartesian_position_max_step_deg': 0.0,
            'cartesian_position_rpm_accel_rpm_s': 2400.0,
            'cartesian_position_rpm_decel_rpm_s': 2400.0,
            # 笛卡尔增量限幅（mm/度）：单帧最大平移/旋转增量，防止摇杆突变导致跳变
            'cartesian_max_increment_dxyz_mm': 8.0,
            'cartesian_max_increment_rpy_deg': 3.0,
            # TCP 偏移 [x,y,z] mm：DH 已含夹爪时为 [0,0,0]；若 FK 为 flange 则填 flange->TCP
            'cartesian_tcp_offset_mm': [0.0, 0.0, 0.0],
            # speed 模式反馈 TTL（秒）：越短越准（绕点旋转），但 CAN 读取更频繁；0=每帧强制读
            'cartesian_speed_feedback_ttl_s': 0.06,

            # 控制循环节拍（Hz）：仅用于控制循环 sleep 的“稳频”，不改变原来 dt=0.02 的映射逻辑
            'control_hz': 40.0,
            # 笛卡尔命令与真实反馈分离；高速链未通过固件能力探测时自动回退 control_hz。
            'cartesian_control_hz': 90.0,
            'cartesian_feedback_hz': 40.0,
            'cartesian_servo_enabled': True,
            # 连续超过该时间未收到真实 Joy-Con 输入报告时，停止全部手柄输出。
            'input_watchdog_timeout_s': 0.5,
            
            # 关节模式参数（摇杆和方向键共用）
            'joint_angle_step': 0.5,             # 度/步（统一步长）
            'joint_max_speed': 200,              # RPM（梯形曲线模式的最大速度）
            'joint_acceleration': 100,           # RPM/s（梯形曲线模式的加速度）
            'joint_deceleration': 100,           # RPM/s（梯形曲线模式的减速度）
            # 参照示教器：关节模式也用"速度式 jog"生成更细腻的增量（stick → deg/s → dt）
            'joint_velocity_jog': True,
            'joint_jog_max_deg_per_sec': 40.0,      # 降低基础速度（60→40），更平滑

            # === 关节模式位置控制（优化平滑度）===
            'joint_drive_mode': "position",         # 使用位置模式（到位即停，无漂移）
            'joint_use_direct_mode': True,          # True=直通限速(0x12)，False=梯形曲线(0x13)
            'joint_position_smooth_alpha': 0.5,     # 目标位置平滑系数（0.7→0.5，更强平滑）
            'joint_position_max_step_deg': 1.0,     # 单帧最大步长（2.0→1.0，更细腻）

            # === 跟手“收束停”策略（不急停，但限制漂移距离）===
            # 说明：Joy-Con 点动/连续增量控制会以 50Hz 连续下发“目标位置点”。
            # 如果上层内部状态只按“已到位”更新（而不跟真实反馈），目标会越下越远，导致松手后继续追目标点“漂移很长”。
            # 这里加入“目标领先量上限”：目标最多领先真实位置 max_command_lead_deg（单位：输出端角度°）。
            # - 值越小：松手漂移越短，但跟随更“硬”（更像急停）
            # - 值越大：更柔和，但松手会继续走得更远
            'max_command_lead_deg': 2.0,
            # 反馈缓存时间（秒）：避免每 20ms 都读位置导致控制循环卡顿
            'feedback_cache_ttl_s': 0.12,

            # ==========================
            # 启动控制：安全位姿参数（位置控制+低速，确保到位后再开始控制）
            # ==========================
            'safe_pose_max_rpm': 120,          # 安全位姿最大速度（越小越慢）
            'safe_pose_accel_rpm_s': 600,      # 加速度
            'safe_pose_decel_rpm_s': 600,      # 减速度
            'safe_pose_timeout_s': 8.0,        # 等待到位超时
            'safe_pose_tol_deg': 1.0,          # 认为到位的误差阈值（输出端角度°）

            # === 方向键（J5/J6）点动：速度模式 jog（更像示教器点动，避免“一个点一个点停顿”）===
            # 输出端角速度基准（deg/s），会随 speed_multiplier 线性放大
            'dpad_output_deg_per_sec': 60.0,
            # 速度模式的加速度（RPM/s），会随 speed_multiplier 线性放大；越小刹车越软，但响应更慢
            'dpad_speed_accel_rpm_s': 1200,
            # keepalive：相同速度重复下发周期（秒），避免部分驱动“超时降速”
            'dpad_keepalive_s': 0.15,
            
            # 速度等级
            # 速度等级（倍率）- 降低高档位以配合降速，避免圆弧偏差
            'speed_levels': [0.5, 1.0, 1.5, 2.0, 2.2, 2.5, 3.0],  # 最高3.0x（原4.0x）
            'current_speed_index': 1,  # 默认1.0x（索引1对应1.0倍速）
            
            # 夹爪状态（二指平行力矩夹爪使用硬件默认配置）
            'gripper_open': False,

            # ==========================
            # 姿态模式（ATTITUDE）参数
            # ==========================
            # IMU -> 末端姿态映射比例（UI 中可调，默认 1:1 实现1:1控制）
            'attitude_rotation_gain': 1.0,
            # Mode2 映射比例（手柄角度->关节角度），默认严格 1:1
            'attitude_mode2_rotation_gain': 1.0,
            # 单手柄遥操模式离合：持续按住才允许 IMU 输出；松开立即锁住。
            # 面键/方向键布局一一对应：右 Y / 左 ↑ 均为离合。
            'attitude_clutch_button_right': 'y',
            'attitude_clutch_button_left': 'up',
            'attitude_clutch_settle_frames': 8,
            # 开启单手柄遥操模式时自动保存完整诊断记录（原始 HID、输入和输出状态）。
            'attitude_diagnostic_logging_enabled': True,
            # 姿态坐标对齐：roll 额外偏移 -90deg
            'attitude_roll_offset_deg': -90.0,
            # Mode1 pitch增益：默认1.0实现1:1控制（原1.5用于人体工学，但会导致不同姿态下比例不一致）
            'attitude_pitch_gain': 1.0,
            # 估计陀螺零偏校准时长（秒）：越长越稳，但启用/复位时等待越久
            'attitude_gyro_bias_calib_s': 3.0,
            # 陀螺死区（deg/s）：小于该阈值认为是噪声，不积分（抑制静止漂移）
            'attitude_gyro_deadband_dps': 0.6,
            # 单轴最大角速度（deg/s）：异常尖峰限幅，避免姿态跳变造成 IK 抖动
            'attitude_gyro_max_dps': 220.0,
            # 姿态单帧最大增量（deg）：进一步限制尖峰
            'attitude_max_step_deg': 4.0,
            # IMU 原始单位自动识别阈值：若读到的 gyro 绝对值超过该值，认为是 raw，按 Joy-Con 系数换算到 deg/s
            'attitude_gyro_raw_threshold': 300.0,
            # raw -> deg/s 系数（用于单位换算）
            'attitude_gyro_raw_to_dps': 0.06103,
            # 姿态模式独立速度（不走基础速度倍率）
            'attitude_position_speed_mm_s': 200.0,  # 基坐标平移速度（mm/s）
            # 姿态模式输入去抖（避免静止噪声导致“松手还在跑/停不下来”）
            # 单位：deg（本帧姿态增量的模长阈值）；越大越稳，越小越跟手
            'attitude_motion_deadzone_deg': 0.08,
            # Mode2 适当放大死区，抑制急停/反向时的微抖
            'attitude_mode2_motion_deadzone_deg': 0.25,
            # Mode1 TCP漂移检测阈值（mm）：超过此值会强制同步TCP锚点到当前FK，避免高速旋转时累积误差
            'attitude_tcp_drift_threshold_mm': 2.0,
            # Mode2 平移速度：只影响 Mode2，不跟随基础速度倍率
            'attitude_mode2_position_speed_mm_s': 200.0,
            # Mode2 下发节拍：电机链路常见 20Hz（用于 dt/限速对齐，减少“点感”）
            'attitude_mode2_command_hz': 40.0,
            # Mode2：平移结束后的“姿态回追”软跟随（避免 J1/J5/J6 弹射到 IMU 位置）
            # - 平移期间不处理 IMU 旋转；松手后需要把旋转关节跟回 IMU 基准
            # - 直接回追会很快，体验像“弹一下”，这里用短窗口限速
            'attitude_mode2_reacquire_time_s': 0.55,
            'attitude_mode2_reacquire_deg_per_s': 45.0,
            # Mode2 下发方式：内部固定用“速度跟随”来提升连贯性（不在 UI 暴露更多参数）
            'attitude_mode2_joint_drive_mode': "speed",
            # Mode2 关节速度上限/加减速（用于“跟手速度”调节，UI可改；不影响 Mode1）
            'attitude_mode2_joint_max_speed': 200,        # RPM
            'attitude_mode2_joint_acceleration': 100,     # RPM/s
            'attitude_mode2_joint_deceleration': 100,     # RPM/s
            # The joint IMU mode is the primary teleoperation profile.
            'attitude_mode2_selected': True,
            # Mode2 直通位置模式（use_direct_mode=True）专用去抖/最小转速：
            # - 低速段段抖通常来自“delta_deadband + min_rpm”组合
            'attitude_mode2_joint_direct_deadband_deg': 0.0,
            'attitude_mode2_joint_direct_min_rpm': 0.0,
            # Mode2 默认使用平滑链路：关闭 strict_1to1，启用二次低通/死区，改善变向过渡抖动
            'attitude_mode2_strict_1to1': False,
            # IMU 内部 roll/pitch 低通（Mode2）：越小越稳，越大越跟手
            'attitude_mode2_imu_lpf_alpha': 0.7,
            'attitude_mode2_accel_trust_min_g': 0.82,
            'attitude_mode2_accel_trust_max_g': 1.18,
            'attitude_mode2_accel_correction_alpha': 0.08,
            # Mode2 相对姿态增量低通（J1/J5/J6 映射前）：抑制急停和反向瞬态
            'attitude_mode2_rpy_lpf_alpha': 0.22,
            # ----------------------------
            # Mode2 方向对齐（按手柄侧/按臂可独立配置）
            # 说明：默认按“右手柄控机械臂1”为基准；若现场出现反向，只需改符号为 -1。
            # ----------------------------
            'attitude_mode2_yaw_sign_right': 1.0,
            'attitude_mode2_yaw_sign_left': 1.0,
            'attitude_mode2_yaw_rate_gain': 1.0,
            'attitude_mode2_yaw_rate_deadband_dps': 2.5,
            'attitude_mode2_yaw_rate_max_deg_s': 75.0,
            'attitude_mode2_yaw_rate_max_lead_deg': 3.0,
            'attitude_mode2_pitch_sign_right': 1.0,
            # 左手柄硬件镜像已在 IMU 读取层处理；映射层左右保持相同语义。
            'attitude_mode2_pitch_sign_left': 1.0,
            # 默认单臂（右手柄->机械臂1）按自然方向映射
            'attitude_mode2_roll_sign_right': -1.0,
            'attitude_mode2_roll_sign_left': 1.0,
            # 机械臂2额外修正（默认不翻；若现场 arm2 的 J6 与 arm1 相反，再把该项设为 -1）
            'attitude_mode2_arm2_yaw_sign_mult': 1.0,
            'attitude_mode2_arm2_pitch_sign_mult': 1.0,
            'attitude_mode2_arm2_roll_sign_mult': 1.0,
            'attitude_joint_max_speed': 200,        # 关节最大速度（RPM）
            'attitude_joint_acceleration': 100,     # 关节加速度（RPM/s）
            'attitude_joint_deceleration': 100,     # 关节减速度（RPM/s）
            # 姿态模式 Z 软限位（mm）：以“TCP 点”的基座 Z 为准（桌面=0），默认仅保留离桌面 5mm 的安全距离
            'attitude_min_z_mm': 5.0,
            # raw -> g 系数（用于单位换算）
            'attitude_accel_raw_to_g': (4.0 / 0x4000),

            # ==========================
            # 关节“硬限位”安全裕度（手柄控制专用）
            # ==========================
            # 说明：配置文件里 joint_limits 可能是例如 J5=±90°。
            # 手柄控制要求“硬限位”提前收紧 ±5°：即限制在 [min+5, max-5] 内，防止撞硬件。
            # - 对关节点动/方向键：到达硬限位后禁止继续同方向移动，但允许往回走。
            # - 对 IK（笛卡尔/姿态模式）：若解算结果任一轴超出硬限位，则整帧拒绝下发；若解算能回到限位内则允许。
            'joint_hard_limit_margin_deg': 5.0,
            'joint_hard_limit_eps_deg': 0.2,  # 边界比较的容差（避免抖动来回触发）
        }
        
        # 限位
        self.joint_limits = [
            (-180, 180),  # 关节1
            (-90, 90),    # 关节2
            (-90, 90),    # 关节3
            (-180, 180),  # 关节4
            (-90, 90),    # 关节5
            (-180, 180),  # 关节6
        ]
        
        # 工作空间限制
        self.workspace_limits = {
            'min_radius': 50,   # mm
            'max_radius': 600,  # mm
            'min_z': -200,      # mm（扩大Z轴负向范围）
            'max_z': 600,       # mm
        }
        
        # 控制标志
        self.running = False
        self.paused = False
        self.emergency_stopped = False
        self.control_thread: Optional[threading.Thread] = None
        
        # 按键状态缓存（用于检测按键变化）
        self.last_button_states = {}
        # 单左手柄基础控制是独立输入适配层，不改变原双手柄映射。
        self._single_left_control_enabled = False
        self._single_left_control_phase = "translation"
        self._single_left_no_motion_since = None
        self._single_left_no_motion_last_log = 0.0

        # ==========================
        # 数据采集回调函数（按键映射）
        # ==========================
        # 右摇杆按下回调：用于数据采集中的开始/停止录制
        self._right_stick_callback = None
        # R + ZR 同时按回调：用于数据采集中的保存并退出
        self._r_zr_callback = None
        # 按键状态跟踪（避免重复触发）
        self._last_right_stick_state = False
        self._last_r_zr_state = False

        # --------------------------
        # 数据采集“触发键”可配置（上层可覆盖，解决与控制模式/姿态模式冲突）
        # - record_trigger: 默认右摇杆按下（right_stick）
        # - save_exit_trigger: 默认 R + ZR 同时按
        # 触发器格式（建议在上层使用 JoyconSDK 配置）：
        # - str: "sr" / "plus" / "right_stick" / "r+zr"
        # - tuple: ("right","sr") / ("right", ("r","zr"))
        # --------------------------
        self._data_collection_record_trigger = ("right", ("right_stick",))
        self._data_collection_save_exit_trigger = ("right", ("r", "zr"))
        # 是否“吞掉”用于数据采集的按键上升沿事件，避免同一按键在同一帧又触发模式切换/调速等逻辑
        self._data_collection_consume_buttons = True
        self._data_collection_last_record_state = False
        self._data_collection_last_save_exit_state = False

        # ==========================
        # 可配置按钮映射（面向上层 Embodied_SDK 二创）
        # ==========================
        # 设计目标：
        # - 默认保持原有硬编码行为，不影响现有 GUI/脚本；
        # - 上层可按“模式上下文”覆盖 edge 按键映射（base / attitude）；
        # - 可选 disable_default=True，完全关闭默认硬编码映射，仅走上层配置。
        self._custom_button_mapping_enabled = False
        self._custom_button_mapping_disable_default = False
        # schema:
        # {
        #   "base": {"right.x": "toggle_mode", "right.home": "emergency_stop"},
        #   "attitude": {"right.a": {"action": "close_gripper", "target": "right_binding"}}
        # }
        self._custom_button_mapping: Dict[str, Dict[str, Any]] = {"base": {}, "attitude": {}}
        self._custom_button_mapping_consume_buttons = True
        self._custom_button_action_handlers: Dict[str, Callable[..., Any]] = {}

        # ==========================
        # 姿态模式（ATTITUDE）内部状态
        # 目标位置/目标姿态相互独立，避免“旋转带着末端点漂移”与“平移带着姿态倾斜”
        # ==========================
        self._att_mode = JoyConAttitudeMode(self, preferred_side="right")
        self._att_mode2 = JoyConAttitudeMode2(self, preferred_side="right")
        self._att_mode_variant: int = 1  # 1=JoyConAttitudeMode；2=JoyConAttitudeMode2
        # 双臂姿态模式：仅在 ATTITUDE 下启用；右手柄控制本控制器(Arm1)，左手柄控制 Arm2 控制器
        self._dual_attitude_enabled: bool = False
        self._arm2_controller: Optional["JoyConArmController"] = None
        self._att_last_has_input_arm1: bool = False
        self._att_last_has_input_arm2: bool = False
        self._joint_state_initialized: bool = False
        self._joint_mode_anchor_dirty: bool = True
        self._control_start_guard_active: bool = False
        self._control_start_guard_neutral_since: Optional[float] = None
        self._control_start_guard_last_log: float = 0.0
        self._stick_centers = {
            "left": {"horizontal": 2048.0, "vertical": 2048.0},
            "right": {"horizontal": 2048.0, "vertical": 2048.0},
        }
        self._startup_stick_sample = None
        self._input_watchdog_tripped = False
        self._input_watchdog_last_log = 0.0
        self._safety_stop_lock = threading.Lock()

    # ------------------------------------------------------------------
        # 姿态模式实现选择（TCP模式 / 关节模式）
    # ------------------------------------------------------------------
    def set_attitude_mode2_enabled(self, enabled: bool) -> None:
        """
        姿态模式实现切换（建议在启用姿态模式前设置）：
        - False: 使用原 `JoyConAttitudeMode`
        - True : 使用 `JoyConAttitudeMode2`（关节模式：IMU 映射 J1/J5/J6 + 基坐标平移）
        """
        # 安全：运行中的姿态模式禁止热切换（避免旧目标/新目标同时生效造成突跳）
        try:
            if bool(getattr(self, "running", False)) and (getattr(self, "control_mode", None) == ControlMode.ATTITUDE):
                self._log("⚠️ 姿态模式运行中不允许切换模式2：请先关闭姿态模式后再切换。")
                return
        except Exception:
            pass
        try:
            self._att_mode_variant = 2 if bool(enabled) else 1
        except Exception:
            self._att_mode_variant = 1
        # 双臂姿态：同步给 arm2（若已创建）
        try:
            if getattr(self, "_arm2_controller", None) is not None:
                self._arm2_controller._att_mode_variant = int(self._att_mode_variant)
        except Exception:
            pass
        # 双保险：切换实现时，重置两套姿态模块状态，避免旧锚点/旧目标残留造成“打架”
        try:
            if hasattr(self, "_att_mode") and hasattr(self._att_mode, "reset_state"):
                self._att_mode.reset_state()
        except Exception:
            pass
        try:
            if hasattr(self, "_att_mode2") and hasattr(self._att_mode2, "reset_state"):
                self._att_mode2.reset_state()
        except Exception:
            pass
        try:
            if getattr(self, "_arm2_controller", None) is not None:
                try:
                    if hasattr(self._arm2_controller, "_att_mode") and hasattr(self._arm2_controller._att_mode, "reset_state"):
                        self._arm2_controller._att_mode.reset_state()
                except Exception:
                    pass
                try:
                    if hasattr(self._arm2_controller, "_att_mode2") and hasattr(self._arm2_controller._att_mode2, "reset_state"):
                        self._arm2_controller._att_mode2.reset_state()
                except Exception:
                    pass
        except Exception:
            pass

    def _get_att_mode(self):
        try:
            if int(getattr(self, "_att_mode_variant", 1)) == 2:
                return self._att_mode2
        except Exception:
            pass
        return self._att_mode

    # ------------------------------------------------------------------
    # 数据采集按键回调设置
    # ------------------------------------------------------------------
    def set_right_stick_callback(self, callback):
        """
        设置右摇杆按下回调函数
        用于数据采集中的开始/停止录制
        
        Args:
            callback: 回调函数，当右摇杆按下时调用（无参数）
        """
        self._right_stick_callback = callback
    
    def set_r_zr_callback(self, callback):
        """
        设置 R + ZR 同时按回调函数
        用于数据采集中的保存并退出
        
        Args:
            callback: 回调函数，当 R + ZR 同时按下时调用（无参数）
        """
        self._r_zr_callback = callback
    
    def clear_data_collection_callbacks(self):
        """清除所有数据采集回调"""
        self._right_stick_callback = None
        self._r_zr_callback = None

    # ------------------------------------------------------------------
    # 数据采集按键触发器配置（把按钮映射放到上层可调）
    # ------------------------------------------------------------------

    def _normalize_data_collection_trigger(self, trigger, *, default_side: str = "right"):
        """
        将多种触发器写法统一为: (side, (btn1, btn2, ...))
        - 单键：("right", ("sr",))
        - 组合键：("right", ("r","zr"))
        """
        if trigger is None:
            return None
        side = str(default_side or "right").strip().lower() or "right"

        # tuple / list: (side, button) 或 (side, (b1,b2))
        if isinstance(trigger, (tuple, list)) and len(trigger) == 2:
            s, b = trigger[0], trigger[1]
            try:
                side = str(s).strip().lower() or side
            except Exception:
                pass
            if isinstance(b, (tuple, list)):
                buttons = tuple(str(x).strip().lower() for x in b if str(x).strip())
            else:
                bs = str(b).strip()
                if "+" in bs:
                    buttons = tuple(x.strip().lower() for x in bs.split("+") if x.strip())
                else:
                    buttons = (bs.lower(),) if bs else tuple()
            return (side, buttons) if buttons else None

        # str: "sr" / "r+zr" / "plus"
        if isinstance(trigger, str):
            s = trigger.strip()
            if not s:
                return None
            if "+" in s:
                buttons = tuple(x.strip().lower() for x in s.split("+") if x.strip())
            else:
                buttons = (s.lower(),)
            return (side, buttons)

        return None

    def configure_data_collection_triggers(
        self,
        *,
        record_trigger=None,
        save_exit_trigger=None,
        consume_buttons: bool | None = None,
        default_side: str = "right",
    ) -> None:
        """
        配置“数据采集触发键”，用于 LeRobot 等场景自定义“开始/停止录制”和“保存退出”按键。

        Args:
            record_trigger: 触发 _right_stick_callback 的按键（默认 right_stick）
            save_exit_trigger: 触发 _r_zr_callback 的按键/组合键（默认 r+zr）
            consume_buttons: 触发后是否吞掉该按键的“上升沿事件”，避免同帧触发其它功能
            default_side: 省略 side 时默认使用的 Joy-Con 侧（right/left）
        """
        try:
            if record_trigger is not None:
                trig = self._normalize_data_collection_trigger(record_trigger, default_side=default_side)
                if trig is not None:
                    self._data_collection_record_trigger = trig
            if save_exit_trigger is not None:
                trig = self._normalize_data_collection_trigger(save_exit_trigger, default_side=default_side)
                if trig is not None:
                    self._data_collection_save_exit_trigger = trig
            if consume_buttons is not None:
                self._data_collection_consume_buttons = bool(consume_buttons)
        except Exception:
            pass

    def get_data_collection_triggers(self) -> dict:
        """返回当前数据采集触发器配置（调试用）。"""
        return {
            "record_trigger": getattr(self, "_data_collection_record_trigger", None),
            "save_exit_trigger": getattr(self, "_data_collection_save_exit_trigger", None),
            "consume_buttons": bool(getattr(self, "_data_collection_consume_buttons", True)),
        }

    # ------------------------------------------------------------------
    # 通用按钮映射配置（上层可覆盖所有 edge 按钮）
    # ------------------------------------------------------------------
    def configure_button_mapping(
        self,
        mapping: Optional[Dict[str, Dict[str, Any]]] = None,
        *,
        enabled: Optional[bool] = None,
        disable_default: Optional[bool] = None,
        consume_buttons: Optional[bool] = None,
        replace: bool = False,
    ) -> None:
        """
        配置可自定义按钮映射（按上下文区分）：

        mapping schema:
        {
          "base": {
            "right.x": "toggle_mode",
            "right.home": "emergency_stop",
            "left.capture": {"action": "save_position", "target": "self"},
          },
          "attitude": {
            "right.x": {"action": "att_toggle_imu_pause", "target": "right_binding"},
            "left.left": {"action": "att_toggle_imu_pause", "target": "left_binding"},
            "right.a": {"action": "close_gripper", "target": "right_binding"},
          }
        }

        action 支持：
        - 内置动作字符串（见 `_execute_mapped_action`）
        - dict 形式：{"action": "...", "target": "..."}，target 可选
          - self / arm2 / right_binding / left_binding
        """
        try:
            if enabled is not None:
                self._custom_button_mapping_enabled = bool(enabled)
            if disable_default is not None:
                self._custom_button_mapping_disable_default = bool(disable_default)
            if consume_buttons is not None:
                self._custom_button_mapping_consume_buttons = bool(consume_buttons)

            if mapping is None:
                return

            if replace:
                self._custom_button_mapping = {"base": {}, "attitude": {}}

            for ctx in ("base", "attitude"):
                sub = mapping.get(ctx, None) if isinstance(mapping, dict) else None
                if not isinstance(sub, dict):
                    continue
                if ctx not in self._custom_button_mapping or not isinstance(self._custom_button_mapping.get(ctx), dict):
                    self._custom_button_mapping[ctx] = {}
                for k, v in sub.items():
                    key = str(k).strip().lower()
                    if not key:
                        continue
                    self._custom_button_mapping[ctx][key] = v
        except Exception:
            pass

    def clear_button_mapping(self) -> None:
        """清空自定义按钮映射并关闭映射功能（恢复默认硬编码行为）。"""
        try:
            self._custom_button_mapping = {"base": {}, "attitude": {}}
            self._custom_button_mapping_enabled = False
            self._custom_button_mapping_disable_default = False
        except Exception:
            pass

    def get_button_mapping(self) -> Dict[str, Any]:
        """返回当前按钮映射配置（调试/导出用）。"""
        try:
            return {
                "enabled": bool(getattr(self, "_custom_button_mapping_enabled", False)),
                "disable_default": bool(getattr(self, "_custom_button_mapping_disable_default", False)),
                "consume_buttons": bool(getattr(self, "_custom_button_mapping_consume_buttons", True)),
                "mapping": dict(getattr(self, "_custom_button_mapping", {"base": {}, "attitude": {}})),
            }
        except Exception:
            return {"enabled": False, "disable_default": False, "consume_buttons": True, "mapping": {"base": {}, "attitude": {}}}

    def register_button_action_handler(self, action_name: str, handler: Callable[..., Any]) -> None:
        """注册自定义动作处理器，供按钮映射 action=action_name 时调用。"""
        try:
            name = str(action_name).strip()
            if not name:
                return
            self._custom_button_action_handlers[name] = handler
        except Exception:
            pass

    def unregister_button_action_handler(self, action_name: str) -> None:
        """取消注册自定义动作处理器。"""
        try:
            name = str(action_name).strip()
            if name in self._custom_button_action_handlers:
                del self._custom_button_action_handlers[name]
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 兼容/自愈：旧实例缺少字段时自动补齐，避免线程崩溃
    # ------------------------------------------------------------------
    def _ensure_runtime_attrs(self) -> None:
        """
        GUI 热更新/旧对象残留时，可能出现 __init__ 未执行导致属性缺失。
        本方法用于在关键路径补齐必要字段，避免 AttributeError 让控制线程中断。
        """
        try:
            if not hasattr(self, "on_status_message"):
                self.on_status_message = None
            if not hasattr(self, "on_mode_changed"):
                self.on_mode_changed = None
            if not hasattr(self, "on_position_changed"):
                self.on_position_changed = None
        except Exception:
            pass

        if not hasattr(self, "_single_left_control_enabled"):
            self._single_left_control_enabled = False
        if not hasattr(self, "_single_left_control_phase"):
            self._single_left_control_phase = "translation"
        if not hasattr(self, "_single_left_no_motion_since"):
            self._single_left_no_motion_since = None
        if not hasattr(self, "_single_left_no_motion_last_log"):
            self._single_left_no_motion_last_log = 0.0

        try:
            if not hasattr(self, "_direct_last_cmd_joints"):
                self._direct_last_cmd_joints = None
            if not hasattr(self, "_direct_dt_eff_prev"):
                self._direct_dt_eff_prev = None
            if not hasattr(self, "_direct_last_speed_rpm"):
                self._direct_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
        except Exception:
            pass

        # Mode2 速度跟随缓存（缺失会导致速度模式低通取不到历史值）
        try:
            if not hasattr(self, "_att2_last_speed_rpm"):
                self._att2_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
        except Exception:
            pass

        try:
            if not hasattr(self, "_dpad_last_cmd_rpm"):
                self._dpad_last_cmd_rpm = {5: 0.0, 6: 0.0}
            if not hasattr(self, "_dpad_last_send_t"):
                self._dpad_last_send_t = {5: 0.0, 6: 0.0}
            if not hasattr(self, "_dpad_last_feedback_t"):
                self._dpad_last_feedback_t = {5: 0.0, 6: 0.0}
        except Exception:
            pass

        # 基础笛卡尔 speed 模式缓存（缺失会导致摇杆/R/ZR/L/ZL 路径直接报错）
        try:
            if not hasattr(self, "_cart_last_speed_rpm"):
                self._cart_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
            if not hasattr(self, "_cart_last_speed_send_t"):
                self._cart_last_speed_send_t = 0.0
            if not hasattr(self, "_cart_speed_filtered_target_rpm"):
                self._cart_speed_filtered_target_rpm = {}
            if not hasattr(self, "_cart_position_rpm_envelope"):
                self._cart_position_rpm_envelope = 0.0
            if not hasattr(self, "_cartesian_speed_release_state"):
                self._cartesian_speed_release_state = None
            if not hasattr(self, "_cartesian_position_release_state"):
                self._cartesian_position_release_state = None
            if not hasattr(self, "_cartesian_shaped_twist"):
                self._cartesian_shaped_twist = {
                    "linear_velocity_mm_s": [0.0, 0.0, 0.0],
                    "angular_velocity_deg_s": [0.0, 0.0, 0.0],
                }
            if not hasattr(self, "_cartesian_last_input_twist"):
                self._cartesian_last_input_twist = {
                    "linear_velocity_mm_s": [0.0, 0.0, 0.0],
                    "angular_velocity_deg_s": [0.0, 0.0, 0.0],
                }
        except Exception:
            pass

        # speed 模式/平滑状态缓存
        try:
            if not hasattr(self, "_joint_last_speed_rpm"):
                self._joint_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
            if not hasattr(self, "_joint_last_feedback_t"):
                self._joint_last_feedback_t = {i: 0.0 for i in range(1, 7)}
            if not hasattr(self, "_cart_last_cmd_joints"):
                self._cart_last_cmd_joints = None
            if not hasattr(self, "_cartesian_servo"):
                self._cartesian_servo = None
            if not hasattr(self, "_cartesian_servo_last_feedback"):
                self._cartesian_servo_last_feedback = 0.0
            if not hasattr(self, "_high_rate_active"):
                self._high_rate_active = False
            if not hasattr(self, "_high_rate_degrade_reason"):
                self._high_rate_degrade_reason = "尚未完成固件能力探测"
            if not hasattr(self, "_control_dt_s"):
                self._control_dt_s = 1.0 / 40.0
            if not hasattr(self, "_rate_window_started"):
                self._rate_window_started = time.monotonic()
            if not hasattr(self, "_rate_window_ticks"):
                self._rate_window_ticks = 0
            if not hasattr(self, "_actual_command_hz"):
                self._actual_command_hz = 0.0
            if not hasattr(self, "_actual_scheduler_hz"):
                self._actual_scheduler_hz = 0.0
            if not hasattr(self, "_command_send_window_started"):
                self._command_send_window_started = time.monotonic()
            if not hasattr(self, "_command_send_window_count"):
                self._command_send_window_count = 0
            if not hasattr(self, "_feedback_updates"):
                self._feedback_updates = 0
            if not hasattr(self, "_feedback_rate_started"):
                self._feedback_rate_started = time.monotonic()
            if not hasattr(self, "_feedback_rate_count"):
                self._feedback_rate_count = 0
            if not hasattr(self, "_actual_feedback_hz"):
                self._actual_feedback_hz = 0.0
            if not hasattr(self, "_stale_feedback_count"):
                self._stale_feedback_count = 0
            if not hasattr(self, "_feedback_snapshot_lock"):
                self._feedback_snapshot_lock = threading.Lock()
            if not hasattr(self, "_feedback_snapshot"):
                self._feedback_snapshot = None
            if not hasattr(self, "_feedback_snapshot_signature"):
                self._feedback_snapshot_signature = None
            if not hasattr(self, "_feedback_consumed_signature"):
                self._feedback_consumed_signature = None
            if not hasattr(self, "_feedback_worker_stop"):
                self._feedback_worker_stop = threading.Event()
            if not hasattr(self, "_feedback_worker_thread"):
                self._feedback_worker_thread = None
            if not hasattr(self, "_joint_last_targets"):
                self._joint_last_targets = None
            if not hasattr(self, "_ws_clamp_last_log_t"):
                self._ws_clamp_last_log_t = 0.0
            if not hasattr(self, "_output_angle_cache"):
                self._output_angle_cache = {}
            if not hasattr(self, "_joint_state_initialized"):
                self._joint_state_initialized = False
            if not hasattr(self, "_joint_mode_anchor_dirty"):
                self._joint_mode_anchor_dirty = True
            if not hasattr(self, "_control_start_guard_active"):
                self._control_start_guard_active = False
            if not hasattr(self, "_control_start_guard_neutral_since"):
                self._control_start_guard_neutral_since = None
            if not hasattr(self, "_control_start_guard_last_log"):
                self._control_start_guard_last_log = 0.0
            if not hasattr(self, "_stick_centers"):
                self._stick_centers = {
                    "left": {"horizontal": 2048.0, "vertical": 2048.0},
                    "right": {"horizontal": 2048.0, "vertical": 2048.0},
                }
            if not hasattr(self, "_startup_stick_sample"):
                self._startup_stick_sample = None
            if not hasattr(self, "_input_watchdog_tripped"):
                self._input_watchdog_tripped = False
            if not hasattr(self, "_input_watchdog_last_log"):
                self._input_watchdog_last_log = 0.0
            if not hasattr(self, "_safety_stop_lock"):
                self._safety_stop_lock = threading.Lock()
            if not hasattr(self, "_output_command_lock"):
                self._output_command_lock = threading.RLock()
            if not hasattr(self, "_control_transition_lock"):
                self._control_transition_lock = threading.Lock()
            if not hasattr(self, "_control_transition_active"):
                self._control_transition_active = False
            if not hasattr(self, "_control_owner"):
                self._control_owner = "base_cartesian"
            if not hasattr(self, "_active_output_source"):
                self._active_output_source = "idle"
            if not hasattr(self, "_motion_diagnostics"):
                self._motion_diagnostics = {
                    "rejection_count": 0,
                    "last_rejection_reason": "",
                    "last_rejection_monotonic": 0.0,
                }
            if not hasattr(self, "_feedback_snapshots"):
                self._feedback_snapshots = {}
            if not hasattr(self, "_feedback_io_lock"):
                self._feedback_io_lock = threading.RLock()
            if not hasattr(self, "_basic_feedback_stop"):
                self._basic_feedback_stop = threading.Event()
            if not hasattr(self, "_basic_feedback_thread"):
                self._basic_feedback_thread = None
            if not hasattr(self, "_last_cartesian_feedback_cache_signature"):
                self._last_cartesian_feedback_cache_signature = None
            if not hasattr(self, "_cartesian_last_sent_target_joints"):
                self._cartesian_last_sent_target_joints = None
            if not hasattr(self, "_joycon_cartesian_servo"):
                self._joycon_cartesian_servo = None
            if not hasattr(self, "_joycon_cartesian_servo_kinematics_id"):
                self._joycon_cartesian_servo_kinematics_id = None
            if not hasattr(self, "_joycon_cartesian_servo_mode"):
                self._joycon_cartesian_servo_mode = None
            if not hasattr(self, "_motor_runtime_config_cache"):
                self._motor_runtime_config_cache = {}
            if not hasattr(self, "_test_logger"):
                self._test_logger = None
            if not hasattr(self, "control_thread"):
                self.control_thread = None
        except Exception:
            pass

        # 数据采集回调函数（兼容旧对象）
        try:
            if not hasattr(self, "_right_stick_callback"):
                self._right_stick_callback = None
            if not hasattr(self, "_r_zr_callback"):
                self._r_zr_callback = None
            if not hasattr(self, "_last_right_stick_state"):
                self._last_right_stick_state = False
            if not hasattr(self, "_last_r_zr_state"):
                self._last_r_zr_state = False
            if not hasattr(self, "_data_collection_record_trigger"):
                self._data_collection_record_trigger = ("right", ("right_stick",))
            if not hasattr(self, "_data_collection_save_exit_trigger"):
                self._data_collection_save_exit_trigger = ("right", ("r", "zr"))
            if not hasattr(self, "_data_collection_consume_buttons"):
                self._data_collection_consume_buttons = True
            if not hasattr(self, "_data_collection_last_record_state"):
                self._data_collection_last_record_state = False
            if not hasattr(self, "_data_collection_last_save_exit_state"):
                self._data_collection_last_save_exit_state = False
            if not hasattr(self, "_custom_button_mapping_enabled"):
                self._custom_button_mapping_enabled = False
            if not hasattr(self, "_custom_button_mapping_disable_default"):
                self._custom_button_mapping_disable_default = False
            if not hasattr(self, "_custom_button_mapping"):
                self._custom_button_mapping = {"base": {}, "attitude": {}}
            if not hasattr(self, "_custom_button_mapping_consume_buttons"):
                self._custom_button_mapping_consume_buttons = True
            if not hasattr(self, "_custom_button_action_handlers"):
                self._custom_button_action_handlers = {}
        except Exception:
            pass

    # ------------------------------------------------------------------
    # 配置读取（方向/减速比）：必须与“当前控制器绑定的机械臂”一致，不能依赖全局 active_arm_index
    # ------------------------------------------------------------------
    def _get_motor_direction(self, motor_id: int) -> int:
            cache = getattr(self, "_motor_runtime_config_cache", {}) or {}
            if self._motor_runtime_cache_is_current():
                cached = (cache.get("directions") or {}).get(int(motor_id))
                if cached is not None:
                    return int(cached)
            try:
                mcm = getattr(self, "motor_config_manager", None)
                if mcm is None:
                    return 1
                arm = int(getattr(self, "_arm_index_for_config", 1) or 1)
                # 兼容旧版本 motor_config_manager：可能不支持 arm_index 参数
                try:
                    return int(mcm.get_motor_direction(int(motor_id), arm_index=int(arm)))
                except TypeError:
                    return int(mcm.get_motor_direction(int(motor_id)))
            except Exception:
                return 1


    def _get_motor_reducer_ratio(self, motor_id: int) -> float:
            cache = getattr(self, "_motor_runtime_config_cache", {}) or {}
            if self._motor_runtime_cache_is_current():
                cached = (cache.get("ratios") or {}).get(int(motor_id))
                if cached is not None:
                    return float(cached)
            try:
                mcm = getattr(self, "motor_config_manager", None)
                if mcm is None:
                    return 1.0
                return float(mcm.get_motor_reducer_ratio(int(motor_id)))
            except Exception:
                return 1.0

    
    def _basic_cartesian_command_rotation(self) -> np.ndarray:
            """Return the current commanded TCP orientation expressed in the base frame."""
            servo = getattr(self, "_joycon_cartesian_servo", None)
            candidates = [
                getattr(servo, "command_transform", None),
                getattr(self, "_cart_target_transform", None),
            ]
            for transform in candidates:
                try:
                    matrix = np.asarray(transform, dtype=float)
                    if matrix.shape == (4, 4) and np.all(np.isfinite(matrix)):
                        return matrix[:3, :3].copy()
                except Exception:
                    continue
    
            try:
                transform = np.asarray(
                    self.kinematics.forward_kinematics(self.current_joint_angles),
                    dtype=float,
                )
                if transform.shape == (4, 4) and np.all(np.isfinite(transform)):
                    return transform[:3, :3].copy()
            except Exception:
                pass
            return np.eye(3, dtype=float)

    def _basic_cartesian_translation_frame(self) -> str:
            frame = str(self.params.get("cartesian_translation_frame", "base")).strip().lower()
            return "tcp" if frame == "tcp" else "base"

    def _basic_cartesian_translation_to_base(
            self,
            semantic_translation: Sequence[float],
        ) -> np.ndarray:
            """
            Convert the physical-controller translation semantics to a base-frame vector.
    
            semantic_translation is [forward, lateral, up].
            Base mode maps it to base [X, Y, Z].
            TCP mode uses the configured Mark-pro TCP axes:
            forward=TCP +Z, lateral=TCP -Y, up=TCP +X.
            """
            semantic = np.asarray(semantic_translation, dtype=float).reshape(3)
            if self._basic_cartesian_translation_frame() == "base":
                return semantic.copy()
    
            tcp_vector = np.array(
                [semantic[2], -semantic[1], semantic[0]],
                dtype=float,
            )
            return self._basic_cartesian_command_rotation() @ tcp_vector

    def _clip_basic_cartesian_workspace_increment(
            self,
            start_position: Sequence[float],
            requested_increment: Sequence[float],
        ) -> Tuple[np.ndarray, bool, float]:
            """
            Clip a basic-controller translation by uniformly scaling its increment.
    
            Unlike radial point projection, uniform scaling never rotates the user's
            requested direction. At a boundary an outward command stops, while an
            inward recovery command remains immediately available.
            """
            start = np.asarray(start_position, dtype=float).reshape(3)
            increment = np.asarray(requested_increment, dtype=float).reshape(3)
            if not np.all(np.isfinite(start)) or not np.all(np.isfinite(increment)):
                return start.copy(), True, 0.0
    
            scale = 1.0
            epsilon = 1e-9
    
            try:
                min_z = float(self.workspace_limits.get("min_z", -1e9))
                max_z = float(self.workspace_limits.get("max_z", 1e9))
                end_z = float(start[2] + increment[2])
                if start[2] > max_z + epsilon:
                    if increment[2] >= 0.0:
                        scale = 0.0
                elif start[2] < min_z - epsilon:
                    if increment[2] <= 0.0:
                        scale = 0.0
                elif increment[2] > 0.0 and end_z > max_z:
                    scale = min(scale, max(0.0, (max_z - start[2]) / increment[2]))
                elif increment[2] < 0.0 and end_z < min_z:
                    scale = min(scale, max(0.0, (min_z - start[2]) / increment[2]))
            except Exception:
                pass
    
            try:
                min_radius = float(self.workspace_limits.get("min_radius", 0.0))
                max_radius = float(self.workspace_limits.get("max_radius", 1e9))
                start_xy = start[:2]
                increment_xy = increment[:2]
                start_radius = float(np.linalg.norm(start_xy))
                end_radius = float(np.linalg.norm(start_xy + increment_xy))
    
                if start_radius > max_radius + epsilon:
                    if end_radius >= start_radius - epsilon:
                        scale = 0.0
                elif end_radius > max_radius + epsilon:
                    a = float(np.dot(increment_xy, increment_xy))
                    b = 2.0 * float(np.dot(start_xy, increment_xy))
                    c = float(np.dot(start_xy, start_xy) - max_radius * max_radius)
                    discriminant = max(0.0, b * b - 4.0 * a * c)
                    if a > epsilon:
                        roots = (
                            (-b - math.sqrt(discriminant)) / (2.0 * a),
                            (-b + math.sqrt(discriminant)) / (2.0 * a),
                        )
                        crossings = [root for root in roots if -epsilon <= root <= 1.0 + epsilon]
                        scale = min(scale, max(0.0, min(crossings))) if crossings else 0.0
    
                if min_radius > 0.0:
                    if start_radius < min_radius - epsilon:
                        if end_radius <= start_radius + epsilon:
                            scale = 0.0
                    elif end_radius < min_radius - epsilon:
                        a = float(np.dot(increment_xy, increment_xy))
                        b = 2.0 * float(np.dot(start_xy, increment_xy))
                        c = float(np.dot(start_xy, start_xy) - min_radius * min_radius)
                        discriminant = max(0.0, b * b - 4.0 * a * c)
                        if a > epsilon:
                            roots = (
                                (-b - math.sqrt(discriminant)) / (2.0 * a),
                                (-b + math.sqrt(discriminant)) / (2.0 * a),
                            )
                            crossings = [root for root in roots if -epsilon <= root <= 1.0 + epsilon]
                            scale = min(scale, max(0.0, min(crossings))) if crossings else 0.0
            except Exception:
                pass
    
            scale = max(0.0, min(1.0, float(scale)))
            return start + increment * scale, scale < 1.0 - 1e-9, scale

    def _execute_basic_cartesian_servo(
            self,
            *,
            linear_velocity_mm_s,
            angular_velocity_deg_s,
            control_dt_s: Optional[float] = None,
            position_rpm_cap_override: Optional[float] = None,
        ) -> bool:
            """Run one fixed-rate TCP twist step for the basic Joy-Con controller."""
            servo_started = time.perf_counter()
            try:
                nominal_dt = 1.0 / max(1.0, self._configured_control_hz())
                dt = nominal_dt if control_dt_s is None else float(control_dt_s)
                dt = max(0.005, min(0.05, dt))
                mode = str(self.params.get("cartesian_drive_mode", "position")).strip().lower()
                if mode not in ("position", "speed"):
                    mode = "position"
    
                feedback_hz = float(self.params.get("cartesian_feedback_hz", 40.0) or 40.0)
                feedback_hz = 40.0 if not math.isfinite(feedback_hz) or feedback_hz <= 1.0 else feedback_hz
                feedback_updated = bool(
                    self._sync_joint_angles_from_feedback_cached(
                        only_if_new=True,
                        cache_ttl_s=1.0 / feedback_hz,
                        update_pose=False,
                    )
                )
                feedback_elapsed_ms = (time.perf_counter() - servo_started) * 1000.0
                self._cartesian_feedback_updated_this_frame = feedback_updated
    
                feedback = self.get_feedback_snapshot()
                if self.motors and int(feedback.get("expected_count", 0) or 0) > 0:
                    if not bool(feedback.get("complete", False)):
                        return self._reject_cartesian_motion(
                            "feedback_incomplete",
                            "⚠️ 关节反馈不完整，基础手柄笛卡尔命令未下发",
                        )
    
                current_joints = np.asarray(self.current_joint_angles, dtype=float).reshape(6)
                if not np.all(np.isfinite(current_joints)):
                    return self._reject_cartesian_motion("invalid_feedback_joints")
                servo = self._get_or_create_joycon_cartesian_servo()
                if servo.command_joints_deg is None or self._joycon_cartesian_servo_mode != mode:
                    servo.reset(current_joints)
                    self._joycon_cartesian_servo_mode = mode
                elif feedback_updated:
                    servo.correct_feedback(current_joints)
    
                max_motor_rpm = max(
                    8.0,
                    float(self.params.get("joint_max_speed", 200.0) or 200.0)
                    * float(self._get_current_speed_multiplier()),
                )
                joint_speed_caps = [
                    max_motor_rpm
                    * 6.0
                    / max(abs(float(self._get_motor_reducer_ratio(motor_id))), 1e-9)
                    for motor_id in range(1, 7)
                ]
    
                requested_linear_velocity = np.asarray(linear_velocity_mm_s, dtype=float).reshape(3)
                linear_velocity = requested_linear_velocity.copy()
                angular_velocity = np.asarray(angular_velocity_deg_s, dtype=float).reshape(3)
                command_transform = (
                    np.asarray(servo.command_transform, dtype=float).copy()
                    if servo.command_transform is not None
                    else self.kinematics.forward_kinematics(servo.command_joints_deg)
                )
                clamped_position, workspace_clamped, workspace_scale = (
                    self._clip_basic_cartesian_workspace_increment(
                        command_transform[:3, 3],
                        linear_velocity * dt,
                    )
                )
                if workspace_clamped:
                    linear_velocity = (
                        np.asarray(clamped_position, dtype=float).reshape(3)
                        - command_transform[:3, 3]
                    ) / dt
                    now = time.time()
                    if now - float(getattr(self, "_ws_clamp_last_log_t", 0.0) or 0.0) >= 1.5:
                        self._ws_clamp_last_log_t = now
                        self._log(
                            "⚠️ 已到达基础手柄工作空间边界，当前平移按原方向缩短或停止"
                        )
    
                result = servo.step(
                    linear_velocity_mm_s=linear_velocity,
                    angular_velocity_deg_s=angular_velocity,
                    dt_s=dt,
                    joint_speed_caps_deg_s=joint_speed_caps,
                    joint_limits_deg=self._get_runtime_hard_joint_limits(),
                )
    
                send_started = time.perf_counter()
                if mode == "position":
                    sent = self._cartesian_waypoint_position_follow_targets(
                        result.joints_deg.tolist(),
                        control_dt_s=dt,
                        planned_joint_velocity_deg_s=result.joint_velocity_deg_s,
                        rpm_cap_override=position_rpm_cap_override,
                    )
                    sent_target = getattr(self, "_cartesian_last_sent_target_joints", None)
                    if sent and sent_target is not None:
                        servo.command_joints_deg = np.asarray(sent_target, dtype=float).reshape(6)
                else:
                    sent = self._cartesian_speed_send_joint_velocity(
                        result.joint_velocity_deg_s,
                        control_dt_s=dt,
                    )
                send_elapsed_ms = (time.perf_counter() - send_started) * 1000.0
                if self.motors and not sent:
                    return self._reject_cartesian_motion(
                        "cartesian_servo_send_failed",
                        "⚠️ 基础手柄笛卡尔伺服下发失败，已停止本帧",
                    )
    
                self._cart_last_cmd_joints = np.asarray(servo.command_joints_deg, dtype=float).copy()
                pose_from_transform = getattr(
                    self.kinematics,
                    "get_end_effector_pose_from_transform",
                    None,
                )
                if callable(pose_from_transform):
                    achieved_pose = pose_from_transform(result.achieved_transform)
                else:
                    achieved_pose = self.kinematics.get_end_effector_pose(result.joints_deg)
                if not self.motors:
                    self.current_joint_angles = result.joints_deg.tolist()
                self.current_position = np.asarray(achieved_pose["position"], dtype=float)
                self.current_orientation = np.asarray(achieved_pose["euler_angles"], dtype=float)
                self._record_test_log(
                    "joycon_cartesian_servo_step",
                    protocol=f"joycon_cartesian_dls_{mode}",
                    drive_mode=mode,
                    control_dt_s=float(dt),
                    requested_linear_velocity_mm_s=requested_linear_velocity.tolist(),
                    linear_velocity_mm_s=linear_velocity.tolist(),
                    angular_velocity_deg_s=angular_velocity.tolist(),
                    target_joints_deg=result.joints_deg.tolist(),
                    joint_velocity_deg_s=result.joint_velocity_deg_s.tolist(),
                    requested_tcp_mm=result.requested_transform[:3, 3].tolist(),
                    achieved_tcp_mm=result.achieved_transform[:3, 3].tolist(),
                    translation_error_mm=result.translation_error_mm.tolist(),
                    rotation_error_deg=result.rotation_error_deg.tolist(),
                    condition_number=float(result.condition_number),
                    damping=float(result.damping),
                    speed_scale=float(result.speed_scale),
                    limit_scale=float(result.limit_scale),
                    workspace_clamped=bool(workspace_clamped),
                    workspace_scale=float(workspace_scale),
                    feedback_updated=bool(feedback_updated),
                    solve_elapsed_ms=float(result.elapsed_ms),
                    feedback_elapsed_ms=float(feedback_elapsed_ms),
                    send_elapsed_ms=float(send_elapsed_ms),
                    total_elapsed_ms=float((time.perf_counter() - servo_started) * 1000.0),
                )
                return True
            except Exception as error:
                return self._reject_cartesian_motion(
                    "basic_cartesian_servo_failed",
                    f"⚠️ 基础手柄笛卡尔伺服失败: {error}",
                )

    def _feedback_for_test_log(self) -> Dict[str, Any]:
            """Read diagnostics defensively; logging must never affect motion safety."""
            try:
                return self.get_feedback_snapshot()
            except Exception:
                return {}

    def _get_or_create_joycon_cartesian_servo(self) -> JoyconCartesianServo:
            """Return the basic Joy-Con Cartesian servo without importing Quest code."""
            self._ensure_runtime_attrs()
            if self.kinematics is None:
                raise RuntimeError("Cartesian kinematics unavailable")
            kinematics_id = id(self.kinematics)
            if (
                self._joycon_cartesian_servo is None
                or self._joycon_cartesian_servo_kinematics_id != kinematics_id
            ):
                self._joycon_cartesian_servo = JoyconCartesianServo(self.kinematics)
                self._joycon_cartesian_servo_kinematics_id = kinematics_id
                self._joycon_cartesian_servo_mode = None
            return self._joycon_cartesian_servo

    def _get_runtime_hard_joint_limits(self):
            cache = getattr(self, "_motor_runtime_config_cache", {}) or {}
            limits = cache.get("hard_limits") if self._motor_runtime_cache_is_current() else None
            if isinstance(limits, list) and len(limits) == 6:
                return [tuple(item) for item in limits]
            return [self._get_hard_joint_limits(index) for index in range(6)]

    def _hold_joint_control_on_release(self):
            """关节摇杆松开时停止旧目标，并把下一次增量重新锚定到真实反馈。"""
            transition_started = False
            transition_success = False
            try:
                if str(self.params.get("joint_drive_mode", "position")).strip().lower() == "speed":
                    self._joint_speed_soft_stop()
                else:
                    # 位置点控制若不取消最后一个目标，电机会在松手后继续追赶目标领先量。
                    self._immediate_stop_all_motors()
            finally:
                # 不在松手边沿同步阻塞式反馈；标脏后由下一次有效输入执行安全锚定。
                self._mark_joint_anchor_dirty()
                self._reset_joint_control_targets(anchor_to_current=True)

    def _motor_runtime_cache_is_current(self) -> bool:
            cache = getattr(self, "_motor_runtime_config_cache", {}) or {}
            arm = 2 if int(getattr(self, "_arm_index_for_config", 1) or 1) == 2 else 1
            return bool(
                cache
                and int(cache.get("arm_index", 0) or 0) == arm
                and int(cache.get("manager_id", -1)) == id(getattr(self, "motor_config_manager", None))
            )

    def _record_test_log(self, event: str, **data: Any) -> bool:
            logger = getattr(self, "_test_logger", None)
            if logger is None:
                return False
            try:
                return bool(logger.record(
                    event,
                    arm_index=int(getattr(self, "_arm_index_for_config", 1) or 1),
                    control_mode=getattr(getattr(self, "control_mode", None), "name", str(getattr(self, "control_mode", ""))),
                    control_owner=str(getattr(self, "_control_owner", "")),
                    active_output_source=str(getattr(self, "_active_output_source", "idle")),
                    **data,
                ))
            except Exception:
                return False

    @staticmethod
    def _attitude_diagnostic_input(status: dict) -> Dict[str, Any]:
        """Return the complete normalized input snapshot without retaining mutable HID data."""
        state = status or {}
        return {
            "present": bool(state.get("_present", True)),
            "buttons": dict(state.get("buttons") or {}),
            "analog_stick": dict(state.get("analog_stick") or {}),
            "accel": dict(state.get("accel") or {}),
            "gyro": dict(state.get("gyro") or {}),
            "gyro_unit": str(state.get("_gyro_unit", "") or ""),
            "battery": state.get("battery"),
        }

    def _record_attitude_diagnostic_frame(self, left_status: dict, right_status: dict, *, has_input: bool) -> None:
        """Record one complete teleoperation decision frame when diagnostic logging is active."""
        try:
            mode = self._get_att_mode()
            self._record_test_log(
                "attitude_decision_frame",
                selected_variant=int(getattr(self, "_att_mode_variant", 1) or 1),
                preferred_side=str(getattr(mode, "preferred_side", "") or ""),
                clutch={
                    "pressed": bool(getattr(mode, "_clutch_pressed", False)),
                    "ready": bool(getattr(mode, "_clutch_ready", False)),
                    "settle_frames": int(getattr(mode, "_clutch_settle_frames", 0) or 0),
                    "button_right": str(self.params.get("attitude_clutch_button_right", "y")),
                    "button_left": str(self.params.get("attitude_clutch_button_left", "up")),
                    "last_error": str(getattr(mode, "_clutch_last_error", "") or ""),
                },
                home={
                    "pressed": bool(getattr(mode, "_home_pressed", False)),
                    "cooldown_until": float(getattr(mode, "_home_cooldown_until", 0.0) or 0.0),
                },
                imu_paused=bool(getattr(mode, "imu_paused", False)),
                has_input=bool(has_input),
                left_input=self._attitude_diagnostic_input(left_status),
                right_input=self._attitude_diagnostic_input(right_status),
                current_joints_deg=list(getattr(self, "current_joint_angles", []) or []),
                motion_diagnostics=self.get_motion_diagnostics(),
            )
        except Exception:
            # Diagnostics must never perturb the safety/control path.
            pass

    def _refresh_motor_runtime_config_cache(self) -> Dict[str, Any]:
            """Load immutable per-run motor conversion data outside the control hot path."""
            manager = getattr(self, "motor_config_manager", None)
            arm = 2 if int(getattr(self, "_arm_index_for_config", 1) or 1) == 2 else 1
            ratios = {}
            directions = {}
            for motor_id in range(1, 7):
                try:
                    ratio = float(manager.get_motor_reducer_ratio(motor_id)) if manager else 1.0
                    ratios[motor_id] = ratio if math.isfinite(ratio) and abs(ratio) > 1e-9 else 1.0
                except Exception:
                    ratios[motor_id] = 1.0
                try:
                    if manager is None:
                        direction = 1
                    else:
                        try:
                            direction = int(manager.get_motor_direction(motor_id, arm_index=arm))
                        except TypeError:
                            direction = int(manager.get_motor_direction(motor_id))
                    directions[motor_id] = -1 if direction < 0 else 1
                except Exception:
                    directions[motor_id] = 1
    
            hard_limits = [
                tuple(float(value) for value in self._get_hard_joint_limits(index))
                for index in range(6)
            ]
            cache = {
                "manager_id": id(manager),
                "arm_index": arm,
                "ratios": ratios,
                "directions": directions,
                "hard_limits": hard_limits,
                "refreshed_monotonic": time.monotonic(),
            }
            self._motor_runtime_config_cache = cache
            return cache

    def get_joint_control_capabilities(self) -> Dict[str, Any]:
            """Describe configured joint path and readiness without reading hardware."""
            self._ensure_runtime_attrs()
            drive_mode = str(self.params.get("joint_drive_mode", "position")).strip().lower()
            motor_count = len([motor_id for motor_id in range(1, 7) if motor_id in (self.motors or {})])
            snapshot = self.get_feedback_snapshot()
            reasons = []
            if drive_mode not in {"position", "speed"}:
                reasons.append("unsupported_drive_mode")
            if motor_count != 6:
                reasons.append("six_motors_required")
            if self.motor_config_manager is None:
                reasons.append("motor_config_unavailable")
            if self.kinematics is None:
                reasons.append("kinematics_unavailable")
            if not bool(snapshot.get("complete", False)):
                reasons.append("complete_feedback_required")
            return {
                "selected_drive_mode": drive_mode,
                "supported_drive_modes": ["position", "speed"],
                "position_protocol": "direct_position" if bool(self.params.get("joint_use_direct_mode", True)) else "trapezoid_position",
                "motor_count": motor_count,
                "feedback_complete": bool(snapshot.get("complete", False)),
                "ready": not reasons,
                "reasons": reasons,
                "hardware_validated": False,
            }

    def get_test_logging_status(self) -> Dict[str, Any]:
            logger = getattr(self, "_test_logger", None)
            if logger is None:
                return {"active": False, "session_dir": "", "written_records": 0, "dropped_records": 0, "writer_errors": 0, "queued_records": 0}
            return logger.status()

    def start_test_logging(self, root_dir: Optional[str] = None) -> Dict[str, Any]:
            """Start a persistent, asynchronous Joy-Con diagnostic session."""
            self._ensure_runtime_attrs()
            if self._test_logger is None:
                self._test_logger = JoyconTestLogger()
            logger = self._test_logger
            metadata = {
                "controller": "JoyConArmController",
                "arm_index": int(getattr(self, "_arm_index_for_config", 1) or 1),
                "control_hz": self.params.get("control_hz"),
                "cartesian_control_hz": self.params.get("cartesian_control_hz"),
                "cartesian_feedback_hz": self.params.get("cartesian_feedback_hz"),
                "params_snapshot": dict(self.params),
                "joint_limits_snapshot": [list(limit) for limit in self.joint_limits],
                "workspace_limits_snapshot": dict(self.workspace_limits),
                "motor_ids": sorted(int(key) for key in (self.motors or {}).keys()),
            }
            status = logger.start(root_dir=root_dir, metadata=metadata)
    
            def _raw_report(side, payload, input_monotonic, sequence):
                logger.record(
                    "hid_report",
                    side=str(side),
                    report_hex=bytes(payload).hex(),
                    report_length=len(payload),
                    input_monotonic=float(input_monotonic),
                    input_sequence=int(sequence),
                )
    
            try:
                self.joycon.set_raw_report_callback(_raw_report)
            except Exception:
                pass
            arm2 = getattr(self, "_arm2_controller", None)
            if arm2 is not None:
                arm2._test_logger = logger
            self._record_test_log("logging_enabled", logger_status=status)
            return logger.status()

    def stop_test_logging(self, reason: str = "user_stop") -> Dict[str, Any]:
            logger = getattr(self, "_test_logger", None)
            if logger is None:
                return {"active": False, "session_dir": "", "written_records": 0, "dropped_records": 0}
            self._record_test_log("logging_disabled", reason=str(reason))
            try:
                self.joycon.set_raw_report_callback(None)
            except Exception:
                pass
            arm2 = getattr(self, "_arm2_controller", None)
            if arm2 is not None:
                arm2._test_logger = None
            return logger.stop(reason=str(reason))

    def set_arm(self, motors, motor_config_manager, kinematics, mujoco_controller=None, arm_index: int = None):
        """
        设置机械臂相关对象
        
        Args:
            motors: 电机字典 {motor_id: ZDTMotorController}
            motor_config_manager: 电机配置管理器
            kinematics: 运动学计算器
            mujoco_controller: MuJoCo控制器（可选）
        """
        self.motors = motors
        self.motor_config_manager = motor_config_manager
        self.kinematics = kinematics
        self.mujoco_controller = mujoco_controller

        # 绑定到哪只臂，就固定用哪只臂的方向配置（避免“双臂姿态时臂1被臂2方向污染”）
        try:
            if arm_index is not None:
                ai = int(arm_index)
            else:
                # 兜底：沿用 motor_config_manager.active_arm_index（保持旧行为）
                ai = int(getattr(motor_config_manager, "active_arm_index", 1) or 1)
        except Exception:
            ai = 1
        self._arm_index_for_config = 2 if ai == 2 else 1
        self._refresh_motor_runtime_config_cache()
        
        # 同步当前关节角度
        self.sync_current_joint_angles()
        self._joint_mode_anchor_dirty = True
        # 初始化 S 曲线状态到当前角度
        try:
            self._joint_scurve_pos = np.array(self.current_joint_angles, dtype=float)
            self._joint_scurve_vel = np.zeros(6, dtype=float)
            self._joint_scurve_acc = np.zeros(6, dtype=float)
        except Exception:
            pass
        self._log("✅ 机械臂对象已设置")

    def _refresh_high_rate_feedback_snapshot_once(self) -> bool:
        """Refresh one real feedback snapshot outside the command loop."""
        self._ensure_runtime_attrs()
        motors = self.motors or {}
        if not self.running or not self._high_rate_active or len(motors) < 6:
            return False

        first_motor = next(
            (motors.get(mid) for mid in range(1, 7) if motors.get(mid)),
            None,
        )
        client = getattr(first_motor, "client", None) if first_motor is not None else None
        signature_getter = getattr(client, "get_feedback_snapshot_signature", None)

        joints = [None] * 6
        for motor_id in range(1, 7):
            motor = motors.get(motor_id)
            if motor is None:
                return False
            try:
                motor_angle = float(motor.read_parameters.get_position())
                ratio = float(self._get_motor_reducer_ratio(motor_id) or 1.0)
                direction = int(self._get_motor_direction(motor_id))
                output_angle = motor_angle * float(direction) / ratio
                if self.kinematics is not None:
                    output_angle = self.kinematics.normalize_angle(output_angle)
                if not math.isfinite(output_angle):
                    return False
                joints[motor_id - 1] = float(output_angle)
            except Exception:
                return False

        try:
            signature = tuple(signature_getter()) if callable(signature_getter) else ()
        except Exception:
            signature = ()
        if not signature:
            signature = ("sample", time.monotonic_ns())

        with self._feedback_snapshot_lock:
            if signature == self._feedback_snapshot_signature:
                self._stale_feedback_count += 1
                return False
            captured = time.monotonic()
            self._feedback_snapshot_signature = signature
            self._feedback_snapshot = {
                "signature": signature,
                "joints": tuple(float(value) for value in joints),
                "captured_monotonic": captured,
            }

        cache_time = time.time()
        self._output_angle_cache = {
            motor_id: (cache_time, float(joints[motor_id - 1]))
            for motor_id in range(1, 7)
        }
        self._feedback_updates += 1
        self._feedback_rate_count += 1
        feedback_elapsed = captured - self._feedback_rate_started
        if feedback_elapsed >= 1.0:
            self._actual_feedback_hz = self._feedback_rate_count / feedback_elapsed
            self._feedback_rate_count = 0
            self._feedback_rate_started = captured
        return True

    def _high_rate_feedback_loop(self, stop_event: threading.Event) -> None:
        """Keep 0x75 feedback sampling off the 90 Hz command path."""
        next_tick = time.perf_counter()
        while self.running and not stop_event.is_set():
            try:
                feedback_hz = float(
                    self.params.get("cartesian_feedback_hz", 40.0) or 40.0
                )
            except Exception:
                feedback_hz = 40.0
            period = 1.0 / max(5.0, min(50.0, feedback_hz))
            now = time.perf_counter()
            if now < next_tick:
                stop_event.wait(next_tick - now)
                continue
            next_tick = max(next_tick + period, now)
            self._refresh_high_rate_feedback_snapshot_once()

    def _start_high_rate_feedback_worker(self) -> None:
        self._ensure_runtime_attrs()
        thread = self._feedback_worker_thread
        if thread is not None and thread.is_alive():
            return
        stop_event = threading.Event()
        self._feedback_worker_stop = stop_event
        self._feedback_worker_thread = threading.Thread(
            target=self._high_rate_feedback_loop,
            args=(stop_event,),
            name="JoyConHighRateFeedback",
            daemon=True,
        )
        self._feedback_worker_thread.start()

    def _stop_high_rate_feedback_worker(self) -> None:
        """Request worker shutdown without waiting on serial I/O."""
        self._ensure_runtime_attrs()
        self._feedback_worker_stop.set()
        self._feedback_worker_thread = None

    def _consume_high_rate_feedback_snapshot(self) -> bool:
        """Apply a new cached snapshot without performing any CAN I/O."""
        self._ensure_runtime_attrs()
        with self._feedback_snapshot_lock:
            snapshot = dict(self._feedback_snapshot or {})
        signature = snapshot.get("signature")
        joints = snapshot.get("joints")
        if not signature or signature == self._feedback_consumed_signature:
            return False
        if not isinstance(joints, (tuple, list)) or len(joints) != 6:
            return False
        values = [float(value) for value in joints]
        if not all(math.isfinite(value) for value in values):
            return False
        self.current_joint_angles = values
        self._feedback_consumed_signature = signature
        return True

    def _configure_high_rate_feedback(self) -> None:
        """Enable the optional 40 Hz firmware cache only after capability probing."""
        self._high_rate_active = False
        self._high_rate_degrade_reason = "固件反馈缓存尚未启用"
        try:
            motors = self.motors or {}
            first_motor = next((motors.get(mid) for mid in range(1, 7) if motors.get(mid)), None)
            client = getattr(first_motor, "client", None) if first_motor is not None else None
            if client is None or not hasattr(client, "get_capabilities"):
                self._high_rate_degrade_reason = "当前驱动不提供固件能力信息"
                return
            capabilities = client.get_capabilities()
            if not bool(capabilities.get("feedback_snapshot")):
                self._high_rate_degrade_reason = "固件不支持 0x75 多轴反馈快照"
                return
            if not bool(capabilities.get("feedback_cache_active")):
                feedback_hz = float(self.params.get("cartesian_feedback_hz", 40.0) or 40.0)
                period_ms = max(20, min(1000, int(round(1000.0 / feedback_hz))))
                if not bool(client.configure_feedback_cache(period_ms=period_ms)):
                    self._high_rate_degrade_reason = "固件 0x76 反馈调度启用失败"
                    return
                capabilities = client.get_capabilities()
            if not bool(capabilities.get("feedback_cache_active")):
                self._high_rate_degrade_reason = "反馈缓存未进入活动状态"
                return
            self._high_rate_active = True
            self._high_rate_degrade_reason = ""
            if self.running:
                self._stop_basic_feedback_worker()
                self._start_high_rate_feedback_worker()
            self._log("✅ 手柄高速链已启用：命令目标90Hz，固件反馈目标40Hz")
        except Exception as error:
            self._high_rate_degrade_reason = f"高速反馈初始化失败：{error}"
            self._log(f"⚠️ {self._high_rate_degrade_reason}，已回退稳定路径")

    def get_frequency_diagnostics(self) -> Dict[str, Any]:
        requested = (
            float(self.params.get("cartesian_control_hz", 90.0) or 90.0)
            if self.control_mode == ControlMode.CARTESIAN
            else float(self.params.get("control_hz", 40.0) or 40.0)
        )
        return {
            "requested_command_hz": requested,
            "actual_command_hz": float(getattr(self, "_actual_command_hz", 0.0) or 0.0),
            "actual_scheduler_hz": float(
                getattr(self, "_actual_scheduler_hz", 0.0) or 0.0
            ),
            "requested_feedback_hz": float(
                self.params.get("cartesian_feedback_hz", 40.0) or 40.0
            ),
            "actual_feedback_hz": float(
                getattr(self, "_actual_feedback_hz", 0.0) or 0.0
            ),
            "feedback_updates": int(getattr(self, "_feedback_updates", 0) or 0),
            "stale_feedback_count": int(getattr(self, "_stale_feedback_count", 0) or 0),
            "high_rate_active": bool(getattr(self, "_high_rate_active", False)),
            "degrade_reason": str(getattr(self, "_high_rate_degrade_reason", "") or ""),
        }

    def _record_successful_command(self) -> None:
        """Count only command batches accepted by the transport call."""
        now = time.monotonic()
        self._command_send_window_count += 1
        elapsed = now - self._command_send_window_started
        if elapsed >= 1.0:
            self._actual_command_hz = self._command_send_window_count / elapsed
            self._command_send_window_count = 0
            self._command_send_window_started = now

    # ------------------------------------------------------------------
    # 双臂姿态模式（仅 ATTITUDE）
    # ------------------------------------------------------------------
    def set_arm2(self, motors, motor_config_manager, kinematics, mujoco_controller=None, *, arm_index: int = 2, preferred_side: str = "left") -> None:
        """
        绑定“副臂”（用于双臂姿态模式）。
        注意：此处只准备副臂的控制器实例，不会启动第二个 Joy-Con 连接/线程。

        Args:
            motors: 该臂电机字典
            arm_index: 该臂编号（用于读取方向/减速比配置；默认 2）
            preferred_side: 该臂使用哪侧 Joy-Con（默认 left）
        """
        try:
            ai = 2 if int(arm_index) == 2 else 1
        except Exception:
            ai = 2
        try:
            ps = str(preferred_side or "left").strip().lower()
        except Exception:
            ps = "left"
        if ps not in ("left", "right"):
            ps = "left"
        arm_label = f"机械臂{ai}"
        try:
            if self._arm2_controller is None:
                self._arm2_controller = JoyConArmController(arm_index=ai)
                # 共享同一个 JoyConMap，避免重复打开 HID
                try:
                    self._arm2_controller.joycon = self.joycon
                except Exception:
                    pass
                try:
                    # 固定用指定手柄作为输入源（默认 left）
                    self._arm2_controller._att_mode.preferred_side = ps
                except Exception:
                    pass
                try:
                    self._arm2_controller._att_mode2.preferred_side = ps
                except Exception:
                    pass
                try:
                    self._arm2_controller._dual_attitude_enabled = False
                except Exception:
                    pass
                # 同步姿态模式实现选择（Mode1/Mode2）
                try:
                    self._arm2_controller._att_mode_variant = int(getattr(self, "_att_mode_variant", 1))
                except Exception:
                    self._arm2_controller._att_mode_variant = 1
            else:
                # 已存在时也要刷新：绑定臂编号/输入侧（用于 UI 切换绑定）
                try:
                    self._arm2_controller._arm_index_for_config = ai
                except Exception:
                    pass
                try:
                    self._arm2_controller._att_mode.preferred_side = ps
                except Exception:
                    pass
                try:
                    self._arm2_controller._att_mode2.preferred_side = ps
                except Exception:
                    pass
        except Exception:
            self._arm2_controller = None

        if self._arm2_controller is None:
            return

        # 仅绑定机械臂对象（不 connect_joycon / 不 start_control）
        try:
            self._arm2_controller.set_arm(
                motors=motors,
                motor_config_manager=motor_config_manager,
                kinematics=kinematics,
                mujoco_controller=mujoco_controller,
                arm_index=ai,
            )
            # 同步主臂的安全/速度/限位参数，避免 arm2 使用旧默认导致"更容易超限"
            try:
                self._arm2_controller.params.update(dict(self.params))
                self._log(f"✅ {arm_label} params 已同步（姿态速度={self._arm2_controller.params.get('attitude_position_speed_mm_s')}, "
                         f"关节最大速度={self._arm2_controller.params.get('attitude_joint_max_speed')}）")
            except Exception as e:
                self._log(f"⚠️ {arm_label} params 同步失败: {e}")
            try:
                self._arm2_controller.joint_limits = list(self.joint_limits)
                self._log(f"✅ {arm_label} joint_limits 已同步: {self._arm2_controller.joint_limits}")
            except Exception as e:
                self._log(f"⚠️ {arm_label} joint_limits 同步失败: {e}")
            try:
                self._arm2_controller.workspace_limits.update(dict(self.workspace_limits))
                self._log(f"✅ {arm_label} workspace_limits 已同步: {self._arm2_controller.workspace_limits}")
            except Exception as e:
                self._log(f"⚠️ {arm_label} workspace_limits 同步失败: {e}")
        except Exception as e:
            self._log(f"⚠️ {arm_label} 绑定失败: {e}")

    def set_dual_attitude_enabled(self, enabled: bool) -> None:
        self._dual_attitude_enabled = bool(enabled)
        # 启用双臂姿态时同步 arm2 的参数/限位，确保一致
        try:
            if self._dual_attitude_enabled and (self._arm2_controller is not None):
                try:
                    self._arm2_controller.params.update(dict(self.params))
                    self._log(f"✅ 双臂模式启用：机械臂2 params 已重新同步（姿态速度={self._arm2_controller.params.get('attitude_position_speed_mm_s')}, "
                             f"关节最大速度={self._arm2_controller.params.get('attitude_joint_max_speed')}）")
                except Exception as e:
                    self._log(f"⚠️ 双臂模式：机械臂2 params 同步失败: {e}")
                try:
                    self._arm2_controller.joint_limits = list(self.joint_limits)
                    self._log(f"✅ 双臂模式启用：机械臂2 joint_limits 已重新同步")
                except Exception as e:
                    self._log(f"⚠️ 双臂模式：机械臂2 joint_limits 同步失败: {e}")
                try:
                    self._arm2_controller.workspace_limits.update(dict(self.workspace_limits))
                    self._log(f"✅ 双臂模式启用：机械臂2 workspace_limits 已重新同步")
                except Exception as e:
                    self._log(f"⚠️ 双臂模式：机械臂2 workspace_limits 同步失败: {e}")
        except Exception:
            pass

    def set_dual_arm_binding(self, right_arm_index: int, left_arm_index: int) -> None:
        """记录当前双臂姿态绑定关系（右/左手柄 -> Arm1/Arm2），供按钮/夹爪/HOME 等逻辑使用。"""
        try:
            r = int(right_arm_index)
        except Exception:
            r = 1
        try:
            l = int(left_arm_index)
        except Exception:
            l = 2
        self._dual_right_arm_index = 1 if r == 1 else 2
        self._dual_left_arm_index = 1 if l == 1 else 2

        # 同步：让两只臂各自监听“绑定到它的那侧 Joy-Con”
        # - Arm1 控制器（self）默认监听 right
        # - Arm2 控制器（self._arm2_controller）默认监听 left
        # 当 UI 交换绑定（右控Arm2、左控Arm1）时，只需要交换 preferred_side，而不交换 controller 实例，
        # 否则会导致夹爪/配置（例如 claw_controller_arm2）跟错对象。
        try:
            # 注意：这里不要求“已启用双臂姿态开关”。
            # 绑定关系的写入应立即生效（至少用于按钮/夹爪路由 + 后续启用双臂姿态时的输入侧一致性）。
            if self._arm2_controller is not None:
                arm1_side = "right" if self._dual_right_arm_index == 1 else "left"
                arm2_side = "right" if self._dual_right_arm_index == 2 else "left"
                try:
                    self.set_preferred_side(arm1_side)
                except Exception:
                    pass
                try:
                    self._arm2_controller.set_preferred_side(arm2_side)
                except Exception:
                    pass
        except Exception:
            pass

    def set_preferred_side(self, side: str) -> None:
        """设置本控制器在姿态模式下使用的 Joy-Con 侧（left/right）。"""
        try:
            ps = str(side or "").strip().lower()
        except Exception:
            ps = "right"
        if ps not in ("left", "right"):
            ps = "right"
        try:
            self._att_mode.preferred_side = ps
        except Exception:
            pass
        try:
            self._att_mode2.preferred_side = ps
        except Exception:
            pass

    def get_status_arm2(self) -> Optional[dict]:
        try:
            if self._arm2_controller is None:
                return None
            return self._arm2_controller.get_status()
        except Exception:
            return None

    def get_input_status(self) -> dict:
        """暴露左右手柄原始状态（用于GUI展示IMU/按键是否工作）。"""
        try:
            left_status = self.joycon.get_left_status()
        except Exception:
            left_status = None
        try:
            right_status = self.joycon.get_right_status()
        except Exception:
            right_status = None
        return {"left": left_status or {}, "right": right_status or {}}
    
    def set_input_backend(self, backend: str) -> bool:
        """Select the input device while control is disconnected."""
        if backend not in {"joycon", "gamesir_xinput"} or self.running:
            return False
        if getattr(self.joycon, "backend_name", "joycon") == backend:
            return True
        self.joycon.disconnect()
        self.joycon = GameSirXInputMap() if backend == "gamesir_xinput" else JoyConMap()
        if self._arm2_controller is not None:
            self._arm2_controller.joycon = self.joycon
        self.set_single_left_control_enabled(False)
        if self.control_mode == ControlMode.ATTITUDE:
            self.disable_attitude_mode()
        return True

    def connect_joycon(self) -> Tuple[bool, bool]:
        """
        连接Joy-Con手柄
        
        Returns:
            (左手柄连接状态, 右手柄连接状态)
        """
        left_ok, right_ok = self.joycon.connect_both()
        
        if left_ok:
            self.joycon.set_player_light('left', 0b0001)
        if right_ok:
            self.joycon.set_player_light('right', 0b1000)
        
        return left_ok, right_ok

    def connect_left_joycon(self) -> Tuple[bool, bool]:
        """只连接左 Joy-Con，供隔离的单手柄基础控制使用。"""
        if isinstance(self.joycon, GameSirXInputMap):
            return False, False
        left_ok = bool(self.joycon.connect_left())
        if left_ok:
            self.joycon.set_player_light('left', 0b0001)
        return left_ok, False

    def set_single_left_control_enabled(self, enabled: bool) -> None:
        """启停单左手柄输入适配；不会改写双手柄的默认键位。"""
        self._ensure_runtime_attrs()
        enabled = bool(enabled) and not isinstance(self.joycon, GameSirXInputMap)
        previous = bool(self._single_left_control_enabled)
        if self.running and enabled != previous:
            self._safe_stop_all_outputs("single_left_mode_change")
            self._arm_neutral_recovery_guard()
        self._single_left_control_enabled = enabled
        self._single_left_control_phase = "translation"
        self._single_left_no_motion_since = None
        if enabled:
            self.control_mode = ControlMode.CARTESIAN
            self._cartesian_servo = None
            if not previous:
                self._log("🎮 单手柄控制已启用：左手柄平移模式")
        elif previous:
            self._log("🎮 已恢复双手柄基础控制映射")

    def is_single_left_control_enabled(self) -> bool:
        self._ensure_runtime_attrs()
        return bool(self._single_left_control_enabled)
    
    def disconnect_joycon(self):
        """断开Joy-Con连接"""
        self.stop(reason="joycon_disconnect")
        self.joycon.disconnect()
    
    def start(self):
        """启动控制"""
        # 兼容：避免旧实例缺属性导致线程崩溃/启动失败
        try:
            self._ensure_runtime_attrs()
        except Exception:
            pass
        if self.running:
            self._log("⚠️ 控制器已在运行")
            return
        
        if not self.motors:
            self._log("❌ 未设置机械臂对象，无法启动")
            return

        # 关节模式是“增量 jog”，第一帧必须以真实反馈为起点。
        # 否则 current_joint_angles 的默认 [0..0] 或旧目标缓存会被当作绝对位置，
        # 一有输入就可能把机械臂拉回硬件零位。
        try:
            self.sync_current_joint_angles()
            self._reset_joint_control_targets(anchor_to_current=True)
            self._joint_mode_anchor_dirty = True
        except Exception:
            pass

        # 启动后的前几帧只做输入状态预热：等待摇杆回中/按键松开后再接管机械臂。
        # 否则 last_button_states 为空时，当前已按下的 Y/方向键会被当作“新按下”，
        # 或摇杆初始偏移会在第一帧直接触发运动。
        try:
            self._control_start_guard_active = True
            self._control_start_guard_neutral_since = None
            self._control_start_guard_last_log = 0.0
            self._startup_stick_sample = None
        except Exception:
            pass
        
        self.running = True
        self.emergency_stopped = False
        self._input_watchdog_tripped = False
        self._cartesian_servo = None
        self._rate_window_started = time.monotonic()
        self._rate_window_ticks = 0
        self._start_basic_feedback_worker()
        threading.Thread(
            target=self._configure_high_rate_feedback,
            name="JoyConFeedbackCapability",
            daemon=True,
        ).start()
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
        self._log("🎮 Joy-Con控制已启动")
    
    def stop(self, reason: str = "controller_stop"):
        """停止控制"""
        self.running = False
        self._stop_basic_feedback_worker()
        self._stop_high_rate_feedback_worker()
        self._cartesian_servo = None
        self._safe_stop_all_outputs(reason)
        if self.control_thread and self.control_thread is not threading.current_thread():
            self.control_thread.join(timeout=2.0)
        self._safe_stop_all_outputs(reason)
        self._log("⏹️ Joy-Con控制已停止")
    
    def pause(self):
        """暂停控制"""
        self.paused = True
        self._safe_stop_all_outputs("controller_pause")
        self._arm_neutral_recovery_guard()
        self._log("⏸️ 控制已暂停")
    
    def resume(self):
        """恢复控制"""
        self.paused = False
        self.emergency_stopped = False
        self._arm_neutral_recovery_guard()
        self._log("▶️ 控制已恢复")
    
    def emergency_stop(self):
        """紧急停止"""
        self.emergency_stopped = True
        self._safe_stop_all_outputs("emergency_stop")
        self._arm_neutral_recovery_guard()
        self._log("🛑 紧急停止！")

    def _arm_neutral_recovery_guard(self) -> None:
        """安全切换后必须重新收到新鲜且回中的输入，才能恢复运动。"""
        self._control_start_guard_active = True
        self._control_start_guard_neutral_since = None
        self._control_start_guard_last_log = 0.0
        self._startup_stick_sample = None
        self._mark_joint_anchor_dirty()

    def _safe_stop_all_outputs(self, reason: str) -> None:
        """幂等停止本控制器及双臂从控制器拥有的全部输出。"""
        self._ensure_runtime_attrs()
        output_lock = getattr(self, "_output_command_lock", None)
        if output_lock is None:
            output_lock = threading.RLock()
            self._output_command_lock = output_lock
        safety_lock = getattr(self, "_safety_stop_lock", None)
        if safety_lock is None:
            safety_lock = threading.Lock()
            self._safety_stop_lock = safety_lock
        with output_lock, safety_lock:
            self._active_output_source = "idle"
            controllers = [self]
            arm2 = getattr(self, "_arm2_controller", None)
            if arm2 is not None and arm2 is not self:
                controllers.append(arm2)
            for controller in controllers:
                try:
                    controller._immediate_stop_all_motors()
                except Exception:
                    for motor in (getattr(controller, "motors", {}) or {}).values():
                        try:
                            motor.control_actions.stop()
                        except Exception:
                            pass
                try:
                    controller._dpad_last_cmd_rpm = {5: 0.0, 6: 0.0}
                    controller._joint_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
                    controller._cart_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
                    controller._att2_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
                    controller._att_last_has_input_arm1 = False
                    controller._att_last_has_input_arm2 = False
                    controller._reset_cartesian_path_state()
                    controller._mark_joint_anchor_dirty()
                    controller._reset_joint_control_targets(anchor_to_current=True)
                except Exception:
                    pass
            self._last_safety_stop_reason = str(reason or "unspecified")

    def _reset_cartesian_path_state(self) -> None:
            """Re-anchor the next base Cartesian gesture from fresh robot feedback."""
            self._cart_target_transform = None
            self._cart_last_cmd_joints = None
            self._cartesian_last_sent_target_joints = None
            self._cart_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
            self._cart_speed_filtered_target_rpm = {i: 0.0 for i in range(1, 7)}
            self._cart_position_rpm_envelope = 0.0
            self._cart_last_speed_send_t = 0.0
            self._cartesian_position_release_state = None
            self._cartesian_speed_release_state = None
            self._cartesian_shaped_twist = {
                "linear_velocity_mm_s": [0.0, 0.0, 0.0],
                "angular_velocity_deg_s": [0.0, 0.0, 0.0],
            }
            self._cart_quest_target_wrist = None
            self._cart_quest_target_rotation = None
            self._cart_quest_q = None
            self._last_cartesian_feedback_cache_signature = None
            self._cartesian_feedback_updated_this_frame = False
            servo = getattr(self, "_joycon_cartesian_servo", None)
            if servo is not None:
                servo.command_joints_deg = None
                servo.command_transform = None
            self._joycon_cartesian_servo_mode = None


    def get_motion_diagnostics(self) -> Dict[str, Any]:
        self._ensure_runtime_attrs()
        return dict(self._motion_diagnostics)

    def _reject_cartesian_motion(self, reason: str, message: Optional[str] = None) -> bool:
            """Reject one Cartesian frame and clear any persistent speed command."""
            self._ensure_runtime_attrs()
            now = time.monotonic()
            diagnostics = self._motion_diagnostics
            diagnostics["rejection_count"] = int(diagnostics.get("rejection_count", 0)) + 1
            diagnostics["last_rejection_source"] = "cartesian"
            diagnostics["last_rejection_reason"] = str(reason)
            diagnostics["last_rejection_monotonic"] = now
            self._record_test_log(
                "motion_rejected",
                source="cartesian",
                reason=str(reason),
                feedback=self._feedback_for_test_log(),
                current_joints=list(getattr(self, "current_joint_angles", []) or []),
            )
            if str(self.params.get("cartesian_drive_mode", "position")).strip().lower() == "speed":
                try:
                    self._cartesian_speed_soft_stop()
                except Exception:
                    pass
            self._active_output_source = "idle"
            if message:
                last_key = f"_cart_reject_log_{reason}"
                last_log = float(getattr(self, last_key, 0.0) or 0.0)
                if now - last_log >= 0.8:
                    setattr(self, last_key, now)
                    self._log(message)
            return False
    def _reject_joint_motion(self, reason: str, message: Optional[str] = None) -> bool:
            """Reject one joint-control frame and force the next input to re-anchor."""
            self._ensure_runtime_attrs()
            now = time.monotonic()
            diagnostics = self._motion_diagnostics
            diagnostics["rejection_count"] = int(diagnostics.get("rejection_count", 0)) + 1
            diagnostics["last_rejection_source"] = "joint"
            diagnostics["last_rejection_reason"] = str(reason)
            diagnostics["last_rejection_monotonic"] = now
            self._record_test_log(
                "motion_rejected",
                source="joint",
                reason=str(reason),
                feedback=self._feedback_for_test_log(),
                current_joints=list(getattr(self, "current_joint_angles", []) or []),
            )
            if str(self.params.get("joint_drive_mode", "position")).strip().lower() == "speed":
                try:
                    self._joint_speed_soft_stop()
                except Exception:
                    pass
            self._active_output_source = "idle"
            self._mark_joint_anchor_dirty()
            self._reset_joint_control_targets(anchor_to_current=True)
            if message:
                last_key = f"_joint_reject_log_{reason}"
                last_log = float(getattr(self, last_key, 0.0) or 0.0)
                if now - last_log >= 0.8:
                    setattr(self, last_key, now)
                    self._log(message)
            return False



    def _store_feedback_snapshot(
        self,
        *,
        arm_index: int,
        joints,
        position=None,
        orientation=None,
        read_count: int,
        expected_count: int,
        error: str = "",
    ) -> Dict[str, Any]:
        self._ensure_runtime_attrs()
        arm = 2 if int(arm_index) == 2 else 1
        joint_values = [None if value is None else float(value) for value in list(joints or [])[:6]]
        while len(joint_values) < 6:
            joint_values.append(None)
        pos_values = _normalize_feedback_pose_vector(position)
        ori_values = _normalize_feedback_pose_vector(orientation)
        snapshot = {
            "arm_index": arm,
            "joints": joint_values,
            "position": pos_values,
            "orientation": ori_values,
            "read_count": int(read_count),
            "expected_count": int(expected_count),
            "all_expected_read": bool(expected_count > 0 and read_count >= expected_count),
            "complete": bool(
                expected_count == 6
                and read_count >= 6
                and all(value is not None for value in joint_values)
            ),
            "valid": bool(read_count > 0),
            "updated_monotonic": time.monotonic(),
            "error": str(error or ""),
        }
        with self._feedback_snapshot_lock:
            self._feedback_snapshots[arm] = snapshot
        return dict(snapshot)

    def get_feedback_snapshot(self, arm_index: Optional[int] = None) -> Dict[str, Any]:
        self._ensure_runtime_attrs()
        index = 2 if int(arm_index or getattr(self, "_arm_index_for_config", 1) or 1) == 2 else 1
        with self._feedback_snapshot_lock:
            snapshot = dict(self._feedback_snapshots.get(index, {}))
        if not snapshot:
            return {
                "arm_index": index,
                "joints": [None] * 6,
                "position": None,
                "orientation": None,
                "read_count": 0,
                "expected_count": 0,
                "complete": False,
                "all_expected_read": False,
                "valid": False,
                "updated_monotonic": 0.0,
                "age_s": float("inf"),
                "error": "no_feedback_snapshot",
            }
        snapshot["joints"] = list(snapshot.get("joints") or [None] * 6)
        snapshot["position"] = None if snapshot.get("position") is None else list(snapshot["position"])
        snapshot["orientation"] = None if snapshot.get("orientation") is None else list(snapshot["orientation"])
        updated = float(snapshot.get("updated_monotonic", 0.0) or 0.0)
        snapshot["age_s"] = max(0.0, time.monotonic() - updated) if updated > 0.0 else float("inf")
        return snapshot

    def refresh_feedback_snapshot_for_arm(
        self,
        motors,
        *,
        arm_index: int,
        motor_config_manager=None,
        kinematics=None,
    ) -> Dict[str, Any]:
        """Read one arm through the shared feedback path and publish a snapshot."""
        self._ensure_runtime_attrs()
        arm = 2 if int(arm_index) == 2 else 1
        manager = motor_config_manager or getattr(self, "motor_config_manager", None)
        kin = kinematics or getattr(self, "kinematics", None)
        joints = [None] * 6
        read_count = 0
        expected_count = 0
        with self._output_command_lock, self._feedback_io_lock:
            for motor_id in range(1, 7):
                motor = (motors or {}).get(motor_id)
                if motor is None:
                    continue
                expected_count += 1
                try:
                    motor_angle = float(motor.read_parameters.get_position())
                    ratio = float(manager.get_motor_reducer_ratio(motor_id) or 1.0) if manager else 1.0
                    ratio = 1.0 if ratio == 0.0 else ratio
                    if manager:
                        try:
                            direction = int(manager.get_motor_direction(motor_id, arm_index=arm))
                        except TypeError:
                            direction = int(manager.get_motor_direction(motor_id))
                    else:
                        direction = 1
                    output_angle = motor_angle * float(direction) / ratio
                    if math.isfinite(output_angle):
                        joints[motor_id - 1] = float(output_angle)
                        read_count += 1
                except Exception:
                    continue

        position = None
        orientation = None
        if expected_count == 6 and read_count == 6 and kin is not None:
            try:
                pose = kin.get_end_effector_pose([float(value) for value in joints])
                position = pose.get("position")
                orientation = pose.get("euler_angles")
            except Exception:
                position = None
                orientation = None
        snapshot = self._store_feedback_snapshot(
            arm_index=arm,
            joints=joints,
            position=position,
            orientation=orientation,
            read_count=read_count,
            expected_count=expected_count,
            error="" if expected_count == 6 and read_count == 6 else f"feedback_incomplete:{read_count}/{expected_count}",
        )
        if arm == int(getattr(self, "_arm_index_for_config", 1) or 1) and snapshot["all_expected_read"]:
            self.current_joint_angles = [
                float(value) if value is not None else float(self.current_joint_angles[index])
                for index, value in enumerate(snapshot["joints"])
            ]
            if snapshot["complete"] and snapshot.get("position") is not None:
                self.current_position = np.asarray(snapshot["position"], dtype=float)
            if snapshot["complete"] and snapshot.get("orientation") is not None:
                self.current_orientation = np.asarray(snapshot["orientation"], dtype=float)
            now = time.time()
            self._output_angle_cache = {
                motor_id: (now, float(snapshot["joints"][motor_id - 1]))
                for motor_id in range(1, 7)
                if snapshot["joints"][motor_id - 1] is not None
            }
        return snapshot

    def _refresh_basic_feedback_snapshot_once(self) -> Dict[str, Any]:
            """Collect one complete basic-controller feedback snapshot off the Servo thread."""
            self._ensure_runtime_attrs()
            motors = self.motors or {}
            arm = 2 if int(getattr(self, "_arm_index_for_config", 1) or 1) == 2 else 1
            joints = [None] * 6
            expected_count = 0
            read_count = 0
            with self._feedback_io_lock:
                for motor_id in range(1, 7):
                    motor = motors.get(motor_id)
                    if motor is None:
                        continue
                    expected_count += 1
                    try:
                        motor_angle = float(motor.read_parameters.get_position())
                        ratio = float(self._get_motor_reducer_ratio(motor_id) or 1.0)
                        direction = int(self._get_motor_direction(motor_id))
                        output_angle = motor_angle * float(direction) / ratio
                        if self.kinematics is not None:
                            output_angle = self.kinematics.normalize_angle(output_angle)
                        if not math.isfinite(output_angle):
                            continue
                        joints[motor_id - 1] = float(output_angle)
                        read_count += 1
                    except Exception:
                        continue
    
            position = None
            orientation = None
            if expected_count == 6 and read_count == 6 and self.kinematics is not None:
                try:
                    pose = self.kinematics.get_end_effector_pose(joints)
                    position = pose.get("position")
                    orientation = pose.get("euler_angles")
                except Exception:
                    position = None
                    orientation = None
    
            snapshot = self._store_feedback_snapshot(
                arm_index=arm,
                joints=joints,
                position=position,
                orientation=orientation,
                read_count=read_count,
                expected_count=expected_count,
                error="" if expected_count == 6 and read_count == 6 else f"feedback_incomplete:{read_count}/{expected_count}",
            )
            if snapshot.get("complete"):
                updated_wall = time.time()
                self._output_angle_cache = {
                    motor_id: (updated_wall, float(joints[motor_id - 1]))
                    for motor_id in range(1, 7)
                }
            return snapshot


    def _basic_feedback_loop(self) -> None:
        next_tick = time.perf_counter()
        while self.running and not self._basic_feedback_stop.is_set():
            feedback_hz = max(5.0, min(50.0, float(self.params.get("cartesian_feedback_hz", 40.0) or 40.0)))
            period = 1.0 / feedback_hz
            now = time.perf_counter()
            if now < next_tick:
                self._basic_feedback_stop.wait(next_tick - now)
                continue
            next_tick = max(next_tick + period, now)
            if self.paused or self.emergency_stopped or self._control_transition_active:
                continue
            try:
                self._refresh_basic_feedback_snapshot_once()
            except Exception as error:
                recorder = getattr(self, "_record_test_log", None)
                if callable(recorder):
                    recorder("feedback_worker_error", error=str(error))

    def _start_basic_feedback_worker(self) -> None:
        self._ensure_runtime_attrs()
        if self._basic_feedback_thread is not None and self._basic_feedback_thread.is_alive():
            return
        self._basic_feedback_stop.clear()
        self._basic_feedback_thread = threading.Thread(
            target=self._basic_feedback_loop,
            name=f"JoyConFeedbackArm{int(getattr(self, '_arm_index_for_config', 1) or 1)}",
            daemon=True,
        )
        self._basic_feedback_thread.start()

    def _stop_basic_feedback_worker(self) -> None:
        self._ensure_runtime_attrs()
        self._basic_feedback_stop.set()
        thread = self._basic_feedback_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._basic_feedback_thread = None

    def _input_watchdog_reason(self) -> Optional[str]:
        """真实输入报告过期时返回停机原因。"""
        health_getter = getattr(getattr(self, "joycon", None), "get_input_health", None)
        if not callable(health_getter):
            return None
        try:
            timeout_s = float(self.params.get("input_watchdog_timeout_s", 0.5) or 0.5)
        except Exception:
            timeout_s = 0.5
        timeout_s = max(0.1, min(5.0, timeout_s))
        connected_sides = []
        stale_sides = []
        for side in ("left", "right"):
            try:
                health = dict(health_getter(side) or {})
            except Exception:
                health = {}
            if not bool(health.get("connected", False)):
                continue
            connected_sides.append(side)
            try:
                age_s = float(health.get("age_s", float("inf")))
            except Exception:
                age_s = float("inf")
            if not math.isfinite(age_s) or age_s > timeout_s:
                stale_sides.append(
                    f"{side}:{age_s:.3f}s" if math.isfinite(age_s) else f"{side}:no_report"
                )
        if not connected_sides:
            return "joycon_no_connected_input"
        if stale_sides:
            return "joycon_stale_input[" + ",".join(stale_sides) + "]"
        return None

    def _trip_input_watchdog(self, reason: str) -> None:
        first_trip = not bool(getattr(self, "_input_watchdog_tripped", False))
        if first_trip:
            self._safe_stop_all_outputs(reason)
        self._input_watchdog_tripped = True
        self._arm_neutral_recovery_guard()
        now = time.monotonic()
        last_log = float(getattr(self, "_input_watchdog_last_log", 0.0) or 0.0)
        if first_trip or now - last_log >= 1.0:
            self._log(f"⚠️ Joy-Con 输入失联，已停止运动: {reason}")
            self._input_watchdog_last_log = now

    def _prime_button_edge_states(self, left_status: dict, right_status: dict) -> None:
        """把当前按键状态写入边沿缓存，避免启动瞬间把已按下按键当作新事件。"""
        try:
            for side, st in (("left", left_status or {}), ("right", right_status or {})):
                buttons = st.get("buttons", {}) if isinstance(st, dict) else {}
                if not isinstance(buttons, dict):
                    continue
                for name, pressed in buttons.items():
                    self.last_button_states[f"{side}_{name}"] = bool(pressed)
        except Exception:
            pass

        # 数据采集组合键也有独立边沿缓存，启动预热时一起对齐。
        try:
            def _trigger_active(trigger, default_side: str = "right") -> bool:
                try:
                    if not trigger:
                        return False
                    side, btns = trigger
                    side = str(side or default_side).strip().lower() or default_side
                    btns = tuple(btns) if isinstance(btns, (tuple, list)) else (btns,)
                    bmap = (left_status if side == "left" else right_status).get("buttons", {})
                    return all(bool(bmap.get(str(b).strip().lower(), False)) for b in btns if str(b).strip())
                except Exception:
                    return False

            self._data_collection_last_record_state = _trigger_active(
                getattr(self, "_data_collection_record_trigger", ("right", ("right_stick",))),
                "right",
            )
            self._data_collection_last_save_exit_state = _trigger_active(
                getattr(self, "_data_collection_save_exit_trigger", ("right", ("r", "zr"))),
                "right",
            )
            self._last_right_stick_state = bool(self._data_collection_last_record_state)
            self._last_r_zr_state = bool(self._data_collection_last_save_exit_state)
        except Exception:
            pass

    def _get_stick_center(self, side: str, axis: str) -> float:
        """读取本次控制会话校准后的摇杆中位。"""
        try:
            centers = getattr(self, "_stick_centers", {}) or {}
            return float((centers.get(side, {}) or {}).get(axis, 2048.0))
        except Exception:
            return 2048.0

    def _startup_stick_neutral_limit(self) -> float:
        """Return a calibration window that cannot overlap the active stick zone."""
        try:
            configured_limit = float(self.params.get("startup_stick_held_limit", 1200) or 1200)
        except Exception:
            configured_limit = 1200.0
        try:
            deadzone = float(self.params.get("stick_deadzone", 700) or 700)
        except Exception:
            deadzone = 700.0
        try:
            stable_band = float(self.params.get("startup_stick_stable_band", 80) or 80)
        except Exception:
            stable_band = 80.0
        safe_limit = max(0.0, deadzone - stable_band)
        return min(configured_limit, safe_limit)

    @staticmethod
    def _stick_snapshot_max_nominal_offset(snapshot: dict) -> float:
        max_offset = 0.0
        for side in ("left", "right"):
            axes = (snapshot.get(side, {}) or {}) if isinstance(snapshot, dict) else {}
            for axis in ("horizontal", "vertical"):
                max_offset = max(max_offset, abs(float(axes.get(axis, 2048.0)) - 2048.0))
        return max_offset

    def _stick_raw_snapshot(self, left_status: dict, right_status: dict) -> dict:
        """提取当前双手柄摇杆原始值，用于启动阶段稳定性判断和中位校准。"""
        out = {}
        for side, st in (("left", left_status or {}), ("right", right_status or {})):
            try:
                stick = st.get("analog_stick", {}) if isinstance(st, dict) else {}
                horizontal = stick.get("horizontal", 2048)
                vertical = stick.get("vertical", 2048)
                out[side] = {
                    "horizontal": float(2048 if horizontal is None else horizontal),
                    "vertical": float(2048 if vertical is None else vertical),
                }
            except Exception:
                out[side] = {"horizontal": 2048.0, "vertical": 2048.0}
        return out

    def _calibrate_stick_centers_from_status(self, left_status: dict, right_status: dict) -> bool:
        """Calibrate only from a physically neutral candidate."""
        try:
            candidate = self._stick_raw_snapshot(left_status, right_status)
            max_offset = self._stick_snapshot_max_nominal_offset(candidate)
            neutral_limit = self._startup_stick_neutral_limit()
            if max_offset > neutral_limit:
                self._log(
                    "⏳ 拒绝把未回中的摇杆读数作为中位: "
                    f"偏移={max_offset:.0f}, 安全阈值={neutral_limit:.0f}"
                )
                return False
            self._stick_centers = candidate
            l = self._stick_centers.get("left", {})
            r = self._stick_centers.get("right", {})
            self._log(
                "🎚️ 已校准手柄摇杆中位: "
                f"L({l.get('horizontal', 2048):.0f},{l.get('vertical', 2048):.0f}) "
                f"R({r.get('horizontal', 2048):.0f},{r.get('vertical', 2048):.0f})"
            )
            return True
        except Exception:
            return False

    def _startup_active_inputs(self, left_status: dict, right_status: dict) -> List[str]:
        """返回启动保护阶段仍处于激活状态的按键列表。摇杆用稳定校准处理，不再硬卡 2048。"""
        active: List[str] = []

        try:
            for side_key, side_label, st in (("left", "左", left_status or {}), ("right", "右", right_status or {})):
                buttons = st.get("buttons", {}) if isinstance(st, dict) else {}
                if not isinstance(buttons, dict):
                    continue
                for name, pressed in buttons.items():
                    if bool(pressed):
                        active.append(f"{side_label}:{name}")
        except Exception:
            pass

        return active

    def _wait_for_neutral_start_inputs(self, left_status: dict, right_status: dict) -> bool:
        """
        启动保护：返回 True 表示仍在等待中，本帧不能处理按钮/摇杆控制。
        """
        try:
            if not bool(getattr(self, "_control_start_guard_active", False)):
                return False
        except Exception:
            return False

        self._prime_button_edge_states(left_status, right_status)
        active = self._startup_active_inputs(left_status, right_status)
        now = time.time()

        if active:
            self._control_start_guard_neutral_since = None
            self._startup_stick_sample = None
            try:
                last_log = float(getattr(self, "_control_start_guard_last_log", 0.0) or 0.0)
                if now - last_log >= 1.0:
                    shown = ", ".join(active[:6])
                    more = f" 等{len(active)}项" if len(active) > 6 else ""
                    self._log(f"⏳ 等待手柄回中/松开按键后再接管: {shown}{more}")
                    self._control_start_guard_last_log = now
            except Exception:
                pass
            return True

        try:
            sample = self._stick_raw_snapshot(left_status, right_status)
            max_from_nominal = self._stick_snapshot_max_nominal_offset(sample)
            neutral_limit = self._startup_stick_neutral_limit()
            if max_from_nominal > neutral_limit:
                self._control_start_guard_neutral_since = None
                self._startup_stick_sample = None
                try:
                    last_log = float(getattr(self, "_control_start_guard_last_log", 0.0) or 0.0)
                    if now - last_log >= 1.0:
                        self._log(
                            "⏳ 检测到摇杆未进入安全回中窗口，等待松手后再接管: "
                            f"偏移={max_from_nominal:.0f}, 安全阈值={neutral_limit:.0f}"
                        )
                        self._control_start_guard_last_log = now
                except Exception:
                    pass
                return True

            prev = getattr(self, "_startup_stick_sample", None)
            if not isinstance(prev, dict):
                self._startup_stick_sample = sample
                self._control_start_guard_neutral_since = now
                return True

            max_delta = 0.0
            for side in ("left", "right"):
                for axis in ("horizontal", "vertical"):
                    max_delta = max(max_delta, abs(float(sample[side][axis]) - float(prev[side][axis])))
            stable_band = float(self.params.get("startup_stick_stable_band", 80) or 80)
            if max_delta > stable_band:
                self._startup_stick_sample = sample
                self._control_start_guard_neutral_since = now
                try:
                    last_log = float(getattr(self, "_control_start_guard_last_log", 0.0) or 0.0)
                    if now - last_log >= 1.0:
                        self._log(f"⏳ 等待摇杆读数稳定后再接管: Δ={max_delta:.0f}")
                        self._control_start_guard_last_log = now
                except Exception:
                    pass
                return True
        except Exception:
            return True

        try:
            neutral_since = getattr(self, "_control_start_guard_neutral_since", None)
            if neutral_since is None:
                self._control_start_guard_neutral_since = now
                return True
            if now - float(neutral_since) < 0.25:
                return True
        except Exception:
            return True

        self._control_start_guard_active = False
        self._control_start_guard_neutral_since = None
        self._startup_stick_sample = None
        if not self._calibrate_stick_centers_from_status(left_status, right_status):
            self._control_start_guard_neutral_since = None
            self._startup_stick_sample = None
            return True
        try:
            self._log("✅ 手柄输入已回中，Joy-Con 控制正式接管")
        except Exception:
            pass
        return False
    
    def _control_loop(self):
        """控制主循环"""
        # 兼容：避免旧实例缺属性导致线程崩溃
        try:
            self._ensure_runtime_attrs()
        except Exception:
            pass
        # 采用“稳频调度”而不是简单 time.sleep(0.02)：减少帧间节拍抖动带来的割裂感
        last_has_input = False  # 上一次是否有输入
        next_tick = time.perf_counter()
        last_tick = next_tick
        
        while self.running:
            try:
                hz = self._configured_control_hz()
                hz = 40.0 if (not math.isfinite(hz) or hz <= 1.0) else hz
                update_interval = 1.0 / hz
                # 固定节拍：若上次循环超时，允许“追赶”，避免持续漂移
                now_tick = time.perf_counter()
                if now_tick < next_tick:
                    time.sleep(max(0.0, next_tick - now_tick))
                frame_tick = time.perf_counter()
                self._control_dt_s = max(0.005, min(0.05, frame_tick - last_tick))
                last_tick = frame_tick
                next_tick = max(next_tick + update_interval, frame_tick)
                self._rate_window_ticks += 1
                elapsed = time.monotonic() - self._rate_window_started
                if elapsed >= 1.0:
                    self._actual_scheduler_hz = self._rate_window_ticks / elapsed
                    self._rate_window_ticks = 0
                    self._rate_window_started = time.monotonic()

                if self.paused or self.emergency_stopped:
                    continue
                
                def _empty_status() -> dict:
                    return {
                        "buttons": {},
                        "analog_stick": {"horizontal": 2048, "vertical": 2048},
                        "accel": {},
                        "gyro": {},
                        "battery": 0,
                        "_raw": {},
                        "_present": False,
                    }

                # 读取Joy-Con状态（基础模式也允许单手柄：缺失侧填充空状态）
                left_status = self.joycon.get_left_status()
                right_status = self.joycon.get_right_status()

                watchdog_reason = self._input_watchdog_reason()
                if watchdog_reason:
                    self._trip_input_watchdog(watchdog_reason)
                    last_has_input = False
                    continue

                if (not left_status) and (not right_status):
                    self._trip_input_watchdog("joycon_status_unavailable")
                    last_has_input = False
                    continue

                if self._input_watchdog_tripped:
                    self._input_watchdog_tripped = False
                    self._arm_neutral_recovery_guard()

                if not left_status:
                    left_status = _empty_status()
                else:
                    try:
                        left_status["_present"] = True
                    except Exception:
                        pass

                if not right_status:
                    right_status = _empty_status()
                else:
                    try:
                        right_status["_present"] = True
                    except Exception:
                        pass

                if isinstance(self.joycon, GameSirXInputMap) and right_status["buttons"].get("home"):
                    self.emergency_stop()
                    continue

                if self._wait_for_neutral_start_inputs(left_status, right_status):
                    last_has_input = False
                    continue
                
                # 处理按键输入
                self._process_buttons(left_status, right_status)

                control_left_status = left_status
                control_right_status = right_status
                if bool(getattr(self, "_single_left_control_enabled", False)):
                    control_left_status, control_right_status = self._single_left_cartesian_statuses(left_status)

                # 姿态模式：HOME 支持短/长按（双臂模式下两侧各自生效）
                if self.control_mode == ControlMode.ATTITUDE:
                    try:
                        self._get_att_mode().process_home_button(left_status, right_status)
                    except Exception:
                        pass
                    try:
                        self._get_att_mode().process_clutch_button(left_status, right_status)
                    except Exception:
                        pass

                    # 双臂姿态模式：arm2 也处理 HOME（left: minus）
                    if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                        try:
                            self._arm2_controller._get_att_mode().process_home_button(left_status, right_status)
                        except Exception:
                            pass
                        try:
                            self._arm2_controller._get_att_mode().process_clutch_button(left_status, right_status)
                        except Exception:
                            pass

                    # 双臂姿态：分别检测输入并下发
                    if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                        has1 = bool(self._get_att_mode().has_input(left_status, right_status))
                        has2 = bool(self._arm2_controller._get_att_mode().has_input(left_status, right_status))
                        if has1:
                            self._get_att_mode().step(left_status, right_status)
                        elif bool(getattr(self, "_att_last_has_input_arm1", False)):
                            # 姿态模式松手：立即 hold（吸附目标+stop），避免继续跑完上一帧目标
                            try:
                                self._get_att_mode().hold_on_release()
                            except Exception:
                                pass

                        if has2:
                            self._arm2_controller._get_att_mode().step(left_status, right_status)
                        elif bool(getattr(self, "_att_last_has_input_arm2", False)):
                            try:
                                self._arm2_controller._get_att_mode().hold_on_release()
                            except Exception:
                                pass

                        self._att_last_has_input_arm1 = bool(has1)
                        self._att_last_has_input_arm2 = bool(has2)
                        has_input = bool(has1 or has2)
                    else:
                        has_input = self._get_att_mode().has_input(left_status, right_status)
                        self._record_attitude_diagnostic_frame(
                            left_status,
                            right_status,
                            has_input=bool(has_input),
                        )
                        if has_input:
                            self._get_att_mode().step(left_status, right_status)
                        elif last_has_input:
                            # 姿态模式松手：立即 hold（吸附目标+stop），避免继续跑完上一帧目标
                            try:
                                # 关键：如果本帧右手柄状态无效（读数丢帧/未连接），不要触发 hold，
                                # 否则会把内部目标吸附到“当前反馈误差”，造成直线平移中途被改写方向。
                                if bool((right_status or {}).get("_present", True)):
                                    self._get_att_mode().hold_on_release()
                            except Exception:
                                pass
                else:
                    # 基础模式的方向键点动取决于所选手柄。
                    single_rotation = bool(
                        getattr(self, "_single_left_control_enabled", False)
                        and getattr(self, "_single_left_control_phase", "translation") == "rotation"
                    )
                    dpad_input = False if single_rotation else self._process_dpad_joint_control(left_status)

                    # 检测是否有摇杆输入
                    has_input = self._check_stick_input(control_left_status, control_right_status)

                    # 根据模式处理摇杆输入（方向键不影响时）
                    if has_input and not dpad_input:
                        if self.control_mode == ControlMode.CARTESIAN:
                            self._cancel_cartesian_release()
                            motion_sent = bool(
                                self._process_cartesian_control(
                                    control_left_status,
                                    control_right_status,
                                )
                            )
                            self._note_single_left_motion_result(True, motion_sent)
                        else:
                            self._process_joint_control(
                                control_left_status,
                                control_right_status,
                                dt=self._control_dt_s,
                            )
                    elif (not has_input) and (not dpad_input):
                        self._note_single_left_motion_result(False, False)
                        if self.control_mode == ControlMode.CARTESIAN:
                            drive_mode = str(
                                self.params.get("cartesian_drive_mode", "position")
                            ).strip().lower()
                            if last_has_input:
                                if drive_mode == "speed":
                                    self._begin_cartesian_speed_release()
                                else:
                                    self._begin_cartesian_position_release()
                            if drive_mode == "speed":
                                self._step_cartesian_speed_release(self._control_dt_s)
                            else:
                                self._step_cartesian_position_release(self._control_dt_s)

                last_has_input = bool(has_input)
            except Exception as e:
                self._log(f"❌ 控制循环错误: {e}")
                # 发生异常时让出一点时间，避免刷屏/占满 CPU
                time.sleep(min(0.05, update_interval))

    def _configured_control_hz(self) -> float:
        try:
            if self.control_mode == ControlMode.CARTESIAN:
                key = (
                    "cartesian_control_hz"
                    if bool(getattr(self, "_high_rate_active", False))
                    else "control_hz"
                )
            elif (
                self.control_mode == ControlMode.ATTITUDE
                and int(getattr(self, "_att_mode_variant", 1) or 1) == 2
            ):
                key = "attitude_mode2_command_hz"
            else:
                key = "control_hz"
            value = float(self.params.get(key, 40.0) or 40.0)
        except Exception:
            value = 40.0
        return 40.0 if (not math.isfinite(value) or value <= 1.0) else value

    def _resolve_button_target(self, target: Optional[str], side: str):
        """解析按钮动作目标控制器（self/arm2/right_binding/left_binding）。"""
        t = str(target or "").strip().lower()
        s = str(side or "").strip().lower()
        dual = bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None)

        if t == "self":
            return self
        if t == "arm2":
            return self._arm2_controller if self._arm2_controller is not None else self
        if t == "right_binding":
            if dual:
                try:
                    r_idx = int(getattr(self, "_dual_right_arm_index", 1) or 1)
                except Exception:
                    r_idx = 1
                return self if r_idx == 1 else self._arm2_controller
            return self
        if t == "left_binding":
            if dual:
                try:
                    l_idx = int(getattr(self, "_dual_left_arm_index", 2) or 2)
                except Exception:
                    l_idx = 2
                return self._arm2_controller if l_idx == 2 else self
            return self

        # 默认目标：姿态模式下按 side 取绑定，非姿态模式用 self
        if self.control_mode == ControlMode.ATTITUDE:
            if s == "left":
                return self._resolve_button_target("left_binding", s)
            return self._resolve_button_target("right_binding", s)
        return self

    def _execute_mapped_action(self, action_spec: Any, *, side: str, left_status: dict, right_status: dict) -> None:
        """
        执行自定义按钮动作。
        - action_spec: str / dict / callable
        """
        target_name = None
        action_name = None
        handler = None

        if callable(action_spec):
            handler = action_spec
        elif isinstance(action_spec, dict):
            action_name = str(action_spec.get("action", "")).strip()
            target_name = str(action_spec.get("target", "")).strip() or None
        else:
            action_name = str(action_spec).strip()

        target_ctrl = self._resolve_button_target(target_name, side)
        context = {
            "side": side,
            "mode": str(getattr(self.control_mode, "name", self.control_mode)),
            "left_status": left_status,
            "right_status": right_status,
            "controller": self,
            "target_controller": target_ctrl,
        }

        if handler is not None:
            try:
                handler(context)
            except Exception as e:
                self._log(f"⚠️ 自定义按钮回调执行失败: {e}")
            return

        if not action_name:
            return

        # 用户注册的动作优先
        try:
            reg = self._custom_button_action_handlers.get(action_name, None)
            if callable(reg):
                reg(self, target_ctrl, context)
                return
        except Exception:
            pass

        # 内置动作
        try:
            if action_name == "toggle_mode":
                self.toggle_control_mode()
            elif action_name == "increase_speed":
                self.increase_speed()
            elif action_name == "decrease_speed":
                self.decrease_speed()
            elif action_name == "save_position":
                self.save_current_position()
            elif action_name == "emergency_stop":
                self.emergency_stop()
            elif action_name == "home_to_hardware_zero":
                target_ctrl.home_to_hardware_zero()
            elif action_name == "close_gripper":
                target_ctrl.close_gripper()
            elif action_name == "open_gripper":
                target_ctrl.open_gripper()
            elif action_name == "att_toggle_imu_pause":
                status = left_status if str(side).lower() == "left" else right_status
                target_ctrl._get_att_mode().toggle_imu_pause(status)
            else:
                self._log(f"⚠️ 未知按钮动作: {action_name}")
        except Exception as e:
            self._log(f"⚠️ 执行按钮动作失败({action_name}): {e}")

    def _apply_custom_button_mapping(
        self,
        *,
        is_button_pressed,
        consumed_edge_buttons: set,
        left_status: dict,
        right_status: dict,
    ) -> bool:
        """
        应用自定义按钮映射。
        Returns:
            bool: True 表示应当跳过默认硬编码映射（disable_default 生效）
        """
        try:
            enabled = bool(getattr(self, "_custom_button_mapping_enabled", False))
            disable_default = bool(getattr(self, "_custom_button_mapping_disable_default", False))
            if not enabled:
                return False

            ctx = "attitude" if self.control_mode == ControlMode.ATTITUDE else "base"
            mapping = getattr(self, "_custom_button_mapping", {}).get(ctx, {}) or {}
            consume = bool(getattr(self, "_custom_button_mapping_consume_buttons", True))

            if not isinstance(mapping, dict):
                return disable_default

            for raw_key, action_spec in mapping.items():
                key = str(raw_key).strip().lower()
                if "." not in key:
                    continue
                side, btn = key.split(".", 1)
                side = side.strip().lower()
                btn = btn.strip().lower()
                if side not in ("left", "right") or not btn:
                    continue

                if is_button_pressed(side, btn):
                    self._execute_mapped_action(
                        action_spec,
                        side=side,
                        left_status=left_status,
                        right_status=right_status,
                    )
                    if consume:
                        consumed_edge_buttons.add((side, btn))

            return disable_default
        except Exception:
            return False

    def _process_buttons(self, left_status: dict, right_status: dict):
        """处理按键输入"""
        left_buttons = left_status['buttons']
        right_buttons = right_status['buttons']
        
        # 数据采集触发时，可选择吞掉其上升沿事件，避免同帧触发其它逻辑（例如 PLUS 同时调速）
        consumed_edge_buttons = set()
        
        # 检测按键变化（只在按键按下瞬间触发）
        def is_button_pressed(side, button_name):
            key = f"{side}_{button_name}"
            current = side == 'left' and left_buttons.get(button_name, False) or \
                     side == 'right' and right_buttons.get(button_name, False)
            last = self.last_button_states.get(key, False)
            self.last_button_states[key] = current
            # 若该按键被数据采集触发器“吞掉”，则不再向下游暴露上升沿，但仍更新 last_button_states
            if (side, button_name) in consumed_edge_buttons:
                return False
            return current and not last  # 上升沿检测
        

        # ==========================
        # 数据采集专用按键（仅使用右手柄按键）
        # 优先级最高，在所有模式下都生效
        # ==========================
        try:
            def _get_buttons_by_side(_side: str):
                s = str(_side or "").strip().lower()
                return left_buttons if s == "left" else right_buttons

            def _trigger_state(trig):
                """
                Returns:
                    (active, buttons_used)
                    buttons_used: list[(side, button)]
                """
                try:
                    if not trig:
                        return False, []
                    side, btns = trig
                    btns = tuple(btns) if isinstance(btns, (tuple, list)) else (btns,)
                    btns = tuple(str(b).strip().lower() for b in btns if str(b).strip())
                    if not btns:
                        return False, []
                    bmap = _get_buttons_by_side(side)
                    active = True
                    used = []
                    norm_side = str(side).strip().lower() or "right"
                    for b in btns:
                        used.append((norm_side, b))
                        if not bool(bmap.get(b, False)):
                            active = False
                    return bool(active), used
                except Exception:
                    return False, []

            record_trig = getattr(self, "_data_collection_record_trigger", ("right", ("right_stick",)))
            save_exit_trig = getattr(self, "_data_collection_save_exit_trigger", ("right", ("r", "zr")))
            consume = bool(getattr(self, "_data_collection_consume_buttons", True))

            # record trigger
            record_current, record_used = _trigger_state(record_trig)
            last_record = bool(getattr(self, "_data_collection_last_record_state", False))
            if record_current and (not last_record):
                if self._right_stick_callback is not None:
                    try:
                        self._right_stick_callback()
                    except Exception as e:
                        self._log(f"⚠️ 数据采集回调失败: {e}")
                if consume:
                    for it in record_used:
                        consumed_edge_buttons.add(it)
            self._data_collection_last_record_state = record_current
            # 兼容旧字段名（不再强绑定 right_stick）
            self._last_right_stick_state = record_current

            # save_exit trigger
            save_current, save_used = _trigger_state(save_exit_trig)
            last_save = bool(getattr(self, "_data_collection_last_save_exit_state", False))
            if save_current and (not last_save):
                if self._r_zr_callback is not None:
                    try:
                        self._r_zr_callback()
                    except Exception as e:
                        self._log(f"⚠️ 数据采集回调失败: {e}")
                if consume:
                    for it in save_used:
                        consumed_edge_buttons.add(it)
            self._data_collection_last_save_exit_state = save_current
            # 兼容旧字段名（不再强绑定 r+zr）
            self._last_r_zr_state = save_current
        except Exception:
            pass

        if bool(getattr(self, "_single_left_control_enabled", False)):
            # 单手柄平移阶段保留原方向键 J5/J6；旋转阶段才复用右手柄 ABXY 功能。
            if is_button_pressed('left', 'minus'):
                self._single_left_control_phase = (
                    "rotation"
                    if self._single_left_control_phase == "translation"
                    else "translation"
                )
                self._reset_cartesian_input_shape()
                self._arm_neutral_recovery_guard()
                phase_text = "旋转" if self._single_left_control_phase == "rotation" else "平移"
                self._log(f"🎮 单手柄已切换为{phase_text}控制")
            if self._single_left_control_phase == "rotation":
                if is_button_pressed('left', 'left'):
                    self.home_to_hardware_zero()
                if is_button_pressed('left', 'right'):
                    self.close_gripper()
                if is_button_pressed('left', 'down'):
                    self.open_gripper()
                # 旋转阶段上键对应原 X，但按需求明确禁用关节模式切换。
                is_button_pressed('left', 'up')
            if is_button_pressed('left', 'capture'):
                self.save_current_position()
            return

        # 上层自定义按钮映射（可选）：
        # - enabled=False（默认）：保持原始硬编码行为；
        # - enabled=True, disable_default=False：自定义映射与默认映射并存（同键通常由自定义优先消费）；
        # - enabled=True, disable_default=True：完全由上层映射接管 edge 按键。
        try:
            if self._apply_custom_button_mapping(
                is_button_pressed=is_button_pressed,
                consumed_edge_buttons=consumed_edge_buttons,
                left_status=left_status,
                right_status=right_status,
            ):
                return
        except Exception:
            pass
        
        # 姿态模式：避免与基础手柄控制混在一起（左手柄静默）
        if self.control_mode == ControlMode.ATTITUDE:
            # 双臂姿态：右手柄的按钮需要按“右手柄绑定”分发到对应机械臂
            # 注意：此处不交换 controller 实例，只选择目标控制器。
            if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                try:
                    r_idx = int(getattr(self, "_dual_right_arm_index", 1) or 1)
                except Exception:
                    r_idx = 1
                right_target = self if r_idx == 1 else self._arm2_controller
            else:
                right_target = self

            try:
                if is_button_pressed('right', 'plus'):
                    self.increase_speed()
            except Exception:
                pass
            try:
                if is_button_pressed('left', 'minus'):
                    self.decrease_speed()
            except Exception:
                pass

            # 左手柄方向键映射（单手柄遥操模式专用）：复现右手柄 ABXY 的功能。
            # 约定：X(左) / Y(上) / A(右) / B(下)
            # - 左(←) = X：硬件回零
            # - 上(↑) = Y：离合（由 process_clutch_button 处理）
            # - 右(→) = A：闭合夹爪
            # - 下(↓) = B：张开夹爪
            if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                # 根据当前绑定关系决定：左手柄到底控制 Arm1 还是 Arm2
                try:
                    l_idx = int(getattr(self, "_dual_left_arm_index", 2) or 2)
                except Exception:
                    l_idx = 2
                target_ctrl = self._arm2_controller if l_idx == 2 else self

                try:
                    if is_button_pressed('left', 'left'):
                        target_ctrl.home_to_hardware_zero()
                except Exception:
                    pass
                # ↑ 是持续按住的离合；不要作为上升沿动作消费。
                try:
                    if is_button_pressed('left', 'right'):
                        target_ctrl.close_gripper()
                    if is_button_pressed('left', 'down'):
                        target_ctrl.open_gripper()
                except Exception:
                    pass
            else:
                # 单臂姿态：若只连接左手柄，也允许左方向键控制同一套逻辑
                try:
                    if is_button_pressed('left', 'left'):
                        self.home_to_hardware_zero()
                except Exception:
                    pass
                # ↑ 是持续按住的离合；不要作为上升沿动作消费。
                try:
                    if is_button_pressed('left', 'right'):
                        self.close_gripper()
                    if is_button_pressed('left', 'down'):
                        self.open_gripper()
                except Exception:
                    pass

            # X按键 - 触发硬件回零（回到驱动器保存的坐标原点，homing_mode=4）
            if is_button_pressed('right', 'x'):
                try:
                    right_target.home_to_hardware_zero()
                except Exception:
                    pass

            # A按键 - 关闭夹爪
            if is_button_pressed('right', 'a'):
                try:
                    right_target.close_gripper()
                except Exception:
                    pass

            # B按键 - 打开夹爪
            if is_button_pressed('right', 'b'):
                try:
                    right_target.open_gripper()
                except Exception:
                    pass

            # 其余按键在姿态模式下不处理（包括 X/Plus/Minus/Capture/Home）
            return

        # X按键 - 切换控制模式（仅基础控制）
        if is_button_pressed('right', 'x'):
            self.toggle_control_mode()
        
        # Y按键 - 触发硬件回零（回到驱动器保存的坐标原点，homing_mode=4）
        if is_button_pressed('right', 'y'):
            self.home_to_hardware_zero()
        
        # A按键 - 关闭夹爪
        if is_button_pressed('right', 'a'):
            self.close_gripper()
        
        # B按键 - 打开夹爪
        if is_button_pressed('right', 'b'):
            self.open_gripper()
        
        # +按键 - 增加速度 ⚡
        if is_button_pressed('right', 'plus'):
            self.increase_speed()
        
        # -按键 - 降低速度 🐌
        if is_button_pressed('left', 'minus'):
            self.decrease_speed()
        
        # Capture按键 - 记录位置 💾
        if is_button_pressed('left', 'capture'):
            self.save_current_position()
        
        # HOME按键 - 紧急停止（仅基础控制）
        if is_button_pressed('right', 'home'):
            self.emergency_stop()
        
        # === 方向键：直接控制关节5和6 ===
        # 这些按键支持持续按下（在控制循环中处理）
        # 这里不处理方向键，移到控制循环中

    def _reset_cartesian_input_shape(self) -> None:
        """切换单手柄子模式时清空平滑残量，避免上一模式继续漂移。"""
        try:
            self._cartesian_shaped_twist = {
                "linear_velocity_mm_s": [0.0, 0.0, 0.0],
                "angular_velocity_deg_s": [0.0, 0.0, 0.0],
            }
            self._cartesian_last_input_twist = {
                "linear_velocity_mm_s": [0.0, 0.0, 0.0],
                "angular_velocity_deg_s": [0.0, 0.0, 0.0],
            }
        except Exception:
            pass

    def _single_left_cartesian_statuses(self, left_status: dict) -> Tuple[dict, dict]:
        """把左手柄输入映射到现有双手柄笛卡尔算法，不复制运动逻辑。"""
        left_buttons = dict((left_status or {}).get("buttons") or {})
        left_stick = dict((left_status or {}).get("analog_stick") or {})
        raw_left_h = left_stick.get("horizontal", 2048)
        raw_left_v = left_stick.get("vertical", 2048)
        left_h = float(2048 if raw_left_h is None else raw_left_h)
        left_v = float(2048 if raw_left_v is None else raw_left_v)
        neutral_left = {
            "buttons": {"l": False, "zl": False},
            "analog_stick": {
                "horizontal": self._get_stick_center("left", "horizontal"),
                "vertical": self._get_stick_center("left", "vertical"),
            },
            "_present": True,
        }
        neutral_right = {
            "buttons": {"r": False, "zr": False},
            "analog_stick": {
                "horizontal": self._get_stick_center("right", "horizontal"),
                "vertical": self._get_stick_center("right", "vertical"),
            },
            "_present": False,
        }
        if self._single_left_control_phase != "rotation":
            return left_status, neutral_right

        # 保留左摇杆相对中位的偏移量，投影到既有右摇杆旋转输入。
        right_h = self._get_stick_center("right", "horizontal") + (
            left_h - self._get_stick_center("left", "horizontal")
        )
        right_v = self._get_stick_center("right", "vertical") + (
            left_v - self._get_stick_center("left", "vertical")
        )
        synthetic_right = {
            "buttons": {
                "r": bool(left_buttons.get("l", False)),
                "zr": bool(left_buttons.get("zl", False)),
            },
            "analog_stick": {"horizontal": right_h, "vertical": right_v},
            "_present": True,
        }
        return neutral_left, synthetic_right

    def _note_single_left_motion_result(self, has_input: bool, motion_sent: bool) -> None:
        """单手柄输入持续有效但没有运动时给出节流诊断。"""
        if not bool(getattr(self, "_single_left_control_enabled", False)):
            return
        if not has_input or motion_sent:
            self._single_left_no_motion_since = None
            return
        now = time.monotonic()
        if self._single_left_no_motion_since is None:
            self._single_left_no_motion_since = now
            return
        if now - float(self._single_left_no_motion_since) < 0.35:
            return
        if now - float(self._single_left_no_motion_last_log or 0.0) < 1.0:
            return
        diagnostics = self.get_motion_diagnostics()
        reason = str(diagnostics.get("last_rejection_reason") or "no_motion_output")
        self._single_left_no_motion_last_log = now
        self._log(
            "⚠️ 已收到左手柄输入，但机械臂未产生运动："
            f"{reason}；请检查当前方向是否触发关节限位、工作空间边界或反馈未就绪"
        )
    
    def _process_dpad_joint_control(self, left_status: dict) -> bool:
        """
        处理方向键点动，上下控制 J5，左右控制 J6。
        
        Returns:
            bool: 是否有方向键输入
        """
        left_buttons = left_status['buttons']
        
        # 检测方向键
        up = left_buttons.get('up', False)
        down = left_buttons.get('down', False)
        left = left_buttons.get('left', False)
        right = left_buttons.get('right', False)
        
        # 使用速度模式 jog：按住连续转，松手软停（更贴近示教器点动体验）
        speed_mult = self._get_current_speed_multiplier()
        base_deg_per_sec = float(self.params.get("dpad_output_deg_per_sec", 60.0) or 60.0)
        out_deg_per_sec = base_deg_per_sec * float(speed_mult)
        out_rpm = out_deg_per_sec / 6.0  # 输出端 deg/s -> rpm
        accel = int(float(self.params.get("dpad_speed_accel_rpm_s", 1200) or 1200) * float(speed_mult))
        keepalive_s = float(self.params.get("dpad_keepalive_s", 0.15) or 0.15)

        # 相反方向同时按下时不点动。
        vertical_sign = 0
        if up ^ down:
            vertical_sign = -1 if up else 1
        j6_sign = 0
        if left ^ right:
            j6_sign = 1 if right else -1  # 右正，左负

        # 方向键是速度 jog，限位判断前尽量刷新两个关节的真实反馈。
        # 否则 current_joint_angles 可能是旧命令值，长按时会让软限位判断滞后。
        try:
            for motor_id, joint_index in ((5, 4), (6, 5)):
                motor = self.motors.get(motor_id) if self.motors else None
                if motor is None:
                    continue
                rr = float(self._get_motor_reducer_ratio(motor_id))
                direction = int(self._get_motor_direction(motor_id))
                actual = self._get_cached_output_angle(motor_id, motor, rr, direction)
                if actual is not None:
                    self.current_joint_angles[joint_index] = float(actual)
        except Exception:
            pass

        # 方向键点动同样受“硬限位(±margin)”约束：到达边界后禁止继续同方向，但允许往回走
        try:
            eps = float(self.params.get("joint_hard_limit_eps_deg", 0.2) or 0.2)
        except Exception:
            eps = 0.2
        try:
            vertical_cur = float(self.current_joint_angles[4])
            j6_cur = float(self.current_joint_angles[5])
        except Exception:
            vertical_cur = 0.0
            j6_cur = 0.0
        try:
            vertical_mn, vertical_mx = self._get_hard_joint_limits(4)
            if vertical_sign > 0 and vertical_cur >= float(vertical_mx) - eps:
                vertical_sign = 0
            if vertical_sign < 0 and vertical_cur <= float(vertical_mn) + eps:
                vertical_sign = 0
        except Exception:
            pass
        try:
            j6_mn, j6_mx = self._get_hard_joint_limits(5)
            if j6_sign > 0 and j6_cur >= float(j6_mx) - eps:
                j6_sign = 0
            if j6_sign < 0 and j6_cur <= float(j6_mn) + eps:
                j6_sign = 0
        except Exception:
            pass

        has_movement = False
        has_movement |= self._dpad_jog_motor(motor_id=5, joint_index=4, output_sign=vertical_sign, out_rpm=out_rpm, accel=accel, keepalive_s=keepalive_s)
        has_movement |= self._dpad_jog_motor(motor_id=6, joint_index=5, output_sign=j6_sign, out_rpm=out_rpm, accel=accel, keepalive_s=keepalive_s)
        if has_movement:
            self._mark_joint_anchor_dirty()
        return has_movement

    def _dpad_jog_motor(self, *, motor_id: int, joint_index: int, output_sign: int, out_rpm: float, accel: int, keepalive_s: float) -> bool:
        """
        方向键速度点动：根据 output_sign（-1/0/+1）给指定关节发送速度模式。
        - output_sign!=0：持续 jog（必要时 keepalive）
        - output_sign==0：下发 speed=0 软停（避免硬急停抖动）
        """
        if not self.motors or motor_id not in self.motors:
            return False

        # 兼容：避免旧实例/热更新导致的属性缺失（线程里不允许炸）
        try:
            if not hasattr(self, "_dpad_last_cmd_rpm"):
                self._dpad_last_cmd_rpm = {5: 0.0, 6: 0.0}
            if not hasattr(self, "_dpad_last_send_t"):
                self._dpad_last_send_t = {5: 0.0, 6: 0.0}
            if not hasattr(self, "_dpad_last_feedback_t"):
                self._dpad_last_feedback_t = {5: 0.0, 6: 0.0}
        except Exception:
            pass

        motor = self.motors[motor_id]

        # 将“输出端 rpm”转换为“电机端 rpm”
        try:
            reducer_ratio = float(self._get_motor_reducer_ratio(motor_id))
            direction = int(self._get_motor_direction(motor_id))
        except Exception:
            reducer_ratio = 1.0
            direction = 1

        desired_motor_rpm = float(output_sign) * float(out_rpm) * reducer_ratio * float(direction)
        now = time.time()
        last_rpm = float(self._dpad_last_cmd_rpm.get(motor_id, 0.0) or 0.0)
        last_send = float(self._dpad_last_send_t.get(motor_id, 0.0) or 0.0)

        # 重要：output_sign==0 时，仅在“从非0 -> 0”的释放瞬间下发一次 soft-stop。
        # 否则 keepalive 会持续下发 speed=0，可能导致其它位置控制（例如 UI 单独调 J5）一直抢不过来。
        if int(output_sign) == 0:
            need_send = abs(last_rpm) > 1e-3
        else:
            # 是否需要发送：速度变化 or keepalive 超时
            need_send = (abs(desired_motor_rpm - last_rpm) > 1e-3) or ((now - last_send) >= keepalive_s)
        if need_send:
            try:
                motor.control_actions.set_speed(speed=desired_motor_rpm, acceleration=int(accel), multi_sync=False)
                self._dpad_last_cmd_rpm[motor_id] = float(desired_motor_rpm)
                self._dpad_last_send_t[motor_id] = now
            except Exception:
                # 关键：失败也要节流，否则会在 50Hz 控制循环里“无限重试 -> 刷屏(0x0101) -> 更忙”
                try:
                    self._dpad_last_cmd_rpm[motor_id] = float(desired_motor_rpm)
                    self._dpad_last_send_t[motor_id] = now
                except Exception:
                    pass

        # 低频同步反馈到 current_joint_angles（保证笛卡尔控制 FK/IK 基于真实状态）
        try:
            fb_t = float(self._dpad_last_feedback_t.get(motor_id, 0.0) or 0.0)
            if (now - fb_t) >= 0.12:
                actual_output_angle = self._get_cached_output_angle(motor_id, motor, reducer_ratio, direction)
                if actual_output_angle is not None:
                    self.current_joint_angles[joint_index] = float(actual_output_angle)
                self._dpad_last_feedback_t[motor_id] = now
        except Exception:
            pass

        return output_sign != 0
    
    def _move_single_joint(self, joint_index: int, angle_delta: float):
        """
        单独控制指定关节（使用统一的关节模式参数）
        
        Args:
            joint_index: 关节索引 (0-5)
            angle_delta: 角度增量 (度)
        """
        if not self.motors:
            return
        
        try:
            motor_id = joint_index + 1  # 电机ID从1开始
            
            if motor_id not in self.motors:
                self._log(f"⚠️ 关节J{motor_id}未连接")
                return
            
            # 1. 获取当前输出端角度
            current_angle = self.current_joint_angles[joint_index]
            
            # 2. 计算新的输出端角度（目标）
            # 注意：这里**不能**对目标做 normalize_angle（会在接近 ±180° 时 wrap 导致“超限反转”）。
            # 示教器行为：到达限位边界就停下（clamp），不允许反向绕圈去追目标。
            min_angle, max_angle = self.joint_limits[joint_index]
            new_angle = current_angle + float(angle_delta)
            # 手柄“硬限位”：提前收紧 margin（默认±5°）
            try:
                margin = float(self.params.get("joint_hard_limit_margin_deg", 5.0) or 5.0)
            except Exception:
                margin = 5.0
            new_angle = self._clamp_angle_to_limits_with_margin(joint_index, new_angle, margin)
            # 若已在限位且继续往外推，则不再重复发同位置命令
            if abs(new_angle - current_angle) < 1e-6:
                return
            
            # 5. 获取电机反馈（输出端角度）并限制“目标领先量”，避免松手后漂移太长
            motor = self.motors[motor_id]
            
            # 获取减速比和方向
            reducer_ratio = self._get_motor_reducer_ratio(motor_id)
            direction = self._get_motor_direction(motor_id)

            actual_output_angle = self._get_cached_output_angle(motor_id, motor, reducer_ratio, direction)
            lead_limit = float(self.params.get('max_command_lead_deg', 0.0) or 0.0)
            if actual_output_angle is not None and lead_limit > 0.0:
                diff = self._angle_diff_deg(new_angle, actual_output_angle)
                if abs(diff) > lead_limit:
                    # 将目标限制在“真实位置 + lead_limit”以内（保持方向一致）
                    new_angle = float(actual_output_angle) + (lead_limit if diff > 0 else -lead_limit)
                    # 仍需按限位 clamp（同样不做 normalize，防止 wrap）
                    new_angle = self._clamp_angle_to_limits(joint_index, new_angle)

            # 6. 更新当前角度状态（注意：这是“指令参考角”，不是物理真实角）
            self.current_joint_angles[joint_index] = new_angle
            
            # 转换为电机角度
            motor_angle = new_angle * reducer_ratio * direction
            
            # 使用统一的关节模式参数
            speed = int(self.params['joint_max_speed'] * self._get_current_speed_multiplier())
            acceleration = int(self.params['joint_acceleration'])
            deceleration = int(self.params['joint_deceleration'])
            
            # 发送梯形曲线命令（单关节，不同步）
            motor.control_actions.move_to_position_trapezoid(
                position=motor_angle,
                max_speed=speed,
                acceleration=acceleration,
                deceleration=deceleration,
                is_absolute=True,
                multi_sync=False  # 单关节运动不使用同步模式
            )
            
            # 7. 更新末端位置（正运动学）
            if self.kinematics:
                end_pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                self.current_position = end_pose['position']
                self.current_orientation = end_pose['euler_angles']
            
            # 8. 更新MuJoCo仿真
            if self.mujoco_controller:
                self.mujoco_controller.set_joint_positions(self.current_joint_angles)

            self._mark_joint_anchor_dirty()
            
        except Exception as e:
            self._log(f"❌ 关节J{motor_id}运动失败: {e}")
            # 回退角度
            self.current_joint_angles[joint_index] = current_angle

    def _angle_diff_deg(self, target: float, current: float) -> float:
        """
        计算 target-current 的最短角差（范围 [-180, 180)），用于角度 wrap-around 情况下的稳定比较。
        """
        try:
            diff = float(target) - float(current)
        except Exception:
            return 0.0
        # wrap to [-180, 180)
        diff = (diff + 180.0) % 360.0 - 180.0
        return diff

    def _get_cached_output_angle(
            self,
            motor_id: int,
            motor,
            reducer_ratio: float,
            direction: int,
            *,
            cache_ttl_s: Optional[float] = None,
        ) -> Optional[float]:
            """
            读取/缓存电机当前“输出端角度”（度）。
    
            - 为避免控制循环卡顿，默认使用缓存（ttl=feedback_cache_ttl_s）。
            - 读取失败则返回 None（上层会跳过 lead 限制，保持原行为）。
            """
            if cache_ttl_s is None:
                ttl = float(self.params.get("feedback_cache_ttl_s", 0.25) or 0.25)
            else:
                ttl = float(cache_ttl_s)
            ttl = max(0.0, ttl)
            now = time.time()
            try:
                t0, a0 = self._output_angle_cache.get(int(motor_id), (0.0, None))
                if a0 is not None and (now - float(t0) <= ttl):
                    return float(a0)
            except Exception:
                pass
    
            # 尝试读取电机角度（电机端）并换算到输出端角度
            try:
                with self._output_command_lock, self._feedback_io_lock:
                    motor_angle = motor.read_parameters.get_position()
                # motor_angle -> output_angle（与 sync_current_joint_angles 一致）
                output_angle = (float(motor_angle) * int(direction)) / float(reducer_ratio)
                output_angle = self.kinematics.normalize_angle(output_angle) if self.kinematics else output_angle
                # Debug：诊断输出端角度换算链路（默认关闭，避免刷屏）
                try:
                    if bool(self.params.get("debug_joycon_feedback", False)):
                        now = time.time()
                        last = getattr(self, "_dbg_fb_last_ts", 0.0)
                        if now - float(last) > 0.25:
                            setattr(self, "_dbg_fb_last_ts", now)
                            print(
                                f"[DBG][joycon_fb] M{int(motor_id)} motor={float(motor_angle):+.2f} rr={float(reducer_ratio):g} "
                                f"dir={int(direction):+d} out={float(output_angle):+.2f}"
                            )
                except Exception:
                    pass
                try:
                    self._output_angle_cache[int(motor_id)] = (now, float(output_angle))
                except Exception:
                    pass
                try:
                    arm = int(getattr(self, "_arm_index_for_config", 1) or 1)
                    previous = self.get_feedback_snapshot(arm)
                    joints = list(previous.get("joints") or [None] * 6)
                    joints[int(motor_id) - 1] = float(output_angle)
                    expected = len([mid for mid in range(1, 7) if mid in (self.motors or {})])
                    read_count = len([value for value in joints if value is not None])
                    position = previous.get("position")
                    orientation = previous.get("orientation")
                    if expected == 6 and read_count >= expected and all(value is not None for value in joints) and self.kinematics is not None:
                        pose = self.kinematics.get_end_effector_pose([float(value) for value in joints])
                        position = pose.get("position")
                        orientation = pose.get("euler_angles")
                    self._store_feedback_snapshot(
                        arm_index=arm,
                        joints=joints,
                        position=position,
                        orientation=orientation,
                        read_count=read_count,
                        expected_count=expected,
                    )
                except Exception:
                    pass
                return float(output_angle)
            except Exception:
                return None

    
    def _process_cartesian_control(
        self,
        left_status: dict,
        right_status: dict,
        dt: Optional[float] = None,
    ):
        """处理笛卡尔模式控制（混合坐标系）
        
        左手柄：世界坐标系平移
        右手柄：TCP工具坐标系旋转
        """
        # 读取摇杆值
        left_stick = left_status['analog_stick']
        right_stick = right_status['analog_stick']
        left_buttons = left_status['buttons']
        right_buttons = right_status['buttons']

        left_present = bool(left_status.get("_present", True))
        right_present = bool(right_status.get("_present", True))

        dt = float(dt or getattr(self, "_control_dt_s", 1.0 / 40.0) or (1.0 / 40.0))
        speed_mult = self._get_current_speed_multiplier()

        # === 笛卡尔增量限幅（防止摇杆突变导致跳变）===
        try:
            max_dxyz = float(self.params.get("cartesian_max_increment_dxyz_mm", 8.0) or 8.0)
            max_rpy = float(self.params.get("cartesian_max_increment_rpy_deg", 3.0) or 3.0)
        except Exception:
            max_dxyz, max_rpy = 8.0, 3.0
        max_dxyz = max(0.0, min(50.0, max_dxyz))
        max_rpy = max(0.0, min(15.0, max_rpy))
        
        # === 平移（基础笛卡尔键位）===
        # 约定：笛卡尔模式的平移只使用左手柄（左摇杆 + L/ZL）。
        # 右手柄“单独存在”时，不应切到姿态模式的键位（右摇杆 + R/ZR 平移），否则会造成你看到的错位映射。
        dx = dy = dz = 0.0
        if left_present:
            # 摇杆横向(←→)控制Y轴，纵向(↑↓)控制X轴
            trans_stick = left_stick
            if bool(self.params.get("cartesian_velocity_jog", True)):
                ux = self._map_cartesian_stick_unit(trans_stick['vertical'], center=self._get_stick_center("left", "vertical"))
                uy = -self._map_cartesian_stick_unit(trans_stick['horizontal'], center=self._get_stick_center("left", "horizontal"))
                v = float(self.params.get("cartesian_max_speed", 200.0) or 200.0) * float(speed_mult)
                dx = ux * v * dt
                dy = uy * v * dt
            else:
                dx = self._map_stick_value(trans_stick['vertical'], 'position', center=self._get_stick_center("left", "vertical")) * speed_mult
                dy = -self._map_stick_value(trans_stick['horizontal'], 'position', center=self._get_stick_center("left", "horizontal")) * speed_mult

            # Z 轴：L/ZL
            if left_buttons.get('l', False):
                dz = (float(self.params.get("cartesian_max_speed", 200.0) or 200.0) * float(speed_mult) * dt) if bool(self.params.get("cartesian_velocity_jog", True)) else (self.params['cartesian_position_step'] * speed_mult)
            elif left_buttons.get('zl', False):
                dz = -(float(self.params.get("cartesian_max_speed", 200.0) or 200.0) * float(speed_mult) * dt) if bool(self.params.get("cartesian_velocity_jog", True)) else (-self.params['cartesian_position_step'] * speed_mult)
        
        # === 旋转（基础笛卡尔键位）===
        # 右手柄：右摇杆 Roll/Pitch，R/ZR 控制 Yaw。
        droll = dpitch = dyaw = 0.0
        if right_present:
            # 摇杆控制Roll/Pitch（世界坐标系）
            if bool(self.params.get("cartesian_velocity_jog", True)):
                ur = self._map_cartesian_stick_unit(right_stick['horizontal'], center=self._get_stick_center("right", "horizontal"))   # Roll
                up = -self._map_cartesian_stick_unit(right_stick['vertical'], center=self._get_stick_center("right", "vertical"))    # Pitch
                w = float(self.params.get("cartesian_max_angular_speed", 30.0) or 30.0) * float(speed_mult)
                droll = ur * w * dt
                dpitch = up * w * dt
            else:
                droll = self._map_stick_value(right_stick['horizontal'], 'rotation', center=self._get_stick_center("right", "horizontal")) * speed_mult    # Roll
                dpitch = -self._map_stick_value(right_stick['vertical'], 'rotation', center=self._get_stick_center("right", "vertical")) * speed_mult   # Pitch
            # R/ZR控制Yaw（世界坐标系）
            if right_buttons.get('r', False):
                dyaw = (float(self.params.get("cartesian_max_angular_speed", 30.0) or 30.0) * float(speed_mult) * dt) if bool(self.params.get("cartesian_velocity_jog", True)) else (self.params['cartesian_rotation_step'] * speed_mult)
            elif right_buttons.get('zr', False):
                dyaw = -(float(self.params.get("cartesian_max_angular_speed", 30.0) or 30.0) * float(speed_mult) * dt) if bool(self.params.get("cartesian_velocity_jog", True)) else (-self.params['cartesian_rotation_step'] * speed_mult)

        if bool(self.params.get("cartesian_velocity_jog", True)):
            shaped_linear, shaped_angular = self._shape_cartesian_input_twist(
                [dx / dt, dy / dt, dz / dt],
                [droll / dt, dpitch / dt, dyaw / dt],
                dt,
            )
            linear_cap = (
                float(self.params.get("cartesian_max_speed", 200.0) or 200.0)
                * float(speed_mult)
            )
            angular_cap = (
                float(
                    self.params.get("cartesian_max_angular_speed", 30.0) or 30.0
                )
                * float(speed_mult)
            )
            linear_norm = float(np.linalg.norm(shaped_linear))
            if linear_cap > 0.0 and linear_norm > linear_cap:
                shaped_linear *= linear_cap / linear_norm
            angular_norm = float(np.linalg.norm(shaped_angular))
            if angular_cap > 0.0 and angular_norm > angular_cap:
                shaped_angular *= angular_cap / angular_norm
            self._cartesian_last_input_twist = {
                "linear_velocity_mm_s": shaped_linear.tolist(),
                "angular_velocity_deg_s": shaped_angular.tolist(),
            }
            dx, dy, dz = (shaped_linear * dt).tolist()
            droll, dpitch, dyaw = (shaped_angular * dt).tolist()
        
        # 应用笛卡尔增量限幅（防止摇杆突变导致跳变）
        if max_dxyz > 0 and (abs(dx) > max_dxyz or abs(dy) > max_dxyz or abs(dz) > max_dxyz):
            dxyz = np.array([dx, dy, dz], dtype=float)
            norm_xyz = float(np.linalg.norm(dxyz))
            if norm_xyz > 1e-9:
                scale = min(1.0, max_dxyz / norm_xyz)
                dx, dy, dz = float(dxyz[0] * scale), float(dxyz[1] * scale), float(dxyz[2] * scale)
        if max_rpy > 0 and (abs(droll) > max_rpy or abs(dpitch) > max_rpy or abs(dyaw) > max_rpy):
            drpy = np.array([droll, dpitch, dyaw], dtype=float)
            norm_rpy = float(np.linalg.norm(drpy))
            if norm_rpy > 1e-9:
                scale = min(1.0, max_rpy / norm_rpy)
                droll, dpitch, dyaw = float(drpy[0] * scale), float(drpy[1] * scale), float(drpy[2] * scale)
        
        # 如果有移动，执行笛卡尔增量运动（世界坐标系）
        if abs(dx) > 1e-6 or abs(dy) > 1e-6 or abs(dz) > 1e-6 or \
           abs(droll) > 1e-6 or abs(dpitch) > 1e-6 or abs(dyaw) > 1e-6:
            return bool(self._execute_cartesian_increment(
                dx,
                dy,
                dz,
                droll,
                dpitch,
                dyaw,
                control_dt_s=dt,
                persistent_target=True,
            ))
        return False

    def _process_joint_control(
        self,
        left_status: dict,
        right_status: dict,
        dt: Optional[float] = None,
    ):
        """处理关节模式控制"""
        if dt is None:
            dt = getattr(self, "_control_dt_s", 1.0 / 40.0)
        dt = max(0.005, min(0.05, float(dt or (1.0 / 40.0))))
        # 读取摇杆值
        left_stick = left_status['analog_stick']
        right_stick = right_status['analog_stick']
        left_buttons = left_status['buttons']
        right_buttons = right_status['buttons']
        
        left_present = bool(left_status.get("_present", True))
        right_present = bool(right_status.get("_present", True))

        # 关节角度增量
        joint_deltas = [0.0] * 6

        speed_mult = self._get_current_speed_multiplier()
        if bool(self.params.get("joint_velocity_jog", True)):
            wj = float(self.params.get("joint_jog_max_deg_per_sec", 60.0) or 60.0) * float(speed_mult)

            if left_present:
                # 左摇杆控制关节1和2（对换方向）
                joint_deltas[0] = -self._map_stick_unit(left_stick['horizontal'], center=self._get_stick_center("left", "horizontal")) * wj * dt
                joint_deltas[1] = self._map_stick_unit(left_stick['vertical'], center=self._get_stick_center("left", "vertical")) * wj * dt

                # L/ZL 控制关节3
                if left_buttons.get('zl', False):
                    joint_deltas[2] = wj * dt
                elif left_buttons.get('l', False):
                    joint_deltas[2] = -wj * dt

            if right_present:
                # 右摇杆控制关节4和5（对换方向）
                joint_deltas[3] = -self._map_stick_unit(right_stick['horizontal'], center=self._get_stick_center("right", "horizontal")) * wj * dt
                joint_deltas[4] = self._map_stick_unit(right_stick['vertical'], center=self._get_stick_center("right", "vertical")) * wj * dt

                # R/ZR 控制关节6
                if right_buttons.get('r', False):
                    joint_deltas[5] = wj * dt
                elif right_buttons.get('zr', False):
                    joint_deltas[5] = -wj * dt
        else:
            # 旧行为：固定步长点动
            joint_deltas[0] = -self._map_stick_value(left_stick['horizontal'], 'joint', center=self._get_stick_center("left", "horizontal"))  # 横向对换
            joint_deltas[1] = self._map_stick_value(left_stick['vertical'], 'joint', center=self._get_stick_center("left", "vertical"))     # 纵向对换
            if left_buttons.get('zl', False):  # ZL → 正向
                joint_deltas[2] = self.params['joint_angle_step']
            elif left_buttons.get('l', False):  # L → 负向
                joint_deltas[2] = -self.params['joint_angle_step']
            joint_deltas[3] = -self._map_stick_value(right_stick['horizontal'], 'joint', center=self._get_stick_center("right", "horizontal"))  # 横向对换
            joint_deltas[4] = self._map_stick_value(right_stick['vertical'], 'joint', center=self._get_stick_center("right", "vertical"))     # 纵向对换
            if right_buttons.get('r', False):
                joint_deltas[5] = self.params['joint_angle_step']
            elif right_buttons.get('zr', False):
                joint_deltas[5] = -self.params['joint_angle_step']
            joint_deltas = [delta * speed_mult for delta in joint_deltas]
        
        # 摇杆死区已在映射函数中处理。这里不能再用“每帧角度 > 0.1°”
        # 作为第二层死区，否则刷新率提高或速度降低后，合法输入会被静默吞掉。
        if any(abs(delta) > 1e-9 for delta in joint_deltas):
            self._record_test_log(
                "mapped_joint_input",
                control_dt_s=float(dt),
                speed_multiplier=float(speed_mult),
                joint_deltas_deg=list(joint_deltas),
                left_stick=left_stick,
                right_stick=right_stick,
                left_buttons=left_buttons,
                right_buttons=right_buttons,
            )
            if not self._anchor_joint_mode_to_feedback():
                return False
            result = self._execute_joint_increment(joint_deltas)
            if result is not True:
                self._record_test_log(
                    "joint_command_rejected",
                    joint_deltas_deg=list(joint_deltas),
                    feedback=self._feedback_for_test_log(),
                )
            return result
        return False

    def _execute_joint_scurve(self, v_des_out_deg_s: List[float], dt: float = 0.02):
        """
        关节模式 S 曲线（jerk/加速度受限）：输入期望角速度(输出端deg/s)，输出连续的目标角度并下发。

        注意：这是“速度跟随器”，不会像轨迹规划那样一次生成一整段点列；它更适合手柄实时输入。
        """
        if not self.motors or not self.motor_config_manager:
            return
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return

        # 参数
        try:
            a_max = float(self.params.get("joint_scurve_max_acc_deg_s2", 240.0) or 240.0)
        except Exception:
            a_max = 240.0
        a_max = max(1.0, float(a_max))

        try:
            j_max = float(self.params.get("joint_scurve_max_jerk_deg_s3", 2200.0) or 2200.0)
        except Exception:
            j_max = 2200.0
        j_max = max(10.0, float(j_max))

        try:
            dead_v = float(self.params.get("joint_scurve_deadband_deg_s", 0.5) or 0.5)
        except Exception:
            dead_v = 0.5
        dead_v = max(0.0, float(dead_v))

        try:
            v_gain = float(self.params.get("joint_scurve_speed_gain", 1.0) or 1.0)
        except Exception:
            v_gain = 1.0
        v_gain = max(0.05, min(2.0, float(v_gain)))

        try:
            rpm_min = float(self.params.get("joint_scurve_min_rpm", 12.0) or 12.0)
        except Exception:
            rpm_min = 12.0
        rpm_min = max(0.0, min(80.0, float(rpm_min)))

        try:
            accel_rpm_s = int(float(self.params.get("joint_scurve_speed_accel_rpm_s", 1200) or 1200))
        except Exception:
            accel_rpm_s = 1200
        accel_rpm_s = max(10, int(accel_rpm_s))

        max_rpm = int(self.params['joint_max_speed'] * self._get_current_speed_multiplier())
        max_rpm = max(8, int(max_rpm))

        # 同步一点反馈，避免内部状态漂移造成抖动
        try:
            self._sync_joint_angles_from_feedback_cached()
        except Exception:
            pass

        # 初始化状态
        try:
            if self._joint_scurve_pos is None or len(self._joint_scurve_pos) != 6:
                self._joint_scurve_pos = np.array(self.current_joint_angles, dtype=float)
                self._joint_scurve_vel = np.zeros(6, dtype=float)
                self._joint_scurve_acc = np.zeros(6, dtype=float)
        except Exception:
            self._joint_scurve_pos = np.array(self.current_joint_angles, dtype=float)
            self._joint_scurve_vel = np.zeros(6, dtype=float)
            self._joint_scurve_acc = np.zeros(6, dtype=float)

        v_des = np.array([float(x) for x in (v_des_out_deg_s[:6] if v_des_out_deg_s else [0]*6)], dtype=float) * float(v_gain)
        # 小速度死区
        v_des[np.abs(v_des) < dead_v] = 0.0

        # jerk-limited acceleration to reach v_des
        v = self._joint_scurve_vel.astype(float)
        a = self._joint_scurve_acc.astype(float)
        p_prev = self._joint_scurve_pos.astype(float).copy()

        # desired acceleration to reach v_des within dt, clipped by a_max
        a_des = (v_des - v) / max(1e-6, float(dt))
        a_des = np.clip(a_des, -a_max, a_max)

        # jerk limit: a -> a_des
        da_max = j_max * float(dt)
        da = np.clip(a_des - a, -da_max, da_max)
        a = a + da

        # integrate
        v = v + a * float(dt)
        p = self._joint_scurve_pos.astype(float) + v * float(dt)

        # clamp to joint limits; clamp hit => stop that axis (avoid windup)
        for i in range(6):
            try:
                p_i = float(p[i])
                p_clamped = float(self._clamp_angle_to_limits(i, p_i))
                if abs(p_clamped - p_i) > 1e-9:
                    p[i] = p_clamped
                    v[i] = 0.0
                    a[i] = 0.0
            except Exception:
                pass

        # 更新状态
        self._joint_scurve_pos = p
        self._joint_scurve_vel = v
        self._joint_scurve_acc = a

        # 发送：使用速度模式（和方向键 J5/J6 一样），方向由 RPM 正负决定，避免“方向位解释差异”导致锁死。
        commands = []
        for i in range(6):
            motor_id = i + 1
            if motor_id not in self.motors:
                continue
            try:
                rr = float(self._get_motor_reducer_ratio(motor_id))
                direction = int(self._get_motor_direction(motor_id))
            except Exception:
                rr = 1.0
                direction = 1

            # 输出端角速度(deg/s) -> 电机端RPM（带符号）
            motor_rpm = (float(v[i]) * rr * float(direction)) / 6.0
            if abs(motor_rpm) < 1e-6:
                motor_rpm = 0.0
            else:
                # 小速度保底（避免粘滞），但保留符号
                if rpm_min > 0.0 and abs(motor_rpm) < float(rpm_min):
                    motor_rpm = float(math.copysign(float(rpm_min), motor_rpm))
                motor_rpm = float(np.clip(motor_rpm, -float(max_rpm), float(max_rpm)))

            func_body = ZDTCommandBuilder.speed_mode(
                speed=float(motor_rpm),
                acceleration=int(accel_rpm_s),
                multi_sync=False,
            )
            commands.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, func_body))

        if commands:
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(commands, expected_ack_motor_id=1, wait_ack=False, timeout_ms=200, mode="control")

        # 更新对外状态（用于 UI/FK 等）
        try:
            self.current_joint_angles = [float(x) for x in p.tolist()]
            if self.kinematics:
                end_pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                self.current_position = end_pose['position']
                self.current_orientation = end_pose['euler_angles']
        except Exception:
            pass
    
    def _check_stick_input(self, left_status: dict, right_status: dict) -> bool:
        """
        检测是否有摇杆或按键输入
        
        Returns:
            bool: 是否有输入
        """
        left_stick = left_status['analog_stick']
        right_stick = right_status['analog_stick']
        left_buttons = left_status['buttons']
        right_buttons = right_status['buttons']
        
        # 检测左摇杆
        left_h = left_stick['horizontal'] - self._get_stick_center("left", "horizontal")
        left_v = left_stick['vertical'] - self._get_stick_center("left", "vertical")
        if abs(left_h) > self.params['stick_deadzone'] or abs(left_v) > self.params['stick_deadzone']:
            return True
        
        # 检测右摇杆
        right_h = right_stick['horizontal'] - self._get_stick_center("right", "horizontal")
        right_v = right_stick['vertical'] - self._get_stick_center("right", "vertical")
        if abs(right_h) > self.params['stick_deadzone'] or abs(right_v) > self.params['stick_deadzone']:
            return True
        
        # 检测L/ZL/R/ZR按键
        if left_buttons.get('l', False) or left_buttons.get('zl', False):
            return True
        if right_buttons.get('r', False) or right_buttons.get('zr', False):
            return True
        
        return False

    # ------------------------------------------------------------------
    # 姿态模式（ATTITUDE）
    # ------------------------------------------------------------------

    def enable_attitude_mode(self) -> bool:
        """
        启用姿态模式：
        - IMU 仅控制末端姿态（Yaw/Pitch/Roll）
        - 末端位置保持在启用瞬间的位置，并仅由右摇杆与 R/ZR 更新
        - 启用时执行一次 IMU 校准 + 末端姿态对齐
        """
        if not getattr(self.joycon, "supports_imu", True):
            self._log("启明星 XInput 仅支持基础控制。")
            return False
        try:
            # 兼容：避免旧实例缺属性导致 enable 失败
            try:
                self._ensure_runtime_attrs()
            except Exception:
                pass
            if not self.kinematics:
                self._log("❌ 运动学未设置，无法启用姿态模式")
                return False

            # 同步真实关节角，避免用“指令缓存”作为起点
            try:
                self._sync_joint_angles_from_feedback_cached()
            except Exception:
                pass

            # IMU 校准（hidapi 分支）：零偏 + yaw 归零
            try:
                sec = float(self.params.get("attitude_gyro_bias_calib_s", 1.5) or 1.5)
            except Exception:
                sec = 1.5
            try:
                samples = int(max(40, min(400, round(sec * 100.0))))
            except Exception:
                samples = 100
            try:
                if hasattr(self.joycon, "calibrate_imu"):
                    self.joycon.calibrate_imu("right", samples=samples)
                    if bool(getattr(self, "_dual_attitude_enabled", False)):
                        self.joycon.calibrate_imu("left", samples=samples)
            except Exception:
                pass

            # 记录当前末端位姿为姿态模式的初始目标
            try:
                pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                pos = np.array(pose.get("position", [0.0, 0.0, 0.0]), dtype=float)
                ori = np.array(pose.get("euler_angles", [0.0, 0.0, 0.0]), dtype=float)  # [yaw,pitch,roll] deg
            except Exception:
                # 兜底：用 controller 内部缓存
                pos = np.array(self.current_position, dtype=float)
                ori = np.array(self.current_orientation, dtype=float)

            # 关键：刷新 controller 的当前末端位姿，供姿态模式 on_enable / HOME 短按“重置IMU姿态”使用
            try:
                self.current_position = pos.copy()
                self.current_orientation = ori.copy()
            except Exception:
                pass

            # 读取左右手柄状态：用于姿态模式“位置初始化 + FK姿态对齐/基准初始化”
            # 关键修复：不能写死只读右手柄，否则在 UI “交换绑定”（主臂监听 left）时会初始化错手柄，
            # 表现为左手柄无法控制 / 基准错乱。
            try:
                left_status = self.joycon.get_left_status()
            except Exception:
                left_status = None
            try:
                right_status = self.joycon.get_right_status()
            except Exception:
                right_status = None

            def _side_of(ctrl_obj) -> str:
                try:
                    m = ctrl_obj._get_att_mode()
                    ps = str(getattr(m, "preferred_side", "") or "").strip().lower()
                except Exception:
                    ps = ""
                return ps if ps in ("left", "right") else "right"

            def _pick_status(side: str):
                return left_status if side == "left" else right_status

            # 主臂：单臂姿态模式下不要被 preferred_side 误伤（优先右手柄；右不存在才用左）。
            # 只有开启双臂姿态时才严格按绑定侧检查。
            if bool(getattr(self, "_dual_attitude_enabled", False)):
                main_side = _side_of(self)
                main_status = _pick_status(main_side)
                if not main_status:
                    self._log(f"⚠️ 启用姿态模式：未读取到 {main_side} 手柄状态（请先连接{main_side}手柄）")
                    return False
            else:
                main_side = "right" if right_status else "left"
                main_status = _pick_status(main_side)
                if not main_status:
                    self._log("⚠️ 启用姿态模式：未读取到手柄状态（请先连接手柄）")
                    return False

            # 双臂：副臂同样必须能读到它监听的那侧
            if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                arm2_side = _side_of(self._arm2_controller)
                arm2_status = _pick_status(arm2_side)
                if not arm2_status:
                    self._log(f"⚠️ 启用双臂姿态：未读取到 {arm2_side} 手柄状态（请先连接{arm2_side}手柄）")
                    return False

            # 第一人称姿态模式：由独立模块维护 position_m / rpy_offset
            try:
                # 双保险：启用姿态模式前，清空两套姿态模块状态，避免历史目标残留
                try:
                    self._att_mode.reset_state()
                except Exception:
                    pass
                try:
                    self._att_mode2.reset_state()
                except Exception:
                    pass
                # 按主臂监听侧初始化（而不是写死 right）
                self._get_att_mode().on_enable(main_status)
            except Exception:
                pass

            # 兼容：清掉旧字段（避免误用旧逻辑遗留状态）
            try:
                m = self._get_att_mode()
                m.pos_target = pos.copy()  # type: ignore
                m.ori_target = ori.copy()  # type: ignore
            except Exception:
                pass
            try:
                self._dpad_soft_stop_j5j6()
            except Exception:
                pass
            # 启用姿态模式时执行一次初始化校准（静止校准），
            # IMU 姿态对齐仍由 HOME 短按/长按触发（短按=重置姿态；长按=回安全位+重置姿态）。

            # 输出关键参数（参考脚本那种“能看到参数”的体验）
            try:
                self._log(
                    "🧾 姿态模式参数："
                    f" rot_gain={float(self.params.get('attitude_rotation_gain', 0.5) or 0.5):.2f}"
                    f" roll_offset_deg={float(self.params.get('attitude_roll_offset_deg', -90.0) or -90.0):+.1f}"
                    f" pitch_gain={float(self.params.get('attitude_pitch_gain', 1.5) or 1.5):.2f}"
                    f" pos_speed_m={float(self.params.get('attitude_position_speed_m', 0.003) or 0.003):.4f}"
                )
            except Exception:
                pass

            self.control_mode = ControlMode.ATTITUDE
            if bool(self.params.get("attitude_diagnostic_logging_enabled", True)):
                try:
                    status = self.start_test_logging()
                    self._log(f"🧾 单手柄遥操完整诊断已开启：{status.get('session_dir', '')}")
                except Exception as error:
                    self._log(f"⚠️ 单手柄遥操诊断日志启动失败: {error}")
            try:
                if int(getattr(self, "_att_mode_variant", 1)) == 2:
                    self._log("🧩 关节模式已启用：IMU 映射 J1/J5/J6 + 基坐标平移（右摇杆+R/ZR 或左摇杆+L/ZL）")
                else:
                    self._log("🎯 TCP模式已启用：IMU控制TCP姿态，位置由右摇杆+R/ZR控制")
            except Exception:
                self._log("🎯 单手柄遥操模式已启用")
            
            # 双臂姿态模式：同步设置 ARM2 的 control_mode 并输出关键参数
            try:
                if self._dual_attitude_enabled and (self._arm2_controller is not None):
                    self._arm2_controller.control_mode = ControlMode.ATTITUDE
                    self._log("✅ 机械臂2 control_mode 已设置为 ATTITUDE")
                    # 关键修复：副臂也需要按它监听的那侧手柄初始化姿态模块基准
                    try:
                        arm2_side = _side_of(self._arm2_controller)
                        arm2_status = _pick_status(arm2_side)
                        try:
                            self._arm2_controller._att_mode.reset_state()
                        except Exception:
                            pass
                        try:
                            self._arm2_controller._att_mode2.reset_state()
                        except Exception:
                            pass
                        if arm2_status:
                            self._arm2_controller._get_att_mode().on_enable(arm2_status)
                    except Exception:
                        pass
                    # 输出 ARM2 的姿态模式参数（确认同步是否成功）
                    try:
                        arm2_params = self._arm2_controller.params
                        self._log(
                            f"📊 机械臂2姿态参数："
                            f" 平移速度={float(arm2_params.get('attitude_position_speed_mm_s', 0) or 0):.1f}mm/s"
                            f" 关节最大={int(arm2_params.get('attitude_joint_max_speed', 0) or 0)}RPM"
                            f" 加速度={int(arm2_params.get('attitude_joint_acceleration', 0) or 0)}RPM/s"
                            f" 减速度={int(arm2_params.get('attitude_joint_deceleration', 0) or 0)}RPM/s"
                        )
                    except Exception:
                        pass
            except Exception as e:
                self._log(f"⚠️ 机械臂2 control_mode 设置失败: {e}")
            
            try:
                cb = getattr(self, "on_mode_changed", None)
            except Exception:
                cb = None
            if cb:
                try:
                    cb(self.control_mode)
                except Exception:
                    pass
            return True
        except Exception as e:
            self._log(f"❌ 启用姿态模式失败: {e}")
            return False

    def disable_attitude_mode(self) -> None:
        """退出姿态模式，回到笛卡尔模式（不继承姿态模式的目标状态）。"""
        try:
            # 若当前使用 speed 输出，先软停，避免退出瞬间残留速度。
            # Mode2 可能走关节 speed-follow；平移则可能走笛卡尔 speed。
            try:
                if int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                    self._attitude_mode2_speed_soft_stop()
            except Exception:
                pass
            try:
                if str(self.params.get("cartesian_drive_mode", "position")).strip().lower() == "speed":
                    self._cartesian_speed_soft_stop()
            except Exception:
                pass

            self.control_mode = ControlMode.CARTESIAN
            # 清理姿态模式状态，防止下次进入继承旧目标
            try:
                self._att_mode.pos_target = None
                self._att_mode.ori_target = None
            except Exception:
                pass
            try:
                self._att_mode.reset_state()
            except Exception:
                pass
            try:
                self._att_mode2.pos_target = None
                self._att_mode2.ori_target = None
            except Exception:
                pass
            try:
                self._att_mode2.reset_state()
            except Exception:
                pass
            # 切回后重置笛卡尔平滑状态，避免突跳
            try:
                self._cart_last_cmd_joints = None
            except Exception:
                pass
            
            # 双臂姿态模式：同步重置 ARM2 的 control_mode
            try:
                if self._arm2_controller is not None:
                    self._arm2_controller.control_mode = ControlMode.CARTESIAN
                    self._log("✅ 机械臂2 control_mode 已重置为 CARTESIAN")
            except Exception as e:
                self._log(f"⚠️ 机械臂2 control_mode 重置失败: {e}")
            
            self._log("🔄 已退出姿态模式，返回笛卡尔模式")
            if bool(self.params.get("attitude_diagnostic_logging_enabled", True)):
                try:
                    self.stop_test_logging(reason="single_joycon_teleop_disabled")
                except Exception:
                    pass
            try:
                cb = getattr(self, "on_mode_changed", None)
            except Exception:
                cb = None
            if cb:
                try:
                    cb(self.control_mode)
                except Exception:
                    pass
        except Exception:
            pass

    def _dpad_soft_stop_j5j6(self) -> None:
        """将方向键点动的 J5/J6 速度置零（用于切换到姿态模式时的安全收口）。"""
        if not self.motors:
            return
        try:
            accel = int(float(self.params.get("dpad_speed_accel_rpm_s", 1200) or 1200))
        except Exception:
            accel = 1200
        keepalive_s = 0.0
        # 输出端 out_rpm 传 0 即可，output_sign=0 会下发 speed=0
        try:
            self._dpad_jog_motor(motor_id=5, joint_index=4, output_sign=0, out_rpm=0.0, accel=accel, keepalive_s=keepalive_s)
        except Exception:
            pass
        try:
            self._dpad_jog_motor(motor_id=6, joint_index=5, output_sign=0, out_rpm=0.0, accel=accel, keepalive_s=keepalive_s)
        except Exception:
            pass

    def move_to_joycon_start_pose(self, *, force: bool = False, wait: bool = False) -> bool:
        """
        启动手柄控制前的安全预位姿：
        - 目标：尽量避开 J4/J5/J6 的奇异区与万向锁，避免启动瞬间“乱转”
        - 默认使用一套温和的安全关节角；如需强制执行可传 force=True
        """
        try:
            if not self.motors or not self.kinematics:
                return False
            # 若正在运行且未强制，则不重复下发
            if self.running and (not force):
                return True

            prev_paused = bool(self.paused)
            self.paused = True

            # 与“安全位置”保持一致（用户侧更好理解），也便于 HOME 长按复用
            safe_joints = [0.0, 0.0, 50.0, -0.0, -50.0, 0.0]
            self._log("🧩 手柄启动安全预位姿：移动到安全关节角...")
            try:
                present = sorted([int(k) for k in (self.motors or {}).keys()])
                missing = [i for i in range(1, 7) if i not in set(present)]
                if missing:
                    self._log(f"⚠️ 安全位姿：缺少电机 {missing}，对应关节不会动作（例如J5=电机5）")
            except Exception:
                pass

            # 安全位姿：使用“位置模式(梯形曲线)+低速”下发
            try:
                from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
                max_rpm = int(float(self.params.get("safe_pose_max_rpm", 120) or 120))
                max_rpm = max(5, min(800, max_rpm))
                acc = int(float(self.params.get("safe_pose_accel_rpm_s", 600) or 600))
                dec = int(float(self.params.get("safe_pose_decel_rpm_s", 600) or 600))
                timeout_s = float(self.params.get("safe_pose_timeout_s", 8.0) or 8.0)
                tol_deg = float(self.params.get("safe_pose_tol_deg", 1.0) or 1.0)
            except Exception:
                ZDTCommandBuilder = None  # type: ignore
                max_rpm, acc, dec, timeout_s, tol_deg = 120, 600, 600, 8.0, 1.0

            # 下发目标
            try:
                commands = []
                for i, target_angle in enumerate(safe_joints[:6]):
                    motor_id = i + 1
                    if (not self.motors) or (motor_id not in self.motors):
                        continue
                    try:
                        reducer_ratio = float(self._get_motor_reducer_ratio(motor_id))
                        direction = int(self._get_motor_direction(motor_id))
                    except Exception:
                        reducer_ratio = 1.0
                        direction = 1
                    motor_angle = float(target_angle) * float(reducer_ratio) * float(direction)

                    if ZDTCommandBuilder is not None:
                        func_body = ZDTCommandBuilder.position_mode_trapezoid(
                            position=motor_angle,
                            max_speed=int(max_rpm),
                            acceleration=int(acc),
                            deceleration=int(dec),
                            is_absolute=True,
                            multi_sync=False,
                        )
                        commands.append(self._build_single_command_for_multi(motor_id, func_body))
                if commands:
                    first_motor = list(self.motors.values())[0]
                    # 不阻塞等待 ACK（避免某些链路卡住），改为下面轮询“是否到位”
                    first_motor.multi_motor_command(commands, expected_ack_motor_id=1, wait_ack=False, timeout_ms=300, mode="control")
            except Exception as e:
                self._log(f"⚠️ 安全位姿下发失败（将退回旧逻辑）: {e}")
                self._move_to_joint_angles(safe_joints, use_direct_mode=False)

            # 默认不做“到位轮询等待”：用户可直接观察是否到位（启动控制时不阻塞）
            # 但 HOME/⭕ 长按要求“强优先级”：必须等到位后再清零 IMU/恢复控制，因此支持 wait=True。
            if bool(wait):
                try:
                    t0 = time.time()
                    # 简单轮询：只检查已连接电机 1~6
                    while (time.time() - t0) < float(timeout_s):
                        all_ok = True
                        for i, target_angle in enumerate(safe_joints[:6]):
                            motor_id = i + 1
                            if (not self.motors) or (motor_id not in self.motors):
                                continue
                            motor = self.motors[motor_id]
                            try:
                                motor_angle = float(motor.read_parameters.get_position())
                                rr = float(self._get_motor_reducer_ratio(motor_id))
                                di = int(self._get_motor_direction(motor_id))
                                out = (motor_angle * float(di)) / float(rr) if rr != 0 else 0.0
                                if abs(float(out) - float(target_angle)) > float(tol_deg):
                                    all_ok = False
                            except Exception:
                                all_ok = False
                        if all_ok:
                            break
                        time.sleep(0.20)
                except Exception:
                    pass
                # 等待结束后，从电机同步一次真实角度（避免后续 FK/IK 基于“缓存安全位”导致回跳）
                try:
                    self.sync_current_joint_angles()
                except Exception:
                    pass
                # 等待模式下：保持“真实同步角度”，不要强制写入 safe_joints（避免超时未到位时造成回跳）
                try:
                    if self.kinematics:
                        pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                        self.current_position = pose["position"]
                        self.current_orientation = pose["euler_angles"]
                except Exception:
                    pass
                return True

            # 非等待模式：立即更新内部目标（避免后续 IK 从旧状态跳）
            try:
                self.current_joint_angles = [float(x) for x in safe_joints]
                pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                self.current_position = pose["position"]
                self.current_orientation = pose["euler_angles"]
            except Exception:
                pass
            return True
        except Exception as e:
            self._log(f"❌ 手柄安全预位姿失败: {e}")
            return False
        finally:
            try:
                self.paused = prev_paused  # type: ignore
            except Exception:
                pass

    # 姿态模式核心已迁移到 core/joycon_attitude_mode.py（JoyConAttitudeMode）
    
    def _immediate_stop_all_motors(self):
        """立即停止所有电机（松开摇杆时调用）"""
        # 速度软停失败不能阻断后续逐电机硬停。
        try:
            if self.control_mode == ControlMode.CARTESIAN and str(self.params.get("cartesian_drive_mode", "position")).strip().lower() == "speed":
                self._cartesian_speed_soft_stop()
        except Exception:
            pass

        # 无论软停是否成功，都继续向当前控制器拥有的全部电机下发硬停。
        for motor in (getattr(self, "motors", {}) or {}).values():
            try:
                motor.control_actions.stop()
            except Exception:
                pass  # 单个电机停止失败不影响其他电机
    
    def _map_stick_value(self, stick_value: int, control_type: str, center: float = 2048.0) -> float:
        """
        映射摇杆值到控制增量
        
        Args:
            stick_value: 摇杆原始值 (约 0 ~ 4096)
            control_type: 'position', 'rotation', 'joint'
            center: 本次会话校准后的中位
        """
        # 去中心化：不同 Joy-Con 的静止中位不一定是 2048，启动接管前会自动校准。
        centered_value = float(stick_value) - float(center)
        
        # 应用死区
        if abs(centered_value) < self.params['stick_deadzone']:
            return 0.0
        
        # 归一化到 -1.0 ~ +1.0
        # 摇杆范围约 -1200 ~ +1400，取1400作为归一化基准
        normalized = centered_value / 1400.0
        
        # 限制在 -1.0 ~ +1.0
        normalized = np.clip(normalized, -1.0, 1.0)
        
        # 应用非线性映射（增强小幅度控制精度）
        normalized = np.sign(normalized) * (abs(normalized) ** 1.5)
        
        # 映射到实际增量
        if control_type == 'position':
            step = self.params['cartesian_position_step']
        elif control_type == 'rotation':
            step = self.params['cartesian_rotation_step']
        else:  # joint
            step = self.params['joint_angle_step']
        
        return normalized * step

    def _map_stick_unit(self, stick_value: int, center: float = 2048.0) -> float:
        """
        将摇杆原始值映射到 -1~+1（应用死区 + 非线性曲线），用于“速度式 jog”。
        """
        centered_value = float(stick_value) - float(center)
        if abs(centered_value) < self.params['stick_deadzone']:
            return 0.0
        normalized = centered_value / 1400.0
        normalized = float(np.clip(normalized, -1.0, 1.0))
        normalized = float(np.sign(normalized) * (abs(normalized) ** 1.5))
        return normalized

    def _map_cartesian_stick_unit(
        self, stick_value: int, center: float = 2048.0
    ) -> float:
        """Map the usable travel outside the deadzone continuously to [-1, 1]."""
        centered_value = float(stick_value) - float(center)
        deadzone = max(
            0.0, min(1399.0, float(self.params.get("stick_deadzone", 0.0) or 0.0))
        )
        magnitude = abs(centered_value)
        if magnitude <= deadzone:
            return 0.0
        normalized = (magnitude - deadzone) / max(1.0, 1400.0 - deadzone)
        normalized = float(np.clip(normalized, 0.0, 1.0))
        return float(np.sign(centered_value) * (normalized ** 1.5))

    def _shape_cartesian_input_twist(
        self,
        linear_velocity_mm_s,
        angular_velocity_deg_s,
        control_dt_s: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply time-based smoothing so 40Hz and 90Hz have the same response."""
        self._ensure_runtime_attrs()
        dt = max(0.005, min(0.05, float(control_dt_s)))
        try:
            tau_s = float(
                self.params.get("cartesian_input_attack_tau_s", 0.10) or 0.10
            )
        except Exception:
            tau_s = 0.10
        tau_s = max(0.02, min(0.30, tau_s))
        alpha = 1.0 - math.exp(-dt / tau_s)
        target_linear = np.asarray(linear_velocity_mm_s, dtype=float).reshape(3)
        target_angular = np.asarray(angular_velocity_deg_s, dtype=float).reshape(3)
        previous = dict(getattr(self, "_cartesian_shaped_twist", {}) or {})
        previous_linear = np.asarray(
            previous.get("linear_velocity_mm_s", [0.0, 0.0, 0.0]), dtype=float
        ).reshape(3)
        previous_angular = np.asarray(
            previous.get("angular_velocity_deg_s", [0.0, 0.0, 0.0]), dtype=float
        ).reshape(3)
        shaped_linear = previous_linear + alpha * (target_linear - previous_linear)
        shaped_angular = previous_angular + alpha * (
            target_angular - previous_angular
        )
        self._cartesian_shaped_twist = {
            "linear_velocity_mm_s": shaped_linear.tolist(),
            "angular_velocity_deg_s": shaped_angular.tolist(),
        }
        return shaped_linear, shaped_angular
    
    def apply_web_cartesian_increment(self, *, dx=0.0, dy=0.0, dz=0.0, j1_delta=0.0):
        """Apply one mobile-web control tick using the existing Joy-Con IK path.

        The web mapping is deliberately separate from the physical Joy-Con mapping:
        X/Y/Z use Cartesian IK, while the left-stick horizontal axis is a direct J1
        increment.  Both operations stay on the controller's normal safety path.
        """
        xyz = (float(dx), float(dy), float(dz))
        if any(abs(value) > 1e-6 for value in xyz):
            self._execute_cartesian_increment(*xyz, 0.0, 0.0, 0.0)
        elif abs(float(j1_delta)) > 1e-6:
            self._cartesian_speed_soft_stop()
        elif self.motors:
            self._cartesian_speed_soft_stop()
        if abs(float(j1_delta)) > 1e-6:
            self._execute_joint_increment([float(j1_delta), 0.0, 0.0, 0.0, 0.0, 0.0])

    def _execute_high_rate_cartesian_increment(
        self, dx, dy, dz, droll, dpitch, dyaw
    ) -> bool:
        """Advance one DLS Cartesian frame at the current 40/90 Hz loop rate."""
        if not bool(self.params.get("cartesian_servo_enabled", True)):
            return False
        if self.kinematics is None or not self.motors:
            return False
        try:
            dt = float(getattr(self, "_control_dt_s", 1.0 / 90.0) or (1.0 / 90.0))
            dt = max(0.005, min(0.05, dt))
            now = time.monotonic()
            feedback_updated = False
            if bool(getattr(self, "_high_rate_active", False)):
                feedback_updated = self._consume_high_rate_feedback_snapshot()
            elif self._cartesian_servo is None:
                feedback_updated = self._sync_joint_angles_from_feedback_cached() > 0
            else:
                feedback_hz = float(
                    self.params.get("cartesian_feedback_hz", 40.0) or 40.0
                )
                feedback_period = 1.0 / max(5.0, feedback_hz)
                if now - float(self._cartesian_servo_last_feedback) >= feedback_period:
                    feedback_updated = self._sync_joint_angles_from_feedback_cached() > 0

            if self._cartesian_servo is None:
                self._cartesian_servo = JoyconCartesianServo(self.kinematics)
                self._cartesian_servo.reset(self.current_joint_angles)
                self._cartesian_servo_last_feedback = now
            elif feedback_updated:
                self._cartesian_servo.correct_feedback(self.current_joint_angles)
                self._cartesian_servo_last_feedback = now

            max_rpm = max(
                1.0,
                float(self.params.get("joint_max_speed", 200.0) or 200.0)
                * float(self._get_current_speed_multiplier()),
            )
            speed_caps = []
            for motor_id in range(1, 7):
                ratio = max(1e-6, abs(float(self._get_motor_reducer_ratio(motor_id))))
                speed_caps.append(max_rpm * 6.0 / ratio)
            hard_limits = [self._get_hard_joint_limits(index) for index in range(6)]
            result = self._cartesian_servo.step(
                linear_velocity_mm_s=[float(dx) / dt, float(dy) / dt, float(dz) / dt],
                angular_velocity_deg_s=[
                    float(droll) / dt,
                    float(dpitch) / dt,
                    float(dyaw) / dt,
                ],
                dt_s=dt,
                joint_speed_caps_deg_s=speed_caps,
                joint_limits_deg=hard_limits,
            )
            requested_position, clamped = self._clamp_to_workspace(
                result.requested_transform[:3, 3]
            )
            if clamped and not np.allclose(
                requested_position, result.requested_transform[:3, 3], atol=1e-6
            ):
                self._cartesian_servo.reset(self.current_joint_angles)
                return True
            target_joints = [float(value) for value in result.joints_deg]
            mode = str(self.params.get("cartesian_drive_mode", "position")).strip().lower()
            if mode == "speed":
                sent = self._cartesian_speed_send_joint_velocity(
                    result.joint_velocity_deg_s,
                    control_dt_s=dt,
                )
            else:
                sent = self._cartesian_waypoint_position_follow_targets(
                    target_joints,
                    control_dt_s=dt,
                    planned_joint_velocity_deg_s=result.joint_velocity_deg_s,
                )
            if self.motors and not sent:
                if mode == "speed":
                    self._cartesian_speed_soft_stop()
                self._reset_cartesian_command_anchor()
                self._log("笛卡尔同步命令下发失败，本帧已停止，未回退旧控制链")
                return True
            self._cart_last_cmd_joints = np.asarray(target_joints, dtype=float)
            end_pose = self.kinematics.get_end_effector_pose(target_joints)
            self.current_position = end_pose["position"]
            self.current_orientation = end_pose["euler_angles"]
            return True
        except Exception as error:
            self._high_rate_active = False
            self._high_rate_degrade_reason = f"高速笛卡尔链异常：{error}"
            self._cartesian_servo = None
            self._cartesian_speed_soft_stop()
            self._log(f"{self._high_rate_degrade_reason}，已停止输出")
            return True

    def _cartesian_speed_send_joint_velocity(
            self,
            joint_velocity_deg_s,
            *,
            control_dt_s: Optional[float] = None,
            bypass_target_filter: bool = False,
            ramp_dt_override_s: Optional[float] = None,
        ) -> bool:
            """Send the DLS joint velocity directly through one synchronized batch."""
            self._ensure_runtime_attrs()
            if not self.motors:
                return not bool(self.motors)
            try:
                from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            except Exception:
                return False
    
            try:
                velocity = np.asarray(joint_velocity_deg_s, dtype=float).reshape(6)
            except Exception:
                return False
            if not np.all(np.isfinite(velocity)):
                return False
    
            try:
                dt = float(control_dt_s)
            except Exception:
                dt = 1.0 / max(1.0, self._configured_control_hz())
            dt = max(0.005, min(0.05, dt))
            try:
                accel_limit = max(
                    10,
                    int(float(self.params.get("cartesian_speed_accel_rpm_s", 1200) or 1200)),
                )
            except Exception:
                accel_limit = 1200
            try:
                max_rpm = max(
                    8.0,
                    float(self.params.get("joint_max_speed", 200.0) or 200.0)
                    * float(self._get_current_speed_multiplier()),
                )
            except Exception:
                max_rpm = 200.0
    
            rpm_targets = np.zeros(6, dtype=float)
            present = np.zeros(6, dtype=bool)
            reducers = np.ones(6, dtype=float)
            directions = np.ones(6, dtype=int)
            for joint_index in range(6):
                motor_id = joint_index + 1
                if motor_id not in self.motors:
                    continue
                present[joint_index] = True
                reducers[joint_index] = float(self._get_motor_reducer_ratio(motor_id))
                directions[joint_index] = int(self._get_motor_direction(motor_id))
                rpm_targets[joint_index] = (
                    velocity[joint_index]
                    * reducers[joint_index]
                    * float(directions[joint_index])
                    / 6.0
                )
    
            desired_rpm = np.clip(rpm_targets, -max_rpm, max_rpm)
            previous = np.array(
                [
                    float(self._cart_last_speed_rpm.get(index + 1, 0.0) or 0.0)
                    for index in range(6)
                ],
                dtype=float,
            )
            now = time.perf_counter()
            try:
                last_send_t = float(getattr(self, "_cart_last_speed_send_t", 0.0) or 0.0)
            except Exception:
                last_send_t = 0.0
            if last_send_t > 0.0:
                measured_send_dt = now - last_send_t
            else:
                measured_send_dt = dt
            if not math.isfinite(measured_send_dt) or measured_send_dt <= 0.0:
                measured_send_dt = dt
            if ramp_dt_override_s is not None:
                try:
                    ramp_dt = float(ramp_dt_override_s)
                except Exception:
                    ramp_dt = dt
            else:
                ramp_dt = measured_send_dt
            ramp_dt = max(0.005, min(0.05, ramp_dt))
    
            try:
                nominal_alpha = float(
                    self.params.get("cartesian_speed_lp_alpha", 0.35) or 0.35
                )
            except Exception:
                nominal_alpha = 0.35
            nominal_alpha = max(0.05, min(1.0, nominal_alpha))
            # cartesian_speed_lp_alpha is defined at a 30 Hz reference. Convert it
            # to the measured send interval so 40/90 Hz modes have the same feel.
            filter_alpha = 1.0 - (1.0 - nominal_alpha) ** (ramp_dt * 30.0)
            filtered_cache = getattr(self, "_cart_speed_filtered_target_rpm", None)
            if not isinstance(filtered_cache, dict):
                filtered_cache = {
                    motor_id: float(desired_rpm[motor_id - 1])
                    for motor_id in range(1, 7)
                }
                self._cart_speed_filtered_target_rpm = filtered_cache
            previous_filtered = np.array(
                [
                    float(filtered_cache.get(index + 1, desired_rpm[index]) or 0.0)
                    for index in range(6)
                ],
                dtype=float,
            )
            if bypass_target_filter:
                filtered_desired_rpm = desired_rpm.copy()
                filter_alpha = 1.0
            else:
                filtered_desired_rpm = (
                    previous_filtered
                    + filter_alpha * (desired_rpm - previous_filtered)
                )
    
            # Preserve the complete six-axis DLS velocity vector while accelerating.
            # The previous implementation changed each drive's acceleration from the
            # difference between two adjacent targets. A large but steady target then
            # fell to the 10 RPM/s minimum while another axis remained at 1200 RPM/s,
            # destroying the joint-velocity ratio required for Cartesian motion.
            changes = filtered_desired_rpm - previous
            max_change = float(np.max(np.abs(changes[present]))) if np.any(present) else 0.0
            common_ramp_s = max_change / float(accel_limit) if max_change > 1e-9 else 0.0
            max_rpm_step = float(accel_limit) * ramp_dt
            ramp_scale = (
                min(1.0, max_rpm_step / max_change)
                if max_change > max_rpm_step and max_change > 1e-9
                else 1.0
            )
            rpm_commands = previous + changes * ramp_scale
            rpm_commands[~present] = 0.0
    
            commands = []
            details = []
            for joint_index in range(6):
                if not present[joint_index]:
                    continue
                motor_id = joint_index + 1
                rpm_command = float(rpm_commands[joint_index])
                body = ZDTCommandBuilder.speed_mode(
                    speed=rpm_command,
                    acceleration=accel_limit,
                    multi_sync=False,
                )
                commands.append(
                    ZDTCommandBuilder.build_single_command_bytes(motor_id, body)
                )
                details.append(
                    {
                        "motor_id": motor_id,
                        "joint_velocity_deg_s": float(velocity[joint_index]),
                        "desired_rpm": float(desired_rpm[joint_index]),
                        "filtered_desired_rpm": float(filtered_desired_rpm[joint_index]),
                        "previous_rpm": float(previous[joint_index]),
                        "rpm_command": rpm_command,
                        "acceleration_rpm_s": accel_limit,
                        "reducer_ratio": float(reducers[joint_index]),
                        "direction": int(directions[joint_index]),
                    }
                )
    
            if not commands:
                return False
            self._record_test_log(
                "motor_command_batch",
                protocol="joycon_cartesian_dls_speed",
                control_dt_s=float(dt),
                measured_send_dt_s=float(measured_send_dt),
                ramp_dt_s=float(ramp_dt),
                target_filter_alpha=float(filter_alpha),
                target_filter_bypassed=bool(bypass_target_filter),
                ramp_scale=float(ramp_scale),
                common_ramp_s=float(common_ramp_s),
                commands=details,
            )
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(
                commands,
                expected_ack_motor_id=1,
                wait_ack=False,
                timeout_ms=200,
                mode="control",
                prevalidated_joint_targets=True,
            )
            for joint_index in range(6):
                if present[joint_index]:
                    self._cart_last_speed_rpm[joint_index + 1] = float(rpm_commands[joint_index])
                    self._cart_speed_filtered_target_rpm[joint_index + 1] = float(
                        filtered_desired_rpm[joint_index]
                    )
            self._cart_last_speed_send_t = now
            return True


    def _cartesian_waypoint_position_follow_targets(
            self,
            target_joints: List[float],
            *,
            control_dt_s: Optional[float] = None,
            planned_joint_velocity_deg_s=None,
            rpm_cap_override: Optional[float] = None,
        ) -> bool:
            """Send one teach-pendant-style synchronized Cartesian waypoint.
    
            The target is an IK solution of the next Cartesian path point.  All
            motor speeds are computed from one common segment time, while the
            absolute motor positions let the drive close the endpoint error.  No
            Cartesian orientation correction is added here: translation remains
            translation-only exactly as mapped by the left Joy-Con.
            """
            self._ensure_runtime_attrs()
            if not self.motors:
                return False
            try:
                from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            except Exception:
                return False
    
            try:
                target = np.asarray(target_joints, dtype=float).reshape(6)
                actual = np.asarray(self.current_joint_angles, dtype=float).reshape(6)
            except Exception:
                return False
            if not np.all(np.isfinite(target)) or not np.all(np.isfinite(actual)):
                return False
    
            try:
                if control_dt_s is None:
                    hz = self._configured_control_hz()
                    dt = 1.0 / max(1.0, hz)
                else:
                    dt = float(control_dt_s)
            except Exception:
                dt = 0.025
            dt = max(0.005, min(0.05, dt))
    
            try:
                configured_max_rpm = float(self.params.get("joint_max_speed", 200.0) or 200.0)
                configured_max_rpm *= float(self._get_current_speed_multiplier())
            except Exception:
                configured_max_rpm = 200.0
            configured_max_rpm = max(8.0, min(3000.0, configured_max_rpm))
            max_rpm = configured_max_rpm
    
            motor_targets = np.zeros(6, dtype=float)
            motor_errors = np.zeros(6, dtype=float)
            reducers = np.ones(6, dtype=float)
            directions = np.ones(6, dtype=int)
            present = np.zeros(6, dtype=bool)
            for joint_index in range(6):
                motor_id = joint_index + 1
                if motor_id not in self.motors:
                    continue
                present[joint_index] = True
                try:
                    reducers[joint_index] = float(self._get_motor_reducer_ratio(motor_id))
                    directions[joint_index] = int(self._get_motor_direction(motor_id))
                except Exception:
                    reducers[joint_index] = 1.0
                    directions[joint_index] = 1
                motor_targets[joint_index] = (
                    float(target[joint_index])
                    * reducers[joint_index]
                    * float(directions[joint_index])
                )
                current_motor = (
                    float(actual[joint_index])
                    * reducers[joint_index]
                    * float(directions[joint_index])
                )
                motor_errors[joint_index] = abs(motor_targets[joint_index] - current_motor)
    
            planned_peak_rpm = None
            if planned_joint_velocity_deg_s is not None:
                try:
                    planned_velocity = np.asarray(
                        planned_joint_velocity_deg_s,
                        dtype=float,
                    ).reshape(6)
                    if np.all(np.isfinite(planned_velocity)):
                        planned_motor_rpm = (
                            np.abs(planned_velocity)
                            * np.abs(reducers)
                            / 6.0
                        )
                        planned_peak_rpm = float(
                            np.max(planned_motor_rpm[present])
                        ) if np.any(present) else 0.0
                        # Use one shared cap, so all axes still share a common
                        # arrival time and the Cartesian direction is preserved.
                        max_rpm = max(
                            1.0,
                            min(configured_max_rpm, planned_peak_rpm),
                        )
                except Exception:
                    planned_peak_rpm = None
    
            desired_rpm_cap = float(max_rpm)
            if rpm_cap_override is not None:
                try:
                    override = max(0.0, float(rpm_cap_override))
                    if math.isfinite(override):
                        desired_rpm_cap = min(desired_rpm_cap, override)
                except Exception:
                    pass
    
            profile_dt = 0.0
            if planned_joint_velocity_deg_s is not None or rpm_cap_override is not None:
                try:
                    configured_hz = float(
                        self.params.get(
                            "cartesian_control_hz",
                            self.params.get("control_hz", 90.0),
                        )
                        or 90.0
                    )
                except Exception:
                    configured_hz = 90.0
                nominal_dt = 1.0 / max(1.0, configured_hz)
                # A blocked send must not skip tens of milliseconds of the RPM
                # profile on the next call. Advance by at most 1.5 nominal frames.
                profile_dt = min(dt, nominal_dt * 1.5)
                try:
                    accel_rate = max(
                        10.0,
                        float(
                            self.params.get(
                                "cartesian_position_rpm_accel_rpm_s",
                                2400.0,
                            )
                            or 2400.0
                        ),
                    )
                except Exception:
                    accel_rate = 2400.0
                try:
                    decel_rate = max(
                        10.0,
                        float(
                            self.params.get(
                                "cartesian_position_rpm_decel_rpm_s",
                                2400.0,
                            )
                            or 2400.0
                        ),
                    )
                except Exception:
                    decel_rate = 2400.0
                envelope = max(
                    0.0,
                    float(getattr(self, "_cart_position_rpm_envelope", 0.0) or 0.0),
                )
                rate = accel_rate if desired_rpm_cap >= envelope else decel_rate
                max_change = rate * profile_dt
                envelope += float(
                    np.clip(
                        desired_rpm_cap - envelope,
                        -max_change,
                        max_change,
                    )
                )
                envelope = max(0.0, min(configured_max_rpm, envelope))
                self._cart_position_rpm_envelope = envelope
                max_rpm = max(1.0, envelope)
    
            active = present & (np.abs(target - actual) > 0.002)
            if not np.any(active):
                self._cartesian_last_sent_target_joints = target.tolist()
                return True
    
            # Keep the complete moving target.  Feedback is intentionally slower
            # than the command stream, so forcing every target to be reachable in
            # one command period repeatedly collapses a valid 90 Hz path to about
            # ten percent of its requested motion.  A common arrival time preserves
            # the DLS joint ratio while the next absolute target can safely replace
            # this one on the following frame.
            required_at_dt = motor_errors[active] / (6.0 * dt)
            peak_required_rpm = float(np.max(required_at_dt)) if required_at_dt.size else 0.0
            target_scale = 1.0
            self._cartesian_last_sent_target_joints = target.tolist()
            segment_time_s = max(
                dt,
                float(np.max(motor_errors[active])) / (6.0 * max_rpm),
            )
    
            commands = []
            details = []
            for joint_index in range(6):
                if not active[joint_index]:
                    continue
                motor_id = joint_index + 1
                raw_rpm = float(motor_errors[joint_index]) / (6.0 * max(segment_time_s, 1e-6))
                # Position-direct uses integer RPM.  A 1 RPM floor is only the
                # protocol quantization floor, not the old per-axis 10/15 RPM boost.
                speed_rpm = int(round(max(1.0, min(max_rpm, raw_rpm))))
                body = ZDTCommandBuilder.position_mode_direct(
                    position=float(motor_targets[joint_index]),
                    speed=speed_rpm,
                    is_absolute=True,
                    multi_sync=False,
                )
                commands.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))
                output_speed_deg_s = (
                    float(speed_rpm) * 6.0 / max(abs(float(reducers[joint_index])), 1e-9)
                )
                expected_arrival_s = (
                    abs(float(target[joint_index] - actual[joint_index]))
                    / max(output_speed_deg_s, 1e-9)
                )
                details.append({
                    "motor_id": motor_id,
                    "target_output_deg": float(target[joint_index]),
                    "feedback_output_deg": float(actual[joint_index]),
                    "error_output_deg": float(target[joint_index] - actual[joint_index]),
                    "target_motor_deg": float(motor_targets[joint_index]),
                    "motor_error_deg": float(motor_errors[joint_index]),
                    "speed_rpm": speed_rpm,
                    "raw_speed_rpm": raw_rpm,
                    "expected_arrival_s": expected_arrival_s,
                    "reducer_ratio": float(reducers[joint_index]),
                    "direction": int(directions[joint_index]),
                })
    
            if not commands:
                return True
            self._record_test_log(
                "motor_command_batch",
                protocol="cartesian_waypoint_position",
                target_joints_deg=target.tolist(),
                requested_target_joints_deg=np.asarray(target_joints, dtype=float).reshape(6).tolist(),
                feedback_joints_deg=actual.tolist(),
                control_dt_s=dt,
                segment_time_s=float(segment_time_s),
                peak_required_rpm=float(peak_required_rpm),
                max_motor_rpm=float(max_rpm),
                configured_max_motor_rpm=float(configured_max_rpm),
                planned_peak_motor_rpm=planned_peak_rpm,
                desired_motor_rpm_cap=float(desired_rpm_cap),
                position_rpm_envelope=float(
                    getattr(self, "_cart_position_rpm_envelope", max_rpm) or 0.0
                ),
                position_rpm_profile_dt_s=float(profile_dt),
                target_scale=float(target_scale),
                commands=details,
            )
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(
                commands,
                expected_ack_motor_id=1,
                wait_ack=False,
                timeout_ms=200,
                mode="control",
                prevalidated_joint_targets=True,
            )
            return True


    def _execute_cartesian_increment(
        self,
        dx,
        dy,
        dz,
        droll,
        dpitch,
        dyaw,
        *,
        control_dt_s: Optional[float] = None,
        persistent_target: bool = False,
    ):
        """执行笛卡尔增量运动（世界坐标系）
        
        Args:
            dx, dy, dz: 世界坐标系下的平移增量 (mm)
            droll, dpitch, dyaw: 世界坐标系下的旋转增量 (度)
        """
        try:
            # 兼容：避免旧实例缺属性导致基础笛卡尔路径直接报错
            try:
                self._ensure_runtime_attrs()
            except Exception:
                pass

            increments = np.asarray([dx, dy, dz, droll, dpitch, dyaw], dtype=float)
            if not np.all(np.isfinite(increments)):
                return self._reject_cartesian_motion(
                    "nonfinite_increment",
                    "⛔ 笛卡尔输入包含非有限数值，本帧已拒绝。",
                )

            if persistent_target and callable(getattr(self, "_execute_basic_cartesian_servo", None)):
                dt_value = max(1e-4, float(control_dt_s or self._control_dt_s or (1.0 / 40.0)))
                return bool(
                    self._execute_basic_cartesian_servo(
                        linear_velocity_mm_s=(increments[:3] / dt_value).tolist(),
                        angular_velocity_deg_s=(increments[3:] / dt_value).tolist(),
                        control_dt_s=dt_value,
                    )
                )

            if len(getattr(self, "motors", {}) or {}) >= 6:
                feedback = self.get_feedback_snapshot()
                if int(feedback.get("expected_count", 0) or 0) >= 6 and not bool(
                    feedback.get("complete", False)
                ):
                    return self._reject_cartesian_motion(
                        "feedback_incomplete",
                        "⛔ 六轴反馈不完整，本帧笛卡尔运动已拒绝。",
                    )

            if self._execute_high_rate_cartesian_increment(
                dx, dy, dz, droll, dpitch, dyaw
            ):
                return True

            # 优先用反馈（缓存）同步 current_joint_angles，减少“指令状态漂移”导致的 IK 微抖/跳解
            try:
                self._sync_joint_angles_from_feedback_cached()
            except Exception:
                pass
            if len(getattr(self, "motors", {}) or {}) >= 6:
                feedback = self.get_feedback_snapshot()
                if not bool(feedback.get("complete", False)):
                    return self._reject_cartesian_motion(
                        "feedback_incomplete",
                        "⛔ 六轴反馈不完整，本帧笛卡尔运动已拒绝。",
                    )

            # === 1. 获取当前变换矩阵 ===
            current_transform = self.kinematics.forward_kinematics(self.current_joint_angles)
            if current_transform is None:
                self._log("⚠️ 正运动学计算失败")
                return False
            
            # === 2. 应用世界坐标系平移（以 TCP 点为基准） ===
            # 当前 FK 输出点为 flange；旋转控制需要考虑 TCP 偏移，否则“转姿态会带着末端点绕圈漂移”。
            # TCP 偏移：优先用 params（可配置）；DH 已含夹爪时用 [0,0,0]
            try:
                off = self.params.get("cartesian_tcp_offset_mm")
                if off is not None and len(off) >= 3:
                    tcp_offset_vec_mm = np.array([float(off[0]), float(off[1]), float(off[2])], dtype=float).reshape(3)
                else:
                    tcp_offset_vec_mm = np.array(getattr(self, "_CARTESIAN_TCP_OFFSET_XYZ_MM", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
            except Exception:
                tcp_offset_vec_mm = np.array([0.0, 0.0, 0.0], dtype=float).reshape(3)
            target_transform = current_transform.copy()

            R_cur = np.array(current_transform[:3, :3], dtype=float)
            flange_pos = np.array(current_transform[:3, 3], dtype=float).reshape(3)
            tcp_pos = (flange_pos + (R_cur @ tcp_offset_vec_mm)).astype(float)
            target_tcp_pos = (tcp_pos + np.array([dx, dy, dz], dtype=float).reshape(3)).astype(float)
            
            # 工作空间限制：不要直接 return（会造成“断续/速度像没生效”）。
            # 改为 clamp 到安全边界，让高倍率下仍然连续运动。
            target_tcp_pos, clamped = self._clamp_to_workspace(target_tcp_pos)
            if clamped:
                now = time.time()
                if now - float(getattr(self, "_ws_clamp_last_log_t", 0.0) or 0.0) >= 1.5:
                    self._ws_clamp_last_log_t = now
                    self._log("⚠️ 已到达工作空间边界，平移被限制（已自动贴边）")
            
            # === 3. 应用世界坐标系旋转 ===
            # 在世界坐标系（基座坐标系）中创建旋转矩阵
            roll_rad = np.deg2rad(droll)
            pitch_rad = np.deg2rad(dpitch)
            yaw_rad = np.deg2rad(dyaw)
            
            # Rx(roll) - 绕世界X轴旋转
            Rx = np.array([
                [1, 0, 0],
                [0, np.cos(roll_rad), -np.sin(roll_rad)],
                [0, np.sin(roll_rad), np.cos(roll_rad)]
            ])
            
            # Ry(pitch) - 绕世界Y轴旋转
            Ry = np.array([
                [np.cos(pitch_rad), 0, np.sin(pitch_rad)],
                [0, 1, 0],
                [-np.sin(pitch_rad), 0, np.cos(pitch_rad)]
            ])
            
            # Rz(yaw) - 绕世界Z轴旋转
            Rz = np.array([
                [np.cos(yaw_rad), -np.sin(yaw_rad), 0],
                [np.sin(yaw_rad), np.cos(yaw_rad), 0],
                [0, 0, 1]
            ])
            
            # 组合旋转：Yaw-Pitch-Roll顺序（ZYX，世界坐标系固定角）
            world_rotation = Rz @ Ry @ Rx
            
            # 应用世界坐标系旋转到当前姿态（关键：左乘=在世界坐标系中旋转）
            R_target = (world_rotation @ R_cur).astype(float)
            target_transform[:3, :3] = R_target

            # 关键：保持 TCP 点不变，回算 flange 位置
            # flange_pos = tcp_pos - R * tcp_offset_vec
            target_flange_pos = (target_tcp_pos - (R_target @ tcp_offset_vec_mm)).astype(float)
            target_transform[:3, 3] = target_flange_pos
            
            # === 4. 逆运动学求解 ===
            try:
                solutions = self.kinematics.inverse_kinematics(
                    target_transform,
                    return_all=True,
                    seed=self.current_joint_angles,
                )
            except TypeError:
                solutions = self.kinematics.inverse_kinematics(target_transform, return_all=True)
            
            if solutions is None or len(solutions) == 0:
                self._log("⚠️ 逆运动学求解失败")
                return False
            
            # 选择解：优先选择满足“硬限位窗口”的解，确保到达边界时会“往回收”而不是继续撞限位
            solution_result = self._select_closest_solution_with_hard_limits(solutions, self.current_joint_angles)
            
            if solution_result is None:
                now = time.time()
                if now - float(getattr(self, "_cart_hard_limit_last_log_t", 0.0) or 0.0) >= 0.8:
                    self._cart_hard_limit_last_log_t = now
                    self._log("⛔ IK无可用解：所有候选解都触发硬限位（预留±5°）或不可达")
                return False
            
            # 使用规范化解进行控制
            target_joints = solution_result['normalized']
            
            # 确保是列表格式
            if isinstance(target_joints, np.ndarray):
                target_joints = target_joints.tolist()

            # 注：硬限位过滤已在“选解”阶段完成，这里不再重复检查。

            # === 4.5 关节目标平滑/限幅（不改控制范式，只抑制 IK 微抖/跳解）===
            # 位置模式：使用专用参数，从真实反馈向 IK 目标插值，兼顾平滑与到位、减少点感/跳变
            # 速度模式：使用通用参数（或关闭），prev 用上一帧指令
            mode = str(self.params.get("cartesian_drive_mode", "position")).strip().lower()
            if mode == "position":
                try:
                    alpha = float(self.params.get("cartesian_position_smooth_alpha", 0.5) or 0.5)
                except Exception:
                    alpha = 0.5
                try:
                    max_step = float(self.params.get("cartesian_position_max_step_deg", 1.2) or 1.2)
                except Exception:
                    max_step = 1.2
                prev = np.array(self.current_joint_angles, dtype=float)  # 位置模式：从真实反馈插值
            else:
                try:
                    alpha = float(self.params.get("cartesian_joint_smooth_alpha", 1.0) or 1.0)
                except Exception:
                    alpha = 1.0
                try:
                    max_step = float(self.params.get("cartesian_joint_max_step_deg", 0.0) or 0.0)
                except Exception:
                    max_step = 0.0
                if self._cart_last_cmd_joints is None or len(self._cart_last_cmd_joints) != 6:
                    prev = np.array(self.current_joint_angles, dtype=float)
                else:
                    prev = np.array(self._cart_last_cmd_joints, dtype=float)
            if not math.isfinite(alpha):
                alpha = 1.0
            alpha = max(0.0, min(1.0, alpha))
            if (not math.isfinite(max_step)) or max_step < 0.0:
                max_step = 0.0

            try:
                tgt = np.array(target_joints, dtype=float)
                if alpha >= 0.999:
                    out = tgt
                else:
                    out = prev + alpha * (tgt - prev)

                if max_step > 1e-9:
                    d = out - prev
                    d = np.clip(d, -max_step, max_step)
                    out = prev + d

                target_joints = out.tolist()
                self._cart_last_cmd_joints = out.copy()
            except Exception:
                # 若平滑失败，退化为原始 target_joints（不影响运动）
                pass
            
            # 注：这里不再对 IK 结果做 clamp。
            # 原因：用户要求“到达硬限位后禁止继续同方向移动”，clamp 会导致其它轴还能继续动、姿态/位置偏离。
            # 我们改为：超过硬限位就整帧拒绝下发；若 IK 回到限位内则继续。
            
            # === 5. 发送到机械臂（笛卡尔模式使用直通限速位置模式）===
            mode = str(self.params.get("cartesian_drive_mode", "position")).strip().lower()
            if mode == "speed":
                self._cartesian_speed_follow_targets(target_joints)
            else:
                self._move_to_joint_angles(target_joints, use_direct_mode=True)
            
            # === 6. 更新状态 ===
            # 关键修复（速度模式漂移）：speed 模式下不将 target 写入 current_joint_angles，
            # 保持由下一帧 sync 用真实反馈更新，确保绕 TCP 旋转的 pivot 始终基于实际位姿
            if mode != "speed":
                self.current_joint_angles = target_joints
                end_pose = self.kinematics.get_end_effector_pose(target_joints)
            else:
                # speed 模式：用实际位姿更新显示，避免状态漂移
                end_pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
            self.current_position = end_pose['position']
            self.current_orientation = end_pose['euler_angles']
            self._active_output_source = "cartesian"
            return True
            
        except Exception as e:
            self._log(f"❌ 笛卡尔运动失败: {e}")
            return self._reject_cartesian_motion("exception")

    def _sync_joint_angles_from_feedback_cached(
        self,
        *,
        only_if_new: bool = False,
        cache_ttl_s: Optional[float] = None,
        update_pose: bool = True,
    ) -> bool:
        """用缓存读数把 current_joint_angles 拉回到“更接近真实”的状态（降低 IK 抖动/漂移）。"""
        if not self.motors:
            return False
        feedback_thread = getattr(self, "_basic_feedback_thread", None)
        if feedback_thread is not None and feedback_thread.is_alive():
            snapshot = self.get_feedback_snapshot()
            max_age_s = max(0.05, float(self.params.get("feedback_cache_ttl_s", 0.12) or 0.12))
            if not snapshot.get("complete") or float(snapshot.get("age_s", float("inf"))) > max_age_s:
                return False
            signature = float(snapshot.get("updated_monotonic", 0.0) or 0.0)
            if only_if_new and signature == getattr(self, "_last_cartesian_feedback_cache_signature", None):
                return False
            self._last_cartesian_feedback_cache_signature = signature
            self.current_joint_angles = [float(value) for value in snapshot["joints"][:6]]
            if update_pose and snapshot.get("position") is not None:
                self.current_position = np.asarray(snapshot["position"], dtype=float)
            if update_pose and snapshot.get("orientation") is not None:
                self.current_orientation = np.asarray(snapshot["orientation"], dtype=float)
            return True
        out = list(self.current_joint_angles)
        feedback_count = 0
        for motor_id in range(1, 7):
            m = self.motors.get(motor_id)
            if m is None:
                continue
            try:
                rr = float(self._get_motor_reducer_ratio(motor_id))
                direction = int(self._get_motor_direction(motor_id))
            except Exception:
                rr = 1.0
                direction = 1
            ang = self._get_cached_output_angle(
                motor_id,
                m,
                rr,
                direction,
                cache_ttl_s=cache_ttl_s,
            )
            if ang is not None:
                out[motor_id - 1] = float(ang)
                feedback_count += 1
        signature = tuple(
            float((self._output_angle_cache.get(motor_id) or (0.0, None))[0] or 0.0)
            for motor_id in range(1, 7)
        )
        if only_if_new:
            if signature == getattr(self, "_last_cartesian_feedback_cache_signature", None):
                return False
            self._last_cartesian_feedback_cache_signature = signature
        self.current_joint_angles = out
        try:
            pose = self.kinematics.get_end_effector_pose(out) if update_pose and self.kinematics is not None else {}
        except Exception:
            pose = {}
        self._store_feedback_snapshot(
            arm_index=int(getattr(self, "_arm_index_for_config", 1) or 1),
            joints=out,
            position=(pose or {}).get("position") or [],
            orientation=(pose or {}).get("euler_angles") or [],
            read_count=feedback_count,
            expected_count=sum(
                1 for motor_id in range(1, 7)
                if self.motors.get(motor_id) is not None
            ),
        )
        return bool(feedback_count)

    def _cancel_cartesian_release(self) -> None:
        self._cartesian_speed_release_state = None
        self._cartesian_position_release_state = None

    def _begin_cartesian_speed_release(self) -> bool:
            """Keep normal Cartesian speed state alive while ramping all joints to zero."""
            self._ensure_runtime_attrs()
            previous_rpm = np.asarray(
                [
                    float(self._cart_last_speed_rpm.get(index + 1, 0.0) or 0.0)
                    for index in range(6)
                ],
                dtype=float,
            )
            max_previous_rpm = float(np.max(np.abs(previous_rpm)))
            if max_previous_rpm <= 0.5:
                self._reset_cartesian_path_state()
                return False
            try:
                deceleration_rpm_s = max(
                    10.0,
                    float(self.params.get("cartesian_speed_accel_rpm_s", 1200.0) or 1200.0),
                )
            except Exception:
                deceleration_rpm_s = 1200.0
            self._cartesian_speed_release_state = {
                "started_monotonic": time.perf_counter(),
                "elapsed_control_s": 0.0,
                "initial_rpm": previous_rpm.tolist(),
                "initial_max_rpm": max_previous_rpm,
                "deceleration_rpm_s": deceleration_rpm_s,
            }
            self._record_test_log(
                "cartesian_release_begin",
                drive_mode="speed",
                initial_rpm=previous_rpm.tolist(),
                initial_max_rpm=float(max_previous_rpm),
                deceleration_rpm_s=float(deceleration_rpm_s),
                expected_stop_s=float(max_previous_rpm / deceleration_rpm_s),
            )
            return True


    def _send_cartesian_release_rpm(self, rpm_by_motor: Dict[int, float]) -> bool:
        if not self.motors:
            return False
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return False
        try:
            accel = max(
                10,
                int(
                    float(
                        self.params.get("cartesian_speed_accel_rpm_s", 1200)
                        or 1200
                    )
                ),
            )
        except Exception:
            accel = 1200
        commands = []
        for motor_id in range(1, 7):
            if motor_id not in self.motors:
                continue
            rpm = float(rpm_by_motor.get(motor_id, 0.0) or 0.0)
            body = ZDTCommandBuilder.speed_mode(
                speed=rpm, acceleration=accel, multi_sync=False
            )
            commands.append(
                ZDTCommandBuilder.build_single_command_bytes(motor_id, body)
            )
            self._cart_last_speed_rpm[motor_id] = rpm
        if not commands:
            return False
        first_motor = list(self.motors.values())[0]
        sent = first_motor.multi_motor_command(
            commands,
            expected_ack_motor_id=1,
            wait_ack=False,
            timeout_ms=200,
            mode="control",
        )
        if sent is not False:
            self._record_successful_command()
            return True
        return False

    def _step_cartesian_speed_release(self, control_dt_s: float) -> bool:
            """Advance a continuous zero-speed ramp without discarding the live RPM state."""
            state = getattr(self, "_cartesian_speed_release_state", None)
            if not isinstance(state, dict):
                return False
            try:
                configured_hz = float(
                    self.params.get(
                        "cartesian_control_hz",
                        self.params.get("control_hz", 90.0),
                    )
                    or 90.0
                )
            except Exception:
                configured_hz = 90.0
            nominal_dt = 1.0 / max(1.0, configured_hz)
            frame_dt = max(0.005, min(float(control_dt_s), nominal_dt * 1.5))
            state["elapsed_control_s"] = (
                max(0.0, float(state.get("elapsed_control_s", 0.0))) + frame_dt
            )
            sent = self._cartesian_speed_send_joint_velocity(
                np.zeros(6, dtype=float),
                control_dt_s=frame_dt,
                bypass_target_filter=True,
                ramp_dt_override_s=frame_dt,
            )
            remaining_rpm = np.asarray(
                [
                    float(self._cart_last_speed_rpm.get(index + 1, 0.0) or 0.0)
                    for index in range(6)
                ],
                dtype=float,
            )
            max_remaining_rpm = float(np.max(np.abs(remaining_rpm)))
            self._record_test_log(
                "cartesian_release_step",
                drive_mode="speed",
                elapsed_s=float(state["elapsed_control_s"]),
                profile_frame_dt_s=float(frame_dt),
                remaining_rpm=remaining_rpm.tolist(),
                max_remaining_rpm=float(max_remaining_rpm),
                sent=bool(sent),
            )
            if not sent:
                self._cartesian_speed_soft_stop()
                return False
            if max_remaining_rpm <= 0.5:
                self._record_test_log(
                    "cartesian_release_complete",
                    drive_mode="speed",
                    elapsed_s=float(state["elapsed_control_s"]),
                    wall_elapsed_s=float(
                        max(
                            0.0,
                            time.perf_counter()
                            - float(state.get("started_monotonic", time.perf_counter())),
                        )
                    ),
                    max_remaining_rpm=float(max_remaining_rpm),
                )
                self._reset_cartesian_path_state()
                return False
            return True


    def _begin_cartesian_position_release(self) -> bool:
            """Start a short Cartesian deceleration instead of hard-stopping position mode."""
            self._ensure_runtime_attrs()
            twist = dict(getattr(self, "_cartesian_last_input_twist", {}) or {})
            try:
                linear = np.asarray(
                    twist.get("linear_velocity_mm_s", [0.0, 0.0, 0.0]),
                    dtype=float,
                ).reshape(3)
                angular = np.asarray(
                    twist.get("angular_velocity_deg_s", [0.0, 0.0, 0.0]),
                    dtype=float,
                ).reshape(3)
            except Exception:
                linear = np.zeros(3, dtype=float)
                angular = np.zeros(3, dtype=float)
            if not np.all(np.isfinite(linear)) or not np.all(np.isfinite(angular)):
                linear = np.zeros(3, dtype=float)
                angular = np.zeros(3, dtype=float)
    
            try:
                initial_rpm_envelope = max(
                    0.0,
                    float(getattr(self, "_cart_position_rpm_envelope", 0.0) or 0.0),
                )
            except Exception:
                initial_rpm_envelope = 0.0
            try:
                decel_rpm_s = max(
                    10.0,
                    float(
                        self.params.get(
                            "cartesian_position_rpm_decel_rpm_s",
                            2400.0,
                        )
                        or 2400.0
                    ),
                )
            except Exception:
                decel_rpm_s = 2400.0
            duration_s = max(
                float(self._CARTESIAN_POSITION_RELEASE_S),
                initial_rpm_envelope / decel_rpm_s + 0.05,
            )
            if float(np.linalg.norm(linear)) < 1e-6 and float(np.linalg.norm(angular)) < 1e-6:
                self._immediate_stop_all_motors()
                self._reset_cartesian_path_state()
                return False
    
            self._cartesian_position_release_state = {
                "started_monotonic": time.perf_counter(),
                "duration_s": duration_s,
                "elapsed_control_s": 0.0,
                "initial_rpm_envelope": initial_rpm_envelope,
                "linear_velocity_mm_s": linear,
                "angular_velocity_deg_s": angular,
            }
            self._record_test_log(
                "cartesian_release_begin",
                drive_mode="position",
                duration_s=duration_s,
                initial_rpm_envelope=float(initial_rpm_envelope),
                deceleration_rpm_s=float(decel_rpm_s),
                linear_velocity_mm_s=linear.tolist(),
                angular_velocity_deg_s=angular.tolist(),
            )
            return True


    def _step_cartesian_position_release(self, control_dt_s: float) -> bool:
            """Advance one bounded position-mode release step using a zero-slope endpoint."""
            state = getattr(self, "_cartesian_position_release_state", None)
            if not isinstance(state, dict):
                return False
            duration_s = max(0.02, float(state.get("duration_s", self._CARTESIAN_POSITION_RELEASE_S)))
            try:
                configured_hz = float(
                    self.params.get(
                        "cartesian_control_hz",
                        self.params.get("control_hz", 90.0),
                    )
                    or 90.0
                )
            except Exception:
                configured_hz = 90.0
            nominal_dt = 1.0 / max(1.0, configured_hz)
            frame_dt = max(
                0.005,
                min(float(control_dt_s), nominal_dt * 1.5),
            )
            elapsed_s = min(
                duration_s,
                max(0.0, float(state.get("elapsed_control_s", 0.0))) + frame_dt,
            )
            state["elapsed_control_s"] = elapsed_s
            progress = min(1.0, elapsed_s / duration_s)
            # Quintic smootherstep: velocity scale starts and ends with zero slope
            # and zero curvature, avoiding the old release curve's acceleration step.
            smooth_progress = (
                10.0 * progress ** 3
                - 15.0 * progress ** 4
                + 6.0 * progress ** 5
            )
            scale = 1.0 - smooth_progress
            linear = np.asarray(state["linear_velocity_mm_s"], dtype=float) * scale
            angular = np.asarray(state["angular_velocity_deg_s"], dtype=float) * scale
            release_rpm_cap = (
                max(0.0, float(state.get("initial_rpm_envelope", 0.0))) * scale
            )
    
            self._cartesian_shaped_twist = {
                "linear_velocity_mm_s": linear.tolist(),
                "angular_velocity_deg_s": angular.tolist(),
            }
            sent = self._execute_basic_cartesian_servo(
                linear_velocity_mm_s=linear,
                angular_velocity_deg_s=angular,
                control_dt_s=control_dt_s,
                position_rpm_cap_override=release_rpm_cap,
            )
            rpm_envelope = max(
                0.0,
                float(getattr(self, "_cart_position_rpm_envelope", 0.0) or 0.0),
            )
            self._record_test_log(
                "cartesian_release_step",
                drive_mode="position",
                elapsed_s=float(elapsed_s),
                progress=float(progress),
                velocity_scale=float(scale),
                linear_velocity_mm_s=linear.tolist(),
                angular_velocity_deg_s=angular.tolist(),
                release_rpm_cap=float(release_rpm_cap),
                position_rpm_envelope=float(rpm_envelope),
                profile_frame_dt_s=float(frame_dt),
                sent=bool(sent),
            )
            if not sent:
                self._immediate_stop_all_motors()
                self._reset_cartesian_path_state()
                return False
            if progress >= 1.0 and rpm_envelope <= 1.5:
                self._record_test_log(
                    "cartesian_release_complete",
                    drive_mode="position",
                    elapsed_s=float(elapsed_s),
                    wall_elapsed_s=float(
                        max(
                            0.0,
                            time.perf_counter()
                            - float(state.get("started_monotonic", time.perf_counter())),
                        )
                    ),
                    position_rpm_envelope=float(rpm_envelope),
                )
                self._immediate_stop_all_motors()
                self._reset_cartesian_path_state()
                return False
            return True


    def _reset_cartesian_command_anchor(self) -> None:
        """Clear stale twist/servo state without waiting for hardware feedback."""
        zero_twist = {
            "linear_velocity_mm_s": [0.0, 0.0, 0.0],
            "angular_velocity_deg_s": [0.0, 0.0, 0.0],
        }
        self._cartesian_shaped_twist = dict(zero_twist)
        self._cartesian_last_input_twist = dict(zero_twist)
        self._cart_last_cmd_joints = None
        self._cart_speed_filtered_target_rpm = {}
        self._cart_position_rpm_envelope = 0.0
        servo = getattr(self, "_cartesian_servo", None)
        if servo is not None:
            servo.command_joints_deg = None
            servo.command_transform = None

    def _cartesian_speed_soft_stop(self):
            """笛卡尔 speed 模式松手软停（Y42聚合速度=0）。"""
            self._ensure_runtime_attrs()
            speed_cache = getattr(self, "_cart_last_speed_rpm", {}) or {}
            previous_rpm = {
                motor_id: float(speed_cache.get(motor_id, 0.0) or 0.0)
                for motor_id in range(1, 7)
            }
            max_previous_rpm = max((abs(value) for value in previous_rpm.values()), default=0.0)
            self._reset_cartesian_path_state()
            if not self.motors:
                return
            quest_output = getattr(self, "_cart_quest_output", None)
            if quest_output is not None and getattr(self, "_joycon_cartesian_servo", None) is None:
                try:
                    if quest_output.soft_stop():
                        quest_output.reset(self.current_joint_angles)
                        self._record_test_log(
                            "motor_stop_batch",
                            protocol="cartesian_quest_decoupled_dls_speed",
                            motor_ids=[motor_id for motor_id in range(1, 7) if motor_id in self.motors],
                        )
                        return
                except Exception:
                    pass
            try:
                from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            except Exception:
                return
    
            try:
                normal_accel = int(
                    float(self.params.get("cartesian_speed_accel_rpm_s", 1200) or 1200)
                )
            except Exception:
                normal_accel = 1200
            target_stop_s = max(0.02, float(self._CARTESIAN_SPEED_STOP_TARGET_S))
            adaptive_accel = int(math.ceil(max_previous_rpm / target_stop_s))
            accel = max(
                int(self._CARTESIAN_SPEED_STOP_ACCEL_MIN_RPM_S),
                normal_accel,
                adaptive_accel,
            )
            accel = min(int(self._CARTESIAN_SPEED_STOP_ACCEL_MAX_RPM_S), accel)
            expected_stop_s = max_previous_rpm / float(accel) if accel > 0 else 0.0
            cmds = []
            for motor_id in range(1, 7):
                if motor_id not in self.motors:
                    continue
                body = ZDTCommandBuilder.speed_mode(speed=0.0, acceleration=int(accel), multi_sync=False)
                cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))
                try:
                    self._cart_last_speed_rpm[motor_id] = 0.0
                except Exception:
                    pass
    
            if cmds:
                self._record_test_log(
                    "motor_stop_batch",
                    protocol="cartesian_speed_synchronized",
                    motor_ids=[motor_id for motor_id in range(1, 7) if motor_id in self.motors],
                    acceleration_rpm_s=int(accel),
                    normal_acceleration_rpm_s=int(normal_accel),
                    previous_rpm=previous_rpm,
                    max_previous_rpm=float(max_previous_rpm),
                    target_stop_s=float(target_stop_s),
                    expected_stop_s=float(expected_stop_s),
                )
                first_motor = list(self.motors.values())[0]
                first_motor.multi_motor_command(cmds, expected_ack_motor_id=1, wait_ack=False, timeout_ms=200, mode="control")

    
    def _joint_speed_soft_stop(self):
        """关节 speed 模式松手软停（Y42聚合速度=0）。"""
        if not self.motors:
            return
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return

        try:
            accel = int(float(self.params.get("joint_speed_accel_rpm_s", 1200) or 1200))
        except Exception:
            accel = 1200
        cmds = []
        for motor_id in range(1, 7):
            if motor_id not in self.motors:
                continue
            body = ZDTCommandBuilder.speed_mode(speed=0.0, acceleration=int(accel), multi_sync=False)
            cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))
            try:
                self._joint_last_speed_rpm[motor_id] = 0.0
            except Exception:
                pass

        if cmds:
            first_motor = list(self.motors.values())[0]
            sent = first_motor.multi_motor_command(
                cmds,
                expected_ack_motor_id=1,
                wait_ack=False,
                timeout_ms=200,
                mode="control",
            )
            if sent is not False:
                self._record_successful_command()

    def _attitude_mode2_speed_soft_stop(self) -> None:
        """
        姿态模式2 speed-follow：松手软停（Y42聚合速度=0），避免急刹/急停。
        - 不调用 motor.stop()（那是“硬停”）
        - 复用姿态电机加速度参数作为速度模式的加减速斜率
        """
        if not self.motors:
            return
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return

        try:
            accel = int(float(self.params.get("attitude_joint_acceleration", 100) or 100))
        except Exception:
            accel = 300
        accel = max(10, int(accel))

        cmds = []
        for motor_id in range(1, 7):
            if motor_id not in self.motors:
                continue
            body = ZDTCommandBuilder.speed_mode(speed=0.0, acceleration=int(accel), multi_sync=False)
            cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))
            try:
                if hasattr(self, "_att2_last_speed_rpm"):
                    self._att2_last_speed_rpm[motor_id] = 0.0
            except Exception:
                pass

        if cmds:
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(cmds, expected_ack_motor_id=1, wait_ack=False, timeout_ms=200, mode="control")

    def _cartesian_speed_follow_targets(
            self,
            target_joints: List[float],
            *,
            control_dt_s: Optional[float] = None,
        ):
            """Send one synchronized joint-velocity micro-segment for a Cartesian target.
    
            All active motor speeds are derived from one common arrival time.  This
            preserves the IK joint-delta ratio instead of letting per-axis minimum
            RPM and per-axis low-pass state bend the TCP path.
            """
            self._ensure_runtime_attrs()
            if not self.motors:
                return False
            try:
                from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            except Exception:
                return False
    
            try:
                target = np.asarray(target_joints, dtype=float).reshape(6)
                actual = np.asarray(self.current_joint_angles, dtype=float).reshape(6)
            except Exception:
                return False
            if not np.all(np.isfinite(target)) or not np.all(np.isfinite(actual)):
                return False
    
            try:
                if control_dt_s is None:
                    hz = self._configured_control_hz()
                    dt = 1.0 / max(1.0, hz)
                else:
                    dt = float(control_dt_s)
            except Exception:
                dt = 0.025
            dt = max(0.005, min(0.05, dt))
    
            try:
                gain = float(self.params.get("cartesian_speed_gain", 0.7) or 0.7)
            except Exception:
                gain = 0.7
            gain = max(0.05, min(2.0, gain))
    
            try:
                rpm_min = float(self.params.get("cartesian_speed_min_rpm", 10.0) or 10.0)
            except Exception:
                rpm_min = 10.0
            rpm_min = max(0.0, min(80.0, rpm_min))
    
            try:
                accel_limit = int(float(self.params.get("cartesian_speed_accel_rpm_s", 1200) or 1200))
            except Exception:
                accel_limit = 1200
            accel_limit = max(10, int(accel_limit))
    
            try:
                max_rpm = int(float(self.params["joint_max_speed"]) * self._get_current_speed_multiplier())
            except Exception:
                max_rpm = 200
            max_rpm = max(8, int(max_rpm))
    
            output_errors = target - actual
            motor_errors = np.zeros(6, dtype=float)
            reducer_ratios = np.ones(6, dtype=float)
            directions = np.ones(6, dtype=int)
            present = np.zeros(6, dtype=bool)
            for j in range(6):
                motor_id = j + 1
                if motor_id not in self.motors:
                    continue
                present[j] = True
                try:
                    reducer_ratios[j] = float(self._get_motor_reducer_ratio(motor_id))
                    directions[j] = int(self._get_motor_direction(motor_id))
                except Exception:
                    reducer_ratios[j] = 1.0
                    directions[j] = 1
                if abs(float(output_errors[j])) >= 0.005:
                    motor_errors[j] = float(output_errors[j]) * reducer_ratios[j] * float(directions[j])
    
            active = present & (np.abs(motor_errors) > 1e-9)
            nominal_arrival_s = dt / gain
            cap_arrival_s = 0.0
            if np.any(active):
                cap_arrival_s = float(np.max(np.abs(motor_errors[active]))) / (6.0 * float(max_rpm))
            arrival_s = max(1e-4, nominal_arrival_s, cap_arrival_s)
    
            # Preserve the old anti-stiction intent only when it can be applied to
            # the whole velocity vector with one scale.  Never raise axes
            # independently because that destroys Cartesian path ratios.
            min_rpm_feasible = True
            if rpm_min > 0.0 and np.any(active):
                min_error = float(np.min(np.abs(motor_errors[active])))
                min_rpm_arrival_ceiling = min_error / (6.0 * rpm_min)
                if cap_arrival_s <= min_rpm_arrival_ceiling + 1e-12:
                    arrival_s = max(cap_arrival_s, min(arrival_s, min_rpm_arrival_ceiling))
                else:
                    min_rpm_feasible = False
    
            rpm_targets = np.zeros(6, dtype=float)
            rpm_targets[active] = motor_errors[active] / (6.0 * max(arrival_s, 1e-6))
            rpm_targets = np.clip(rpm_targets, -float(max_rpm), float(max_rpm))
    
            previous = np.array(
                [float(self._cart_last_speed_rpm.get(i + 1, 0.0) or 0.0) for i in range(6)],
                dtype=float,
            )
            rpm_changes = rpm_targets - previous
            max_rpm_change = float(np.max(np.abs(rpm_changes[present]))) if np.any(present) else 0.0
            common_ramp_s = max_rpm_change / float(accel_limit) if max_rpm_change > 1e-9 else 0.0
    
            cmds = []
            command_details = []
            for j in range(6):
                motor_id = j + 1
                if not present[j]:
                    continue
                rpm_cmd = float(rpm_targets[j])
                if common_ramp_s > 1e-9:
                    axis_accel = int(round(abs(float(rpm_changes[j])) / common_ramp_s))
                    axis_accel = max(10, min(accel_limit, axis_accel))
                else:
                    axis_accel = accel_limit
                self._cart_last_speed_rpm[motor_id] = rpm_cmd
    
                body = ZDTCommandBuilder.speed_mode(
                    speed=rpm_cmd,
                    acceleration=int(axis_accel),
                    multi_sync=False,
                )
                cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))
                expected_arrival_s = 0.0
                output_speed_deg_s = abs(rpm_cmd) * 6.0 / max(abs(reducer_ratios[j]), 1e-9)
                if abs(float(output_errors[j])) >= 0.005 and output_speed_deg_s > 1e-9:
                    expected_arrival_s = abs(float(output_errors[j])) / output_speed_deg_s
                command_details.append({
                    "motor_id": int(motor_id),
                    "target_output_deg": float(target[j]),
                    "feedback_output_deg": float(actual[j]),
                    "error_output_deg": float(output_errors[j]),
                    "motor_error_deg": float(motor_errors[j]),
                    "rpm_before_filter": rpm_cmd,
                    "rpm_command": rpm_cmd,
                    "acceleration_rpm_s": int(axis_accel),
                    "reducer_ratio": float(reducer_ratios[j]),
                    "direction": int(directions[j]),
                    "expected_arrival_s": float(expected_arrival_s),
                })
    
            if not cmds:
                return False
            self._record_test_log(
                "motor_command_batch",
                protocol="cartesian_speed_synchronized",
                target_joints_deg=target.tolist(),
                control_dt_s=float(dt),
                common_arrival_s=float(arrival_s),
                common_ramp_s=float(common_ramp_s),
                min_rpm_feasible=bool(min_rpm_feasible),
                commands=command_details,
            )
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(
                cmds,
                expected_ack_motor_id=1,
                wait_ack=False,
                timeout_ms=200,
                mode="control",
            )
            return True

    
    def _joint_speed_follow_targets(self, target_joints: List[float]):
        """
        关节 speed 模式：将"本帧目标关节角"转为各轴速度命令（rpm），用 Y42 聚合下发。
        目标：速度连续，减少"点感/折线速度"，松手立停。
        
        完全参考笛卡尔速度模式的实现逻辑。
        """
        if not self.motors or not self.motor_config_manager:
            return
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return

        # 控制周期
        try:
            hz = float(self.params.get("control_hz", 50.0) or 50.0)
        except Exception:
            hz = 50.0
        hz = 50.0 if (not math.isfinite(hz) or hz <= 1.0) else hz
        dt = 1.0 / hz

        # 参数
        try:
            gain = float(self.params.get("joint_speed_gain", 0.7) or 0.7)
        except Exception:
            gain = 0.7
        gain = max(0.05, min(2.0, gain))

        try:
            rpm_min = float(self.params.get("joint_speed_min_rpm", 8.0) or 8.0)
        except Exception:
            rpm_min = 8.0
        rpm_min = max(0.0, min(80.0, rpm_min))

        try:
            accel = int(float(self.params.get("joint_speed_accel_rpm_s", 1200) or 1200))
        except Exception:
            accel = 1200
        accel = max(10, int(accel))

        try:
            lp_a = float(self.params.get("joint_speed_lp_alpha", 0.35) or 0.35)
        except Exception:
            lp_a = 0.35
        lp_a = max(0.0, min(1.0, lp_a))

        max_rpm = int(self.params["joint_max_speed"] * self._get_current_speed_multiplier())
        max_rpm = max(8, int(max_rpm))

        # === 低频同步反馈（避免累积误差和 IK 漂移）===
        now = time.time()
        try:
            fb_interval = 0.2  # 降低同步频率（200ms），减少CAN总线压力和超时
            for j in range(6):
                motor_id = j + 1
                if motor_id not in self.motors:
                    continue
                try:
                    fb_t = float(self._cart_last_speed_rpm.get(f"fb_t_{motor_id}", 0.0) or 0.0)
                    if (now - fb_t) >= fb_interval:
                        motor = self.motors[motor_id]
                        rr = float(self._get_motor_reducer_ratio(motor_id))
                        direction = int(self._get_motor_direction(motor_id))
                        actual_output_angle = self._get_cached_output_angle(motor_id, motor, rr, direction)
                        if actual_output_angle is not None:
                            self.current_joint_angles[j] = float(actual_output_angle)
                        self._cart_last_speed_rpm[f"fb_t_{motor_id}"] = now
                except Exception:
                    pass
        except Exception:
            pass

        # 由角度误差反推 rpm（试图在 dt 内跟上本帧目标），并做低通
        cmds = []
        for j in range(6):
            motor_id = j + 1
            if motor_id not in self.motors:
                continue
            try:
                rr = float(self._get_motor_reducer_ratio(motor_id))
                direction = int(self._get_motor_direction(motor_id))
            except Exception:
                rr = 1.0
                direction = 1

            try:
                err_out_deg = float(target_joints[j]) - float(self.current_joint_angles[j])
            except Exception:
                err_out_deg = 0.0

            # 小误差直接 0（避免抖动与 busy）👈 关键：松手后误差快速收敛到0，速度自动为0
            if abs(err_out_deg) < 0.02:
                rpm_need_motor = 0.0
            else:
                # output deg -> motor deg
                err_motor_deg = err_out_deg * rr * float(direction)
                rpm_need_motor = (err_motor_deg / max(1e-6, dt)) / 6.0
                rpm_need_motor = float(np.clip(rpm_need_motor * gain, -max_rpm, max_rpm))
                if rpm_min > 0.0 and abs(rpm_need_motor) > 1e-6:
                    if abs(rpm_need_motor) < rpm_min:
                        rpm_need_motor = float(math.copysign(rpm_min, rpm_need_motor))

            # 低通滤波（减少速度折线感）
            prev = float(self._joint_last_speed_rpm.get(motor_id, 0.0) or 0.0)
            rpm_cmd = (lp_a * float(rpm_need_motor) + (1.0 - lp_a) * prev) if lp_a < 0.999 else float(rpm_need_motor)
            rpm_cmd = float(np.clip(rpm_cmd, -max_rpm, max_rpm))
            self._joint_last_speed_rpm[motor_id] = float(rpm_cmd)

            body = ZDTCommandBuilder.speed_mode(speed=rpm_cmd, acceleration=int(accel), multi_sync=False)
            cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))

        if cmds:
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(cmds, expected_ack_motor_id=1, wait_ack=False, timeout_ms=200, mode="control")
    
    def _execute_joint_increment(self, joint_deltas: List[float]):
            """执行关节增量运动（位置模式，优化平滑度）"""
            try:
                self._ensure_runtime_attrs()
                try:
                    deltas = np.asarray(joint_deltas, dtype=float).reshape(-1)
                except Exception:
                    return self._reject_joint_motion("invalid_increment", "⚠️ 关节增量格式无效，本帧已拒绝")
                if deltas.size != 6 or not np.all(np.isfinite(deltas)):
                    return self._reject_joint_motion("nonfinite_increment", "⚠️ 关节增量包含非有限数，本帧已拒绝")
                try:
                    current = np.asarray(self.current_joint_angles, dtype=float).reshape(-1)
                except Exception:
                    return self._reject_joint_motion("invalid_current_state", "⚠️ 当前关节状态无效，本帧已拒绝")
                if current.size != 6 or not np.all(np.isfinite(current)):
                    return self._reject_joint_motion("invalid_current_state", "⚠️ 当前关节状态无效，本帧已拒绝")
                joint_deltas = deltas.tolist()
    
                drive_mode = str(self.params.get("joint_drive_mode", "position")).strip().lower()
                if drive_mode not in {"position", "speed"}:
                    return self._reject_joint_motion("unsupported_drive_mode", "⚠️ 未知关节驱动模式，本帧已拒绝")
                self._record_test_log(
                    "joint_request",
                    drive_mode=drive_mode,
                    current_joints_deg=current.tolist(),
                    joint_deltas_deg=list(joint_deltas),
                )
    
                feedback = self.get_feedback_snapshot()
                if self.motors and not bool(feedback.get("complete", False)):
                    return self._reject_joint_motion("feedback_incomplete", "⚠️ 六关节反馈不完整，关节本帧已拒绝")
    
                # 计算新的目标关节角度
                target_joints = [
                    self.current_joint_angles[i] + joint_deltas[i]
                    for i in range(6)
                ]
    
                # === 目标平滑：EMA 滤波 + 单帧限幅（减少抖动，提升平滑度）===
                try:
                    alpha = float(self.params.get("joint_position_smooth_alpha", 0.7) or 0.7)
                    alpha = max(0.0, min(1.0, alpha))
                    
                    max_step = float(self.params.get("joint_position_max_step_deg", 2.0) or 2.0)
                    max_step = max(0.1, min(10.0, max_step))
                    
                    if self._joint_last_targets is not None and len(self._joint_last_targets) == 6:
                        smoothed = []
                        for i in range(6):
                            prev = float(self._joint_last_targets[i])
                            curr = float(target_joints[i])
                            
                            # EMA 平滑
                            if alpha < 0.999:
                                smoothed_val = prev + alpha * (curr - prev)
                            else:
                                smoothed_val = curr
                            
                            # 单帧限幅（防止突变）
                            delta = smoothed_val - prev
                            if abs(delta) > max_step:
                                delta = math.copysign(max_step, delta)
                                smoothed_val = prev + delta
                            
                            smoothed.append(smoothed_val)
                        target_joints = smoothed
                    
                    self._joint_last_targets = list(target_joints)
                except Exception:
                    self._joint_last_targets = list(target_joints)
    
                # ⚠️ 关节模式/点动模式：不要 normalize（避免接近 ±180° 时 wrap 导致反转）
                # 示教器行为：超限方向 clamp 到边界。
                target_joints = [self._clamp_angle_to_limits(i, a) for i, a in enumerate(target_joints)]
                self._record_test_log(
                    "joint_target",
                    drive_mode=drive_mode,
                    target_joints_deg=list(target_joints),
                    feedback=self._feedback_for_test_log(),
                )
                
                # 关节限位检查
                if not self._check_joint_limits(target_joints):
                    return self._reject_joint_motion("joint_limit", "⚠️ 关节目标超限，本帧已拒绝")
                
                # === 发送到机械臂：位置模式（到位即停，无漂移）===
                use_direct = bool(self.params.get("joint_use_direct_mode", True))
                if drive_mode == "speed":
                    self._joint_speed_follow_targets(target_joints)
                else:
                    self._move_to_joint_angles(target_joints, use_direct_mode=use_direct)
                
                # 更新状态
                if drive_mode != "speed":
                    self.current_joint_angles = target_joints
                
                # 更新末端位置（正运动学）
                pose_joints = target_joints if drive_mode != "speed" else self.current_joint_angles
                end_pose = self.kinematics.get_end_effector_pose(pose_joints)
                self.current_position = end_pose['position']
                self.current_orientation = end_pose['euler_angles']
                self._record_test_log(
                    "joint_command_result",
                    drive_mode=drive_mode,
                    target_joints_deg=list(target_joints),
                    state_joints_deg=list(self.current_joint_angles),
                    state_position=self.current_position,
                    state_orientation=self.current_orientation,
                    feedback=self._feedback_for_test_log(),
                )
                return True
                
            except Exception as e:
                self._log(f"❌ 关节运动失败: {e}")
                return self._reject_joint_motion("exception")


    def _clamp_angle_to_limits(self, joint_index: int, angle: float) -> float:
        """将角度 clamp 到关节限位内（不做 wrap/normalize，避免超限反转）。"""
        try:
            mn, mx = self.joint_limits[int(joint_index)]
            a = float(angle)
            if a < float(mn):
                return float(mn)
            if a > float(mx):
                return float(mx)
            return a
        except Exception:
            return float(angle)
    
    def _clamp_angle_to_limits_with_margin(self, joint_index: int, angle: float, margin_deg: float) -> float:
        """将角度 clamp 到关节限位内，并预留安全裕度（用于速度模式防止漂移超限）。
        
        Args:
            joint_index: 关节索引
            angle: 目标角度
            margin_deg: 安全裕度（度），目标会限制在 [min+margin, max-margin] 范围内
        
        Returns:
            收束后的角度
        """
        try:
            mn, mx = self.joint_limits[int(joint_index)]
            margin = abs(float(margin_deg))
            
            # 给限位预留裕度
            mn_safe = float(mn) + margin
            mx_safe = float(mx) - margin
            
            # 如果裕度太大导致范围无效，则回退到正常 clamp
            if mn_safe >= mx_safe:
                return self._clamp_angle_to_limits(joint_index, angle)
            
            a = float(angle)
            if a < mn_safe:
                return mn_safe
            if a > mx_safe:
                return mx_safe
            return a
        except Exception:
            return self._clamp_angle_to_limits(joint_index, angle)

    def _get_hard_joint_limits(self, joint_index: int) -> Tuple[float, float]:
        """
        手柄控制“硬限位窗口”：
        - 基础限位来自 self.joint_limits（通常来自配置/DH）
        - 硬限位 = [min+margin, max-margin]，默认 margin=5°
        若 margin 过大导致区间无效，则回退到基础限位。
        """
        try:
            mn, mx = self.joint_limits[int(joint_index)]
        except Exception:
            return (-1e9, 1e9)
        try:
            margin = abs(float(self.params.get("joint_hard_limit_margin_deg", 5.0) or 5.0))
        except Exception:
            margin = 5.0
        mn_safe = float(mn) + float(margin)
        mx_safe = float(mx) - float(margin)
        if mn_safe >= mx_safe:
            return float(mn), float(mx)
        return float(mn_safe), float(mx_safe)

    def _check_joint_hard_limits(self, joint_angles: List[float]) -> bool:
        """
        检查“硬限位窗口”是否满足：任一轴超出 [min+margin, max-margin] 视为不允许下发。
        说明：用于 IK（笛卡尔/姿态模式）整体“禁止继续往外走”的需求。
        """
        try:
            eps = float(self.params.get("joint_hard_limit_eps_deg", 0.2) or 0.2)
        except Exception:
            eps = 0.2
        for i, angle in enumerate(joint_angles[:6]):
            try:
                mn, mx = self._get_hard_joint_limits(i)
                a = float(angle)
                if a < float(mn) - float(eps) or a > float(mx) + float(eps):
                    return False
            except Exception:
                continue
        return True

    def _select_closest_solution_with_hard_limits(self, solutions, current_angles: List[float]):
        """
        折中策略（保证连贯/直线优先）：
        - 默认：仍然选择“最近解”（全解集合里选），避免解分支跳变破坏直线/连贯性
        - 仅当“最近解”触发硬限位窗口（±margin）时：
          再从其它解里筛出满足硬限位的解，并在这些解里选最近解作为备选
        - 若没有任何解满足硬限位：
          - 若当前关节已经越出“硬限位窗口”（例如 J5 已到 59°，而硬限位窗口上限是 55°）：
            允许选择“反向运动/反推”的解：即 **不引入新的越界轴**，并且让已越界轴的越界程度变小（往回收）。
            这样可以避免“卡住后完全不能动，连往回退都不行”的问题。
          - 否则返回 None（整帧拒绝下发）
        """
        if solutions is None:
            return None

        def _select_weighted(sol_list, cur_angles: List[float]) -> Optional[dict]:
            """
            自定义“加权最近解”：
            - 默认沿用 kinematics.select_closest_solution
            - 姿态模式（ATTITUDE）下：对 J4 大幅翻转施加更高惩罚，优先让 J5/J6 承担腕部姿态变化
              解决现场反馈：J5 不抬、而是 J4 翻腕走“另类向上”的问题。
            """
            if sol_list is None:
                return None
            if not isinstance(sol_list, list):
                sol_list = [sol_list]
            if not sol_list:
                return None

            # 非姿态模式：保持原逻辑
            try:
                if self.control_mode != ControlMode.ATTITUDE:
                    return self.kinematics.select_closest_solution(sol_list, cur_angles)
            except Exception:
                return self.kinematics.select_closest_solution(sol_list, cur_angles)

            # 姿态模式：加权距离（J4 权重更高，避免 180° 翻转）
            try:
                w_j4 = float(self.params.get("attitude_ik_weight_j4", 6.0) or 6.0)
            except Exception:
                w_j4 = 6.0
            try:
                w_j6 = float(self.params.get("attitude_ik_weight_j6", 2.0) or 2.0)
            except Exception:
                w_j6 = 2.0
            weights = [1.0, 1.0, 1.0, float(w_j4), 1.0, float(w_j6)]

            # 归一化当前角度，保证比较一致
            cur6 = []
            for i in range(min(6, len(cur_angles))):
                try:
                    a = float(cur_angles[i])
                    a = float(self.kinematics.normalize_angle(a)) if self.kinematics else a
                except Exception:
                    a = 0.0
                cur6.append(a)

            best = None
            best_cost = float("inf")
            for s in sol_list:
                try:
                    s_list = s.tolist() if hasattr(s, "tolist") else list(s)
                except Exception:
                    continue
                if not s_list:
                    continue
                try:
                    norm = self.kinematics.normalize_joint_angles(s_list) if self.kinematics else s_list[:6]
                except Exception:
                    norm = s_list[:6]
                if norm is None:
                    continue

                # 加权代价：用 wrap 差值，避免 ±180 边界误判
                cost = 0.0
                try:
                    for j in range(6):
                        try:
                            dj = float(self._angle_diff_deg(float(norm[j]), float(cur6[j])))
                        except Exception:
                            dj = float(norm[j]) - float(cur6[j])
                        w = float(weights[j]) if j < len(weights) else 1.0
                        cost += w * (dj ** 2)

                    # 强惩罚：J4 发生接近翻腕的巨大跳变（避免“J4翻转代偿”）
                    try:
                        d4 = abs(float(self._angle_diff_deg(float(norm[3]), float(cur6[3]))))
                        if d4 >= 120.0:
                            cost += 1e6
                    except Exception:
                        pass
                except Exception:
                    continue

                if cost < best_cost:
                    best_cost = cost
                    best = {"original": s, "normalized": norm}

            return best

        # 单解：直接按硬限位判定
        if not isinstance(solutions, list):
            sel = _select_weighted(solutions, current_angles)
            if not sel:
                return None
            try:
                norm = sel.get("normalized")
            except Exception:
                norm = None
            if norm is None:
                return None
            return sel if self._check_joint_hard_limits(list(norm)) else None

        if len(solutions) == 0:
            return None

        def _norm6(angles_like) -> Optional[List[float]]:
            try:
                a = angles_like.tolist() if hasattr(angles_like, "tolist") else list(angles_like)
            except Exception:
                return None
            if not a or len(a) < 6:
                return None
            try:
                return list(self.kinematics.normalize_joint_angles(list(a)))
            except Exception:
                try:
                    return list(a[:6])
                except Exception:
                    return None

        def _hard_violation_amount(angle_deg: float, mn: float, mx: float) -> float:
            a = float(angle_deg)
            if a < float(mn):
                return float(mn) - a
            if a > float(mx):
                return a - float(mx)
            return 0.0

        # 当前角度相对于硬限位窗口的越界程度（用于“反推兜底”）
        cur_norm = _norm6(current_angles)
        try:
            eps_h = float(self.params.get("joint_hard_limit_eps_deg", 0.2) or 0.2)
        except Exception:
            eps_h = 0.2
        cur_viol = None
        if cur_norm is not None:
            try:
                cur_viol = []
                for j in range(6):
                    mn, mx = self._get_hard_joint_limits(j)
                    cur_viol.append(_hard_violation_amount(float(cur_norm[j]), float(mn), float(mx)))
            except Exception:
                cur_viol = None

        # 1) 先选最近解（不加过滤，保证连贯）
        sel = _select_weighted(solutions, current_angles)
        if sel:
            try:
                norm = sel.get("normalized")
            except Exception:
                norm = None
            if norm is not None:
                try:
                    if self._check_joint_hard_limits(list(norm)):
                        return sel
                except Exception:
                    pass

        # 2) 最近解触发硬限位：再选“满足硬限位的最近解”作为备选
        valid = []
        for s in solutions:
            if s is None:
                continue
            try:
                s_list = s.tolist() if hasattr(s, "tolist") else list(s)
            except Exception:
                s_list = s
            try:
                norm2 = self.kinematics.normalize_joint_angles(s_list)
            except Exception:
                norm2 = s_list
            if self._check_joint_hard_limits(norm2):
                valid.append(s)

        if valid:
            return _select_weighted(valid, current_angles)

        # 3) 兜底：反向运动/反推（仅当“当前已越出硬限位窗口”时启用）
        # 规则：
        # - 对于当前未越界的关节：候选解不允许越界（避免引入新的越界轴）
        # - 对于当前已越界的关节：候选解允许仍越界，但必须“越界更小”（往回收）
        if (cur_viol is None) or (not any(float(v) > float(eps_h) for v in cur_viol)):
            return None

        retreat_candidates = []
        for s in solutions:
            norm = _norm6(s)
            if norm is None:
                continue
            try:
                cand_viol = []
                ok = True
                for j in range(6):
                    mn, mx = self._get_hard_joint_limits(j)
                    vj = _hard_violation_amount(float(norm[j]), float(mn), float(mx))
                    cand_viol.append(float(vj))
                    cur_vj = float(cur_viol[j]) if cur_viol is not None else 0.0

                    # 当前未越界：不允许候选越界
                    if cur_vj <= float(eps_h):
                        if float(vj) > float(eps_h):
                            ok = False
                            break
                    else:
                        # 当前已越界：必须越界更小（允许少量 eps 抖动）
                        if float(vj) > float(cur_vj) + float(eps_h):
                            ok = False
                            break
                if not ok:
                    continue
                retreat_candidates.append((s, norm, cand_viol))
            except Exception:
                continue

        if not retreat_candidates:
            return None

        # 在“反推允许集合”里选一个最优：
        # - 优先：剩余越界总量更小
        # - 次优：加权最近（保持连贯）
        best = None
        best_cost = float("inf")
        for (s, norm, cand_viol) in retreat_candidates:
            try:
                viol_sum = float(sum([float(v) for v in cand_viol]))
            except Exception:
                viol_sum = 0.0
            # 违例代价给很大权重，确保优先回到硬限位窗口内
            viol_cost = 1e6 * (viol_sum ** 2)

            # 距离代价：复用 _select_weighted 的角差逻辑（简化版）
            dist_cost = 0.0
            try:
                cur6 = cur_norm if cur_norm is not None else _norm6(current_angles)
                if cur6 is None:
                    cur6 = [0.0] * 6
                for j in range(6):
                    try:
                        dj = float(self._angle_diff_deg(float(norm[j]), float(cur6[j])))
                    except Exception:
                        dj = float(norm[j]) - float(cur6[j])
                    dist_cost += float(dj) ** 2
            except Exception:
                dist_cost = 0.0

            cost = float(viol_cost) + float(dist_cost)
            if cost < best_cost:
                best_cost = cost
                best = {"original": s, "normalized": norm}

        return best
    
    def _move_to_joint_angles(self, target_joints: List[float], use_direct_mode: bool = False):
        """发送关节角度命令到机械臂（Y板多电机同步）
        
        Args:
            target_joints: 目标关节角度列表
            use_direct_mode: True=直通限速位置模式（笛卡尔模式），False=梯形曲线模式（关节模式）
        """
        # 兼容：避免旧实例缺属性导致“发送电机命令失败”
        try:
            self._ensure_runtime_attrs()
        except Exception:
            pass
        try:
            # 准备多电机命令
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            
            commands = []
            # 姿态模式：使用独立速度参数（不走基础速度倍率）
            if self.control_mode == ControlMode.ATTITUDE:
                try:
                    # Mode2：优先使用 mode2 专用上限（UI可调），不影响 Mode1
                    if int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                        max_rpm = int(self.params.get('attitude_mode2_joint_max_speed', self.params.get('attitude_joint_max_speed', self.params.get('joint_max_speed', 200))) or 200)
                    else:
                        max_rpm = int(self.params.get('attitude_joint_max_speed', self.params.get('joint_max_speed', 200)) or 200)
                except Exception:
                    max_rpm = int(self.params.get('joint_max_speed', 200) or 200)
            else:
                max_rpm = int(self.params['joint_max_speed'] * self._get_current_speed_multiplier())
            max_rpm = max(8, int(max_rpm))
            
            if use_direct_mode:
                # 笛卡尔模式：直通限速位置模式
                # 关键：用“同步时间尺度”按本帧每轴角度增量计算各轴 speed(RPM)，
                # 避免所有轴共用一个 speed 导致：有的轴饱和追不上、有的轴提前到位 -> 末端速度不均匀/割裂。
                try:
                    # 注意：姿态模式2本身会限频到 attitude_mode2_command_hz（默认 20Hz），
                    # 这里必须用同一节拍计算 dt/限速，否则会出现“按 50Hz 计算速度、按 20Hz 下发”的速度折线与抖动。
                    if self.control_mode == ControlMode.ATTITUDE and int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                        hz = float(self.params.get("attitude_mode2_command_hz", self.params.get("control_hz", 50.0)) or 20.0)
                    else:
                        hz = float(self.params.get("control_hz", 50.0) or 50.0)
                except Exception:
                    hz = 50.0
                hz = 50.0 if (not math.isfinite(hz) or hz <= 1.0) else hz
                dt = 1.0 / hz

                # 计算每轴“电机端角度目标”和“电机端角度增量”
                motor_targets = []
                motor_deltas = []
                rr_dir = []
                for i, target_angle in enumerate(target_joints[:6]):
                    motor_id = i + 1
                    if not self.motors or motor_id not in self.motors:
                        motor_targets.append(None)
                        motor_deltas.append(0.0)
                        rr_dir.append((1.0, 1))
                        continue
                    try:
                        reducer_ratio = float(self._get_motor_reducer_ratio(motor_id))
                        direction = int(self._get_motor_direction(motor_id))
                    except Exception:
                        reducer_ratio = 1.0
                        direction = 1
                    rr_dir.append((reducer_ratio, direction))

                    motor_angle = float(target_angle) * reducer_ratio * float(direction)
                    motor_targets.append(motor_angle)

                    try:
                        # 关键修复（Mode2 跟手尾段龟速/停住不追）：
                        # - 直通位置模式的速度估计必须基于“真实反馈角度”而不是“上一帧下发目标”
                        # - 否则当机械臂跟不上时，内部会误以为“已接近目标”，从而把 rpm 拉到很低，
                        #   出现你说的：最后 20% 低速爬行甚至停在半路不追。
                        if (self.control_mode == ControlMode.ATTITUDE) and int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                            prev_out = float(self.current_joint_angles[i])
                        elif self._direct_last_cmd_joints is not None and len(self._direct_last_cmd_joints) >= 6:
                            prev_out = float(self._direct_last_cmd_joints[i])
                        else:
                            prev_out = float(self.current_joint_angles[i])
                    except Exception:
                        prev_out = float(target_angle)
                    prev_motor = prev_out * reducer_ratio * float(direction)
                    motor_deltas.append(abs(float(motor_angle) - float(prev_motor)))

                # 同步时间尺度：保证最大轴不超过 max_rpm
                # rpm = (delta_deg / dt) / 6  => dt_eff >= delta_deg / (6*rpm_max)
                max_delta = max([d for d in motor_deltas if isinstance(d, (int, float))] + [0.0])
                dt_eff_target = max(float(dt), float(max_delta) / (6.0 * float(max_rpm)) if max_rpm > 0 else float(dt))
                # dt_eff 平滑：避免方向切换时 max_delta 跳变导致速度“低-高-平”
                try:
                    if self.control_mode == ControlMode.ATTITUDE:
                        a = float(self.params.get("attitude_joint_direct_dt_eff_lpf_alpha", self.params.get("joint_direct_dt_eff_lpf_alpha", 0.35)) or 0.35)
                    else:
                        a = float(self.params.get("joint_direct_dt_eff_lpf_alpha", 0.35) or 0.35)
                except Exception:
                    a = 0.35
                a = max(0.05, min(1.0, float(a)))
                if self._direct_dt_eff_prev is None or (not math.isfinite(float(self._direct_dt_eff_prev))):
                    dt_eff = float(dt_eff_target)
                else:
                    dt_eff = float(a) * float(dt_eff_target) + (1.0 - float(a)) * float(self._direct_dt_eff_prev)
                dt_eff = max(float(dt), float(dt_eff))
                self._direct_dt_eff_prev = float(dt_eff)

                for i, target_angle in enumerate(target_joints):
                    motor_id = i + 1
                    if motor_id in self.motors:
                        # 获取减速比和方向
                        reducer_ratio = self._get_motor_reducer_ratio(motor_id)
                        direction = self._get_motor_direction(motor_id)
                        
                        # 转换为电机角度
                        motor_angle = target_angle * reducer_ratio * direction

                        # 计算本轴需要的 RPM（同步到 dt_eff），并限制在 [min_rpm, max_rpm]
                        try:
                            delta_motor_deg = float(motor_deltas[i]) if i < len(motor_deltas) else 0.0
                        except Exception:
                            delta_motor_deg = 0.0

                        # 微小增量去抖：避免 IK 细碎抖动被 min_rpm 放大成“点点点”
                        try:
                            if self.control_mode == ControlMode.ATTITUDE:
                                # Mode2：默认不做“增量跳过”，避免出现“走一段-停一段”的段感
                                if int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                                    delta_deadband = float(self.params.get("attitude_mode2_joint_direct_deadband_deg", 0.0) or 0.0)
                                else:
                                    delta_deadband = float(self.params.get("attitude_joint_direct_deadband_deg", 0.03) or 0.03)
                            else:
                                delta_deadband = float(self.params.get("joint_direct_deadband_deg", 0.0) or 0.0)
                        except Exception:
                            delta_deadband = 0.03 if self.control_mode == ControlMode.ATTITUDE else 0.0
                        delta_deadband = float(max(0.0, min(1.0, delta_deadband)))
                        if float(delta_motor_deg) <= float(delta_deadband):
                            continue

                        raw_rpm = (delta_motor_deg / max(1e-6, dt_eff)) / 6.0
                        # 小步进时给一个很小的保底，减少"停一下再动一下"的粘滞感
                        try:
                            if self.control_mode == ControlMode.ATTITUDE:
                                if int(getattr(self, "_att_mode_variant", 1) or 1) == 2:
                                    min_rpm = float(self.params.get("attitude_mode2_joint_direct_min_rpm", 0.0) or 0.0)
                                else:
                                    min_rpm = float(self.params.get("attitude_joint_direct_min_rpm", self.params.get("joint_direct_min_rpm", 15.0)) or 6.0)
                            else:
                                min_rpm = float(self.params.get("joint_direct_min_rpm", 15.0) or 15.0)
                        except Exception:
                            min_rpm = 6.0 if self.control_mode == ControlMode.ATTITUDE else 15.0
                        min_rpm = max(0.0, min(80.0, min_rpm))
                        desired_rpm = float(max(min_rpm, min(float(max_rpm), float(raw_rpm))))
                        # RPM 平滑（姿态模式）：限制每帧变化率，避免“急刹/猛加速”
                        if self.control_mode == ControlMode.ATTITUDE:
                            try:
                                accel_rpm_s = float(self.params.get("attitude_joint_direct_rpm_accel", 2200.0) or 2200.0)
                            except Exception:
                                accel_rpm_s = 2200.0
                            accel_rpm_s = max(200.0, min(20000.0, float(accel_rpm_s)))
                            max_step = float(accel_rpm_s) * float(dt)
                            try:
                                last_r = float(self._direct_last_speed_rpm.get(int(motor_id), desired_rpm) or desired_rpm)
                            except Exception:
                                last_r = desired_rpm
                            lo = last_r - max_step
                            hi = last_r + max_step
                            desired_rpm = float(min(hi, max(lo, desired_rpm)))
                            try:
                                self._direct_last_speed_rpm[int(motor_id)] = float(desired_rpm)
                            except Exception:
                                pass
                        speed = int(round(float(desired_rpm)))
                        
                        # 构建直通限速位置命令
                        func_body = ZDTCommandBuilder.position_mode_direct(
                            position=motor_angle,
                            speed=speed,
                            is_absolute=True,
                            multi_sync=False
                        )
                        
                        # 构建单条命令
                        single_cmd = self._build_single_command_for_multi(motor_id, func_body)
                        commands.append(single_cmd)
                # 记录本次“指令关节角”，供下一帧计算 delta / dt_eff（避免反馈缓存阶梯造成“急刹-再提速”）
                try:
                    self._direct_last_cmd_joints = np.array(target_joints[:6], dtype=float).reshape(6).copy()
                except Exception:
                    self._direct_last_cmd_joints = None
            else:
                # 关节模式：使用梯形曲线模式（平滑加减速）
                # 姿态模式：独立速度/加减速参数
                if self.control_mode == ControlMode.ATTITUDE:
                    try:
                        acceleration = int(self.params.get('attitude_joint_acceleration', self.params.get('joint_acceleration', 100)) or 100)
                    except Exception:
                        acceleration = int(self.params.get('joint_acceleration', 100) or 100)
                    try:
                        deceleration = int(self.params.get('attitude_joint_deceleration', self.params.get('joint_deceleration', 100)) or 100)
                    except Exception:
                        deceleration = int(self.params.get('joint_deceleration', 100) or 100)
                else:
                    acceleration = int(self.params['joint_acceleration'])
                    deceleration = int(self.params['joint_deceleration'])
                
                for i, target_angle in enumerate(target_joints):
                    motor_id = i + 1
                    if motor_id in self.motors:
                        # 获取减速比和方向
                        reducer_ratio = self._get_motor_reducer_ratio(motor_id)
                        direction = self._get_motor_direction(motor_id)
                        
                        # 转换为电机角度
                        motor_angle = target_angle * reducer_ratio * direction
                        
                        # 构建梯形曲线命令
                        func_body = ZDTCommandBuilder.position_mode_trapezoid(
                            position=motor_angle,
                            max_speed=max_rpm,
                            acceleration=acceleration,
                            deceleration=deceleration,
                            is_absolute=True,
                            multi_sync=False
                        )
                        
                        # 构建单条命令
                        single_cmd = self._build_single_command_for_multi(motor_id, func_body)
                        commands.append(single_cmd)
            
            # 一次性发送所有电机命令（Y板同步）
            if commands:
                first_motor = list(self.motors.values())[0]
                sent = first_motor.multi_motor_command(
                    commands, 
                    expected_ack_motor_id=1, 
                    wait_ack=False, 
                    mode='control'
                )
                if sent is not False:
                    self._record_successful_command()
            
            # 更新MuJoCo仿真
            if self.mujoco_controller:
                self.mujoco_controller.set_joint_positions(target_joints)
            
            # 触发回调
            if self.on_position_changed:
                self.on_position_changed(target_joints, self.current_position)
                
        except Exception as e:
            self._log(f"❌ 发送电机命令失败: {e}")
    
    def _build_single_command_for_multi(self, motor_id: int, function_body: list) -> list:
        """构造单条多电机命令"""
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
            return ZDTCommandBuilder.build_single_command_bytes(motor_id, function_body)
        except Exception:
            return [motor_id] + function_body

    def _attitude_mode2_speed_follow_targets(self, target_joints: List[float], dt: float) -> None:
        """
        姿态模式2：速度跟随（把 IK 输出的关节目标转为各轴 rpm，下发 speed_mode）。
        目的：在 20Hz 受限链路下，尽量减少“每帧启停/加减速重启”的点感。
        """
        try:
            self._ensure_runtime_attrs()
        except Exception:
            pass
        if not self.motors or not getattr(self, "motor_config_manager", None):
            return
        try:
            from Embodied_SDK.Horizon_Core.Control_SDK.Control_Core import ZDTCommandBuilder
        except Exception:
            return

        # 参数（统一复用“姿态电机速度/加速度”等通用设置，避免 UI 参数膨胀）
        try:
            max_rpm = int(self.params.get("attitude_joint_max_speed", 200) or 200)
        except Exception:
            max_rpm = 200
        max_rpm = max(8, int(max_rpm))
        gain = 1.0
        try:
            rpm_min = float(self.params.get("attitude_joint_direct_min_rpm", self.params.get("joint_direct_min_rpm", 6.0)) or 6.0)
        except Exception:
            rpm_min = 6.0
        rpm_min = max(0.0, min(80.0, float(rpm_min)))
        try:
            accel = int(float(self.params.get("attitude_joint_direct_rpm_accel", 2200.0) or 2200.0))
        except Exception:
            accel = 2200
        accel = max(10, int(accel))
        try:
            lp_a = float(self.params.get("joint_speed_lp_alpha", self.params.get("cartesian_speed_lp_alpha", 0.35)) or 0.35)
        except Exception:
            lp_a = 0.35
        lp_a = max(0.0, min(1.0, float(lp_a)))
        deadband_deg = 0.02

        # dt 防呆
        try:
            dt = float(dt)
        except Exception:
            dt = 0.05
        dt = 0.05 if (not math.isfinite(dt) or dt <= 1e-4) else dt

        cmds = []
        for j in range(6):
            motor_id = j + 1
            if motor_id not in self.motors:
                continue
            try:
                rr = float(self._get_motor_reducer_ratio(motor_id))
                direction = int(self._get_motor_direction(motor_id))
            except Exception:
                rr = 1.0
                direction = 1
            try:
                err_out_deg = float(target_joints[j]) - float(self.current_joint_angles[j])
            except Exception:
                err_out_deg = 0.0

            if abs(float(err_out_deg)) < float(deadband_deg):
                rpm_need = 0.0
            else:
                err_motor_deg = float(err_out_deg) * float(rr) * float(direction)
                rpm_need = (err_motor_deg / max(1e-6, float(dt))) / 6.0
                rpm_need = float(np.clip(float(rpm_need) * float(gain), -float(max_rpm), float(max_rpm)))
                if float(rpm_min) > 0.0 and abs(float(rpm_need)) > 1e-6 and abs(float(rpm_need)) < float(rpm_min):
                    rpm_need = float(math.copysign(float(rpm_min), float(rpm_need)))

            prev = float(getattr(self, "_att2_last_speed_rpm", {}).get(motor_id, 0.0) or 0.0)
            rpm_cmd = (float(lp_a) * float(rpm_need) + (1.0 - float(lp_a)) * float(prev)) if float(lp_a) < 0.999 else float(rpm_need)
            rpm_cmd = float(np.clip(rpm_cmd, -float(max_rpm), float(max_rpm)))

            # 关键：限制每帧速度变化率（避免“猛刹/猛加速”导致的点感）
            try:
                max_step = float(accel) * float(dt)
                lo = float(prev) - float(max_step)
                hi = float(prev) + float(max_step)
                rpm_cmd = float(min(hi, max(lo, rpm_cmd)))
            except Exception:
                pass

            try:
                self._att2_last_speed_rpm[motor_id] = float(rpm_cmd)
            except Exception:
                pass

            body = ZDTCommandBuilder.speed_mode(speed=float(rpm_cmd), acceleration=int(accel), multi_sync=False)
            cmds.append(ZDTCommandBuilder.build_single_command_bytes(motor_id, body))

        if cmds:
            first_motor = list(self.motors.values())[0]
            first_motor.multi_motor_command(cmds, expected_ack_motor_id=1, wait_ack=False, timeout_ms=200, mode="control")
    
    def _check_joint_limits(self, joint_angles: List[float]) -> bool:
        """检查关节限位"""
        for i, angle in enumerate(joint_angles):
            min_angle, max_angle = self.joint_limits[i]
            if angle < min_angle or angle > max_angle:
                return False
        return True
    
    def _check_workspace(self, position: List[float]) -> bool:
        """检查工作空间"""
        # 检查半径
        radius = np.linalg.norm(position[:2])  # XY平面距离
        if radius < self.workspace_limits['min_radius'] or \
           radius > self.workspace_limits['max_radius']:
            return False
        
        # 检查Z轴
        if position[2] < self.workspace_limits['min_z'] or \
           position[2] > self.workspace_limits['max_z']:
            return False
        
        return True

    def _clamp_to_workspace(self, position: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        将 position clamp 到 workspace_limits 内（用于高倍率下保持连续运动）。

        Returns:
            (clamped_position, did_clamp)
        """
        try:
            p = np.array(position, dtype=float).copy()
        except Exception:
            return position, False

        did = False

        # clamp Z
        try:
            min_z = float(self.workspace_limits.get("min_z", -1e9))
            max_z = float(self.workspace_limits.get("max_z", 1e9))
            z0 = float(p[2])
            z1 = min(max(z0, min_z), max_z)
            if abs(z1 - z0) > 1e-9:
                p[2] = z1
                did = True
        except Exception:
            pass

        # clamp radius in XY
        try:
            min_r = float(self.workspace_limits.get("min_radius", 0.0))
            max_r = float(self.workspace_limits.get("max_radius", 1e9))
            xy = p[:2]
            r = float(np.linalg.norm(xy))
            if r < 1e-9:
                if min_r > 0.0:
                    p[0] = min_r
                    p[1] = 0.0
                    did = True
            else:
                if r < min_r:
                    p[:2] = xy * (min_r / r)
                    did = True
                elif r > max_r:
                    p[:2] = xy * (max_r / r)
                    did = True
        except Exception:
            pass

        return p, did
    
    def _get_current_speed_multiplier(self) -> float:
        """获取当前速度倍率"""
        index = self.params['current_speed_index']
        return self.params['speed_levels'][index]
    
    def sync_current_joint_angles(self):
        """同步当前关节角度。返回 True 表示已绑定电机都读到有效反馈。"""
        if not self.motors or not self.motor_config_manager:
            return False

        read_count = 0
        expected_count = 0
        try:
            for i in range(6):
                motor_id = i + 1
                if motor_id in self.motors:
                    expected_count += 1
                    motor = self.motors[motor_id]
                    try:
                        motor_angle = motor.read_parameters.get_position()

                        # 转换为输出端角度
                        reducer_ratio = self._get_motor_reducer_ratio(motor_id)
                        direction = self._get_motor_direction(motor_id)
                        output_angle = (motor_angle * direction) / reducer_ratio
                        if not math.isfinite(float(output_angle)):
                            continue
                    except Exception:
                        continue

                    self.current_joint_angles[i] = float(output_angle)
                    read_count += 1

            ok = expected_count > 0 and read_count >= expected_count
            if ok:
                self._joint_state_initialized = True

                # 更新末端位置
                if self.kinematics:
                    end_pose = self.kinematics.get_end_effector_pose(self.current_joint_angles)
                    self.current_position = end_pose['position']
                    self.current_orientation = end_pose['euler_angles']

                self._log(f"📍 当前关节角度: {[f'{a:.1f}°' for a in self.current_joint_angles]}")
            else:
                self._log(f"⚠️ 同步关节角度失败: 有效反馈 {read_count}/{expected_count}")
            return ok

        except Exception as e:
            self._log(f"⚠️ 同步关节角度失败: {e}")
            return False

    def _reset_joint_control_targets(self, anchor_to_current: bool = True) -> None:
        """把基础关节模式内部目标缓存重新锚定到当前关节角，避免沿用零位/旧目标。"""
        try:
            base = np.array(self.current_joint_angles, dtype=float).reshape(6)
        except Exception:
            base = np.zeros(6, dtype=float)
        if not np.all(np.isfinite(base)):
            base = np.zeros(6, dtype=float)

        try:
            self._joint_last_targets = base.tolist() if anchor_to_current else None
        except Exception:
            self._joint_last_targets = None
        try:
            self._direct_last_cmd_joints = base.copy() if anchor_to_current else None
        except Exception:
            self._direct_last_cmd_joints = None
        try:
            self._joint_scurve_pos = base.copy()
            self._joint_scurve_vel = np.zeros(6, dtype=float)
            self._joint_scurve_acc = np.zeros(6, dtype=float)
        except Exception:
            pass
        try:
            self._joint_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
        except Exception:
            pass
        try:
            self._direct_dt_eff_prev = None
            self._direct_last_speed_rpm = {i: 0.0 for i in range(1, 7)}
        except Exception:
            pass

    def _mark_joint_anchor_dirty(self) -> None:
        """外部动作改变关节后，下一次基础关节摇杆必须重新锚定真实反馈。"""
        try:
            self._joint_mode_anchor_dirty = True
        except Exception:
            pass

    def _anchor_joint_mode_to_feedback(self, force: bool = False) -> bool:
        """基础关节模式进入/首次输入时强制以真实反馈为目标起点。"""
        try:
            if (not force) and bool(getattr(self, "_joint_state_initialized", False)) and (not bool(getattr(self, "_joint_mode_anchor_dirty", True))):
                return True
        except Exception:
            pass

        ok = False
        try:
            ok = bool(self.sync_current_joint_angles())
        except Exception:
            ok = False
        if not ok:
            try:
                self._log("⚠️ 关节模式未获得真实关节反馈，已跳过本次下发，防止回零")
            except Exception:
                pass
            return False

        self._reset_joint_control_targets(anchor_to_current=True)
        self._joint_mode_anchor_dirty = False
        return True
    
    # === 用户操作方法 ===
    
    def _owner_for_control_mode(self) -> str:
        if self.control_mode == ControlMode.ATTITUDE:
            return "attitude_joint" if int(getattr(self, "_att_mode_variant", 1) or 1) == 2 else "attitude_tcp"
        if self.control_mode == ControlMode.JOINT:
            return "base_joint"
        return "base_cartesian"

    def _select_base_input_source(self, *, dpad_requested: bool, stick_requested: bool) -> Tuple[str, Optional[str]]:
        """Allow one output owner at a time and require neutral before handoff."""
        base_source = self._owner_for_control_mode()
        previous_source = str(getattr(self, "_active_output_source", "idle") or "idle")
        if dpad_requested and stick_requested:
            return "idle", "conflicting_dpad_and_stick_input"
        requested_source = "dpad" if dpad_requested else (base_source if stick_requested else "idle")
        if previous_source != "idle" and requested_source not in ("idle", previous_source):
            return "idle", f"output_source_handoff:{previous_source}->{requested_source}"
        return requested_source, None

    def _begin_control_transition(self, reason: str) -> None:
        self._ensure_runtime_attrs()
        self._output_command_lock.acquire()
        try:
            self._control_transition_lock.acquire()
            self._control_transition_active = True
            self._control_owner = "transition"
            self._active_output_source = "idle"
            self._safe_stop_all_outputs(f"transition:{reason}")
            self._reset_cartesian_path_state()
            self._mark_joint_anchor_dirty()
        finally:
            self._output_command_lock.release()

    def _finish_control_transition(self, reason: str, *, require_neutral: bool = True) -> None:
        try:
            self._control_owner = self._owner_for_control_mode()
            self._active_output_source = "idle"
            if require_neutral and bool(getattr(self, "running", False)):
                self._arm_neutral_recovery_guard()
            self._log(f"🔐 控制权切换完成: {reason} -> {self._control_owner}")
        finally:
            self._control_transition_active = False
            try:
                self._control_transition_lock.release()
            except RuntimeError:
                pass

    def _abort_control_transition(self, reason: str) -> None:
        self._control_owner = "blocked"
        self._active_output_source = "idle"
        self._control_transition_active = True
        self._arm_neutral_recovery_guard()
        self._log(f"⛔ 控制权切换失败，保持停机: {reason}")
        try:
            self._control_transition_lock.release()
        except RuntimeError:
            pass

    def get_control_ownership_status(self) -> Dict[str, Any]:
        self._ensure_runtime_attrs()
        return {
            "owner": str(self._control_owner),
            "active_output": str(self._active_output_source),
            "transition_active": bool(self._control_transition_active),
            "arm_index": int(getattr(self, "_arm_index_for_config", 1) or 1),
        }

    def toggle_control_mode(self) -> bool:
        """Stop the old output owner before switching base control modes."""
        old_mode = self.control_mode
        self._begin_control_transition("toggle_base_mode")
        try:
            new_mode = ControlMode.JOINT if old_mode == ControlMode.CARTESIAN else ControlMode.CARTESIAN
            if not self.sync_current_joint_angles():
                self.control_mode = old_mode
                self._abort_control_transition("toggle_base_mode")
                return False
            self.control_mode = new_mode
            if new_mode == ControlMode.JOINT:
                if not self._anchor_joint_mode_to_feedback(force=True):
                    self.control_mode = old_mode
                    self._abort_control_transition("toggle_base_mode")
                    return False
                self._reset_joint_control_targets(anchor_to_current=True)
            else:
                self._joint_scurve_pos = np.array(self.current_joint_angles, dtype=float)
                self._joint_scurve_vel = np.zeros(6, dtype=float)
                self._joint_scurve_acc = np.zeros(6, dtype=float)
            self._reset_cartesian_path_state()
            self._finish_control_transition("toggle_base_mode")
            self._log(f"🔄 切换到: {self.control_mode.value}")
            if self.on_mode_changed:
                self.on_mode_changed(self.control_mode)
            return True
        except Exception as exc:
            self.control_mode = old_mode
            self._abort_control_transition("toggle_base_mode")
            return False

    def rebind_arm(
        self,
        motors,
        motor_config_manager,
        kinematics,
        mujoco_controller=None,
        *,
        arm_index: int = 1,
    ) -> bool:
        target_arm = 2 if int(arm_index) == 2 else 1
        if (
            getattr(self, "motors", None) is motors
            and int(getattr(self, "_arm_index_for_config", 1) or 1) == target_arm
        ):
            return True
        running = bool(getattr(self, "running", False))
        reason = f"rebind_arm{target_arm}"
        if running:
            self._begin_control_transition(reason)
        success = False
        try:
            self.set_arm(
                motors,
                motor_config_manager,
                kinematics,
                mujoco_controller=mujoco_controller,
                arm_index=target_arm,
            )
            success = bool(self.sync_current_joint_angles())
            if not success:
                return False
            self._reset_joint_control_targets(anchor_to_current=True)
            self._mark_joint_anchor_dirty()
            return True
        except Exception:
            return False
        finally:
            if running:
                if success:
                    self._finish_control_transition(reason)
                else:
                    self._abort_control_transition(reason)
    
    def increase_speed(self):
        """增加速度"""
        current = self.params['current_speed_index']
        if current < len(self.params['speed_levels']) - 1:
            self.params['current_speed_index'] += 1
            mult = self._get_current_speed_multiplier()
            self._log(f"⚡ 速度: {mult:.2f}x")
            # 双臂姿态：两只臂共用同一套速度档
            try:
                if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                    self._arm2_controller.params['current_speed_index'] = int(self.params['current_speed_index'])
            except Exception:
                pass
    
    def decrease_speed(self):
        """降低速度"""
        current = self.params['current_speed_index']
        if current > 0:
            self.params['current_speed_index'] -= 1
            mult = self._get_current_speed_multiplier()
            self._log(f"🐌 速度: {mult:.2f}x")
            # 双臂姿态：两只臂共用同一套速度档
            try:
                if bool(getattr(self, "_dual_attitude_enabled", False)) and (self._arm2_controller is not None):
                    self._arm2_controller.params['current_speed_index'] = int(self.params['current_speed_index'])
            except Exception:
                pass
    
    def move_to_home(self):
        """回到原点"""
        self._log("🏠 回到原点...")
        home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self._move_to_joint_angles(home_joints)
        self.current_joint_angles = home_joints
        self._reset_joint_control_targets(anchor_to_current=True)
        self._mark_joint_anchor_dirty()
        
        # 更新末端位置和姿态（关键！）
        if self.kinematics:
            end_pose = self.kinematics.get_end_effector_pose(home_joints)
            self.current_position = end_pose['position']
            self.current_orientation = end_pose['euler_angles']
            self._log(f"📍 原点位置: X={self.current_position[0]:.1f}, Y={self.current_position[1]:.1f}, Z={self.current_position[2]:.1f}")
    
    def home_to_hardware_zero(self):
        """
        触发所有已连接电机回到驱动器保存的硬件零位（回零模式4：坐标原点）。
        
        说明：
        - 使用的是电机内部通过 set_zero_position 保存的零点参数
        - 行为与数字孪生/示教器等界面中的“回零位(坐标原点)”保持一致
        """
        if not self.motors:
            self._log("⚠️ 未检测到已连接的电机，无法执行硬件回零")
            return

        # 回零期间暂停控制循环，防止回零命令与摇杆控制命令互相抢占导致“弹回旧位置”
        prev_paused = bool(self.paused)
        self.paused = True
        try:
            self._joint_speed_soft_stop()
            self._dpad_soft_stop_j5j6()
            self._cartesian_speed_soft_stop()
            self._attitude_mode2_speed_soft_stop()
        except Exception:
            pass

        # 对外只处理机械臂 1~6，不包含夹爪内部电机（7号）
        try:
            arm_motors = {int(mid): m for mid, m in self.motors.items() if int(mid) != 7}
        except Exception:
            arm_motors = dict(self.motors)

        self._log("🏠 触发硬件回零（mode=4：坐标原点）...")
        success = 0
        for motor_id, motor in arm_motors.items():
            try:
                motor.control_actions.trigger_homing(homing_mode=4, multi_sync=False)
                success += 1
            except Exception as e:
                self._log(f"❌ 电机{motor_id} 硬件回零触发失败: {e}")
        
        if success == 0:
            self._log("❌ 未能成功向任何电机发送硬件回零命令")
            self.paused = prev_paused
            return

        self._log(f"✅ 已向 {success} 个电机发送硬件回零命令（mode=4），等待回零完成...")

        # 同步等待各电机回零完成（使用驱动返回状态，而不是固定延时）
        for motor_id, motor in arm_motors.items():
            try:
                if hasattr(motor, "homing_commands"):
                    # 兼容不同实现的签名：部分版本不支持 check_interval
                    try:
                        ok = motor.homing_commands.wait_for_homing_complete(timeout=30.0, check_interval=0.5)
                    except TypeError:
                        ok = motor.homing_commands.wait_for_homing_complete(timeout=30.0)
                    if ok:
                        self._log(f"✅ 电机{motor_id} 回零完成")
                    else:
                        self._log(f"⚠️ 电机{motor_id} 回零在超时时间内未完成")
                elif hasattr(motor, "wait_for_homing"):
                    ok = motor.wait_for_homing(timeout=30.0, interval=0.5)
                    if ok:
                        self._log(f"✅ 电机{motor_id} 回零完成")
                    else:
                        self._log(f"⚠️ 电机{motor_id} 回零在超时时间内未完成")
                elif hasattr(motor, "wait_for_homing_complete"):
                    ok = motor.wait_for_homing_complete(timeout=30.0)
                    if ok:
                        self._log(f"✅ 电机{motor_id} 回零完成")
                    else:
                        self._log(f"⚠️ 电机{motor_id} 回零在超时时间内未完成")
                else:
                    self._log(f"⚠️ 电机{motor_id} 不支持 homing_commands，跳过等待")
            except Exception as e:
                self._log(f"⚠️ 等待电机{motor_id} 回零完成失败: {e}")

        # 回零完成后立即从电机读取实际位置，同步内部关节角度缓存
        try:
            # 先同步一次（可用于校验/诊断）
            self.sync_current_joint_angles()
            # 对外表现：回零到坐标原点后，Joy-Con 侧角度以 0 作为新的参考系
            home_joints = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.current_joint_angles = home_joints
            if self.kinematics:
                end_pose = self.kinematics.get_end_effector_pose(home_joints)
                self.current_position = end_pose['position']
                self.current_orientation = end_pose['euler_angles']
            self._reset_joint_control_targets(anchor_to_current=True)
            self._mark_joint_anchor_dirty()
            self._log("📍 硬件回零完成，当前关节角度已同步（已归零）")
        except Exception as e:
            self._log(f"⚠️ 回零后同步关节角度失败: {e}")
        finally:
            try:
                self._joint_speed_soft_stop()
                self._dpad_soft_stop_j5j6()
                self._cartesian_speed_soft_stop()
                self._attitude_mode2_speed_soft_stop()
            except Exception:
                pass
            try:
                self._control_start_guard_active = bool(getattr(self, "running", False))
                self._control_start_guard_neutral_since = None
                self._startup_stick_sample = None
                self._control_start_guard_last_log = 0.0
                if self._control_start_guard_active:
                    self._log("🛡️ 回零完成，等待手柄读数稳定并重新校准中位后再恢复控制")
            except Exception:
                pass
            # 恢复暂停状态
            self.paused = prev_paused
    
    def open_gripper(self):
        """打开夹爪"""
        self.params['gripper_open'] = True
        
        # 如果有夹爪控制器，执行实际的夹爪打开操作
        if self.claw_controller and self.claw_controller.is_connected():
            try:
                # 当前版本：夹爪直接使用硬件默认配置张开。
                self.claw_controller.open()
                self._log("✋ 夹爪已打开")
            except Exception as e:
                self._log(f"❌ 夹爪打开失败: {e}")
        else:
            self._log("✋ 夹爪打开（未连接夹爪控制器）")
    
    def close_gripper(self):
        """关闭夹爪"""
        self.params['gripper_open'] = False
        
        # 如果有夹爪控制器，执行实际的夹爪关闭操作
        if self.claw_controller and self.claw_controller.is_connected():
            try:
                # 当前版本：夹爪直接使用硬件默认配置闭合（兼容 clamp/close）。
                if hasattr(self.claw_controller, "clamp"):
                    self.claw_controller.clamp()
                else:
                    self.claw_controller.close()
                self._log("✊ 夹爪已关闭")
            except Exception as e:
                self._log(f"❌ 夹爪关闭失败: {e}")
        else:
            self._log("✊ 夹爪关闭（未连接夹爪控制器）")
    
    def save_current_position(self):
        """保存当前位置到手眼标定配置"""
        try:
            import yaml
            import os
            from Embodied_SDK.Horizon_Core.core.config_manager import resolve_config_dir
            
            # 获取当前关节角度（规范化）：优先读取电机真实位置（避免 current_joint_angles 与真实机械臂不同步）
            current_normalized_angles = []
            for i in range(6):
                motor_id = i + 1
                v = None
                try:
                    if self.motors and self.motor_config_manager and motor_id in self.motors:
                        motor = self.motors[motor_id]
                        mot = motor.read_parameters.get_position()
                        rr = float(self._get_motor_reducer_ratio(motor_id) or 1.0)
                        rr = max(0.1, rr)
                        direction = float(self._get_motor_direction(motor_id) or 1.0)
                        v = (float(mot) * float(direction)) / float(rr)
                except Exception:
                    v = None
                if v is None:
                    try:
                        v = float(self.current_joint_angles[i])
                    except Exception:
                        v = 0.0
                try:
                    v = float(self.kinematics.normalize_angle(float(v)))
                except Exception:
                    pass
                current_normalized_angles.append(float(round(float(v), 1)))
            
            # 构建配置文件路径（确保与手眼标定读取同一份文件）
            config_path = os.path.join(resolve_config_dir(prefer_project_when_not_frozen=True), "hand_eye_calibration_poses.yaml")
            
            # 读取现有配置
            poses_data = {
                'description': '手眼标定预设位置配置',
                'notes': '关节角度单位为度制，范围建议在±120度内',
                'pose_count': 0,
                'poses': []
            }
            
            if os.path.exists(config_path):
                try:
                    with open(config_path, 'r', encoding='utf-8') as f:
                        poses_data = yaml.safe_load(f) or poses_data
                except Exception as e:
                    self._log(f"读取现有配置失败: {e}")
            
            # 生成自动位置名称
            pose_count = len(poses_data.get('poses', []))
            pose_name = f"pose_{pose_count + 1}"
            
            # 添加新位置
            new_pose = {
                'name': pose_name,
                'joint_angles': current_normalized_angles
            }
            poses_data['poses'].append(new_pose)
            poses_data['pose_count'] = len(poses_data['poses'])
            
            # 保存到文件
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            
            # 🔍 调试：打印保存前的文件路径和数据量
            self._log(f"🔍 准备写入文件: {config_path}")
            self._log(f"🔍 待写入数据: {len(poses_data.get('poses', []))} 个位置")
            
            with open(config_path, 'w', encoding='utf-8') as f:
                yaml.dump(poses_data, f, default_flow_style=False, allow_unicode=True, indent=2)
            
            # 🔍 验证写入后的文件
            if os.path.exists(config_path):
                file_size = os.path.getsize(config_path)
                self._log(f"✅ 文件已写入，大小: {file_size} 字节")
                # 立即读回验证
                try:
                    with open(config_path, 'r', encoding='utf-8') as f:
                        verify_data = yaml.safe_load(f)
                        actual_count = len(verify_data.get('poses', []))
                        self._log(f"✅ 验证读取: 文件中有 {actual_count} 个位置")
                        if actual_count != len(poses_data.get('poses', [])):
                            self._log(f"⚠️ 警告：写入的数量({len(poses_data.get('poses', []))})与读取的数量({actual_count})不一致！")
                except Exception as e:
                    self._log(f"⚠️ 验证读取失败: {e}")
            else:
                self._log(f"❌ 文件写入失败：文件不存在")
            
            self._log(f"💾 位置已保存: {pose_name}")
            self._log(f"   关节角度: {[f'J{i+1}={a:.1f}°' for i, a in enumerate(current_normalized_angles)]}")
            self._log(f"   总位置数: {poses_data['pose_count']}")
            
        except Exception as e:
            self._log(f"❌ 保存位置失败: {e}")
    
    
    def get_status(self) -> dict:
        """获取控制器状态"""
        feedback = self.get_feedback_snapshot()
        use_feedback = bool(feedback.get("complete", False))
        feedback_position = (
            _normalize_feedback_pose_vector(feedback.get("position"))
            if use_feedback
            else None
        )
        feedback_orientation = (
            _normalize_feedback_pose_vector(feedback.get("orientation"))
            if use_feedback
            else None
        )
        current_position = _normalize_feedback_pose_vector(self.current_position)
        current_orientation = _normalize_feedback_pose_vector(self.current_orientation)
        st = {
            'control_mode': self.control_mode.value,
            'running': self.running,
            'paused': self.paused,
            'emergency_stopped': self.emergency_stopped,
            'speed_multiplier': self._get_current_speed_multiplier(),
            'gripper_open': self.params['gripper_open'],
            'current_joints': list(feedback["joints"]) if use_feedback else self.current_joint_angles.copy(),
            'current_position': np.asarray(
                feedback_position if feedback_position is not None else (current_position or []),
                dtype=float,
            ),
            'current_orientation': np.asarray(
                feedback_orientation if feedback_orientation is not None else (current_orientation or []),
                dtype=float,
            ),
            'feedback': feedback,
            'control_ownership': self.get_control_ownership_status(),
        }
        return st
    
    def _log(self, message: str):
        """输出日志"""
        print(f"[JoyConArm] {message}")
        try:
            cb = getattr(self, "on_status_message", None)
        except Exception:
            cb = None
        if cb:
            try:
                cb(message)
            except Exception:
                pass
