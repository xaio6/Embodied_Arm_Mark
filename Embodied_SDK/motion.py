#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运动控制 SDK 封装
================

提供关节运动、末端运动和预设动作等无界面控制接口，可用于 Python 脚本、
Web 服务和 ROS2 节点。关节角使用减速器输出端角度，单位为度。
"""

from __future__ import annotations

from typing import Dict, Any, List, Optional
import logging
import math

from .Horizon_Core import gateway as horizon_gateway

from .Horizon_Core.core.embodied_core.internal_motion_executor import (
    dispatch_claw_action,
    dispatch_joint_move,
    dispatch_preset_action,
)
from .Horizon_Core.core.arm_core.kinematics_factory import create_configured_kinematics

def _load_motor_config():
    """从 motor_config.json 加载电机配置（仅保留 Mark）。"""
    import os
    import json
    import sys
    
    # 默认配置
    config = {
        "motor_reducer_ratios": {
            # 默认减速比
            "1": 50.0, "2": 50.0, "3": 50.0, "4": 30.0, "5": 30.0, "6": 30.0
        },
        "motor_directions": {
            # 默认方向
            "1": -1, "2": 1, "3": 1, "4": -1, "5": -1, "6": 1
        }
    }
    
    try:
        # 源码运行：强制用项目内 ./config；打包运行：用外置可写配置目录
        if not getattr(sys, "frozen", False):
            current_dir = os.path.dirname(os.path.abspath(__file__))
            config_dir = os.path.join(os.path.dirname(current_dir), "config")
        else:
            config_dir = os.environ.get("HORIZONARM_CONFIG_DIR", "").strip()
            if not config_dir:
                data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
                if data_root:
                    cand = os.path.join(data_root, "config")
                    if os.path.isdir(cand):
                        config_dir = cand
            if not config_dir:
                current_dir = os.path.dirname(os.path.abspath(__file__))
                config_dir = os.path.join(os.path.dirname(current_dir), "config")

        def _safe_read(p: str) -> dict:
            try:
                if not os.path.exists(p):
                    return {}
                with open(p, "r", encoding="utf-8") as f:
                    return json.load(f) or {}
            except Exception:
                return {}

        config_path = os.path.join(config_dir, "motor_config.json")
        loaded = _safe_read(config_path)
        if loaded:
            if "motor_reducer_ratios" in loaded:
                config["motor_reducer_ratios"].update(loaded["motor_reducer_ratios"])
            if "motor_directions" in loaded:
                config["motor_directions"].update(loaded["motor_directions"])
    except Exception as e:
        print(f" ⚠️ [MotionSDK] 加载电机配置失败，使用默认值: {e}")
        
    return config

def create_motor_controller(*args, **kwargs) -> Any:
    """
    创建电机控制器实例（ZDTMotorController）。
    
    这是获取底层电机控制对象的推荐方式，内部会通过统一网关完成核心初始化与适配。
    """
    return horizon_gateway.create_motor_controller(*args, **kwargs)

def get_function_codes() -> Any:
    """
    获取底层功能码常量类 (FunctionCodes)。
    
    Returns:
        FunctionCodes 类，包含各类控制指令的功能码常量
    """
    Control_Core = horizon_gateway.get_control_core()
    return Control_Core.constants.FunctionCodes

def setup_logging(level=logging.INFO):
    """
    设置日志配置
    
    Args:
        level: 日志级别
    """
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def close_all_shared_interfaces():
    """关闭所有共享的 CAN 接口连接"""
    Control_Core = horizon_gateway.get_control_core()
    Control_Core.ZDTMotorController.close_all_shared_interfaces()

def get_shared_interface_info():
    """获取共享接口信息"""
    Control_Core = horizon_gateway.get_control_core()
    return Control_Core.ZDTMotorController.get_shared_interface_info()

class MotionSDK:
    """
    机械臂基础运动控制 SDK：
    - 与 GUI 解耦，仅依赖底层驱动和 `embodied_internal` 运行态；
    - 主要面向：Web 后端、ROS2 节点、独立 Python 脚本等。
    """

    def __init__(self) -> None:
        # 缓存底层命令构建器类
        self._command_builder_cls = None

    # ------------------------------------------------------------------
    # 电机 & 运动参数绑定
    # ------------------------------------------------------------------

    def bind_motors(
        self,
        motors: Dict[int, Any],
        *,
        use_motor_config: bool = True,
        reducer_ratios: Optional[Dict[int, float]] = None,
        directions: Optional[Dict[int, int]] = None,
    ) -> None:
        """
        绑定真实机械臂电机实例。
        
        与 VisualGraspSDK 的 bind_motors 行为一致，最终都调用
        `embodied_internal._set_real_motors`。
        """
        if use_motor_config:
            config = _load_motor_config()
            all_ratios = {int(k): v for k, v in config["motor_reducer_ratios"].items()}
            all_dirs = {int(k): v for k, v in config["motor_directions"].items()}
            rr = {mid: all_ratios.get(mid, 16.0) for mid in motors.keys()}
            dd = {mid: all_dirs.get(mid, 1) for mid in motors.keys()}
        else:
            rr = reducer_ratios or {}
            dd = directions or {}

        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_real_motors(motors, rr, dd)

    def unbind_motors(self) -> None:
        """
        解绑 / 清空真实机械臂电机绑定。

        本质上是调用 `embodied_internal._set_real_motors(None, None, None)`，
        用于在停止系统或断开机械臂时清理全局状态。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_real_motors(None, None, None)

    def set_motion_params(
        self,
        max_speed: int = 80,
        acceleration: int = 40,
        deceleration: int = 40,
    ) -> None:
        """
        设置真实机械臂的全局运动参数。
        
        对应 `embodied_internal._set_motion_params`，会影响 SDK 的底层关节下发行为。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_motion_params(
            max_speed=max_speed,
            acceleration=acceleration,
            deceleration=deceleration,
        )

    def get_motion_params(self) -> Dict[str, Any]:
        """
        获取当前全局运动参数（直接转发 embodied_internal._get_motion_params）。
        
        Returns:
            dict: {"max_speed": int, "acceleration": int, "deceleration": int}
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        return embodied_internal._get_motion_params()

    def get_joint_angles(self) -> List[float]:
        """读取当前六轴关节输出角，单位为度。

        返回值已经按当前 ``motor_config.json`` 的减速比和方向完成换算，
        可直接作为 ``move_joints`` 的关节角基准。不要把电机端
        ``get_position()`` 的返回值直接传给关节运动接口。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        values = embodied_internal._get_current_joint_angles_output()
        if not isinstance(values, (list, tuple)) or len(values) != 6:
            raise RuntimeError("无法读取完整的六轴关节输出角")
        result = [float(value) for value in values]
        if not all(math.isfinite(value) for value in result):
            raise RuntimeError("关节输出角包含非有限数值")
        return result

    @staticmethod
    def _validate_joint_targets(joint_angles: List[float]) -> List[float]:
        if not isinstance(joint_angles, (list, tuple)) or len(joint_angles) != 6:
            raise ValueError("joint_angles 必须包含 6 个关节输出角")
        targets = [float(value) for value in joint_angles]
        if not all(math.isfinite(value) for value in targets):
            raise ValueError("joint_angles 不能包含 NaN 或无穷值")

        limits = list(getattr(create_configured_kinematics(), "joint_limits", ()) or ())
        if len(limits) != 6:
            raise RuntimeError("当前机械臂配置未提供完整的六轴关节限位")
        violations = []
        for index, (target, limit) in enumerate(zip(targets, limits), start=1):
            lower, upper = float(limit[0]), float(limit[1])
            if target < lower or target > upper:
                violations.append(f"J{index}={target:.3f}° 不在 [{lower:.3f}°, {upper:.3f}°]")
        if violations:
            raise ValueError("关节目标超过安全限位: " + "; ".join(violations))
        return targets

    # ------------------------------------------------------------------
    # 摄像头 / 视觉相关辅助接口
    # ------------------------------------------------------------------

    def set_camera_id(self, camera_id: int) -> None:
        """
        设置用于具身智能 / 视觉抓取的摄像头 ID。

        对应 `embodied_internal._set_camera_id`。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_camera_id(camera_id)

    def set_current_camera_frame(self, frame: Any) -> None:
        """
        将当前摄像头画面传递给底层具身智能模块使用。

        Args:
            frame: OpenCV 读取的图像帧（numpy.ndarray），此处按 Any 透传。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_current_camera_frame(frame)

    def set_current_depth_frame(self, depth_frame: Any) -> None:
        """
        将当前深度图传递给底层具身智能模块使用。

        Args:
            depth_frame: 深度图（通常为 numpy.ndarray），无数据可传 None。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_current_depth_frame(depth_frame)

    def set_current_camera_observation(
        self,
        *,
        frame: Any = None,
        depth_frame: Any = None,
        intrinsics: Any = None,
        source: Optional[str] = None,
        timestamp: Any = None,
    ) -> None:
        """
        一次性更新当前相机观测（RGB / Depth / 内参 / 来源 / 时间戳）。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_current_camera_observation(
            frame=frame,
            depth_frame=depth_frame,
            intrinsics=intrinsics,
            source=source,
            timestamp=timestamp,
        )

    def get_current_camera_observation(self) -> Dict[str, Any]:
        """
        获取当前缓存的相机观测（RGB / Depth / 内参 / 来源 / 时间戳）。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        return embodied_internal._get_current_camera_observation()

    # ------------------------------------------------------------------
    # 抓取参数（姿态 / TCP / 深度）封装
    # ------------------------------------------------------------------

    def get_grasp_params(self) -> Dict[str, Any]:
        """
        获取当前全局抓取参数（直接转发 embodied_internal._get_grasp_params）。

        Returns:
            dict: 包含 yaw/pitch/roll、tcp_offset_x/y/z、grasp_depth 等字段。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        return embodied_internal._get_grasp_params()

    def set_grasp_params(
        self,
        *,
        yaw: Optional[float] = None,
        pitch: Optional[float] = None,
        roll: Optional[float] = None,
        use_dynamic_pose: Optional[bool] = None,
        tcp_offset_x: Optional[float] = None,
        tcp_offset_y: Optional[float] = None,
        tcp_offset_z: Optional[float] = None,
        grasp_mode: Optional[str] = None,
        grasp_depth: Optional[float] = None,
        visual_profile: Optional[str] = None,
        visual_camera_mode: Optional[str] = None,
        calibration_profile: Optional[str] = None,
        depth_camera_provider: Optional[str] = None,
        depth_camera_rgb_index: Optional[int] = None,
        depth_sampling: Optional[str] = None,
        depth_invalid_fallback: Optional[str] = None,
    ) -> None:
        """
        设置视觉抓取相关的全局参数（姿态、TCP 偏移、抓取深度等）。

        所有参数都是可选的，未传入的字段保持原值。
        """
        kwargs: Dict[str, Any] = {}
        if yaw is not None:
            kwargs["yaw"] = yaw
        if pitch is not None:
            kwargs["pitch"] = pitch
        if roll is not None:
            kwargs["roll"] = roll
        if use_dynamic_pose is not None:
            kwargs["use_dynamic_pose"] = use_dynamic_pose
        if tcp_offset_x is not None:
            kwargs["tcp_offset_x"] = tcp_offset_x
        if tcp_offset_y is not None:
            kwargs["tcp_offset_y"] = tcp_offset_y
        if tcp_offset_z is not None:
            kwargs["tcp_offset_z"] = tcp_offset_z
        if grasp_mode is not None:
            kwargs["grasp_mode"] = grasp_mode
        if grasp_depth is not None:
            kwargs["grasp_depth"] = grasp_depth
        if visual_profile is not None:
            kwargs["visual_profile"] = visual_profile
        if visual_camera_mode is not None:
            kwargs["visual_camera_mode"] = visual_camera_mode
        if calibration_profile is not None:
            kwargs["calibration_profile"] = calibration_profile
        if depth_camera_provider is not None:
            kwargs["depth_camera_provider"] = depth_camera_provider
        if depth_camera_rgb_index is not None:
            kwargs["depth_camera_rgb_index"] = depth_camera_rgb_index
        if depth_sampling is not None:
            kwargs["depth_sampling"] = depth_sampling
        if depth_invalid_fallback is not None:
            kwargs["depth_invalid_fallback"] = depth_invalid_fallback

        if kwargs:
            embodied_internal = horizon_gateway.get_embodied_internal_module()
            embodied_internal._set_grasp_params(**kwargs)

    # ------------------------------------------------------------------
    # 关节空间运动
    # ------------------------------------------------------------------

    def move_joints(self, joint_angles: List[float], duration: Optional[float] = None) -> bool:
        """
        关节空间绝对运动。

        注意：
        - 这是 SDK 对外推荐的关节控制入口；
        - 下发前会检查目标数量、数值有效性和当前机械臂配置中的关节限位。
        
        Args:
            joint_angles: 6 轴目标角度，单位度 [J1..J6]
            duration: 期望运动时间（秒），None 则由底层自动计算
        """
        targets = self._validate_joint_targets(joint_angles)
        return bool(dispatch_joint_move(targets, duration))

    def move_joints_servo(
        self,
        joint_angles: List[float],
        duration: Optional[float] = None,
        *,
        realtime_follow: bool = False,
    ) -> bool:
        """平面视觉伺服：只下发最新目标，不阻塞等待到位。

        ``realtime_follow`` 是 Web 闭环抓取使用的显式语义标记。当前底层
        伺服入口本身始终采用“不等待到位”的最新目标策略，因此该标记不再
        改变协议参数，但必须由主 SDK 接收，保证源码和打包运行时接口一致。
        """
        targets = self._validate_joint_targets(joint_angles)
        servo_duration = 0.06 if duration is None else float(duration)
        return bool(dispatch_joint_move(targets, servo_duration, wait_for_completion=False))

    # ------------------------------------------------------------------
    # 笛卡尔空间运动
    # ------------------------------------------------------------------

    def move_cartesian(
        self,
        position: List[float],
        orientation: Optional[List[float]] = None,
        duration: Optional[float] = None,
    ) -> bool:
        """
        末端笛卡尔空间运动。

        实际链路：
        - `RobotKinematics` 执行 IK 求解；
        - `embodied_internal` 负责选解和关节限位过滤；
        - 最终由 SDK 直接走底层关节下发，不经过 `c_a_j` 二次包裹。
        
        Args:
            position: [x, y, z] 末端目标位置（mm）
            orientation: [yaw, pitch, roll] 末端目标姿态（deg），None 则保持当前姿态
            duration: 期望运动时间（秒），None 则由底层自动计算
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()

        # 1) 处理 orientation=None：保持当前姿态
        try:
            if orientation is None:
                pose = embodied_internal._get_current_arm_pose()
                if isinstance(pose, list) and len(pose) >= 6:
                    orientation = [float(pose[3]), float(pose[4]), float(pose[5])]
                else:
                    orientation = [0.0, 0.0, 180.0]
        except Exception:
            if orientation is None:
                orientation = [0.0, 0.0, 180.0]

        # 2) IK 求解（带关节限位）
        try:
            import numpy as np

            kin = create_configured_kinematics()

            T = embodied_internal._build_target_transform(list(position), list(orientation))
            sols = kin.inverse_kinematics(T, return_all=True)
            if not sols:
                return False

            ref = None
            try:
                if hasattr(embodied_internal, "_get_current_joint_angles_output"):
                    ref = embodied_internal._get_current_joint_angles_output()
            except Exception:
                ref = None

            target_joints = None
            if isinstance(sols, list):
                target_joints = embodied_internal.select_best_solution(sols, reference_angles=ref)
            elif isinstance(sols, np.ndarray):
                try:
                    ok, normalized, _ = embodied_internal._check_and_normalize_joint_angles(
                        sols.tolist(), reference_angles=ref, margin_deg=0.0, strict=True
                    )
                    if ok:
                        target_joints = normalized
                except Exception:
                    target_joints = sols.tolist()

            if not target_joints:
                return False

            return bool(dispatch_joint_move(target_joints, duration))
        except Exception as e:
            print(f" ⚠️ [MotionSDK] move_cartesian 失败: {type(e).__name__}: {e}")
            return False

    # ------------------------------------------------------------------
    # 预设动作
    # ------------------------------------------------------------------

    def execute_preset_action(self, name: str, speed: str = "normal") -> bool:
        """
        执行预设动作。

        说明：
        - 预设动作属于 SDK 对外能力，但执行时仍直接走底层关节下发；
        - 不再通过具身内部 `e_p_a -> c_a_j` 链路二次转发。
        
        Args:
            name: 动作名称（JSON 中的 key）
            speed: "slow" / "normal" / "fast"
        """
        return bool(dispatch_preset_action(name, speed))

    # ------------------------------------------------------------------
    # 夹爪控制（SDK 对外直接下发）
    # ------------------------------------------------------------------

    def control_claw(self, action: int) -> bool:
        """
        控制夹爪抓取动作。

        说明：
        - 这是 SDK 对外推荐的夹爪入口；
        - 直接操作底层夹爪控制器，不经过具身内部 `c_c_g` 再转发。

        - action=1: 张开
        - action=0: 闭合
        """
        return bool(dispatch_claw_action(action))

    # ------------------------------------------------------------------
    # 夹爪参数 / 控制器绑定（保持与 GUI 相同能力）
    # ------------------------------------------------------------------

    def bind_claw_controller(self, controller: Any) -> None:
        """
        绑定夹爪控制器实例。
        
        一般在完成串口连接后调用，例如::
        
            motion.bind_claw_controller(claw_controller)
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal._set_claw_controller(controller)

    def set_claw_params(self, **_ignored: Any) -> None:
        """已废弃的兼容入口；夹爪不接受上位机参数配置。"""
        return

    def get_claw_params(self) -> Dict[str, Any]:
        """
        获取当前夹爪参数。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        return embodied_internal._get_claw_params()

    # ------------------------------------------------------------------
    # 低层命令构建器（供示教器 / 轨迹 / 多电机 Y42 命令复用）
    # ------------------------------------------------------------------

    def get_command_builder(self):
        """
        获取底层 `ZDTCommandBuilder` 类，用于构建 Y42 多电机命令等低层功能体。

        说明：
        - 仅作为 GUI / 高级工具模块的兼容接口；
        - 外部脚本 / ROS 等推荐优先使用 move_joints / move_cartesian 等高层 API；
        - 具体实现细节仍通过 `Horizon_Core.gateway.get_control_core()` 间接访问。
        """
        if getattr(self, "_command_builder_cls", None) is None:
            Control_Core = horizon_gateway.get_control_core()
            # ZDTCommandBuilder 为底层提供的命令构建工具类（含 position_mode_* / build_single_command_bytes 等）
            self._command_builder_cls = Control_Core.ZDTCommandBuilder  # type: ignore[attr-defined]
        return self._command_builder_cls
