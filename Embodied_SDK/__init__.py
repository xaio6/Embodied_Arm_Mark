#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embodied_SDK
============

面向网页 / ROS2 / 脚本调用的高层具身智能机械臂 SDK。

设计目标：
- **统一入口**：将项目中已有的视觉抓取、具身智能决策、IO 作业等高级能力，以纯 Python 接口方式暴露出来；
- **与 GUI 解耦**：SDK 不依赖 PyQt5 界面，可在 Ubuntu + ROS2、后端 Web 服务等环境中直接调用；
- **可渐进扩展**：当前优先封装视觉抓取相关能力，后续可以逐步把示教器、数字孪生、IO 作业等模块迁移进来。

当前已提供的模块：
- `visual_grasp.VisualGraspSDK`：基于现有标定 / 像素坐标转换的基础视觉抓取（点/框中心）高层封装；
- `visual_grasp.FollowGraspSDK`：基于 YOLOv8 + CSRT/跟踪器的连续视觉伺服/跟随抓取高层封装；
- `motion.MotionSDK`：基于底层电机下发、`RobotKinematics` IK选解等的机械臂基础运动控制封装；
- `embodied.EmbodiedSDK`：基于 `HierarchicalDecisionSystem` 的具身智能高层封装（自然语言任务 -> 动作序列）；
- `joycon.JoyconSDK`：基于 `JoyConArmController` 的手柄控制封装；
- `io.IOSDK`：基于 `ESP32IOController` 的 IO / 外设控制封装；
- `digital_twin.DigitalTwinSDK`：基于 MuJoCo 的数字孪生运动控制封装（仿真端）；
- `horizon_sdk.HorizonArmSDK`：顶层聚合 SDK，一次性绑定电机/相机，对外统一暴露各类功能入口（vision/follow/motion/embodied/joycon/io/digital_twin/...）。

建议从 `HorizonArmSDK` 开始使用；只需要单项能力时，也可以直接导入对应子 SDK。
- `io`：IO 作业与外部设备交互封装
"""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "VisualGraspSDK": ("Embodied_SDK.visual_grasp", "VisualGraspSDK"),
    "FollowGraspSDK": ("Embodied_SDK.visual_grasp", "FollowGraspSDK"),
    "resolve_planar_follow_target": ("Embodied_SDK.follow_servo", "resolve_planar_follow_target"),
    "select_follow_solution_with_limit_tolerance": ("Embodied_SDK.follow_servo", "select_follow_solution_with_limit_tolerance"),
    "smooth_follow_joint_target": ("Embodied_SDK.follow_servo", "smooth_follow_joint_target"),
    "MotionSDK": ("Embodied_SDK.motion", "MotionSDK"),
    "EmbodiedSDK": ("Embodied_SDK.embodied", "EmbodiedSDK"),
    "JoyconSDK": ("Embodied_SDK.joycon", "JoyconSDK"),
    "IOSDK": ("Embodied_SDK.io", "IOSDK"),
    "DigitalTwinSDK": ("Embodied_SDK.digital_twin", "DigitalTwinSDK"),
    "HorizonArmSDK": ("Embodied_SDK.horizon_sdk", "HorizonArmSDK"),
    "AISDK": ("Embodied_SDK.ai", "AISDK"),
    "DepthEstimationSDK": ("Embodied_SDK.ai", "DepthEstimationSDK"),
    "ZDTGripperSDK": ("Embodied_SDK.gripper_sdk", "ZDTGripperSDK"),
    "create_motor_controller": ("Embodied_SDK.motion", "create_motor_controller"),
    "setup_logging": ("Embodied_SDK.motion", "setup_logging"),
    "close_all_shared_interfaces": ("Embodied_SDK.motion", "close_all_shared_interfaces"),
    "get_shared_interface_info": ("Embodied_SDK.motion", "get_shared_interface_info"),
    "get_function_codes": ("Embodied_SDK.motion", "get_function_codes"),
    "AutomationExecutor": ("Embodied_SDK.automation", "AutomationExecutor"),
    "AutomationCancelled": ("Embodied_SDK.automation", "AutomationCancelled"),
    "AutomationExecutionError": ("Embodied_SDK.automation", "AutomationExecutionError"),
    "validate_recipe": ("Embodied_SDK.automation", "validate_recipe"),
}

__all__ = [
    "VisualGraspSDK",
    "FollowGraspSDK",
    "resolve_planar_follow_target",
    "select_follow_solution_with_limit_tolerance",
    "smooth_follow_joint_target",
    "MotionSDK",
    "EmbodiedSDK",
    "JoyconSDK",
    "IOSDK",
    "DigitalTwinSDK",
    "HorizonArmSDK",
    "AISDK",
    "DepthEstimationSDK",
    "ZDTGripperSDK",
    "create_motor_controller",
    "setup_logging",
    "close_all_shared_interfaces",
    "get_shared_interface_info",
    "get_function_codes",
    "AutomationExecutor",
    "AutomationCancelled",
    "AutomationExecutionError",
    "validate_recipe",
    "Horizon_Core",
]


def __getattr__(name: str) -> Any:
    if name == "Horizon_Core":
        return import_module("Embodied_SDK.Horizon_Core")
    if name not in _EXPORTS:
        raise AttributeError(name)
    module_name, attr = _EXPORTS[name]
    module = import_module(module_name)
    return getattr(module, attr)
