# -*- coding: utf-8 -*-
"""
Self Model - 机械臂自身状态模型

负责采集机械臂当前的：
- 关节角
- 末端位姿
- 相机相对基座位姿
- 当前视点 / 扫描轮次标识

这是 world model 从“只记录看到了什么”升级到“记录自己是怎么看到的”的关键模块。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from ... import gateway as horizon_gateway


class SelfModel:
    """机械臂自身状态快照器。"""

    def __init__(self, embodied_internal_module: Any = None):
        self.embodied_internal = embodied_internal_module or horizon_gateway.get_embodied_internal_module()

    def capture_self_state(
        self,
        *,
        viewpoint_id: str = "",
        scan_round_id: str = "",
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        捕获当前机械臂自身状态。

        Returns:
            包含 joint_state、end_effector_pose、camera_pose_in_base 等字段的字典
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        joint_angles = self._get_joint_state()
        end_pose = self._get_end_effector_pose()
        camera_pose = self.get_camera_pose_in_base(end_pose=end_pose)

        return {
            "timestamp": timestamp,
            "joint_state": {
                "j1": joint_angles[0],
                "j2": joint_angles[1],
                "j3": joint_angles[2],
                "j4": joint_angles[3],
                "j5": joint_angles[4],
                "j6": joint_angles[5],
            },
            "end_effector_pose": {
                "x": end_pose[0],
                "y": end_pose[1],
                "z": end_pose[2],
                "yaw": end_pose[3],
                "pitch": end_pose[4],
                "roll": end_pose[5],
            },
            "camera_pose_in_base": camera_pose,
            "viewpoint_id": viewpoint_id,
            "scan_round_id": scan_round_id,
        }

    def get_camera_pose_in_base(
        self,
        *,
        end_pose: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        计算当前相机相对机械臂基座的位姿。

        当前使用：
        - 末端位姿（FK 计算）
        - 手眼标定中的 RT_camera2end
        """
        if end_pose is None:
            end_pose = self._get_end_effector_pose()

        calib = self.embodied_internal._get_calibration_params()
        if not calib:
            return self._empty_pose()

        rt_camera2end = np.array(
            calib.get("eyeinhand", {}).get("RT_camera2end", []),
            dtype=np.float64,
        )
        if rt_camera2end.size != 16:
            return self._empty_pose()

        rt_camera2end = rt_camera2end.reshape(4, 4)
        rt_camera2end[0:3, 3] = rt_camera2end[0:3, 3] * 1000.0

        rt_end2base = self.embodied_internal._pose_to_homogeneous_matrix(end_pose)
        rt_camera2base = rt_end2base @ rt_camera2end
        rotation = rt_camera2base[0:3, 0:3]
        yaw, pitch, roll = self.embodied_internal._rotation_matrix_to_euler(rotation)
        x, y, z = rt_camera2base[0:3, 3].tolist()

        return {
            "x": float(x),
            "y": float(y),
            "z": float(z),
            "yaw": float(yaw),
            "pitch": float(pitch),
            "roll": float(roll),
        }

    def _get_joint_state(self) -> List[float]:
        motors = getattr(self.embodied_internal, "_get_real_motors", lambda: None)()
        if not motors:
            return [0.0] * 6
        joint_angles = self.embodied_internal._get_current_joint_angles_output()
        if not joint_angles or len(joint_angles) < 6:
            return [0.0] * 6
        return [float(v) for v in joint_angles[:6]]

    def _get_end_effector_pose(self) -> List[float]:
        motors = getattr(self.embodied_internal, "_get_real_motors", lambda: None)()
        if not motors:
            return [0.0] * 6
        pose = self.embodied_internal._get_current_arm_pose()
        if not pose or len(pose) < 6:
            return [0.0] * 6
        return [float(v) for v in pose[:6]]

    def _empty_pose(self) -> Dict[str, float]:
        return {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
        }
