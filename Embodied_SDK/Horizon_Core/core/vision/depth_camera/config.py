"""
深度相机配置模块

定义深度相机的通用配置和相机内参结构
"""

from dataclasses import dataclass
from typing import Optional
from enum import Enum


class CameraType(Enum):
    """支持的深度相机类型"""
    REALSENSE = "realsense"
    AZURE_KINECT = "azure_kinect"
    ORBBEC = "orbbec"


@dataclass
class CameraIntrinsics:
    """相机内参结构"""
    # RGB 相机内参
    fx_rgb: float = 0.0
    fy_rgb: float = 0.0
    cx_rgb: float = 0.0
    cy_rgb: float = 0.0

    # 深度相机内参
    fx_depth: float = 0.0
    fy_depth: float = 0.0
    cx_depth: float = 0.0
    cy_depth: float = 0.0

    # 相对变换 (RGB 相对于 Depth)
    tx: float = 0.0
    ty: float = 0.0
    tz: float = 0.0


@dataclass
class DepthCameraConfig:
    """深度相机通用配置"""
    camera_type: CameraType = CameraType.ORBBEC

    # 可选：配置文件路径 (某些相机需要)
    config_file: Optional[str] = None

    # 流参数
    rgb_width: int = 640
    rgb_height: int = 480
    rgb_fps: int = 30

    depth_width: int = 640
    depth_height: int = 480
    depth_fps: int = 30

    # 深度范围 (单位：毫米)
    min_depth: int = 0
    max_depth: int = 10000

    # 设备选择
    device_id: Optional[str] = None  # 序列号或索引

    # SDK 路径 (对于需要加载 DLL 的相机)
    sdk_path: Optional[str] = None


# 默认 Orbbec 配置
DEFAULT_ORBBEC_CONFIG = DepthCameraConfig(
    camera_type=CameraType.ORBBEC,
    rgb_width=640,
    rgb_height=480,
    rgb_fps=30,
    depth_width=640,
    depth_height=480,
    depth_fps=30,
    min_depth=0,
    max_depth=10000,
)
