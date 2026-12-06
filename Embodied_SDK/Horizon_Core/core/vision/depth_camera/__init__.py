"""
深度相机模块

提供统一的接口来管理不同类型的深度相机 (Orbbec 等)

主要类:
- BaseDepthCamera: 抽象基类
- DepthCameraFactory: 工厂类
- OrbbecCamera: Orbbec DaBai DCW2 实现

使用示例:
```python

# 创建 Orbbec 相机
camera = create_depth_camera("orbbec", rgb_camera_index=1)

# 连接
camera.connect()

# 获取图像
rgb = camera.read_rgb()
depth = camera.read_depth()

# 获取点云 (仅 Orbbec)
points = camera.read_point_cloud(depth)

# 断开
camera.disconnect()
```
"""

from .base import BaseDepthCamera
from .config import (
    CameraType,
    CameraIntrinsics,
    DepthCameraConfig,
    DEFAULT_ORBBEC_CONFIG,
)
from .factory import (
    DepthCameraFactory,
    create_depth_camera,
)
from .orbbec_camera import OrbbecCamera, OrbbecFrame, RealtimeOrbbecCamera

__all__ = [
    # 抽象基类
    "BaseDepthCamera",

    # 配置
    "CameraType",
    "CameraIntrinsics",
    "DepthCameraConfig",
    "DEFAULT_ORBBEC_CONFIG",

    # 工厂
    "DepthCameraFactory",
    "create_depth_camera",

    # 实现
    "OrbbecCamera",
    "OrbbecFrame",
]

__version__ = "1.0.0"
