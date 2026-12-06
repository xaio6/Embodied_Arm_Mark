"""
深度相机抽象基类

定义深度相机的统一接口，所有深度相机实现都需要继承此基类
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import logging

from .config import CameraIntrinsics, DepthCameraConfig

logger = logging.getLogger(__name__)


class BaseDepthCamera(ABC):
    """
    深度相机抽象基类

    所有深度相机实现都应继承此类并实现抽象方法。
    设计原则：
    1. RGB 和 Depth 可以异步获取
    2. 支持点云获取（可选）
    3. 线程安全
    """

    def __init__(self, config: DepthCameraConfig):
        """
        初始化深度相机

        Args:
            config: 深度相机配置
        """
        self.config = config
        self._is_connected = False

        # 缓存的内参
        self._intrinsics: Optional[CameraIntrinsics] = None

    @property
    def is_connected(self) -> bool:
        """检查相机是否已连接"""
        return self._is_connected

    @abstractmethod
    def connect(self) -> bool:
        """
        连接相机

        Returns:
            bool: 连接是否成功

        Raises:
            ConnectionError: 连接失败时抛出
        """
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """
        断开相机连接

        应释放所有资源
        """
        pass

    @abstractmethod
    def read_rgb(self) -> Optional[np.ndarray]:
        """
        读取 RGB 图像

        Returns:
            np.ndarray: RGB 图像，形状为 (height, width, 3)，BGR 格式
                        如果获取失败返回 None
        """
        pass

    @abstractmethod
    def read_depth(self) -> Optional[np.ndarray]:
        """
        读取深度图像

        Returns:
            np.ndarray: 深度图像，形状为 (height, width)，单位为毫米
                        如果获取失败返回 None
        """
        pass

    def read_pointcloud(self) -> Optional[np.ndarray]:
        """
        读取点云数据

        默认实现使用深度图转换，子类可以重写以使用硬件点云

        Returns:
            np.ndarray: 点云数据，形状为 (N, 3)，单位为米
                        如果获取失败返回 None
        """
        depth = self.read_depth()
        if depth is None:
            return None

        # 默认实现：从深度图转换
        return self.depth_to_pointcloud(depth)

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics:
        """
        获取相机内参

        Returns:
            CameraIntrinsics: 相机内参
        """
        pass

    def depth_to_pointcloud(self, depth: np.ndarray) -> np.ndarray:
        """
        将深度图转换为点云

        Args:
            depth: 深度图，单位为毫米

        Returns:
            np.ndarray: 点云，形状为 (N, 3)，单位为米
        """
        intrinsics = self.get_intrinsics()
        h, w = depth.shape

        # 创建网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth.astype(np.float32) / 1000.0  # 转米

        # 过滤无效深度
        valid = (z > 0) & (z < 10.0)  # 0-10米有效

        # 计算 x, y
        x = (u[valid] - intrinsics.cx_depth) * z[valid] / intrinsics.fx_depth
        y = (v[valid] - intrinsics.cy_depth) * z[valid] / intrinsics.fy_depth

        # 堆叠
        points = np.stack([x, y, z[valid]], axis=1)
        return points

    def depth_to_3d(self, u: int, v: int, depth_mm: int) -> Tuple[float, float, float]:
        """
        将单个像素坐标转换为 3D 坐标

        Args:
            u: 像素 x 坐标
            v: 像素 y 坐标
            depth_mm: 深度值（毫米）

        Returns:
            Tuple[float, float, float]: 3D 坐标 (x, y, z)，单位为米
        """
        intrinsics = self.get_intrinsics()
        z = depth_mm / 1000.0
        x = (u - intrinsics.cx_depth) * z / intrinsics.fx_depth
        y = (v - intrinsics.cy_depth) * z / intrinsics.fy_depth
        return (x, y, z)

    def rgb_to_depth_coords(self, u: int, v: int) -> Tuple[int, int]:
        """
        将 RGB 坐标转换为深度图坐标

        适用于 RGB 和 Depth 分辨率不同的情况

        Args:
            u: RGB 图像 x 坐标
            v: RGB 图像 y 坐标

        Returns:
            Tuple[int, int]: 深度图坐标
        """
        # 默认实现：假设分辨率相同
        intrinsics = self.get_intrinsics()

        # 如果有外参，可以进行更精确的转换
        if intrinsics.tx != 0 or intrinsics.ty != 0 or intrinsics.tz != 0:
            # 需要使用 RGB-D 标定转换
            # 这里简化处理
            pass

        return (u, v)

    def __enter__(self):
        """上下文管理器入口"""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口"""
        self.disconnect()
        return False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(connected={self._is_connected})"
