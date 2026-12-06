"""
深度相机工厂模块

提供统一的接口来创建不同类型的深度相机
"""

import logging
from typing import Dict, Type, Optional, Any

from .base import BaseDepthCamera
from .config import DepthCameraConfig, CameraType
from .orbbec_camera import OrbbecCamera

logger = logging.getLogger(__name__)


class DepthCameraFactory:
    """
    深度相机工厂类

    使用方法:
    ```python
    # 注册相机类型
    DepthCameraFactory.register(CameraType.ORBBEC, OrbbecCamera)

    # 创建相机
    camera = DepthCameraFactory.create(CameraType.ORBBEC, config=config)
    ```

    新增相机步骤:
    1. 在 config.py 中添加新的 CameraType
    2. 创建相机实现类 (继承 BaseDepthCamera)
    3. 在工厂中注册
    """

    # 相机类型注册表
    _registry: Dict[CameraType, Type[BaseDepthCamera]] = {}

    @classmethod
    def register(cls, camera_type: CameraType, camera_class: Type[BaseDepthCamera]) -> None:
        """
        注册相机类型

        Args:
            camera_type: 相机类型枚举
            camera_class: 相机类 (必须是 BaseDepthCamera 的子类)
        """
        if not issubclass(camera_class, BaseDepthCamera):
            raise TypeError(f"{camera_class} must inherit from BaseDepthCamera")

        cls._registry[camera_type] = camera_class
        logger.debug(f"Registered camera type: {camera_type.value} -> {camera_class.__name__}")

    @classmethod
    def create(cls, camera_type: CameraType, **kwargs) -> BaseDepthCamera:
        """
        创建深度相机实例

        Args:
            camera_type: 相机类型
            **kwargs: 传递给相机构造函数的参数

        Returns:
            BaseDepthCamera: 深度相机实例

        Raises:
            ValueError: 未知的相机类型
        """
        if camera_type not in cls._registry:
            available = [t.value for t in cls._registry.keys()]
            raise ValueError(
                f"Unknown camera type: {camera_type.value}. "
                f"Available types: {available}"
            )

        camera_class = cls._registry[camera_type]
        config = kwargs.get('config', None)

        if config is None:
            # 使用默认配置
            from .config import DEFAULT_ORBBEC_CONFIG
            if camera_type == CameraType.ORBBEC:
                config = DEFAULT_ORBBEC_CONFIG
            else:
                config = DepthCameraConfig(camera_type=camera_type)

        logger.debug(f"Creating camera: {camera_type.value}")
        return camera_class(config)

    @classmethod
    def create_from_string(cls, camera_type_str: str, **kwargs) -> BaseDepthCamera:
        """
        从字符串创建深度相机

        Args:
            camera_type_str: 相机类型字符串 ("orbbec", "realsense" 等)
            **kwargs: 传递给相机构造函数的参数

        Returns:
            BaseDepthCamera: 深度相机实例
        """
        try:
            camera_type = CameraType(camera_type_str.lower())
        except ValueError:
            available = [t.value for t in CameraType]
            raise ValueError(
                f"Unknown camera type: {camera_type_str}. "
                f"Available types: {available}"
            )

        return cls.create(camera_type, **kwargs)

    @classmethod
    def get_available_types(cls) -> list[str]:
        """
        获取所有可用的相机类型

        Returns:
            list[str]: 可用的相机类型列表
        """
        return [t.value for t in cls._registry.keys()]

    @classmethod
    def is_registered(cls, camera_type: CameraType) -> bool:
        """
        检查相机类型是否已注册

        Args:
            camera_type: 相机类型

        Returns:
            bool: 是否已注册
        """
        return camera_type in cls._registry


# ============== 注册默认相机 ==============

# 注册 Orbbec
DepthCameraFactory.register(CameraType.ORBBEC, OrbbecCamera)


def create_depth_camera(
    camera_type: str = "orbbec",
    config_file: Optional[str] = None,
    sdk_path: Optional[str] = None,
    rgb_camera_index: int = 1,  # 默认1，因为0通常是电脑自带摄像头
    **kwargs
) -> BaseDepthCamera:
    """
    创建深度相机的便捷函数

    Args:
        camera_type: 相机类型 ("orbbec" 等)
        config_file: 配置文件路径
        sdk_path: SDK 路径
        rgb_camera_index: OpenCV RGB 摄像头索引 (仅用于 Orbbec)
        **kwargs: 其他配置参数

    Returns:
        BaseDepthCamera: 深度相机实例

    Example:
        ```python
        # 创建 Orbbec 相机
        camera = create_depth_camera("orbbec", rgb_camera_index=1)

        # 创建并连接
        with create_depth_camera("orbbec") as camera:
            rgb = camera.read_rgb()
            depth = camera.read_depth()
        ```
    """
    from .config import DepthCameraConfig

    camera_type_enum = CameraType(camera_type.lower())

    if camera_type_enum == CameraType.ORBBEC:
        # Orbbec 使用 ctypes，直接传入参数
        config = DepthCameraConfig(
            camera_type=camera_type_enum,
            sdk_path=sdk_path,
            **kwargs
        )
        camera = DepthCameraFactory.create(camera_type_enum, config=config)
        # 设置 RGB 摄像头索引
        camera._rgb_camera_index = rgb_camera_index
        return camera
    else:
        config = DepthCameraConfig(
            camera_type=camera_type_enum,
            config_file=config_file,
            sdk_path=sdk_path,
            **kwargs
        )
        return DepthCameraFactory.create(camera_type_enum, config=config)
