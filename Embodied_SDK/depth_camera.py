"""Public depth-camera SDK adapters.

The hardware implementation remains in Horizon_Core. This module exposes the
supported Orbbec factory and a small external RGB-D adapter for user-provided
frame sources without duplicating the hardware driver.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .Horizon_Core.core.vision.depth_camera import (
    BaseDepthCamera,
    CameraIntrinsics,
    CameraType,
    DEFAULT_ORBBEC_CONFIG,
    DepthCameraConfig,
    DepthCameraFactory,
    OrbbecCamera,
    OrbbecFrame,
)
from .Horizon_Core.core.vision.depth_camera import (
    create_depth_camera as _create_hardware_depth_camera,
)


class ExternalDepthCamera(BaseDepthCamera):
    """Adapt user-provided RGB and depth frame callbacks to the SDK interface."""

    def __init__(
        self,
        config: Optional[DepthCameraConfig] = None,
        intrinsics: Optional[CameraIntrinsics] = None,
        *,
        rgb_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
        depth_provider: Optional[Callable[[], Optional[np.ndarray]]] = None,
    ) -> None:
        super().__init__(config or DepthCameraConfig())
        self._intrinsics = intrinsics
        self._rgb_provider = rgb_provider
        self._depth_provider = depth_provider

    def connect(self) -> bool:
        self._is_connected = True
        return True

    def disconnect(self) -> None:
        self._is_connected = False

    def read_rgb(self) -> Optional[np.ndarray]:
        if not self._is_connected or self._rgb_provider is None:
            return None
        return self._rgb_provider()

    def read_depth(self) -> Optional[np.ndarray]:
        if not self._is_connected or self._depth_provider is None:
            return None
        return self._depth_provider()

    def get_intrinsics(self) -> CameraIntrinsics:
        if self._intrinsics is None:
            raise RuntimeError("外部深度相机尚未设置内参")
        return self._intrinsics


def create_depth_camera(camera_type: str = "orbbec", **kwargs) -> BaseDepthCamera:
    """Create an Orbbec camera or an adapter for external RGB-D providers."""
    normalized = str(camera_type or "orbbec").strip().lower()
    if normalized in {"generic", "external"}:
        return ExternalDepthCamera(
            config=kwargs.pop("config", None),
            intrinsics=kwargs.pop("intrinsics", None),
            rgb_provider=kwargs.pop("rgb_provider", None),
            depth_provider=kwargs.pop("depth_provider", None),
        )
    return _create_hardware_depth_camera(camera_type=normalized, **kwargs)


__all__ = [
    "BaseDepthCamera",
    "CameraIntrinsics",
    "CameraType",
    "DEFAULT_ORBBEC_CONFIG",
    "DepthCameraConfig",
    "DepthCameraFactory",
    "ExternalDepthCamera",
    "OrbbecCamera",
    "OrbbecFrame",
    "create_depth_camera",
]
