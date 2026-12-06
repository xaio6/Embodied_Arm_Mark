"""
Orbbec DaBai DCW2 深度相机实现 (生产级)

支持深度、RGB、点云数据获取，实时采集

硬件特性:
- 深度: Y16 格式 (16位原始深度), 640x400, 15fps (通过 OrbbecSDK ctypes 获取)
- RGB: UVC 摄像头, 640x480 (通过 OpenCV 获取)
- 点云: 从深度图计算生成

使用示例:
```python
from . import create_depth_camera

# 创建相机
camera = create_depth_camera("orbbec", rgb_camera_index=1)

# 连接
camera.connect()

# 获取图像
depth = camera.read_depth()      # numpy (400, 640) uint16, mm
rgb = camera.read_rgb()          # numpy (480, 640, 3) uint8 BGR
points = camera.read_point_cloud(depth)  # 点云

# 实时采集
realtime = RealtimeOrbbecCamera(camera)
realtime.start()
...
realtime.stop()

# 断开
camera.disconnect()
```
"""

import os
import sys
import cv2
import ctypes
import platform
import logging
import time
import threading
from contextlib import contextmanager
from typing import Optional
from dataclasses import dataclass
import numpy as np

from .base import BaseDepthCamera
from .config import DepthCameraConfig, CameraIntrinsics, CameraType

logger = logging.getLogger(__name__)

# 默认 SDK 路径
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_THIS_DIR)))))
DEFAULT_SDK_PATH = os.path.normpath(os.path.join(_DEFAULT_BASE, 'orb', 'OrbbecViewer_v1.10.35_202601281946_win_x64_release'))


def y16_to_depth(y16_data: bytes, width: int, height: int) -> np.ndarray:
    """将 Y16 格式 (16-bit 原始深度) 转换为 numpy 数组"""
    # Y16: 每像素2字节, 直接转换
    depth = np.frombuffer(y16_data[:width * height * 2], dtype=np.uint16)
    return depth.reshape(height, width)


@dataclass
class OrbbecFrame:
    """相机帧数据"""
    depth: Optional[np.ndarray] = None
    rgb: Optional[np.ndarray] = None
    ir: Optional[np.ndarray] = None
    timestamp: float = 0.0


class OrbbecCamera(BaseDepthCamera):
    """
    Orbbec DaBai DCW2 深度相机
    """

    DEPTH_WIDTH = 640
    DEPTH_HEIGHT = 400
    RGB_WIDTH = 640
    RGB_HEIGHT = 480
    _native_io_redirect_lock = threading.RLock()

    DEFAULT_INTRINSICS = CameraIntrinsics(
        fx_depth=429.919, fy_depth=429.4, cx_depth=319.709, cy_depth=237.304,
        fx_rgb=573.584, fy_rgb=573.114, cx_rgb=323.947, cy_rgb=228.582,
    )

    def __init__(self, config: DepthCameraConfig):
        super().__init__(config)
        self._sdk_path = config.sdk_path or os.environ.get("HORIZON_ORBBEC_SDK_PATH") or DEFAULT_SDK_PATH
        self._rgb_camera_index = int(config.device_id) if config.device_id else 1

        self._sdk = None
        self._ctx = None
        self._dev = None
        self._pipeline = None
        self._rgb_cap = None
        self._rgb_cap_failed_until = 0.0
        self._io_lock = threading.Lock()
        self._has_received_color = False
        self._cached_intrinsics: Optional[CameraIntrinsics] = None
        self._camera_info: dict = {}

        # ctypes 函数
        self._ob_create_context = None
        self._ob_delete_context = None
        self._ob_query_device_list = None
        self._ob_device_list_device_count = None
        self._ob_device_list_get_device = None
        self._ob_delete_device_list = None
        self._ob_delete_device = None
        self._ob_create_pipeline = None
        self._ob_pipeline_start = None
        self._ob_pipeline_stop = None
        self._ob_pipeline_wait_for_frameset = None
        self._ob_delete_pipeline = None
        self._ob_delete_frameset = None
        self._ob_frameset_depth_frame = None
        self._ob_frameset_color_frame = None
        self._ob_frame_delete = None
        self._ob_frame_data = None
        self._ob_frame_data_size = None
        self._ob_frame_format = None
        self._ob_video_frame_width = None
        self._ob_video_frame_height = None
        self._ob_device_get_device_info = None
        self._ob_device_info_name = None
        self._ob_device_info_pid = None
        self._ob_device_info_serial_number = None

    @staticmethod
    def _should_suppress_native_output() -> bool:
        value = str(os.environ.get("HORIZONARM_DEPTH_NATIVE_LOG", "0")).strip().lower()
        return value not in ("1", "true", "yes", "on")

    @contextmanager
    def _silence_native_output(self):
        """临时屏蔽 OrbbecSDK 的原生 stdout/stderr 输出。"""
        if not self._should_suppress_native_output():
            yield
            return

        devnull_fd = None
        stdout_fd = None
        stderr_fd = None
        with self._native_io_redirect_lock:
            try:
                try:
                    sys.stdout.flush()
                    sys.stderr.flush()
                except Exception:
                    pass
                stdout_fd = os.dup(1)
                stderr_fd = os.dup(2)
                devnull_fd = os.open(os.devnull, os.O_RDWR)
                os.dup2(devnull_fd, 1)
                os.dup2(devnull_fd, 2)
                yield
            finally:
                try:
                    if stdout_fd is not None:
                        os.dup2(stdout_fd, 1)
                except Exception:
                    pass
                try:
                    if stderr_fd is not None:
                        os.dup2(stderr_fd, 2)
                except Exception:
                    pass
                for fd in (devnull_fd, stdout_fd, stderr_fd):
                    try:
                        if fd is not None:
                            os.close(fd)
                    except Exception:
                        pass

    def _init_sdk(self) -> bool:
        """初始化 ctypes SDK"""
        try:
            original_dir = os.getcwd()
            os.chdir(self._sdk_path)
            if os.name == "nt":
                os.environ['PATH'] = self._sdk_path + ';' + os.environ.get('PATH', '')
                sdk_name = "OrbbecSDK.dll"
            elif platform.system().lower() == "darwin":
                sdk_name = "libOrbbecSDK.dylib"
            else:
                sdk_name = "libOrbbecSDK.so"
                os.environ["LD_LIBRARY_PATH"] = self._sdk_path + ":" + os.environ.get("LD_LIBRARY_PATH", "")

            sdk_file = os.path.join(self._sdk_path, sdk_name)
            if not os.path.exists(sdk_file):
                raise FileNotFoundError(f"{sdk_name} not found in {self._sdk_path}")

            with self._silence_native_output():
                sdk = ctypes.CDLL(sdk_file)

            def setup(name, argtypes=None, restype=None):
                func = getattr(sdk, name)
                if argtypes: func.argtypes = argtypes
                if restype is not None: func.restype = restype
                return func

            self._ob_create_context = setup('ob_create_context', [ctypes.c_void_p], ctypes.c_void_p)
            self._ob_delete_context = setup('ob_delete_context', [ctypes.c_void_p], None)
            self._ob_query_device_list = setup('ob_query_device_list', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_device_list_device_count = setup('ob_device_list_device_count', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int)
            self._ob_device_list_get_device = setup('ob_device_list_get_device', [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_delete_device_list = setup('ob_delete_device_list', [ctypes.c_void_p], None)
            self._ob_delete_device = setup('ob_delete_device', [ctypes.c_void_p], None)
            self._ob_create_pipeline = setup('ob_create_pipeline', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_pipeline_start = setup('ob_pipeline_start', [ctypes.c_void_p], None)
            self._ob_pipeline_stop = setup('ob_pipeline_stop', [ctypes.c_void_p], None)
            self._ob_pipeline_wait_for_frameset = setup('ob_pipeline_wait_for_frameset', [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_delete_pipeline = setup('ob_delete_pipeline', [ctypes.c_void_p], None)
            self._ob_delete_frameset = setup('ob_delete_frameset', [ctypes.c_void_p], None)
            self._ob_frameset_depth_frame = setup('ob_frameset_depth_frame', [ctypes.c_void_p], ctypes.c_void_p)
            self._ob_frameset_color_frame = setup('ob_frameset_color_frame', [ctypes.c_void_p], ctypes.c_void_p)
            self._ob_frame_delete = setup('ob_delete_frame', [ctypes.c_void_p], None)
            self._ob_frame_data = setup('ob_frame_data', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_frame_data_size = setup('ob_frame_data_size', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_uint32)
            self._ob_frame_format = setup('ob_frame_format', [ctypes.c_void_p], ctypes.c_int)
            self._ob_video_frame_width = setup('ob_video_frame_width', [ctypes.c_void_p], ctypes.c_uint32)
            self._ob_video_frame_height = setup('ob_video_frame_height', [ctypes.c_void_p], ctypes.c_uint32)
            self._ob_device_get_device_info = setup('ob_device_get_device_info', [ctypes.c_void_p, ctypes.c_void_p], ctypes.c_void_p)
            self._ob_device_info_name = setup('ob_device_info_name', [ctypes.c_void_p], ctypes.c_char_p)
            self._ob_device_info_pid = setup('ob_device_info_pid', [ctypes.c_void_p], ctypes.c_int)
            self._ob_device_info_serial_number = setup('ob_device_info_serial_number', [ctypes.c_void_p], ctypes.c_char_p)

            self._sdk = sdk
            os.chdir(original_dir)
            return True
        except Exception as e:
            logger.error(f"Failed to initialize SDK: {e}")
            return False

    def connect(self) -> bool:
        """连接相机"""
        if self._is_connected:
            return True

        if not self._init_sdk():
            return False

        try:
            with self._io_lock:
                with self._silence_native_output():
                    self._ctx = self._ob_create_context(None)
                    if not self._ctx:
                        return False

                    dev_list = self._ob_query_device_list(self._ctx, None)
                    count = self._ob_device_list_device_count(dev_list, None)
                    if count < 1:
                        self._ob_delete_device_list(dev_list)
                        return False

                    self._dev = self._ob_device_list_get_device(dev_list, 0, None)
                    self._ob_delete_device_list(dev_list)

                    dev_info = self._ob_device_get_device_info(self._dev, None)
                    if dev_info:
                        name = self._ob_device_info_name(dev_info)
                        pid = self._ob_device_info_pid(dev_info)
                        serial = self._ob_device_info_serial_number(dev_info)
                        self._camera_info = {
                            'model': name.decode() if name else 'Unknown',
                            'pid': f"0x{pid:04x}" if pid else 'Unknown',
                            'serial': serial.decode() if serial else 'Unknown',
                        }

                    self._pipeline = self._ob_create_pipeline(self._dev, None)
                    self._ob_pipeline_start(self._pipeline)
            self._has_received_color = False
            self._is_connected = True
            logger.debug("Orbbec camera connected")
            return True
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            self.disconnect()
            return False

    def disconnect(self) -> None:
        """断开连接"""
        with self._io_lock:
            with self._silence_native_output():
                if self._pipeline:
                    try:
                        self._ob_pipeline_stop(self._pipeline)
                    except Exception as e:
                        logger.debug(f"Error stopping pipeline: {e}")
                    try:
                        self._ob_delete_pipeline(self._pipeline)
                    except Exception as e:
                        logger.debug(f"Error deleting pipeline: {e}")
                    self._pipeline = None

                if self._dev:
                    try:
                        self._ob_delete_device(self._dev)
                    except Exception as e:
                        logger.debug(f"Error deleting device: {e}")
                    self._dev = None

                if self._ctx:
                    try:
                        self._ob_delete_context(self._ctx)
                    except Exception:
                        pass
                    self._ctx = None

                if self._rgb_cap is not None:
                    try:
                        self._rgb_cap.release()
                    except Exception:
                        pass
                    self._rgb_cap = None

        self._sdk = None
        self._is_connected = False
        self._has_received_color = False
        logger.debug("Orbbec camera disconnected")

    def _decode_depth_frame(self, depth_frame) -> Optional[np.ndarray]:
        if not depth_frame:
            return None
        if self._ob_frame_format(depth_frame) != 8:
            return None
        data_ptr = self._ob_frame_data(depth_frame, None)
        if not data_ptr:
            return None
        raw = ctypes.string_at(data_ptr, int(self.DEPTH_WIDTH * self.DEPTH_HEIGHT * 2))
        return y16_to_depth(raw, self.DEPTH_WIDTH, self.DEPTH_HEIGHT)

    def _decode_color_frame(self, color_frame) -> Optional[np.ndarray]:
        if not color_frame:
            return None
        width = int(self._ob_video_frame_width(color_frame))
        height = int(self._ob_video_frame_height(color_frame))
        size = int(self._ob_frame_data_size(color_frame, None))
        if width <= 0 or height <= 0 or size <= 0:
            return None

        data_ptr = self._ob_frame_data(color_frame, None)
        if not data_ptr:
            return None

        raw = ctypes.string_at(data_ptr, size)
        fmt = int(self._ob_frame_format(color_frame))

        # 目前 DaBai DCW2 实测返回 format=5，对应 MJPG 压缩帧。
        if fmt == 5:
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            return img

        if size == width * height * 3:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        if size == width * height * 4:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
            return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)

        if size == (width * height * 3) // 2:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height * 3 // 2, width)
            return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)

        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        return img

    def _read_rgb_from_uvc(self) -> Optional[np.ndarray]:
        """Fallback RGB path for Windows setups where OrbbecSDK color streaming fails."""
        now = time.time()
        if now < self._rgb_cap_failed_until:
            return None

        try:
            if self._rgb_cap is None:
                try:
                    cap = cv2.VideoCapture(int(self._rgb_camera_index), cv2.CAP_DSHOW)
                except Exception:
                    cap = cv2.VideoCapture(int(self._rgb_camera_index))
                if not cap or not cap.isOpened():
                    try:
                        if cap:
                            cap.release()
                    except Exception:
                        pass
                    self._rgb_cap_failed_until = now + 2.0
                    return None
                try:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.RGB_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.RGB_HEIGHT)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                except Exception:
                    pass
                self._rgb_cap = cap

            ret, frame = self._rgb_cap.read()
            if ret and frame is not None:
                self._has_received_color = True
                return frame

            try:
                self._rgb_cap.release()
            except Exception:
                pass
            self._rgb_cap = None
            self._rgb_cap_failed_until = now + 2.0
            return None
        except Exception as e:
            logger.debug(f"Error reading fallback UVC RGB: {e}")
            try:
                if self._rgb_cap is not None:
                    self._rgb_cap.release()
            except Exception:
                pass
            self._rgb_cap = None
            self._rgb_cap_failed_until = now + 2.0
            return None

    @staticmethod
    def _allow_uvc_rgb_fallback() -> bool:
        """UVC fallback can open the wrong webcam, so keep it opt-in only."""
        value = str(os.environ.get("HORIZONARM_ORBBEC_UVC_RGB_FALLBACK", "0")).strip().lower()
        return value in ("1", "true", "yes", "on")

    def _read_packet_once(self, timeout_ms: int = 250) -> OrbbecFrame:
        if not self._is_connected or not self._pipeline:
            return OrbbecFrame(timestamp=time.time())

        frameset = None
        depth_frame = None
        color_frame = None
        try:
            with self._silence_native_output():
                frameset = self._ob_pipeline_wait_for_frameset(self._pipeline, timeout_ms, None)
                if not frameset:
                    return OrbbecFrame(timestamp=time.time())

                depth_frame = self._ob_frameset_depth_frame(frameset)
                color_frame = self._ob_frameset_color_frame(frameset)
                depth = self._decode_depth_frame(depth_frame)
                rgb = self._decode_color_frame(color_frame)
            if rgb is not None:
                self._has_received_color = True
            return OrbbecFrame(depth=depth, rgb=rgb, timestamp=time.time())
        except Exception as e:
            logger.debug(f"Error reading packet: {e}")
            return OrbbecFrame(timestamp=time.time())
        finally:
            for frame_handle in (depth_frame, color_frame):
                if frame_handle:
                    try:
                        self._ob_frame_delete(frame_handle)
                    except Exception:
                        pass
            if frameset:
                try:
                    self._ob_delete_frameset(frameset)
                except Exception:
                    pass

    def read_depth(self) -> Optional[np.ndarray]:
        """读取深度图像"""
        with self._io_lock:
            packet = self._read_packet_once(timeout_ms=250)
            return packet.depth

    def read_rgb(self) -> Optional[np.ndarray]:
        """读取 RGB 图像"""
        with self._io_lock:
            attempts = 6 if not self._has_received_color else 1
            packet = OrbbecFrame(timestamp=time.time())
            for _ in range(attempts):
                packet = self._read_packet_once(timeout_ms=250)
                if packet.rgb is not None:
                    break
            if packet.rgb is not None:
                return packet.rgb
            return self._read_rgb_from_uvc() if self._allow_uvc_rgb_fallback() else None

    def read(self) -> OrbbecFrame:
        """读取所有数据"""
        with self._io_lock:
            attempts = 6 if not self._has_received_color else 1
            packet = OrbbecFrame(timestamp=time.time())
            for _ in range(attempts):
                packet = self._read_packet_once(timeout_ms=250)
                if packet.rgb is not None or packet.depth is not None:
                    if self._has_received_color or packet.rgb is not None:
                        break
            rgb = packet.rgb
            if rgb is None and self._allow_uvc_rgb_fallback():
                rgb = self._read_rgb_from_uvc()
        return OrbbecFrame(
            depth=packet.depth.copy() if isinstance(packet.depth, np.ndarray) else None,
            rgb=rgb.copy() if isinstance(rgb, np.ndarray) else None,
            timestamp=packet.timestamp,
        )

    def read_point_cloud(self, depth: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """生成点云"""
        if depth is None:
            depth = self.read_depth()
        if depth is None:
            return None

        intrinsics = self.get_intrinsics()
        fx, fy = intrinsics.fx_depth, intrinsics.fy_depth
        cx, cy = intrinsics.cx_depth, intrinsics.cy_depth

        h, w = depth.shape
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth.astype(np.float32)
        mask = z > 0

        x = ((u[mask] - cx) * z[mask] / fx).astype(np.float32)
        y = ((v[mask] - cy) * z[mask] / fy).astype(np.float32)
        z = z[mask].astype(np.float32)

        return np.stack([x, y, z], axis=1)

    def get_intrinsics(self) -> CameraIntrinsics:
        """获取相机内参"""
        return self.DEFAULT_INTRINSICS

    def get_camera_info(self) -> dict:
        """获取相机信息"""
        info = self._camera_info.copy() if self._camera_info else {}
        info.update({
            'depth_resolution': f"{self.DEPTH_WIDTH}x{self.DEPTH_HEIGHT}",
            'rgb_resolution': f"{self.RGB_WIDTH}x{self.RGB_HEIGHT}",
            'sdk': 'OrbbecSDK v1 (ctypes)',
            'rgb_interface': 'OrbbecSDK frameset',
        })
        return info

    def set_rgb_camera(self, camera_index: int):
        """设置可选 UVC RGB 回退相机索引。"""
        self._rgb_camera_index = camera_index
        if self._rgb_cap is not None:
            try:
                self._rgb_cap.release()
            except Exception:
                pass
            self._rgb_cap = None
        self._rgb_cap_failed_until = 0.0
        logger.debug("RGB fallback camera index set to: %s", camera_index)

    @staticmethod
    def enumerate_rgb_cameras() -> list:
        """枚举所有可用的 RGB 摄像头"""
        cameras = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    cameras.append({'index': i, 'shape': frame.shape})
                cap.release()
        return cameras


class RealtimeOrbbecCamera:
    """带后台线程的实时 Orbbec 相机"""

    def __init__(self, camera: OrbbecCamera, max_queue: int = 5):
        self._camera = camera
        self._max_queue = max_queue
        self._thread = None
        self._running = False
        self._frame_queue = []
        self._queue_lock = threading.Lock()
        self._fps = 0
        self._frame_count = 0
        self._last_time = time.time()

    def start(self):
        """启动实时采集"""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.debug("RealtimeOrbbecCamera started")

    def stop(self):
        """停止采集"""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        logger.debug("RealtimeOrbbecCamera stopped")

    def _capture_loop(self):
        """后台采集循环"""
        while self._running:
            frame = self._camera.read()
            if frame.depth is not None:
                with self._queue_lock:
                    self._frame_queue.append(frame)
                    if len(self._frame_queue) > self._max_queue:
                        self._frame_queue.pop(0)
                self._frame_count += 1
                now = time.time()
                if now - self._last_time >= 1.0:
                    self._fps = self._frame_count
                    self._frame_count = 0
                    self._last_time = now

    def get_frame(self) -> Optional[OrbbecFrame]:
        """获取最新帧 (非阻塞)"""
        with self._queue_lock:
            if self._frame_queue:
                return self._frame_queue[-1]
        return None

    def get_all_frames(self):
        """获取并清空所有缓冲帧"""
        with self._queue_lock:
            frames = self._frame_queue.copy()
            self._frame_queue.clear()
        return frames

    @property
    def fps(self) -> int:
        return self._fps

    @property
    def camera(self) -> OrbbecCamera:
        return self._camera
