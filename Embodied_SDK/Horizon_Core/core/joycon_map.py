#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Nintendo Switch Joy-Con 手柄控制器
支持读取左右Joy-Con的按键、摇杆和陀螺仪数据
"""

import sys
import time
import threading
from typing import Optional, Callable, Dict, Any
import os
import numpy as np

# Windows hidapi 兜底（仅在 pyjoycon 失败时启用；对外输出结构保持不变）
try:
    from core.joycon_hidapi_reader import JoyConHIDAPIReader  # type: ignore
    _HID_FALLBACK_AVAILABLE = True
except Exception:
    JoyConHIDAPIReader = None  # type: ignore
    _HID_FALLBACK_AVAILABLE = False


# pyjoycon 为可选依赖：未安装时仍应允许整个工程导入/启动（仅禁用 Joy-Con 功能）。
try:
    from pyjoycon import JoyCon, get_R_id, get_L_id  # type: ignore
    _PYJOYCON_AVAILABLE = True
    _PYJOYCON_IMPORT_ERROR = ""
except Exception as _e:
    JoyCon = Any  # type: ignore

    def get_R_id():  # type: ignore
        return None

    def get_L_id():  # type: ignore
        return None

    _PYJOYCON_AVAILABLE = False
    _PYJOYCON_IMPORT_ERROR = str(_e)


def _install_pyjoycon_safe_reader_loop() -> None:
    """Make pyjoycon's daemon reader exit quietly after HID disconnect."""
    if not _PYJOYCON_AVAILABLE or getattr(JoyCon, "_horizon_safe_reader_installed", False):
        return

    def _safe_update_input_report(self) -> None:
        while not bool(getattr(self, "_horizon_stop_reader", False)):
            try:
                report = self._read_input_report()
                while (
                    report
                    and report[0] != 0x30
                    and not bool(getattr(self, "_horizon_stop_reader", False))
                ):
                    report = self._read_input_report()
            except (OSError, ValueError) as exc:
                self._horizon_reader_error = exc
                return
            except Exception as exc:
                self._horizon_reader_error = exc
                return

            if bool(getattr(self, "_horizon_stop_reader", False)):
                return
            if not report:
                continue

            self._input_report = report
            for callback in tuple(getattr(self, "_input_hooks", ())):
                try:
                    callback(self)
                except Exception:
                    continue

    JoyCon._update_input_report = _safe_update_input_report
    JoyCon._horizon_safe_reader_installed = True


class JoyConMap:
    """Joy-Con手柄控制器类"""
    
    def __init__(self):
        
        self.left_joycon: Optional[JoyCon] = None
        self.right_joycon: Optional[JoyCon] = None
        self._hid_left = None
        self._hid_right = None
        self._pyjoycon_gyro_bias = {
            "left": np.zeros(3, dtype=float),
            "right": np.zeros(3, dtype=float),
        }
        self._pyjoycon_gyro_calibrated = {"left": False, "right": False}
        self.running = False
        
        # 回调函数
        self.on_button_pressed: Optional[Callable] = None
        self.on_stick_moved: Optional[Callable] = None
        self.on_gyro_data: Optional[Callable] = None
        self._raw_report_callback: Optional[Callable] = None
        
        # 按键状态缓存
        self.left_button_states = {}
        self.right_button_states = {}
        self._input_health_lock = threading.Lock()
        self._input_health = {
            "left": {"connected": False, "last_input_monotonic": 0.0, "sequence": 0, "source": "none"},
            "right": {"connected": False, "last_input_monotonic": 0.0, "sequence": 0, "source": "none"},
        }

    def _mark_pyjoycon_input(self, side: str) -> None:
        """记录 pyjoycon 的真实输入回调，缓存读取不会刷新该时间戳。"""
        key = "left" if str(side).lower() == "left" else "right"
        with self._input_health_lock:
            health = self._input_health[key]
            health["connected"] = True
            health["last_input_monotonic"] = time.monotonic()
            health["sequence"] = int(health.get("sequence", 0) or 0) + 1
            health["source"] = "pyjoycon"

    def get_input_health(self, side: str) -> Dict[str, Any]:
        """返回指定手柄侧的真实输入新鲜度。"""
        key = "left" if str(side).lower() == "left" else "right"
        hid_reader = self._hid_left if key == "left" else self._hid_right
        if hid_reader is not None and hasattr(hid_reader, "get_input_health"):
            try:
                return dict(hid_reader.get_input_health() or {})
            except Exception:
                pass
        with self._input_health_lock:
            health = dict(self._input_health[key])
        last_input = float(health.get("last_input_monotonic", 0.0) or 0.0)
        age_s = time.monotonic() - last_input if last_input > 0.0 else float("inf")
        health.update({"age_s": max(0.0, float(age_s)), "supported": True})
        return health

    def set_raw_report_callback(self, callback: Optional[Callable]) -> None:
        self._raw_report_callback = callback
        for reader in (self._hid_left, self._hid_right):
            if reader is not None:
                try:
                    reader.on_raw_report = callback
                except Exception:
                    pass

    def _connect_hid(self, side: str) -> bool:
        if (not _HID_FALLBACK_AVAILABLE) or (JoyConHIDAPIReader is None):
            return False
        if os.name != "nt":
            return False
        try:
            r = JoyConHIDAPIReader(side=side)
            r.on_raw_report = self._raw_report_callback
            if not r.connect():
                return False
            try:
                r.calibrate(samples=60)
            except Exception:
                pass
            if side == "left":
                self._hid_left = r
            else:
                self._hid_right = r
            return True
        except Exception as e:
            print(f"[ERROR] Failed to connect {side} Joy-Con (hidapi): {e}")
            return False
    
    # ----------------------------
    # IMU 校准（仅 hidapi 兜底分支）
    # ----------------------------
    def calibrate_imu(self, side: str = "right", *, samples: int = 100) -> bool:
        """
        对 hidapi reader 执行硬件校准；对 pyjoycon 采样静止零偏并软件扣除。
        """
        side = str(side).strip().lower()
        if side not in ("left", "right"):
            side = "right"
        try:
            samples = int(samples)
        except Exception:
            samples = 100
        if samples <= 0:
            samples = 100

        reader = self._hid_right if side == "right" else self._hid_left
        if reader is not None:
            try:
                if hasattr(reader, "calibrate"):
                    reader.calibrate(samples=samples)
                    return True
            except Exception:
                return False

        joycon = self.right_joycon if side == "right" else self.left_joycon
        if joycon is None:
            return False

        def _vec3(value: Any) -> Optional[np.ndarray]:
            try:
                if isinstance(value, dict):
                    vec = np.array(
                        [value.get("x", 0.0), value.get("y", 0.0), value.get("z", 0.0)],
                        dtype=float,
                    )
                else:
                    vec = np.asarray(value, dtype=float).reshape(-1)[:3]
                if vec.size != 3 or not np.all(np.isfinite(vec)):
                    return None
                return vec.astype(float)
            except Exception:
                return None

        collected = []
        deadline = time.monotonic() + max(0.4, min(3.0, float(samples) * 0.01))
        while len(collected) < samples and time.monotonic() < deadline:
            try:
                vec = _vec3((joycon.get_status() or {}).get("gyro"))
            except Exception:
                vec = None
            if vec is not None:
                collected.append(vec)
            time.sleep(0.005)
        if len(collected) < max(20, min(samples, 40)):
            self._pyjoycon_gyro_calibrated[side] = False
            return False
        sample_array = np.asarray(collected, dtype=float)
        # pyjoycon 偶尔会混入单帧数百/数千的尖峰。旧逻辑直接看全量
        # peak-to-peak，导致明明静放也必然校准失败。先用 MAD 去掉尖峰，
        # 再检查保留下来的主体样本是否真的静止。
        center = np.median(sample_array, axis=0)
        abs_dev = np.abs(sample_array - center)
        mad = np.median(abs_dev, axis=0)
        inlier_threshold = np.maximum(8.0, np.minimum(35.0, 6.0 * mad + 2.0))
        inlier_mask = np.all(abs_dev <= inlier_threshold, axis=1)
        filtered = sample_array[inlier_mask]
        minimum_inliers = max(20, int(round(len(sample_array) * 0.55)))
        if len(filtered) < minimum_inliers:
            self._pyjoycon_gyro_calibrated[side] = False
            print(f"[WARN] {side.title()} Joy-Con IMU calibration rejected: stable samples {len(filtered)}/{len(sample_array)}")
            return False
        spread = np.std(filtered, axis=0)
        if not np.all(np.isfinite(spread)) or float(np.max(spread)) > 8.0:
            self._pyjoycon_gyro_calibrated[side] = False
            print(f"[WARN] {side.title()} Joy-Con IMU calibration rejected: motion spread={spread.tolist()}")
            return False
        self._pyjoycon_gyro_bias[side] = np.median(filtered, axis=0).astype(float)
        self._pyjoycon_gyro_calibrated[side] = True
        print(
            f"[OK] {side.title()} Joy-Con IMU bias calibrated: "
            f"bias={self._pyjoycon_gyro_bias[side].round(3).tolist()} "
            f"stable={len(filtered)}/{len(sample_array)}"
        )
        return True

    def _correct_pyjoycon_gyro(self, side: str, gyro: Any) -> Any:
        key = "left" if str(side).lower() == "left" else "right"
        if not bool(self._pyjoycon_gyro_calibrated.get(key, False)):
            return gyro
        try:
            if isinstance(gyro, dict):
                values = np.array(
                    [gyro.get("x", 0.0), gyro.get("y", 0.0), gyro.get("z", 0.0)],
                    dtype=float,
                )
                corrected = values - self._pyjoycon_gyro_bias[key]
                return {"x": float(corrected[0]), "y": float(corrected[1]), "z": float(corrected[2])}
            values = np.asarray(gyro, dtype=float).reshape(-1)
            if values.size < 3:
                return gyro
            corrected = values[:3] - self._pyjoycon_gyro_bias[key]
            return [float(corrected[0]), float(corrected[1]), float(corrected[2])]
        except Exception:
            return gyro

    def _try_pyjoycon_connect(self, side: str) -> bool:
        """尝试 pyjoycon 连接（与 joycon_map1 老版逻辑一致：仅用 if jc_id 判断）"""
        if not _PYJOYCON_AVAILABLE:
            return False
        get_id = get_L_id if side == "left" else get_R_id
        jc_id = get_id()
        if not jc_id:
            print(f"[WARN] pyjoycon: get_{side[0].upper()}_id() 未找到设备，将尝试 hidapi")
            return False
        try:
            _install_pyjoycon_safe_reader_loop()
            jc = JoyCon(*jc_id)
            jc._horizon_stop_reader = False
            try:
                jc._input_hooks.append(lambda _joycon, _side=side: self._mark_pyjoycon_input(_side))
            except Exception:
                pass
            if side == "left":
                self.left_joycon = jc
            else:
                self.right_joycon = jc
            with self._input_health_lock:
                self._input_health[side] = {
                    "connected": True,
                    "last_input_monotonic": 0.0,
                    "sequence": 0,
                    "source": "pyjoycon",
                }
            print(f"[OK] {side.capitalize()} Joy-Con connected (pyjoycon)")
            return True
        except Exception as e:
            print(f"[WARN] pyjoycon open {side} failed: {e}，将尝试 hidapi")
            return False

    def connect_left(self) -> bool:
        """
        连接左Joy-Con（优先 pyjoycon 标准库，失败则用 hidapi 兜底）
        """
        if not _PYJOYCON_AVAILABLE:
            print(f"[WARN] pyjoycon 未安装: {_PYJOYCON_IMPORT_ERROR}，使用 hidapi")
            return self._connect_hid("left")
        if self._try_pyjoycon_connect("left"):
            return True
        return self._connect_hid("left")

    def connect_right(self) -> bool:
        """
        连接右Joy-Con（优先 pyjoycon 标准库，失败则用 hidapi 兜底）
        """
        if not _PYJOYCON_AVAILABLE:
            print(f"[WARN] pyjoycon 未安装: {_PYJOYCON_IMPORT_ERROR}，使用 hidapi")
            return self._connect_hid("right")
        if self._try_pyjoycon_connect("right"):
            return True
        return self._connect_hid("right")
    
    def connect_both(self) -> tuple[bool, bool]:
        """
        连接左右Joy-Con。
        顺序：先连右手柄再连左手柄（右手柄在 Windows 下常被占用，先抢资源）。
        两个连接之间间隔 2 秒，避免 HID 枚举/打开冲突。
        
        Returns:
            tuple: (左手柄连接状态, 右手柄连接状态)
        """
        right_ok = self.connect_right()
        if right_ok:
            time.sleep(2.0)  # 右手柄连上后稍等，再连左手柄，减少 HID 冲突
        left_ok = self.connect_left()
        return left_ok, right_ok
    
    def disconnect(self):
        """断开所有Joy-Con连接"""
        # hidapi 兜底断开
        if self._hid_left is not None:
            try:
                self._hid_left.disconnect()
            except Exception:
                pass
            self._hid_left = None
        if self._hid_right is not None:
            try:
                self._hid_right.disconnect()
            except Exception:
                pass
            self._hid_right = None

        def _close_pyjoycon(jc: JoyCon) -> None:
            try:
                jc._horizon_stop_reader = True
                jc._input_hooks = []
            except Exception:
                pass
            try:
                device = getattr(jc, "_joycon_device", None)
                if device is not None:
                    device.close()
            except Exception:
                pass
            reader_thread = getattr(jc, "_update_input_report_thread", None)
            if (
                reader_thread is not None
                and reader_thread is not threading.current_thread()
                and reader_thread.is_alive()
            ):
                reader_thread.join(timeout=0.5)

        if self.left_joycon:
            try:
                _close_pyjoycon(self.left_joycon)
                self.left_joycon = None
                print("[OK] Left Joy-Con disconnected")
            except Exception as e:
                print(f"[WARN] Error while disconnecting left Joy-Con: {e}")
        
        if self.right_joycon:
            try:
                _close_pyjoycon(self.right_joycon)
                self.right_joycon = None
                print("[OK] Right Joy-Con disconnected")
            except Exception as e:
                print(f"[WARN] Error while disconnecting right Joy-Con: {e}")

        with self._input_health_lock:
            for side in ("left", "right"):
                self._input_health[side]["connected"] = False
        

    def get_left_status(self) -> Optional[Dict[str, Any]]:
        """
        获取左Joy-Con状态
        
        Returns:
            dict: 包含按键、摇杆、陀螺仪等信息
        """
        # hidapi 兜底状态（结构保持与 pyjoycon 分支一致）
        if self.left_joycon is None and self._hid_left is not None:
            try:
                st = self._hid_left.get_state() or {}
                btn = st.get("buttons") or {}
                sx = float(st.get("stick_x", 0.0))
                sy = float(st.get("stick_y", 0.0))
                horizontal = int(max(0, min(4096, 2048 + sx * 2048)))
                vertical = int(max(0, min(4096, 2048 + sy * 2048)))
                # 关键：姿态模式的旋转控制依赖 gyro（而不是 roll/pitch/yaw）。
                # 如果这里返回空 dict，会导致上层把 gyro 解析为 0，从而“左手柄无 IMU 旋转”。
                gyro = st.get("gyro")
                accel = st.get("accel")
                try:
                    gx, gy, gz = float(gyro[0]), float(gyro[1]), float(gyro[2])
                except Exception:
                    gx = gy = gz = 0.0
                try:
                    ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
                except Exception:
                    ax = ay = az = 0.0
                return {
                    "buttons": {
                        "down": bool(btn.get("DOWN", False)),
                        "up": bool(btn.get("UP", False)),
                        "right": bool(btn.get("RIGHT", False)),
                        "left": bool(btn.get("LEFT", False)),
                        "l": bool(btn.get("L", False)),
                        "zl": bool(btn.get("ZL", False)),
                        "sr": bool(btn.get("SR", False) or btn.get("R_SR", False)),
                        "sl": bool(btn.get("SL", False) or btn.get("L_SL", False)),
                        "minus": bool(btn.get("MINUS", False)),
                        "capture": bool(btn.get("CAPTURE", False)),
                        # hidapi reader 使用 "STICK" 表示摇杆按下；pyjoycon 分支可能是 L_STICK
                        "left_stick": bool(btn.get("STICK", False) or btn.get("L_STICK", False)),
                    },
                    "analog_stick": {"horizontal": horizontal, "vertical": vertical},
                    # 与右手柄保持一致：显式提供 accel/gyro（上层姿态模式会统一做单位/滤波处理）
                    "accel": {"x": ax, "y": ay, "z": az},
                    "gyro": {"x": gx, "y": gy, "z": gz},
                    "_gyro_unit": "rad_s",
                    "battery": 0,
                    "_raw": st,
                }
            except Exception:
                return None

        if not self.left_joycon:
            return None
        
        try:
            status = self.left_joycon.get_status()
            
            # pyjoycon的按键数据可能在不同的位置，尝试多种方式获取
            buttons_data = status.get('buttons', {})
            if isinstance(buttons_data, dict) and 'left' in buttons_data:
                # 按键数据在 buttons.left 下
                left_buttons = buttons_data.get('left', {})
            else:
                # 直接在顶层
                left_buttons = status
            
            # 共享按键（如minus, capture等）可能在 buttons.shared 或顶层
            shared_buttons = buttons_data.get('shared', {}) if isinstance(buttons_data, dict) else {}
            
            def _norm_stick_0_4096(v: Any) -> int:
                """
                将不同来源/不同范围的摇杆值统一到 0..4096（中心≈2048）。
                - 已是 0..4096：直接裁剪（pyjoycon 标准格式，必须先于 -1..+1 检查，否则 0 会被误当作居中）
                - -1..+1 浮点：按比例映射到 0..4096
                - 0..255：按 8bit 映射到 0..4096
                兜底：返回 2048（居中），避免“缺字段=0”导致持续平移漂移。
                """
                try:
                    if v is None:
                        return 2048
                    # 某些实现可能直接给 dict（例如 {"horizontal":..,"vertical":..}），这里不处理
                    if isinstance(v, dict):
                        return 2048
                    fv = float(v)
                except Exception:
                    return 2048

                # 0..4096（pyjoycon 原始格式，必须最先检查；0=全左，2048=居中，4096=全右）
                if 0.0 <= fv <= 4096.0:
                    return int(max(0, min(4096, round(fv))))

                # -1..+1（或略超，hidapi 等归一化后的浮点）
                if -1.2 <= fv <= 1.2:
                    return int(max(0, min(4096, round(2048.0 + fv * 2048.0))))

                # 0..255
                if 0.0 <= fv <= 255.0:
                    # 0..255 -> 0..4096
                    return int(max(0, min(4096, round(fv / 255.0 * 4096.0))))

                # 其它异常范围：强制居中
                return 2048

            # pyjoycon 分支：使用 horizontal/vertical（兼容 x/y 等变体）
            try:
                ls = (status.get('analog-sticks', {}).get('left', {}) or {}) if isinstance(status, dict) else {}
                h_raw = ls.get('horizontal', ls.get('x', None)) if isinstance(ls, dict) else None
                v_raw = ls.get('vertical', ls.get('y', None)) if isinstance(ls, dict) else None
            except Exception:
                h_raw = v_raw = None
            horizontal = _norm_stick_0_4096(h_raw)
            vertical = _norm_stick_0_4096(v_raw)

            return {
                'buttons': {
                    'down': bool(left_buttons.get('down', 0)),
                    'up': bool(left_buttons.get('up', 0)),
                    'right': bool(left_buttons.get('right', 0)),
                    'left': bool(left_buttons.get('left', 0)),
                    'l': bool(left_buttons.get('l', 0)),
                    'zl': bool(left_buttons.get('zl', 0)),
                    # 兼容不同实现/固件的 SR/SL 命名
                    'sr': bool(
                        left_buttons.get('sr', 0)
                        or left_buttons.get('l-sr', 0)
                        or left_buttons.get('left-sr', 0)
                        or left_buttons.get('lsr', 0)
                        or shared_buttons.get('sr', 0)
                        or shared_buttons.get('l-sr', 0)
                        or buttons_data.get('sr', 0)
                    ),
                    'sl': bool(
                        left_buttons.get('sl', 0)
                        or left_buttons.get('l-sl', 0)
                        or left_buttons.get('left-sl', 0)
                        or left_buttons.get('lsl', 0)
                        or shared_buttons.get('sl', 0)
                        or shared_buttons.get('l-sl', 0)
                        or buttons_data.get('sl', 0)
                    ),
                    'minus': bool(shared_buttons.get('minus', 0) or buttons_data.get('minus', 0)),
                    'capture': bool(shared_buttons.get('capture', 0) or buttons_data.get('capture', 0)),
                    'left_stick': bool(
                        left_buttons.get('l-stick', 0) or
                        left_buttons.get('left-stick', 0) or 
                        left_buttons.get('stick', 0) or
                        left_buttons.get('lstick', 0) or
                        shared_buttons.get('l-stick', 0) or
                        shared_buttons.get('left-stick', 0) or
                        buttons_data.get('l-stick', 0)
                    ),
                },
                'analog_stick': {
                    # 统一范围：0..4096（中心=2048）
                    'horizontal': horizontal,
                    'vertical': vertical,
                },
                'accel': status.get('accel', {}),
                'gyro': self._correct_pyjoycon_gyro("left", status.get('gyro', {})),
                '_gyro_unit': 'raw',
                'battery': status.get('battery', 0),
                '_raw': status  # 保留原始数据用于调试
            }
        except Exception as e:
            print(f"[WARN] Failed to read left Joy-Con status: {e}")
            return None
    
    def get_right_status(self) -> Optional[Dict[str, Any]]:
        """
        获取右Joy-Con状态
        
        Returns:
            dict: 包含按键、摇杆、陀螺仪等信息
        """
        # hidapi 兜底状态（结构保持与 pyjoycon 分支一致）
        if self.right_joycon is None and self._hid_right is not None:
            try:
                st = self._hid_right.get_state() or {}
                btn = st.get("buttons") or {}
                sx = float(st.get("stick_x", 0.0))
                sy = float(st.get("stick_y", 0.0))
                horizontal = int(max(0, min(4096, 2048 + sx * 2048)))
                vertical = int(max(0, min(4096, 2048 + sy * 2048)))
                gyro = st.get("gyro")
                accel = st.get("accel")
                try:
                    gx, gy, gz = float(gyro[0]), float(gyro[1]), float(gyro[2])
                except Exception:
                    gx = gy = gz = 0.0
                try:
                    ax, ay, az = float(accel[0]), float(accel[1]), float(accel[2])
                except Exception:
                    ax = ay = az = 0.0
                return {
                    "buttons": {
                        "a": bool(btn.get("A", False)),
                        "b": bool(btn.get("B", False)),
                        "x": bool(btn.get("X", False)),
                        "y": bool(btn.get("Y", False)),
                        "r": bool(btn.get("R", False)),
                        "zr": bool(btn.get("ZR", False)),
                        "sr": bool(btn.get("SR", False) or btn.get("R_SR", False)),
                        "sl": bool(btn.get("SL", False) or btn.get("R_SL", False)),
                        "plus": bool(btn.get("PLUS", False)),
                        "home": bool(btn.get("HOME", False)),
                        # hidapi reader 使用 "STICK" 表示摇杆按下；pyjoycon 分支可能是 R_STICK
                        "right_stick": bool(btn.get("STICK", False) or btn.get("R_STICK", False)),
                    },
                    "analog_stick": {"horizontal": horizontal, "vertical": vertical},
                    # 这里暂按“原样浮点”返回；后续姿态模式会统一做单位/滤波处理
                    "accel": {"x": ax, "y": ay, "z": az},
                    "gyro": {"x": gx, "y": gy, "z": gz},
                    "_gyro_unit": "rad_s",
                    "battery": 0,
                    "_raw": st,
                }
            except Exception:
                return None

        if not self.right_joycon:
            return None
        
        try:
            status = self.right_joycon.get_status()
            
            # pyjoycon的按键数据可能在不同的位置，尝试多种方式获取
            buttons_data = status.get('buttons', {})
            if isinstance(buttons_data, dict) and 'right' in buttons_data:
                # 按键数据在 buttons.right 下
                right_buttons = buttons_data.get('right', {})
            else:
                # 直接在顶层
                right_buttons = status
            
            # 共享按键（如plus, home等）可能在 buttons.shared 或顶层
            shared_buttons = buttons_data.get('shared', {}) if isinstance(buttons_data, dict) else {}
            
            def _norm_stick_0_4096(v: Any) -> int:
                # 与 get_left_status 保持一致，避免左右表现不一致
                try:
                    if v is None:
                        return 2048
                    if isinstance(v, dict):
                        return 2048
                    fv = float(v)
                except Exception:
                    return 2048
                # 0..4096 必须先于 -1.2..1.2 检查（同上）
                if 0.0 <= fv <= 4096.0:
                    return int(max(0, min(4096, round(fv))))
                if -1.2 <= fv <= 1.2:
                    return int(max(0, min(4096, round(2048.0 + fv * 2048.0))))
                if 0.0 <= fv <= 255.0:
                    return int(max(0, min(4096, round(fv / 255.0 * 4096.0))))
                return 2048

            try:
                rs = (status.get('analog-sticks', {}).get('right', {}) or {}) if isinstance(status, dict) else {}
                h_raw = rs.get('horizontal', rs.get('x', None)) if isinstance(rs, dict) else None
                v_raw = rs.get('vertical', rs.get('y', None)) if isinstance(rs, dict) else None
            except Exception:
                h_raw = v_raw = None
            horizontal = _norm_stick_0_4096(h_raw)
            vertical = _norm_stick_0_4096(v_raw)

            def _btn(*keys: str) -> bool:
                """兼容不同实现的按钮键名（大小写/连字符/下划线）。"""
                for k in keys:
                    if right_buttons.get(k, 0):
                        return True
                    if shared_buttons.get(k, 0):
                        return True
                    if buttons_data.get(k, 0):
                        return True
                return False

            return {
                'buttons': {
                    'a': _btn('a', 'A'),
                    'b': _btn('b', 'B'),
                    'x': _btn('x', 'X'),
                    'y': _btn('y', 'Y'),
                    'r': _btn('r', 'R'),
                    'zr': _btn('zr', 'ZR', 'z-r', 'z_r'),
                    # 兼容不同实现/固件的 SR/SL 命名
                    'sr': _btn('sr', 'SR', 'r-sr', 'right-sr', 'rsr', 'r_sr', 'R_SR'),
                    'sl': _btn('sl', 'SL', 'r-sl', 'right-sl', 'rsl', 'r_sl', 'R_SL'),
                    'plus': _btn('plus', 'PLUS', '+'),
                    'home': _btn('home', 'HOME'),
                    'right_stick': bool(
                        right_buttons.get('r-stick', 0) or
                        right_buttons.get('right-stick', 0) or 
                        right_buttons.get('stick', 0) or
                        right_buttons.get('rstick', 0) or
                        shared_buttons.get('r-stick', 0) or
                        shared_buttons.get('right-stick', 0) or
                        buttons_data.get('r-stick', 0)
                    ),
                },
                'analog_stick': {
                    'horizontal': horizontal,
                    'vertical': vertical,
                },
                'accel': status.get('accel', {}),
                'gyro': self._correct_pyjoycon_gyro("right", status.get('gyro', {})),
                '_gyro_unit': 'raw',
                'battery': status.get('battery', 0),
                '_raw': status  # 保留原始数据用于调试
            }
        except Exception as e:
            print(f"[WARN] Failed to read right Joy-Con status: {e}")
            return None
    
    def start_monitoring(self, update_interval: float = 0.05):
        """
        开始监控Joy-Con输入
        
        Args:
            update_interval: 更新间隔（秒）
        """
        self.running = True
        print("\n[INFO] Start monitoring Joy-Con input (Ctrl+C to stop)")
        print("-" * 60)
        
        try:
            while self.running:
                # 读取左Joy-Con
                if self.left_joycon:
                    left_status = self.get_left_status()
                    if left_status:
                        self._process_status('LEFT', left_status)
                
                # 读取右Joy-Con
                if self.right_joycon:
                    right_status = self.get_right_status()
                    if right_status:
                        self._process_status('RIGHT', right_status)
                
                time.sleep(update_interval)
                
        except KeyboardInterrupt:
            print("\n\n[INFO] Stop monitoring")
        finally:
            self.running = False
    
    def _process_status(self, side: str, status: Dict[str, Any]):
        """
        处理Joy-Con状态数据
        
        Args:
            side: 'LEFT' 或 'RIGHT'
            status: 状态数据字典
        """
        # 处理按键
        buttons = status['buttons']
        for button_name, pressed in buttons.items():
            if pressed:
                print(f"[BTN] {side} - {button_name.upper()} pressed")
                if self.on_button_pressed:
                    self.on_button_pressed(side, button_name, pressed)
        
        # 处理摇杆
        stick = status['analog_stick']
        h, v = stick['horizontal'], stick['vertical']
        # 只在摇杆移动较大时输出（避免漂移噪音）
        if abs(h) > 500 or abs(v) > 500:
            print(f"[STICK] {side} - h: {h:5d}, v: {v:5d}")
            if self.on_stick_moved:
                self.on_stick_moved(side, h, v)
        
        # 陀螺仪数据（可选输出）
        # gyro = status['gyro']
        # if self.on_gyro_data:
        #     self.on_gyro_data(side, gyro)
    
    def stop_monitoring(self):
        """停止监控"""
        self.running = False
    
    def set_player_light(self, joycon: str, light_pattern: int):
        """
        设置玩家指示灯
        
        Args:
            joycon: 'left' 或 'right'
            light_pattern: 0-15 的灯光模式
        """
        try:
            if joycon.lower() == 'left' and self.left_joycon:
                self.left_joycon.set_player_lamp(light_pattern)
            elif joycon.lower() == 'right' and self.right_joycon:
                self.right_joycon.set_player_lamp(light_pattern)
            # hidapi 兜底：直接发子命令 0x30
            elif joycon.lower() == 'left' and self._hid_left is not None:
                try:
                    self._hid_left.set_player_light(int(light_pattern))
                except Exception:
                    pass
            elif joycon.lower() == 'right' and self._hid_right is not None:
                try:
                    self._hid_right.set_player_light(int(light_pattern))
                except Exception:
                    pass
        except Exception as e:
            print(f"[WARN] Failed to set player light: {e}")



