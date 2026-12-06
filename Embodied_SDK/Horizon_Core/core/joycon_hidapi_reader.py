#!/usr/bin/env python3
"""
JoyCon HID Reader（hidapi 读取实现）

说明：
- 子命令初始化：0x03 -> 0x30，0x40 -> 0x01
- stick：Windows 右手柄常见布局为字节 9-11
- IMU：从字节 13 开始取第一个样本，accel/gyro 缩放与互补滤波用于姿态估计
- 额外：为了项目内“基础控制”需要，也支持 left（pid=0x2006），其 stick 默认使用 6-8。
"""

from __future__ import annotations

import time
import threading
from typing import Dict, Any, Optional

import numpy as np

try:
    import hid  # type: ignore
except Exception as e:  # pragma: no cover
    hid = None  # type: ignore
    _HID_IMPORT_ERROR = str(e)


class JoyConHIDAPIReader:
    """使用 hidapi 读取 JoyCon HID 数据。"""

    VENDOR_ID = 0x057E
    PRODUCT_ID_JOYCON_R = 0x2007
    PRODUCT_ID_JOYCON_L = 0x2006

    IMU_SAMPLE_RATE = 200  # Hz（原实现给出的说明）

    def __init__(self, *, side: str = "right") -> None:
        side = str(side).strip().lower()
        if side not in ("left", "right"):
            side = "right"
        self.side = side

        self.device = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.keepalive_thread: Optional[threading.Thread] = None

        # IMU 原始数据（6轴）
        # 注意：
        # - *_raw 表示“未扣 gyro_offset”的原始物理量（单位已换算到 rad/s / g）
        # - gyro/accel 表示“对外输出”的量（gyro 已扣 gyro_offset）
        self.gyro_raw = np.array([0.0, 0.0, 0.0], dtype=float)   # rad/s
        self.accel_raw = np.array([0.0, 0.0, 0.0], dtype=float)  # g
        self.gyro = np.array([0.0, 0.0, 0.0], dtype=float)       # rad/s (bias-corrected)
        self.accel = np.array([0.0, 0.0, 0.0], dtype=float)      # g

        # 按钮/摇杆
        self.buttons: Dict[str, bool] = {}
        self.stick_x = 0.0
        self.stick_y = 0.0

        # 姿态估计（rad）
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

        # 校准数据
        self.gyro_offset = np.array([0.0, 0.0, 0.0], dtype=float)
        self.roll_offset = 0.0

        # 互补滤波器参数
        self.alpha = 0.55
        # dt 将在解析输入包时按时间戳动态更新（更稳，避免 0.01 与 200Hz 不匹配）
        self.dt = 1.0 / float(self.IMU_SAMPLE_RATE)

        # 低通滤波器参数
        self.lpf_alpha = 0.08
        self.lpf_roll_prev = 0.0
        self.lpf_pitch_prev = 0.0

        # yaw 积分（简化版）
        self.yaw_integrated = 0.0
        # roll/pitch gyro 积分状态（用于互补滤波的“gyro 预测项”）
        self.roll_gyro_integrated = 0.0
        self.pitch_gyro_integrated = 0.0

        # IMU 时间戳（用于动态 dt）
        self._last_imu_t: Optional[float] = None

        # roll 缩放（历史兼容：默认 1.0，不再做额外放大，避免出现 -126° 这类异常初值）
        self.roll_scale = 1.0

        # 包计数器（子命令）
        self.packet_number = 0

        self.lock = threading.Lock()
        # 输入包时间戳：用于判断是否“长时间无输入”从而触发 keepalive
        self._last_input_t = 0.0
        # 安全 watchdog 只接受真实 0x30 输入报告，并使用单调时钟。
        self._last_input_monotonic = 0.0
        self._input_sequence = 0
        # keepalive：当一段时间未收到 0x30 输入包时，轻量发送一次子命令以维持连接/唤醒
        self.keepalive_idle_s = 2.5
        self.keepalive_period_s = 1.0
        # 调试输出（默认关闭）
        self.debug_log = False
        self.on_raw_report = None
        # left 摇杆字节布局在不同驱动/绑定下可能出现在 6-8 或 9-11。
        # 为保证“基础笛卡尔平移直线”，这里对 left 做一次性锁定。
        self._left_stick_base: Optional[int] = None
        self._left_stick_base_logged = False

    def _do_open(self) -> bool:
        """
        执行 HID 打开，返回是否成功（不抛异常）。
        关键：每次 open_path 尝试都使用新的 device 对象，避免失败后复用导致右手柄无法打开。
        """
        try:
            pid = self.PRODUCT_ID_JOYCON_R if self.side == "right" else self.PRODUCT_ID_JOYCON_L
            infos = hid.enumerate(self.VENDOR_ID, pid) or []
            # 逐个 path 尝试，每次创建新的 device 对象（避免 failed open 后对象状态异常）
            for info in infos:
                path = info.get("path")
                if not path:
                    continue
                d = hid.device()
                try:
                    d.open_path(path)
                    d.set_nonblocking(0)
                    self.device = d
                    return True
                except Exception:
                    try:
                        d.close()
                    except Exception:
                        pass
                    continue
            # 兜底：用 vid/pid 打开（适用于单设备场景）
            d = hid.device()
            try:
                d.open(self.VENDOR_ID, pid)
                d.set_nonblocking(0)
                self.device = d
                return True
            except Exception:
                try:
                    d.close()
                except Exception:
                    pass
            return False
        except Exception:
            return False

    def connect(self) -> bool:
        """连接 JoyCon（含重试，蓝牙设备有时需短暂就绪时间）"""
        if hid is None:  # pragma: no cover
            print(f"❌ hidapi 不可用: {_HID_IMPORT_ERROR}")
            return False
        for attempt in range(2):
            try:
                if self._do_open():
                    self._enable_imu()
                    self.running = True
                    self._last_input_t = time.time()
                    self._last_input_monotonic = 0.0
                    self._input_sequence = 0
                    self.thread = threading.Thread(target=self._read_loop, daemon=True)
                    self.thread.start()
                    self.keepalive_thread = threading.Thread(target=self._keepalive_loop, daemon=True)
                    self.keepalive_thread.start()
                    print(f"[OK] {self.side.capitalize()} Joy-Con connected (hidapi)")
                    return True
            except Exception as e:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                print(f"❌ 连接失败 ({self.side} hidapi): {e}")
                return False
        print(f"❌ 连接失败 ({self.side} hidapi): open failed")
        return False

    def _send_subcommand(self, subcommand: int, data: list[int]) -> bool:
        """发送子命令"""
        try:
            if not self.device:
                return False
            packet = [0x01]
            packet += [self.packet_number & 0xFF]
            packet += [0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40]
            packet += [int(subcommand) & 0xFF]
            packet += [int(x) & 0xFF for x in (data or [])]
            packet += [0x00] * (64 - len(packet))
            self.device.write(bytes(packet))
            self.packet_number = (self.packet_number + 1) & 0xFF
            time.sleep(0.05)
            return True
        except Exception:
            return False

    def _enable_imu(self) -> bool:
        """启用 IMU（完整初始化流程）"""
        try:
            self.packet_number = 0
            if not self._send_subcommand(0x03, [0x30]):
                return False
            if not self._send_subcommand(0x40, [0x01]):
                return False
            return True
        except Exception:
            return False

    def _read_loop(self) -> None:
        while self.running:
            try:
                if not self.device:
                    time.sleep(0.01)
                    continue
                # 100ms 超时：避免 read 永久阻塞，便于及时退出
                data = self.device.read(64, timeout_ms=100)
                if data and len(data) >= 49 and data[0] == 0x30:
                    self._last_input_t = time.time()
                    self._last_input_monotonic = time.monotonic()
                    self._input_sequence += 1
                    self._parse_input_report(data)
                    callback = self.on_raw_report
                    if callable(callback):
                        try:
                            callback(
                                self.side,
                                bytes(data),
                                float(self._last_input_monotonic),
                                int(self._input_sequence),
                            )
                        except Exception:
                            pass
            except Exception:
                time.sleep(0.01)

    def _keepalive_loop(self) -> None:
        """
        keepalive 逻辑：
        - 正常情况下 Joy-Con 会持续上报 0x30；此时无需额外发包。
        - 若长时间没有收到输入（例如某些绑定/驱动下 idle 会停报/休眠），则发送一次轻量子命令做“唤醒/维持”。
        """
        while self.running:
            try:
                time.sleep(max(0.1, float(self.keepalive_period_s)))
                if not self.running:
                    break
                if not self.device:
                    continue
                idle_s = float(self.keepalive_idle_s)
                if idle_s <= 0:
                    continue
                last_t = float(self._last_input_t or 0.0)
                if (time.time() - last_t) >= idle_s:
                    # 轻量 poke：重复设置 report mode（对 Joy-Con 来说是幂等的）
                    self._send_subcommand(0x03, [0x30])
            except Exception:
                # 不刷屏；下次循环再试
                continue

    def _parse_input_report(self, data) -> None:
        with self.lock:
            # buttons
            if self.side == "right":
                buttons_right = data[3]
                self.buttons = {
                    "Y": bool(buttons_right & 0x01),
                    "X": bool(buttons_right & 0x02),
                    "B": bool(buttons_right & 0x04),
                    "A": bool(buttons_right & 0x08),
                    "R": bool(buttons_right & 0x40),
                    "ZR": bool(buttons_right & 0x80),
                    "HOME": bool(data[4] & 0x10),
                    "STICK": bool(data[4] & 0x04),
                    # 速度+（右 Joy-Con 的 + 键在共享按键字节）
                    "PLUS": bool(data[4] & 0x02),
                }
            else:
                # left：按标准 0x30 布局解析方向键/L/ZL + shared
                b4 = data[4]
                b5 = data[5]
                self.buttons = {
                    "DOWN": bool(b5 & 0x01),
                    "UP": bool(b5 & 0x02),
                    "RIGHT": bool(b5 & 0x04),
                    "LEFT": bool(b5 & 0x08),
                    "L": bool(b5 & 0x40),
                    "ZL": bool(b5 & 0x80),
                    "MINUS": bool(b4 & 0x01),
                    "CAPTURE": bool(b4 & 0x20),
                    "STICK": bool(b4 & 0x08),
                }

            # stick
            if self.side == "right":
                # Windows 右手柄常见布局：stick 在 9-11
                stick_raw = data[9] | ((data[10] & 0x0F) << 8)
                stick_x = (stick_raw - 2048) / 2048.0
                stick_y_raw = (data[10] >> 4) | (data[11] << 4)
                stick_y = (stick_y_raw - 2048) / 2048.0
            else:
                # left：大多数情况下在 6-8，但 Windows 某些驱动/绑定会把它放到 9-11。
                # 这里对 left 做“自检并锁定”，避免读错造成 XY 轴混入 -> 笛卡尔不直线。
                def _decode(base: int) -> tuple[float, float]:
                    sr = data[base] | ((data[base + 1] & 0x0F) << 8)
                    sx = (sr - 2048) / 2048.0
                    syr = (data[base + 1] >> 4) | (data[base + 2] << 4)
                    sy = (syr - 2048) / 2048.0
                    return float(np.clip(sx, -1.0, 1.0)), float(np.clip(sy, -1.0, 1.0))

                sx6, sy6 = _decode(6)
                sx9, sy9 = _decode(9)

                if self._left_stick_base not in (6, 9):
                    # 选择“更像在动的那组”。若两组都很小（回中附近），优先 6-8（常见布局）。
                    mag6 = abs(sx6) + abs(sy6)
                    mag9 = abs(sx9) + abs(sy9)
                    move_thr = 0.12
                    if (mag6 >= move_thr) or (mag9 >= move_thr):
                        self._left_stick_base = 6 if mag6 >= mag9 else 9
                    else:
                        self._left_stick_base = 6

                if int(self._left_stick_base) == 6:
                    stick_x, stick_y = sx6, sy6
                else:
                    stick_x, stick_y = sx9, sy9

                # 只打印一次，便于现场确认（不刷屏）
                if not self._left_stick_base_logged:
                    try:
                        if bool(self.debug_log):
                            print(f"[HID] Left Joy-Con stick_base locked at {int(self._left_stick_base)}")
                    except Exception:
                        pass
                    self._left_stick_base_logged = True

            self.stick_x = float(np.clip(stick_x, -1.0, 1.0))
            self.stick_y = float(np.clip(stick_y, -1.0, 1.0))

            # IMU（取第一个样本）
            imu_offset = 13
            accel_x_raw = int.from_bytes(data[imu_offset : imu_offset + 2], "little", signed=True)
            accel_y_raw = int.from_bytes(data[imu_offset + 2 : imu_offset + 4], "little", signed=True)
            accel_z_raw = int.from_bytes(data[imu_offset + 4 : imu_offset + 6], "little", signed=True)

            gyro_x_raw = int.from_bytes(data[imu_offset + 6 : imu_offset + 8], "little", signed=True)
            gyro_y_raw = int.from_bytes(data[imu_offset + 8 : imu_offset + 10], "little", signed=True)
            gyro_z_raw = int.from_bytes(data[imu_offset + 10 : imu_offset + 12], "little", signed=True)

            ACCEL_SCALE = 4096.0  # LSB/g
            self.accel_raw[0] = accel_x_raw / ACCEL_SCALE
            self.accel_raw[1] = accel_y_raw / ACCEL_SCALE
            self.accel_raw[2] = accel_z_raw / ACCEL_SCALE
            self.accel[:] = self.accel_raw[:]

            GYRO_SCALE = 13.371  # LSB/(°/s)
            self.gyro_raw[0] = (gyro_x_raw / GYRO_SCALE) * (np.pi / 180.0)
            self.gyro_raw[1] = (gyro_y_raw / GYRO_SCALE) * (np.pi / 180.0)
            self.gyro_raw[2] = (gyro_z_raw / GYRO_SCALE) * (np.pi / 180.0)

            # 动态 dt：按输入包到达时间估计（clamp 防止抖动）
            now = time.time()
            if self._last_imu_t is None:
                dt = float(self.dt)
            else:
                dt = float(now - float(self._last_imu_t))
            self._last_imu_t = now
            # 经验 clamp：Joy-Con 常见 200Hz（0.005s），这里给一定范围以适配不同驱动/丢帧
            self.dt = float(min(0.02, max(0.002, dt)))

            # 对外输出：gyro 扣除偏置
            self.gyro[:] = (self.gyro_raw - self.gyro_offset)
            self._update_attitude()

    def _update_attitude(self) -> None:
        ax = self.accel[0] * np.pi
        ay = self.accel[1] * np.pi
        az = self.accel[2] * np.pi

        gx, gy, gz = float(self.gyro[0]), float(self.gyro[1]), float(self.gyro[2])

        roll_acc = float(np.arctan2(ay, -az))
        pitch_acc = float(np.arctan2(ax, float(np.sqrt(ay**2 + az**2))))

        # gyro 积分（保持状态，不要每帧从 0 开始）
        self.pitch_gyro_integrated = float(self.pitch_gyro_integrated) + float(gy) * float(self.dt)
        self.roll_gyro_integrated = float(self.roll_gyro_integrated) - float(gx) * float(self.dt)  # 关键：减号

        self.pitch = float(self.alpha) * float(self.pitch_gyro_integrated) + (1.0 - float(self.alpha)) * float(pitch_acc)
        self.roll = float(self.alpha) * float(self.roll_gyro_integrated) + (1.0 - float(self.alpha)) * float(roll_acc)

        self.pitch = self.lpf_alpha * self.pitch + (1 - self.lpf_alpha) * self.lpf_pitch_prev
        self.roll = self.lpf_alpha * self.roll + (1 - self.lpf_alpha) * self.lpf_roll_prev

        self.lpf_pitch_prev = self.pitch
        self.lpf_roll_prev = self.roll

        self.yaw_integrated += gz * self.dt
        # 将 yaw wrap 到 [-pi, pi]，避免长时间积分导致数值过大
        try:
            self.yaw = float(np.arctan2(np.sin(-self.yaw_integrated), np.cos(-self.yaw_integrated)))
        except Exception:
            self.yaw = -self.yaw_integrated

        # 可选 roll 缩放（默认 1.0）
        try:
            self.roll = float(self.roll) * float(self.roll_scale)
        except Exception:
            pass

    def calibrate(self, samples: int = 100) -> None:
        """校准陀螺偏移"""
        samples = int(samples)
        if samples <= 0:
            samples = 100
        # 让设备进入稳定输出（避免刚连接第一批包不稳）
        time.sleep(0.25)

        gyro_samples = []
        for _ in range(samples):
            with self.lock:
                # 关键修复：必须用“未扣偏置”的 gyro_raw 做零偏估计；
                # 若用 self.gyro（已扣偏置），二次校准会把 offset 拉回 0，导致漂移/异常。
                gyro_samples.append(self.gyro_raw.copy())
            time.sleep(0.01)

        try:
            self.gyro_offset = np.mean(gyro_samples, axis=0)
        except Exception:
            self.gyro_offset = np.array([0.0, 0.0, 0.0], dtype=float)

        time.sleep(0.2)
        with self.lock:
            ax = self.accel[0] * np.pi
            ay = self.accel[1] * np.pi
            az = self.accel[2] * np.pi
            roll_initial = np.arctan2(ay, -az)
            pitch_initial = np.arctan2(ax, np.sqrt(ay**2 + az**2))
            self.roll = float(roll_initial)
            self.pitch = float(pitch_initial)
            self.yaw = 0.0
            self.yaw_integrated = 0.0
            self.roll_gyro_integrated = float(self.roll)
            self.pitch_gyro_integrated = float(self.pitch)
            self.lpf_roll_prev = self.roll
            self.lpf_pitch_prev = self.pitch
            self.roll_offset = 0.0
            self._last_imu_t = None

    def get_state(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "gyro": self.gyro.copy(),
                "accel": self.accel.copy(),
                "gyro_raw": self.gyro_raw.copy(),
                "accel_raw": self.accel_raw.copy(),
                "roll": float(self.roll),
                "pitch": float(self.pitch),
                "yaw": float(self.yaw),
                "gyro_offset": self.gyro_offset.copy(),
                "dt": float(self.dt),
                "stick_x": float(self.stick_x),
                "stick_y": float(self.stick_y),
                "buttons": dict(self.buttons or {}),
            }

    def get_input_health(self) -> Dict[str, Any]:
        """返回真实 HID 输入报告的连接状态和新鲜度快照。"""
        with self.lock:
            last_input = float(self._last_input_monotonic or 0.0)
            sequence = int(self._input_sequence or 0)
            connected = bool(self.running and self.device is not None)
        age_s = time.monotonic() - last_input if last_input > 0.0 else float("inf")
        return {
            "connected": connected,
            "last_input_monotonic": last_input,
            "age_s": max(0.0, float(age_s)),
            "sequence": sequence,
            "source": "hidapi",
            "supported": True,
        }

    def set_player_light(self, light_pattern: int) -> bool:
        """
        设置玩家灯（Joy-Con 子命令 0x30）。
        light_pattern: 0~15，bit0~bit3 分别对应 1~4 号灯。
        """
        try:
            lp = int(light_pattern) & 0x0F
        except Exception:
            lp = 0
        return bool(self._send_subcommand(0x30, [lp]))

    def disconnect(self) -> None:
        self.running = False
        try:
            if self.thread:
                self.thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.keepalive_thread:
                self.keepalive_thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.device:
                self.device.close()
        except Exception:
            pass
        self.device = None

