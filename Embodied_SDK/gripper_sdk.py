#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
夹爪 SDK（UCP/OmniCAN 硬件保护模式）
=================================

说明
----
当前主版本已将电机控制底层下沉到 OmniCAN（UCP 协议）。因此夹爪应当像普通电机一样控制：
- 固定电机 ID = 7
- 力矩模式（本质电流控制）：通过 `ZDTMotorController.set_torque()` 下发

对外只提供两个动作：
- clamp(): 夹紧（持续夹持）
- open():  张开（固定流程：反向运行 1 秒）

安全限制（软件硬限制）
--------------------
- 默认电流 1200mA
- 电流硬限幅：不超过 2000mA（任何入口都不会发送超过该值的电流）
- open() 反向运行 1 秒：固定（经测试验证）
"""

from __future__ import annotations

from typing import Dict, Optional, Any, Tuple, Callable
import math
import os
import threading
import time

from .Horizon_Core import gateway as horizon_gateway
import logging

from .Horizon_Core.Control_SDK.Control_Core.ucp_connection_pool import UcpConnectionPool
from .Horizon_Core.Control_SDK.Control_Core.ucp_sdk import opcodes

# ----------------------------
# 安全参数（强约束）
# ----------------------------
DEFAULT_CURRENT_MA = 1200
MAX_SAFE_CURRENT_MA = 2000
DEFAULT_CLOSE_TIMEOUT_S = 30.0


def _clamp_safe_current_ma(value: int) -> int:
    """将电流限制在安全范围内（0..MAX_SAFE_CURRENT_MA），超限强制限幅。"""
    try:
        v = abs(int(value))
    except Exception:
        v = DEFAULT_CURRENT_MA
    return min(MAX_SAFE_CURRENT_MA, v)


def _normalize_close_timeout_s(value: Optional[float]) -> float:
    raw_value = os.environ.get("HORIZON_GRIPPER_CLOSE_TIMEOUT_S", DEFAULT_CLOSE_TIMEOUT_S) if value is None else value
    try:
        timeout_s = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("夹爪闭合保护时间必须是正数秒") from exc
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("夹爪闭合保护时间必须是正数秒")
    return timeout_s


class ZDTGripperSDK:
    # ZDT realtime position is encoded in 0.1-degree increments.
    _POSITION_STATE_EPSILON_DEG = 0.11

    """
    夹爪控制 SDK（内部电机ID=7，UCP 硬件保护模式）。

    推荐用法：直接传入已连接的电机实例（来自“连接电机”逻辑）：
        gripper = ZDTGripperSDK(motor=motors[7])

    也支持独立创建（不推荐用于 GUI 主流程，仅供脚本/测试兜底）：
        gripper = ZDTGripperSDK(port="COM31", baudrate=115200)
    """

    def __init__(
        self,
        *,
        motor: Optional[Any] = None,
        port: Optional[str] = None,
        baudrate: int = 115200,
        motor_id: int = 7,
        close_timeout_s: Optional[float] = None,
        on_close_timeout: Optional[Callable[[bool, str], None]] = None,
    ) -> None:
        self.motor_id = int(motor_id)
        self._owns_motor = False
        self._silence_motor_logs = (self.motor_id == 7)
        self._open_position_deg: Optional[float] = None
        self._open_limit_side: Optional[str] = None
        self._open_reference_pending = False
        self._last_commanded_action = "unknown"
        self._action_lock = threading.RLock()
        self._timeout_lock = threading.RLock()
        self._close_timeout_s = _normalize_close_timeout_s(close_timeout_s)
        self._close_timeout_timer: Optional[threading.Timer] = None
        self._close_timeout_generation = 0
        self._close_timeout_active = False
        self._last_close_current_ma = DEFAULT_CURRENT_MA
        self._on_close_timeout = on_close_timeout if callable(on_close_timeout) else None

        if motor is not None:
            self._motor = motor
            self._owns_motor = False
        else:
            if not port:
                raise ValueError("未提供 motor 时必须提供 port（OmniCAN 串口）")
            self._motor = horizon_gateway.create_motor_controller(
                motor_id=self.motor_id,
                port=str(port),
                baudrate=int(baudrate),
            )
            self._owns_motor = True

        # 对外禁止暴露夹爪内部电机 ID：静默 7 号电机的底层日志
        self._maybe_silence_motor_logger()

    def _maybe_silence_motor_logger(self) -> None:
        if not self._silence_motor_logs:
            return
        try:
            lg = logging.getLogger(f"ZDTMotorController[ID:{self.motor_id}]")
            lg.disabled = True
            lg.propagate = False
            lg.setLevel(logging.CRITICAL)
        except Exception:
            pass

    def _release_stall_protection(self) -> None:
        """尽量清除堵转保护，提升张开/闭合的鲁棒性（尤其在用户手动干预时）。"""
        try:
            if hasattr(self._motor, "release_stall_protection"):
                self._motor.release_stall_protection()
            elif hasattr(self._motor, "trigger_actions") and hasattr(self._motor.trigger_actions, "release_stall_protection"):
                self._motor.trigger_actions.release_stall_protection()
        except Exception:
            pass

    def _safe_motor_stop(self) -> None:
        """停止：失败不抛（与 emergency_stop 一致），避免总线瞬时 status=3 导致 open() 整段中断。"""
        try:
            self._motor.stop()
        except Exception:
            try:
                if hasattr(self._motor, "control_actions"):
                    self._motor.control_actions.stop()
            except Exception:
                pass

    def _safe_motor_disable(self) -> None:
        try:
            self._motor.disable()
        except Exception:
            try:
                if hasattr(self._motor, "control_actions"):
                    self._motor.control_actions.disable()
            except Exception:
                pass

    def _motor_enable_once(self) -> None:
        try:
            self._motor.enable()
        except Exception:
            if hasattr(self._motor, "control_actions"):
                self._motor.control_actions.enable()
            else:
                raise

    def _enable_with_retry(self, *, attempts: int = 4) -> None:
        """使能：释放堵转 + 可选再 stop 清状态后重试，缓解 0x3002 / 总线争用。"""
        last_err: Optional[Exception] = None
        n = max(1, int(attempts))
        for i in range(n):
            try:
                self._release_stall_protection()
                if i > 0:
                    self._safe_motor_stop()
                    time.sleep(0.06 + 0.07 * i)
                self._motor_enable_once()
                return
            except Exception as e:
                last_err = e
                time.sleep(0.08 + 0.06 * i)
        if last_err is not None:
            raise last_err

    def _resolve_port_baud(self) -> Tuple[str, int]:
        motor = self._motor
        port = getattr(motor, "port", None)
        baud = getattr(motor, "baudrate", 115200)
        if not port:
            raise RuntimeError("夹爪电机缺少串口信息，无法独占总线")
        return str(port), int(baud)

    def _with_bus_session(self):
        port, baud = self._resolve_port_baud()
        return UcpConnectionPool.instance().port_io_session(port, baud)

    # ----------------- 连接 -----------------
    def connect(self) -> None:
        """连接夹爪电机（仅当本实例自行创建 motor 时才会连接）。"""
        if self._owns_motor and hasattr(self._motor, "connect"):
            self._motor.connect()

    def disconnect(self) -> None:
        """断开夹爪电机（仅当本实例自行创建 motor 时才会断开）。"""
        self.cancel_close_timeout()
        if self._owns_motor and hasattr(self._motor, "disconnect"):
            self._motor.disconnect()

    @property
    def close_timeout_s(self) -> float:
        with self._timeout_lock:
            return float(self._close_timeout_s)

    def set_close_timeout(self, timeout_s: float) -> float:
        normalized = _normalize_close_timeout_s(timeout_s)
        with self._timeout_lock:
            self._close_timeout_s = normalized
            was_active = self._close_timeout_active
            current_ma = self._last_close_current_ma
        if was_active:
            self._arm_close_timeout(current_ma)
        return normalized

    def cancel_close_timeout(self) -> None:
        with self._timeout_lock:
            timer = self._close_timeout_timer
            self._close_timeout_timer = None
            self._close_timeout_active = False
            self._close_timeout_generation += 1
        if timer is not None:
            timer.cancel()

    def _arm_close_timeout(self, current_ma: int) -> None:
        with self._timeout_lock:
            previous = self._close_timeout_timer
            self._close_timeout_generation += 1
            generation = self._close_timeout_generation
            self._close_timeout_active = True
            self._last_close_current_ma = _clamp_safe_current_ma(current_ma)
            timer = threading.Timer(self._close_timeout_s, self._handle_close_timeout, args=(generation, self._last_close_current_ma))
            timer.daemon = True
            self._close_timeout_timer = timer
        if previous is not None:
            previous.cancel()
        timer.start()

    def _handle_close_timeout(self, generation: int, current_ma: int) -> None:
        ok = False
        error = ""
        with self._action_lock:
            with self._timeout_lock:
                if generation != self._close_timeout_generation or not self._close_timeout_active:
                    return
                self._close_timeout_timer = None
                self._close_timeout_active = False
            try:
                self._open_impl(current_ma=current_ma)
                ok = True
            except Exception as exc:
                error = str(exc).strip() or "夹爪超时自动张开失败"
                self._safe_motor_stop()
                self._safe_motor_disable()
                self._last_commanded_action = "timeout_stop"
                logging.getLogger(__name__).exception("夹爪闭合超时后自动张开失败")
        if self._on_close_timeout is not None:
            try:
                self._on_close_timeout(ok, error)
            except Exception:
                logging.getLogger(__name__).exception("夹爪闭合超时回调执行失败")

    def is_connected(self) -> bool:
        # UCP 控制器内部用 _connected 标志；同时有 client 连接池
        try:
            if hasattr(self._motor, "_connected"):
                return bool(getattr(self._motor, "_connected"))
            if hasattr(self._motor, "client"):
                return getattr(self._motor, "client", None) is not None
        except Exception:
            return False
        return True

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()

    def _read_position_deg(self) -> Optional[float]:
        motor = self._motor
        raw_reader = getattr(motor, "_request", None)
        parser = getattr(motor, "parser", None)
        if not callable(raw_reader):
            motor = getattr(motor, "_impl", motor)
            raw_reader = getattr(motor, "_request", None)
            parser = getattr(motor, "parser", parser)
        if callable(raw_reader) and parser is not None:
            try:
                response = raw_reader(
                    opcodes.READ_REALTIME_POSITION,
                    timeout_ms=300,
                    suppress_err_log=True,
                )
                if int(getattr(response, "status", 1) or 0) == 0:
                    return float(parser.parse_position(getattr(response, "data", b"") or b"") or 0.0)
            except Exception:
                pass
        try:
            getter = getattr(self._motor, "get_position", None)
            if callable(getter):
                return float(getter())
            reader = getattr(self._motor, "read_parameters", None)
            getter = getattr(reader, "get_position", None)
            if callable(getter):
                return float(getter())
        except Exception:
            return None
        return None

    def _read_status_flags(self) -> Dict[str, Any]:
        try:
            getter = getattr(self._motor, "get_motor_status", None)
            if not callable(getter):
                reader = getattr(self._motor, "read_parameters", None)
                getter = getattr(reader, "get_motor_status", None)
            status = getter() if callable(getter) else None
            if status is None:
                return {}
            if isinstance(status, dict):
                value = status
            else:
                value = {
                    "enabled": getattr(status, "enabled", None),
                    "in_position": getattr(status, "in_position", None),
                    "stalled": getattr(status, "stalled", None),
                    "stall_protection": getattr(status, "stall_protection", None),
                    "left_limit": getattr(status, "left_limit", None),
                    "right_limit": getattr(status, "right_limit", None),
                    "raw_flags": getattr(status, "raw_flags", None),
                }
            return {key: item for key, item in value.items() if item is not None}
        except Exception:
            return {}

    def _capture_open_reference(self) -> Dict[str, Any]:
        # Motor-7 feedback can lag by one cache sample immediately after open.
        # Use the newest of several realtime reads so the previous closed
        # position is never stored as the new open reference.
        position_deg = None
        for sample_index in range(3):
            latest_position = self._read_position_deg()
            if latest_position is not None:
                position_deg = latest_position
            if sample_index < 2:
                time.sleep(0.02)
        flags = self._read_status_flags()
        left_limit = bool(flags.get("left_limit", False))
        right_limit = bool(flags.get("right_limit", False))
        if left_limit != right_limit:
            self._open_limit_side = "left" if left_limit else "right"
        else:
            self._open_limit_side = None
        self._open_position_deg = position_deg
        state = self.read_physical_state()
        observed_position = state.get("position_deg")
        if self._open_limit_side is None and observed_position is not None:
            self._open_position_deg = float(observed_position)
            state["state"] = "open"
            state["source"] = "motor7_realtime_position"
            state["open_reference_deg"] = self._open_position_deg
            state["position_delta_from_open_deg"] = 0.0
        return state

    def read_physical_state(self) -> Dict[str, Any]:
        """Read the real motor-7 open/closed state without using current."""
        observed_at = time.time()
        position_deg = self._read_position_deg()
        flags = self._read_status_flags()
        left_limit = bool(flags.get("left_limit", False))
        right_limit = bool(flags.get("right_limit", False))

        if self._open_reference_pending and position_deg is not None:
            self._open_position_deg = float(position_deg)
            self._open_limit_side = (
                "left" if left_limit else "right" if right_limit else None
            ) if left_limit != right_limit else None
            self._open_reference_pending = False

        state = "unknown"
        source = "motor7_realtime_unavailable"
        delta_deg = None

        if self._open_limit_side in {"left", "right"} and flags:
            open_limit_active = left_limit if self._open_limit_side == "left" else right_limit
            state = "open" if open_limit_active else "closed"
            source = "motor7_realtime_limit"
        elif self._open_position_deg is not None and position_deg is not None:
            delta_deg = abs(float(position_deg) - float(self._open_position_deg))
            state = "open" if delta_deg <= self._POSITION_STATE_EPSILON_DEG else "closed"
            source = "motor7_realtime_position"
        if self._open_position_deg is not None and position_deg is not None:
            delta_deg = abs(float(position_deg) - float(self._open_position_deg))

        return {
            "state": state,
            "fresh": bool(flags) or position_deg is not None,
            "source": source,
            "position_deg": position_deg,
            "open_reference_deg": self._open_position_deg,
            "position_delta_from_open_deg": delta_deg,
            "open_limit_side": self._open_limit_side,
            "left_limit": left_limit,
            "right_limit": right_limit,
            "enabled": flags.get("enabled"),
            "stalled": flags.get("stalled"),
            "stall_protection": flags.get("stall_protection"),
            "raw_flags": flags.get("raw_flags"),
            "last_commanded_action": self._last_commanded_action,
            "observed_at": observed_at,
        }

    # ----------------- 对外动作接口（只保留两个） -----------------
    def clamp(self, current_ma: int = DEFAULT_CURRENT_MA, *, slope_ma_s: int = 1000) -> None:
        """
        夹紧（力矩/电流模式）；达到闭合保护时间后自动张开。
        """
        with self._action_lock:
            self.cancel_close_timeout()
            with self._with_bus_session():
                cur = _clamp_safe_current_ma(current_ma)
                self._maybe_silence_motor_logger()
                self._safe_motor_stop()
                time.sleep(0.03)
                self._enable_with_retry()
                time.sleep(0.05)
                self._motor.set_torque(int(+cur), slope=int(slope_ma_s))
                self._open_reference_pending = False
                self._last_commanded_action = "close"
            self._arm_close_timeout(cur)

    def close(self, current_ma: int = DEFAULT_CURRENT_MA) -> None:
        """兼容旧接口：close() 等同于 clamp()。"""
        self.clamp(current_ma=current_ma)

    def open(
        self,
        current_ma: int = DEFAULT_CURRENT_MA,
        *,
        slope_ma_s: int = 1000,
        settle_s: float = 0.0,
    ) -> None:
        """
        张开（固定流程：反向运行 1 秒）。
        """
        with self._action_lock:
            self.cancel_close_timeout()
            self._open_impl(current_ma=current_ma, slope_ma_s=slope_ma_s, settle_s=settle_s)

    def _open_impl(
        self,
        current_ma: int = DEFAULT_CURRENT_MA,
        *,
        slope_ma_s: int = 1000,
        settle_s: float = 0.0,
    ) -> None:
        with self._with_bus_session():
            cur = _clamp_safe_current_ma(current_ma)
            self._maybe_silence_motor_logger()
            self._release_stall_protection()

            # stop -> enable -> reverse torque 1s -> stop -> disable -> enable
            self._safe_motor_stop()
            # 起始等待尽量缩短：避免出现“刚点张开瞬间没力→用户手动掰动→触发保护”的窗口
            time.sleep(max(0.0, float(settle_s)))

            self._enable_with_retry()
            time.sleep(0.02)

            # 固定反向 1 秒（按你测试验证的流程保留“双下发”）
            self._motor.set_torque(int(-cur), slope=int(slope_ma_s))
            time.sleep(0.05)
            self._motor.set_torque(int(-cur), slope=int(slope_ma_s))
            time.sleep(1.0)

            self._safe_motor_stop()
            time.sleep(max(0.0, float(settle_s)))

            self._safe_motor_disable()
            time.sleep(max(0.0, float(settle_s)))
            self._enable_with_retry()
            time.sleep(max(0.0, float(settle_s)))
            # 再次尝试清除堵转保护（若用户在张开过程中手动反向掰动）
            self._release_stall_protection()
            self._last_commanded_action = "open"
            self._open_reference_pending = True

