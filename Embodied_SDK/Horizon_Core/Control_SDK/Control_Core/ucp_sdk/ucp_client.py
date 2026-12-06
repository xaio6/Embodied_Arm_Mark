#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UCP 客户端 - 与 OmniCAN 固件通信的核心类
"""

from __future__ import annotations

import struct
import time
import os
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, Optional

import serial
from serial.tools import list_ports
from threading import Lock, get_ident

from .constants import (
    UCP_VERSION, 
    UCP_TYPE_REQUEST, 
    UCP_TYPE_RESPONSE,
    TlvTags,
    DriverType,
)
from .diagnostics import build_ucp_diagnostic


@dataclass
class UcpResponse:
    """UCP 响应数据结构"""
    status: int         # 状态码 (0=成功)
    err_code: int       # 错误码
    data: bytes         # 响应数据
    diag: bytes         # 诊断信息


_RAW_LOG_LOCK = Lock()


def _project_root() -> str:
    current = os.path.abspath(__file__)
    for _ in range(6):
        current = os.path.dirname(current)
    return current


def _raw_log_path() -> str:
    log_dir = os.environ.get("HORIZON_UCP_RAW_LOG_DIR")
    if not log_dir:
        log_dir = os.path.join(_project_root(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    return os.path.join(log_dir, f"ucp_raw_{datetime.now().strftime('%Y%m%d')}.log")


def _port_snapshot() -> str:
    try:
        entries = []
        for port in list_ports.comports():
            entries.append(
                f"{port.device}|{getattr(port, 'description', '')}|{getattr(port, 'hwid', '')}"
            )
        return "[" + "; ".join(entries) + "]"
    except Exception as exc:
        return f"<list_ports_failed:{exc}>"


def _ucp_raw_log(event: str, **fields) -> None:
    """Append low-level UCP/serial diagnostics without depending on app logging."""
    try:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        pairs = [
            f"event={event}",
            f"tid={get_ident()}",
        ]
        for key, value in fields.items():
            if isinstance(value, bytes):
                rendered = value.hex(" ").upper()
            else:
                rendered = str(value)
            pairs.append(f"{key}={rendered}")
        line = f"{timestamp} " + " ".join(pairs) + "\n"
        with _RAW_LOG_LOCK:
            with open(_raw_log_path(), "a", encoding="utf-8") as f:
                f.write(line)
    except Exception:
        pass


def _read_le32(data: bytes, offset: int) -> int:
    if offset + 4 > len(data):
        return 0
    return int.from_bytes(data[offset:offset + 4], "little", signed=False)


def _read_le16(data: bytes, offset: int) -> int:
    if offset + 2 > len(data):
        return 0
    return int.from_bytes(data[offset:offset + 2], "little", signed=False)


def _decode_esp_diag(data: bytes) -> dict:
    if len(data) < 68 or data[:4] != b"HDG1":
        return {"raw_len": len(data), "raw_preview": data[:64].hex(" ").upper()}
    text = data[68:].decode("utf-8", errors="replace")
    return {
        "version": data[4],
        "event_capacity": data[6],
        "event_count": data[7],
        "boot_count": _read_le32(data, 8),
        "uptime_ms": _read_le32(data, 12),
        "reset_reason": _read_le32(data, 16),
        "free_heap": _read_le32(data, 20),
        "min_free_heap": _read_le32(data, 24),
        "largest_free_block": _read_le32(data, 28),
        "request_count": _read_le32(data, 32),
        "ok_count": _read_le32(data, 36),
        "error_count": _read_le32(data, 40),
        "last_opcode": f"0x{data[44]:02X}",
        "last_motor_id": data[45],
        "last_status": data[46],
        "last_err_code": f"0x{_read_le16(data, 48):04X}",
        "can_diag_present": data[52],
        "can_state": data[53],
        "can_tx_err": data[54],
        "can_rx_err": data[55],
        "can_bus_err": _read_le32(data, 56),
        "can_last_tx_err": _read_le32(data, 60),
        "can_last_rx_err": _read_le32(data, 64),
        "events": text.strip(),
    }


# ============================================================================
# UCP 协议工具函数
# ============================================================================

def crc16_ibm(data: bytes) -> int:
    """
    计算 CRC16-IBM 校验码
    
    多项式: 0xA001
    初始值: 0xFFFF
    """
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            lsb = crc & 1
            crc >>= 1
            if lsb:
                crc ^= 0xA001
    return crc & 0xFFFF


def tlv(tag: int, value: bytes) -> bytes:
    """构建 TLV 数据块"""
    return bytes([tag]) + struct.pack("<H", len(value)) + value


def build_ucp_request(seq: int, payload_tlvs: bytes) -> bytes:
    """
    构建 UCP 请求帧
    
    格式: 0x55 0xAA | ver | type | seq(u16) | len(u16) | payload | crc16(u16)
    """
    header = struct.pack("<BBHH", UCP_VERSION, UCP_TYPE_REQUEST, seq, len(payload_tlvs))
    crc = crc16_ibm(header + payload_tlvs)
    return b"\x55\xAA" + header + payload_tlvs + struct.pack("<H", crc)


def parse_tlvs(buf: bytes) -> dict:
    """解析 TLV 数据块"""
    out = {}
    i = 0
    while i + 3 <= len(buf):
        tag = buf[i]
        length = buf[i + 1] | (buf[i + 2] << 8)
        i += 3
        if i + length > len(buf):
            break
        out[tag] = buf[i:i + length]
        i += length
    return out


def read_ucp_frame(ser: serial.Serial, timeout_s: float = 2.0) -> tuple:
    """
    读取 UCP 响应帧
    
    Returns:
        (type, seq, payload)
    """
    # 串口保持真正非阻塞；总等待时间由本函数 deadline 统一控制。
    # in_waiting=0 时绝不调用 read，避免每轮额外阻塞串口 timeout。
    ser.timeout = 0
    start = time.time()
    data = bytearray()

    def try_extract():
        # 查找帧头 0x55 0xAA
        for j in range(len(data) - 1):
            if data[j] == 0x55 and data[j + 1] == 0xAA:
                if len(data) < j + 2 + 6:  # 至少需要头部
                    return None
                
                frame_type = data[j + 3]
                seq = data[j + 4] | (data[j + 5] << 8)
                payload_len = data[j + 6] | (data[j + 7] << 8)
                total = 2 + 6 + payload_len + 2
                
                if len(data) < j + total:
                    return None
                
                frame = bytes(data[j:j + total])
                header = frame[2:2 + 6]
                payload = frame[2 + 6:2 + 6 + payload_len]
                got_crc = frame[-2] | (frame[-1] << 8)
                calc_crc = crc16_ibm(header + payload)
                
                if got_crc != calc_crc:
                    # CRC 错误，跳过这个字节继续查找
                    del data[:j + 1]
                    return None
                
                # 成功提取帧
                del data[:j + total]
                return frame_type, seq, payload
        
        # 防止缓冲区无限增长
        if len(data) > 2048:
            del data[:-2]
        return None

    while time.time() - start < timeout_s:
        n = 0
        try:
            n = int(getattr(ser, "in_waiting", 0) or 0)
        except Exception:
            n = 0
        if n <= 0:
            time.sleep(0.0005)
            continue
        chunk = ser.read(min(512, n))
        if chunk:
            data.extend(chunk)
            result = try_extract()
            if result:
                return result
    
    raise TimeoutError("等待 UCP 响应超时")


# ============================================================================
# UCP 客户端类
# ============================================================================

class UcpClient:
    """
    UCP 客户端
    
    负责与 OmniCAN 固件通信，管理请求序号与串口连接
    
    使用示例:
        client = UcpClient(port='COM13', baud=115200)
        client.connect()
        
        resp = client.request(
            motor_id=1,
            opcode=0x20,  # READ_REALTIME_POSITION
            args=b"",
            timeout_ms=1000
        )
        
        if resp.status == 0:
            print(f"数据: {resp.data.hex()}")
        
        client.disconnect()
    """
    
    def __init__(self, port: str = 'COM13', baud: int = 115200, driver_type: int = DriverType.ZDT):
        """
        初始化 UCP 客户端
        
        Args:
            port: 串口号 (例如: 'COM13', '/dev/ttyUSB0')
            baud: 波特率 (默认: 115200)
            driver_type: 驱动板类型 (默认: ZDT)
        """
        self.port = port
        self.baud = baud
        self.driver_type = driver_type
        self.ser: Optional[serial.Serial] = None
        self.seq: int = 1
        # 关键：共享串口连接池下必须串行化 request/response，防止多线程/多对象并发导致响应串扰与超时
        self._io_lock = Lock()
        self._can_fault_lock = Lock()
        self._can_bus_off_fault: Dict[str, Any] = {}
        self._can_bus_off_diag: bytes = b""
        self._can_bus_off_blocked_requests = 0
        self._capability_lock = Lock()
        self._capabilities: Dict[str, Any] = {
            "source": "software_fallback",
            "nonblocking_serial_read": True,
            "feedback_snapshot": None,
            "feedback_scheduler": False,
            "feedback_cache_active": False,
            "fallback": "synchronous_per_axis",
            "ack_policy": "existing_request_response",
            "trajectory_capacity": None,
        }
        self._feedback_lock = Lock()
        self._feedback_enabled = False
        self._feedback_period_ms = 0
        self._feedback_snapshot_ttl_s = 0.0
        self._feedback_entry_stale_s = 0.25
        self._feedback_snapshot_next_due = 0.0
        self._feedback_entries: Dict[int, Dict[str, Any]] = {}
        self._feedback_sequence_seen: Dict[int, tuple[int, float]] = {}

    def clear_can_fault_state(self) -> None:
        with self._can_fault_lock:
            self._can_bus_off_fault = {}
            self._can_bus_off_diag = b""
            self._can_bus_off_blocked_requests = 0

    def get_can_fault_state(self) -> Dict[str, Any]:
        with self._can_fault_lock:
            fault = dict(self._can_bus_off_fault)
            if fault:
                fault["active"] = True
                fault["blocked_requests"] = self._can_bus_off_blocked_requests
            return fault

    def _latch_can_bus_off(self, diagnostic: Dict[str, Any], diag: bytes = b"") -> None:
        if diagnostic.get("root_cause") != "can_bus_off":
            return
        with self._can_fault_lock:
            should_log = not bool(self._can_bus_off_fault)
            self._can_bus_off_fault = dict(diagnostic)
            self._can_bus_off_diag = bytes(diag or self._can_bus_off_diag or b"")
        if should_log:
            can = dict(diagnostic.get("can") or {})
            _ucp_raw_log(
                "CAN_BUS_OFF_LATCHED",
                port=self.port,
                baud=self.baud,
                status=diagnostic.get("status"),
                err_code=diagnostic.get("err_code_hex"),
                state=can.get("state_name"),
                tx_err=can.get("tx_error_counter"),
                rx_err=can.get("rx_error_counter"),
                bus_err=can.get("bus_error_count"),
                diag=self._can_bus_off_diag,
            )

    def _should_short_circuit_can_request(self, *, driver: int, opcode: int, args: bytes) -> bool:
        if not self.get_can_fault_state():
            return False
        # 诊断、停止和失能在总线故障后仍必须尝试。
        if driver == 0 or opcode in {0x02, 0x42, 0x72, 0x7E}:
            return False
        if opcode == 0x01 and args and args[0] == 0:
            return False
        return True

    def _short_circuit_can_response(self, *, motor_id: int, opcode: int) -> UcpResponse:
        with self._can_fault_lock:
            self._can_bus_off_blocked_requests += 1
            count = self._can_bus_off_blocked_requests
            fault = dict(self._can_bus_off_fault)
            diag = bytes(self._can_bus_off_diag)
        if count == 1 or count % 100 == 0:
            _ucp_raw_log(
                "REQUEST_BLOCKED_CAN_BUS_OFF",
                port=self.port,
                baud=self.baud,
                motor_id=motor_id,
                opcode=f"0x{opcode:02X}",
                blocked_requests=count,
            )
        return UcpResponse(
            status=int(fault.get("status", 4) or 4),
            err_code=int(fault.get("err_code", 0x3002) or 0x3002),
            data=b"",
            diag=diag,
        )
    
    def connect(self) -> None:
        """连接串口"""
        if self.ser and self.ser.is_open:
            return
        self.clear_can_fault_state()
        
        _ucp_raw_log(
            "CONNECT_BEGIN",
            port=self.port,
            baud=self.baud,
            ports=_port_snapshot(),
        )
        try:
            # 明确设置所有串口参数以确保兼容不同类型的串口
            # (USB CDC、USB虚拟串口、UART等)
            self.ser = serial.Serial(
                port=self.port,
                baudrate=self.baud,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=None,           # 读取超时在read_ucp_frame中动态设置
                write_timeout=2.0,      # 写入超时2秒，防止写入阻塞
                xonxoff=False,          # 禁用软件流控
                rtscts=False,           # 禁用硬件流控RTS/CTS
                dsrdtr=False            # 禁用硬件流控DSR/DTR
            )

            # 清空缓冲区，避免旧数据干扰
            self.ser.reset_input_buffer()
            self.ser.reset_output_buffer()
        except Exception as exc:
            _ucp_raw_log(
                "CONNECT_EXCEPTION",
                port=self.port,
                baud=self.baud,
                exc_type=type(exc).__name__,
                exc=exc,
                ports=_port_snapshot(),
            )
            try:
                if self.ser:
                    self.ser.close()
            except Exception:
                pass
            self.ser = None
            raise
        
        # 低延迟优化：USB CDC 通常不需要长时间等待
        time.sleep(0.05)
        self.seq = 1
        _ucp_raw_log(
            "CONNECT_OK",
            port=self.port,
            baud=self.baud,
            is_open=getattr(self.ser, "is_open", None),
            ports=_port_snapshot(),
        )
        self._probe_esp_diagnostics_after_connect()
        self._probe_optional_capabilities_after_connect()
        self._configure_feedback_cache_from_environment()

    def _probe_esp_diagnostics_after_connect(self) -> None:
        if str(os.environ.get("HORIZON_UCP_AUTO_ESP_DIAG", "1")).strip().lower() in ("0", "false", "no", "off"):
            return
        try:
            resp = self._request_locked(
                motor_id=0,
                opcode=0x7E,
                args=b"",
                timeout_ms=300,
                driver_type=0,
            )
            if int(getattr(resp, "status", 0) or 0) == 0:
                decoded = _decode_esp_diag(getattr(resp, "data", b"") or b"")
                _ucp_raw_log("ESP_DIAG_OK", port=self.port, baud=self.baud, **decoded)
            else:
                _ucp_raw_log(
                    "ESP_DIAG_UNAVAILABLE",
                    port=self.port,
                    baud=self.baud,
                    status=getattr(resp, "status", None),
                    err_code=f"0x{int(getattr(resp, 'err_code', 0) or 0) & 0xFFFF:04X}",
                    diag=getattr(resp, "diag", b"") or b"",
                )
        except Exception as exc:
            _ucp_raw_log(
                "ESP_DIAG_EXCEPTION",
                port=self.port,
                baud=self.baud,
                exc_type=type(exc).__name__,
                exc=exc,
                ports=_port_snapshot(),
            )

    def get_capabilities(self) -> Dict[str, Any]:
        """返回当前连接探测到的能力；未知能力保持保守回退。"""
        with self._capability_lock:
            return dict(self._capabilities)

    def _update_capabilities(self, **values: Any) -> None:
        with self._capability_lock:
            self._capabilities.update(values)

    @staticmethod
    def _parse_feedback_snapshot(data: bytes) -> Dict[int, Dict[str, Any]]:
        raw = bytes(data or b"")
        if len(raw) < 12:
            return {}
        version, count, period_ms, observed, positions = struct.unpack_from("<BBHII", raw, 0)
        if version != 1 or count < 1 or count > 7:
            return {}
        entries: Dict[int, Dict[str, Any]] = {}
        offset = 12
        for _ in range(count):
            if offset + 17 > len(raw):
                return {}
            motor_id, valid, raw_len, _, updated_ms, sequence = struct.unpack_from(
                "<BBBBII", raw, offset
            )
            position_raw = raw[offset + 12 : offset + 17]
            if 1 <= motor_id <= 255:
                entries[int(motor_id)] = {
                    "valid": bool(valid),
                    "raw_len": int(raw_len),
                    "updated_ms": int(updated_ms),
                    "sequence": int(sequence),
                    "raw": bytes(position_raw[: min(5, int(raw_len))]),
                    "period_ms": int(period_ms),
                    "observed": int(observed),
                    "positions": int(positions),
                }
            offset += 17
        return entries

    def _probe_optional_capabilities_after_connect(self) -> None:
        """只读探测可选反馈快照；失败时继续使用逐轴同步读取。"""
        enabled = str(os.environ.get("HORIZON_UCP_PROBE_CAPABILITIES", "1")).strip().lower()
        if enabled in ("0", "false", "no", "off"):
            self._update_capabilities(source="probe_disabled", feedback_snapshot=False)
            return
        try:
            resp = self._request_locked(
                motor_id=0,
                opcode=0x75,
                args=b"",
                timeout_ms=200,
                driver_type=DriverType.ZDT,
            )
            supported = int(getattr(resp, "status", 1) or 0) == 0
            self._update_capabilities(
                source="runtime_probe",
                feedback_snapshot=supported,
                feedback_scheduler=False,
                fallback="synchronous_per_axis",
            )
            _ucp_raw_log(
                "UCP_CAPABILITY_PROBE",
                port=self.port,
                feedback_snapshot=supported,
                status=getattr(resp, "status", None),
                err_code=f"0x{int(getattr(resp, 'err_code', 0) or 0) & 0xFFFF:04X}",
            )
        except Exception as exc:
            self._update_capabilities(
                source="runtime_probe_failed",
                feedback_snapshot=False,
                feedback_scheduler=False,
                feedback_cache_active=False,
                fallback="synchronous_per_axis",
            )
            _ucp_raw_log(
                "UCP_CAPABILITY_PROBE_FAILED",
                port=self.port,
                exc_type=type(exc).__name__,
                exc=exc,
            )

    def _configure_feedback_cache_from_environment(self) -> None:
        enabled = str(os.environ.get("HORIZON_UCP_FEEDBACK_CACHE", "0")).strip().lower()
        if enabled not in ("1", "true", "yes", "on"):
            return
        raw_period = str(os.environ.get("HORIZON_UCP_FEEDBACK_PERIOD_MS", "")).strip()
        if not raw_period:
            _ucp_raw_log(
                "FEEDBACK_CACHE_SKIPPED",
                port=self.port,
                reason="explicit_period_required",
            )
            return
        try:
            self.configure_feedback_cache(period_ms=int(raw_period))
        except Exception as exc:
            _ucp_raw_log(
                "FEEDBACK_CACHE_UNAVAILABLE",
                port=self.port,
                exc_type=type(exc).__name__,
                exc=exc,
            )

    def configure_feedback_cache(self, *, period_ms: int) -> bool:
        """显式启用多轴反馈缓存；配置或首帧失败时保持同步读取回退。"""
        period_ms = int(period_ms)
        if period_ms < 20 or period_ms > 1000:
            raise ValueError("反馈周期必须在 20-1000ms 之间")
        if not self.is_connected():
            raise RuntimeError("未连接串口，无法配置反馈缓存")

        config = self.request(
            motor_id=0,
            opcode=0x76,
            args=struct.pack("<HBB", period_ms, 1, 7),
            timeout_ms=500,
            driver_type=DriverType.ZDT,
        )
        if int(getattr(config, "status", 1) or 0) != 0:
            self._update_capabilities(
                feedback_scheduler=False,
                feedback_cache_active=False,
                fallback="synchronous_per_axis",
            )
            return False

        snapshot = self.request(
            motor_id=0,
            opcode=0x75,
            args=b"",
            timeout_ms=300,
            driver_type=DriverType.ZDT,
        )
        entries = (
            self._parse_feedback_snapshot(getattr(snapshot, "data", b"") or b"")
            if int(getattr(snapshot, "status", 1) or 0) == 0
            else {}
        )
        if not entries:
            self.disable_feedback_cache()
            return False

        now = time.monotonic()
        with self._feedback_lock:
            self._feedback_enabled = True
            self._feedback_period_ms = period_ms
            self._feedback_snapshot_ttl_s = period_ms / 1000.0
            self._feedback_entry_stale_s = max(0.1, self._feedback_snapshot_ttl_s * 4.0)
            self._feedback_entries = entries
            self._feedback_sequence_seen = {
                motor_id: (int(entry.get("sequence", 0) or 0), now)
                for motor_id, entry in entries.items()
            }
            self._feedback_snapshot_next_due = now + self._feedback_snapshot_ttl_s
        self._update_capabilities(
            source="explicit_runtime_configuration",
            feedback_snapshot=True,
            feedback_scheduler=True,
            feedback_cache_active=True,
            fallback="synchronous_per_axis",
        )
        return True

    def disable_feedback_cache(self) -> None:
        """停止显式启用的反馈调度，并恢复逐轴同步读取。"""
        if self.is_connected():
            try:
                self.request(
                    motor_id=0,
                    opcode=0x76,
                    args=struct.pack("<HBB", 0, 1, 7),
                    timeout_ms=300,
                    driver_type=DriverType.ZDT,
                )
            except Exception:
                pass
        with self._feedback_lock:
            self._feedback_enabled = False
            self._feedback_period_ms = 0
            self._feedback_snapshot_ttl_s = 0.0
            self._feedback_snapshot_next_due = 0.0
            self._feedback_entries = {}
            self._feedback_sequence_seen = {}
        self._update_capabilities(
            feedback_scheduler=False,
            feedback_cache_active=False,
            fallback="synchronous_per_axis",
        )

    def get_cached_position_raw(self, motor_id: int) -> Optional[bytes]:
        """返回新鲜缓存位置；不可用时返回 None，由调用方走原同步读取。"""
        if not self._feedback_enabled or not self.is_connected():
            return None
        motor_id = int(motor_id)
        now = time.monotonic()
        with self._feedback_lock:
            due = now >= self._feedback_snapshot_next_due
        if due:
            try:
                resp = self.request(
                    motor_id=0,
                    opcode=0x75,
                    args=b"",
                    timeout_ms=300,
                    driver_type=DriverType.ZDT,
                )
                entries = (
                    self._parse_feedback_snapshot(getattr(resp, "data", b"") or b"")
                    if int(getattr(resp, "status", 1) or 0) == 0
                    else {}
                )
                if not entries:
                    return None
                now = time.monotonic()
                with self._feedback_lock:
                    for entry_id, entry in entries.items():
                        sequence = int(entry.get("sequence", 0) or 0)
                        previous = self._feedback_sequence_seen.get(entry_id)
                        if previous is None or previous[0] != sequence:
                            self._feedback_sequence_seen[entry_id] = (sequence, now)
                    self._feedback_entries = entries
                    self._feedback_snapshot_next_due = now + self._feedback_snapshot_ttl_s
            except Exception:
                return None

        with self._feedback_lock:
            entry = self._feedback_entries.get(motor_id)
            seen = self._feedback_sequence_seen.get(motor_id)
            if not entry or not seen or not bool(entry.get("valid", False)):
                return None
            if time.monotonic() - float(seen[1]) > self._feedback_entry_stale_s:
                return None
            raw = bytes(entry.get("raw", b"") or b"")
            return raw if len(raw) >= 5 else None

    def get_feedback_snapshot_signature(self) -> tuple:
        """Return an immutable token for the latest real 0x75 snapshot."""
        with self._feedback_lock:
            if not self._feedback_enabled:
                return ()
            return tuple(
                sorted(
                    (
                        int(motor_id),
                        int(sequence),
                        float(seen_at),
                    )
                    for motor_id, (sequence, seen_at) in self._feedback_sequence_seen.items()
                )
            )
    
    def disconnect(self) -> None:
        """断开串口连接"""
        if self.ser:
            try:
                if self._feedback_enabled:
                    self.disable_feedback_cache()
                _ucp_raw_log(
                    "DISCONNECT",
                    port=self.port,
                    baud=self.baud,
                    is_open=getattr(self.ser, "is_open", None),
                )
                self.ser.close()
            finally:
                self.ser = None
                self.clear_can_fault_state()
                with self._feedback_lock:
                    self._feedback_enabled = False
                    self._feedback_entries = {}
                    self._feedback_sequence_seen = {}
                    self._feedback_snapshot_next_due = 0.0
                self._update_capabilities(feedback_cache_active=False)
    
    def is_connected(self) -> bool:
        """检查是否已连接"""
        return self.ser is not None and self.ser.is_open
    
    def request(
        self, 
        motor_id: int, 
        opcode: int, 
        args: bytes = b"", 
        timeout_ms: int = 1000,
        driver_type: Optional[int] = None
    ) -> UcpResponse:
        """
        发送 UCP 请求并等待响应
        
        Args:
            motor_id: 电机 ID (0-255, 0为广播)
            opcode: 操作码
            args: 参数字节 (小端序)
            timeout_ms: 超时时间 (毫秒)
            driver_type: 驱动板类型 (不指定则使用默认值)
        
        Returns:
            UcpResponse: 响应数据
        
        Raises:
            RuntimeError: 未连接或通信错误
            TimeoutError: 超时
        """
        if not self.ser:
            _ucp_raw_log(
                "REQUEST_NOT_CONNECTED",
                port=self.port,
                baud=self.baud,
                motor_id=motor_id,
                opcode=f"0x{opcode:02X}",
                args=args,
                timeout_ms=timeout_ms,
                ports=_port_snapshot(),
            )
            raise RuntimeError("未连接串口，请先调用 connect()")

        driver = driver_type if driver_type is not None else self.driver_type
        if self._should_short_circuit_can_request(driver=driver, opcode=opcode, args=args):
            return self._short_circuit_can_response(motor_id=motor_id, opcode=opcode)

        from ..ucp_connection_pool import UcpConnectionPool

        pool = UcpConnectionPool.instance()
        with pool.port_io_session(self.port, self.baud):
            try:
                return self._request_locked(motor_id, opcode, args, timeout_ms, driver_type)
            except TimeoutError:
                # UCP 响应超时通常表示 CAN 侧暂时无响应，不等同于 Windows 串口句柄损坏。
                # 2.0 版本不会因为一次响应超时关闭串口；保留连接可避免后续电机对象拿到
                # 已被置空的 client，导致“未连接串口/连续重连失败”被放大。
                _ucp_raw_log(
                    "REQUEST_TIMEOUT",
                    port=self.port,
                    baud=self.baud,
                    motor_id=motor_id,
                    opcode=f"0x{opcode:02X}",
                    args=args,
                    timeout_ms=timeout_ms,
                    ports=_port_snapshot(),
                )
                raise
            except (serial.SerialException, OSError, PermissionError) as exc:
                _ucp_raw_log(
                    "REQUEST_IO_EXCEPTION",
                    port=self.port,
                    baud=self.baud,
                    motor_id=motor_id,
                    opcode=f"0x{opcode:02X}",
                    args=args,
                    timeout_ms=timeout_ms,
                    exc_type=type(exc).__name__,
                    exc=exc,
                    ports=_port_snapshot(),
                )
                pool.invalidate_connection(self.port, self.baud, reason=str(exc))
                raise

    def _request_locked(
        self,
        motor_id: int,
        opcode: int,
        args: bytes = b"",
        timeout_ms: int = 1000,
        driver_type: Optional[int] = None,
    ) -> UcpResponse:
        with self._io_lock:
            # 关键稳定性：发送请求前丢弃串口输入缓冲区的残留字节
            # 场景：若历史上有任何非 UCP 字节/半包残留，会导致 read_ucp_frame 长时间在噪声中找帧头，
            # 进而触发“等待响应超时”，上层就会出现多次重试造成 10s~20s 的卡顿。
            try:
                n0 = int(getattr(self.ser, "in_waiting", 0) or 0)
                if n0 > 0:
                    # 直接读出丢弃（比 reset_input_buffer 更温和，避免驱动兼容性问题）
                    _ = self.ser.read(n0)
            except Exception:
                pass

            # 构建 TLV 载荷
            driver = driver_type if driver_type is not None else self.driver_type
            payload = b"".join([
                tlv(TlvTags.MOTOR_ID, struct.pack("<B", motor_id)),
                tlv(TlvTags.DRIVER, struct.pack("<B", driver)),
                tlv(TlvTags.OPCODE, struct.pack("<B", opcode)),
                tlv(TlvTags.TIMEOUT_MS, struct.pack("<H", timeout_ms)),
                tlv(TlvTags.ARGS, args),
            ])
            
            # 发送请求
            expected_seq = self.seq
            frame = build_ucp_request(expected_seq, payload)
            _ucp_raw_log(
                "TX_BEGIN",
                port=self.port,
                baud=self.baud,
                seq=expected_seq,
                motor_id=motor_id,
                opcode=f"0x{opcode:02X}",
                driver=driver,
                args=args,
                frame_len=len(frame),
                is_open=getattr(self.ser, "is_open", None),
            )
            try:
                written = self.ser.write(frame)
                self.ser.flush()
                _ucp_raw_log(
                    "TX_OK",
                    port=self.port,
                    baud=self.baud,
                    seq=expected_seq,
                    motor_id=motor_id,
                    opcode=f"0x{opcode:02X}",
                    written=written,
                    in_waiting=getattr(self.ser, "in_waiting", None),
                    out_waiting=getattr(self.ser, "out_waiting", None),
                )
            except Exception as exc:
                _ucp_raw_log(
                    "TX_EXCEPTION",
                    port=self.port,
                    baud=self.baud,
                    seq=expected_seq,
                    motor_id=motor_id,
                    opcode=f"0x{opcode:02X}",
                    args=args,
                    exc_type=type(exc).__name__,
                    exc=exc,
                    is_open=getattr(self.ser, "is_open", None),
                    ports=_port_snapshot(),
                )
                raise
            
            # 接收响应
            # 为轨迹/参数写等“较长响应”留出足够余量，同时不引入 2s 的固定地板
            read_timeout = max(0.6, timeout_ms / 1000.0 + 0.5)
            deadline = time.monotonic() + read_timeout
            last_mismatch = None
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if last_mismatch is not None:
                        frame_type, rseq = last_mismatch
                        raise TimeoutError(
                            f"等待匹配 UCP 响应超时，最后收到不匹配响应: "
                            f"type=0x{frame_type:02X} seq={rseq} "
                            f"(期望 type=0x{UCP_TYPE_RESPONSE:02X} seq={expected_seq})"
                        )
                    raise TimeoutError("等待 UCP 响应超时")

                try:
                    frame_type, rseq, rpayload = read_ucp_frame(self.ser, timeout_s=remaining)
                except TimeoutError:
                    if last_mismatch is not None:
                        frame_type, rseq = last_mismatch
                        raise TimeoutError(
                            f"等待匹配 UCP 响应超时，最后收到不匹配响应: "
                            f"type=0x{frame_type:02X} seq={rseq} "
                            f"(期望 type=0x{UCP_TYPE_RESPONSE:02X} seq={expected_seq})"
                        )
                    raise
                if frame_type == UCP_TYPE_RESPONSE and rseq == expected_seq:
                    break

                # 运行中或上次退出时可能有迟到响应留在串口缓冲里。
                # 这些旧帧不能直接让当前请求失败；丢弃后继续读取当前 seq。
                last_mismatch = (frame_type, rseq)
                _ucp_raw_log(
                    "RX_MISMATCH",
                    port=self.port,
                    baud=self.baud,
                    expected_seq=expected_seq,
                    got_type=f"0x{frame_type:02X}",
                    got_seq=rseq,
                    payload_len=len(rpayload),
                )
        
        # 解析 TLV
        tlvs = parse_tlvs(rpayload)
        status = tlvs.get(TlvTags.STATUS, b"\xFF")[0]
        err_bytes = tlvs.get(TlvTags.ERR_CODE, b"\x00\x00")
        err_code = err_bytes[0] | (err_bytes[1] << 8) if len(err_bytes) == 2 else 0
        data = tlvs.get(TlvTags.DATA, b"")
        diag = tlvs.get(TlvTags.DIAG, b"")
        diagnostic = build_ucp_diagnostic(
            status=status,
            err_code=err_code,
            diag=diag,
            operation=f"UCP opcode=0x{opcode:02X}",
        )
        if diagnostic.get("root_cause") == "can_bus_off":
            self._latch_can_bus_off(diagnostic, diag)
        _ucp_raw_log(
            "RX_OK",
            port=self.port,
            baud=self.baud,
            seq=expected_seq,
            motor_id=motor_id,
            opcode=f"0x{opcode:02X}",
            status=status,
            err_code=f"0x{err_code:04X}",
            data_len=len(data),
            data_preview=data[:32],
            diag=diag,
        )
        
        # 更新请求序号
        self.seq = (expected_seq + 1) & 0xFFFF
        if self.seq == 0:
            self.seq = 1
        
        return UcpResponse(status=status, err_code=err_code, data=data, diag=diag)
    
    @staticmethod
    def list_ports() -> list:
        """列出所有可用串口"""
        return [p.device for p in list_ports.comports()]
    
    def __enter__(self):
        """支持 with 语句"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """支持 with 语句"""
        self.disconnect()

