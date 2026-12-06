#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Structured UCP/CAN diagnostics shared by motor and motion layers."""

from __future__ import annotations

import time
from typing import Any, Dict


CAN_STATE_NAMES = {0: "STOPPED", 1: "RUNNING", 2: "BUS_OFF", 3: "RECOVERING"}
_ESP_ERROR_NAMES = {0x00000000: "OK", 0x00000103: "INVALID_STATE", 0x00000107: "TIMEOUT"}

BUS_OFF_RECOVERY_STEPS = [
    "停止机械臂运动并关闭重复轮询",
    "检查电机侧24V供电、CAN H/L、终端电阻和接插件",
    "复位OmniCAN后重新连接",
    "先确认1-6轴状态读取正常，再重新执行运动",
]


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def decode_can_diag(diag: bytes | bytearray | None) -> Dict[str, Any]:
    raw = bytes(diag or b"")
    if len(raw) < 16 or raw[0] != 1:
        return {}
    state = raw[1]
    last_tx_err = int.from_bytes(raw[8:12], "little", signed=True)
    last_rx_err = int.from_bytes(raw[12:16], "little", signed=True)
    return {
        "version": raw[0],
        "state": state,
        "state_name": CAN_STATE_NAMES.get(state, f"UNKNOWN_{state}"),
        "tx_error_counter": raw[2],
        "rx_error_counter": raw[3],
        "bus_error_count": int.from_bytes(raw[4:8], "little", signed=False),
        "last_tx_error": last_tx_err,
        "last_tx_error_hex": f"0x{last_tx_err & 0xFFFFFFFF:08X}",
        "last_tx_error_name": _ESP_ERROR_NAMES.get(last_tx_err & 0xFFFFFFFF, "UNKNOWN"),
        "last_rx_error": last_rx_err,
        "last_rx_error_hex": f"0x{last_rx_err & 0xFFFFFFFF:08X}",
        "last_rx_error_name": _ESP_ERROR_NAMES.get(last_rx_err & 0xFFFFFFFF, "UNKNOWN"),
        "diag_hex": raw.hex(),
    }


def encode_can_diag(can: Dict[str, Any]) -> bytes:
    state = _to_int(can.get("state", can.get("can_state", 0))) & 0xFF
    tx_err = _to_int(can.get("tx_error_counter", can.get("can_tx_err", 0))) & 0xFF
    rx_err = _to_int(can.get("rx_error_counter", can.get("can_rx_err", 0))) & 0xFF
    bus_err = _to_int(can.get("bus_error_count", can.get("can_bus_err", 0))) & 0xFFFFFFFF
    last_tx = _to_int(can.get("last_tx_error", can.get("can_last_tx_err", 0))) & 0xFFFFFFFF
    last_rx = _to_int(can.get("last_rx_error", can.get("can_last_rx_err", 0))) & 0xFFFFFFFF
    return b"".join([
        bytes([1, state, tx_err, rx_err]),
        bus_err.to_bytes(4, "little"),
        last_tx.to_bytes(4, "little"),
        last_rx.to_bytes(4, "little"),
    ])


def build_ucp_diagnostic(*, status: Any, err_code: Any, diag=None, operation: str = "UCP操作") -> Dict[str, Any]:
    status_i = _to_int(status)
    err_i = _to_int(err_code) & 0xFFFF
    can = decode_can_diag(diag)
    if can.get("state") == 2:
        root_cause, code = "can_bus_off", "CAN_BUS_OFF"
        summary = "CAN总线已进入BUS_OFF，整条总线不可用，并非某一个电机单独故障"
        recovery_steps = list(BUS_OFF_RECOVERY_STEPS)
    elif err_i == 0x4035:
        root_cause, code, summary = "can_send_failed", "CAN_SEND_FAILED", "Y42子命令未能写入CAN总线"
        recovery_steps = list(BUS_OFF_RECOVERY_STEPS)
    elif err_i == 0x3002:
        root_cause, code, summary = "can_response_timeout", "CAN_RESPONSE_TIMEOUT", "电机CAN响应超时"
        recovery_steps = list(BUS_OFF_RECOVERY_STEPS)
    elif err_i == 0x4034:
        root_cause, code = "ack_timeout", "ACK_TIMEOUT"
        summary = "Y42确认响应超时，命令是否执行需要通过关节反馈复核"
        recovery_steps = ["读取1-6轴关节反馈确认实际状态", "反馈不可用时停止后续运动并检查CAN通信"]
    else:
        root_cause, code, summary = "ucp_error", "UCP_ERROR", "UCP请求返回异常状态"
        recovery_steps = ["根据原始status、err_code和diag检查通信与设备状态"]
    return {
        "root_cause": root_cause,
        "diagnostic_code": code,
        "operation": str(operation or "UCP操作"),
        "summary": summary,
        "status": status_i,
        "err_code": err_i,
        "err_code_hex": f"0x{err_i:04X}",
        "diag_hex": bytes(diag or b"").hex(),
        "can": can,
        "recovery_steps": recovery_steps,
        "detected_at": time.time(),
    }


def build_bus_off_fault_from_esp_diag(decoded: Dict[str, Any], *, operation: str) -> Dict[str, Any]:
    diag = encode_can_diag({
        "state": decoded.get("can_state", 0),
        "can_tx_err": decoded.get("can_tx_err", 0),
        "can_rx_err": decoded.get("can_rx_err", 0),
        "can_bus_err": decoded.get("can_bus_err", 0),
        "can_last_tx_err": decoded.get("can_last_tx_err", 0),
        "can_last_rx_err": decoded.get("can_last_rx_err", 0),
    })
    return build_ucp_diagnostic(status=4, err_code=0x3002, diag=diag, operation=operation)


def format_ucp_failure(operation: str, diagnostic: Dict[str, Any]) -> str:
    operation = str(operation or diagnostic.get("operation") or "UCP操作")
    code = str(diagnostic.get("diagnostic_code") or "UCP_ERROR")
    summary = str(diagnostic.get("summary") or "UCP请求失败")
    status = _to_int(diagnostic.get("status"))
    err_hex = str(diagnostic.get("err_code_hex") or f"0x{_to_int(diagnostic.get('err_code')) & 0xFFFF:04X}")
    can = dict(diagnostic.get("can") or {})
    raw = f"status={status}, err_code={err_hex}"
    if can:
        raw += (
            f", state={can.get('state_name', can.get('state'))}({can.get('state')}), "
            f"tx_err={can.get('tx_error_counter')}, rx_err={can.get('rx_error_counter')}, "
            f"bus_err={can.get('bus_error_count')}, "
            f"last_tx={can.get('last_tx_error_hex')}/{can.get('last_tx_error_name')}, "
            f"last_rx={can.get('last_rx_error_hex')}/{can.get('last_rx_error_name')}"
        )
    steps = " -> ".join(str(item) for item in diagnostic.get("recovery_steps") or [])
    return f"{operation}失败 [{code}]：{summary} | 原始数据: {raw} | 处理: {steps}"


class UcpOperationError(RuntimeError):
    def __init__(self, operation: str, response: Any):
        self.diagnostic = build_ucp_diagnostic(
            status=getattr(response, "status", 0),
            err_code=getattr(response, "err_code", 0),
            diag=getattr(response, "diag", b""),
            operation=operation,
        )
        super().__init__(format_ucp_failure(operation, self.diagnostic))


def diagnostic_from_exception(exc: BaseException | None) -> Dict[str, Any]:
    diagnostic = getattr(exc, "diagnostic", None)
    return dict(diagnostic) if isinstance(diagnostic, dict) else {}


def is_can_bus_off_exception(exc: BaseException | None) -> bool:
    diagnostic = diagnostic_from_exception(exc)
    return diagnostic.get("root_cause") == "can_bus_off" or "[CAN_BUS_OFF]" in str(exc or "")
