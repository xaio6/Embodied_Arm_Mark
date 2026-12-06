# -*- coding: utf-8 -*-
"""主动感知链路调试输出（终端）。默认关闭；设置 HORIZON_ACTIVE_PERCEPTION_DEBUG=1 开启。"""

from __future__ import annotations

import os
from typing import Any


def ap_debug_enabled() -> bool:
    v = str(os.environ.get("HORIZON_ACTIVE_PERCEPTION_DEBUG", "0") or "").strip().lower()
    return v in ("1", "true", "yes", "on")


def ap_debug_print(msg: str) -> None:
    if not ap_debug_enabled():
        return
    try:
        print(f"[AP_DEBUG] {msg}", flush=True)
    except (OSError, UnicodeEncodeError):
        try:
            print(f"[AP_DEBUG] {msg}".encode("utf-8", errors="replace").decode("utf-8", errors="replace"), flush=True)
        except Exception:
            pass


def ap_debug_kv(label: str, **kwargs: Any) -> None:
    if not ap_debug_enabled():
        return
    parts = [f"{k}={_short(v)}" for k, v in kwargs.items()]
    ap_debug_print(f"{label} | " + " ".join(parts))


def resolve_idle_vlm_timeout_sec() -> float:
    """后台主动感知单帧多模态 HTTP 超时（秒）。

    优先 ``HORIZON_IDLE_VLM_TIMEOUT_SEC``；未设置时沿用 ``HORIZON_VLM_TIMEOUT_SEC``（与 AISDK 阿里云多模态默认一致）。
    未单独设置时默认 **60s**：VL 图理解在弱网/高峰often >18s，过短会导致「每帧超时」、库中无观测。
    """
    raw = os.environ.get("HORIZON_IDLE_VLM_TIMEOUT_SEC")
    if raw is None or str(raw).strip() == "":
        raw = os.environ.get("HORIZON_VLM_TIMEOUT_SEC", "60")
    try:
        v = float(raw)
    except Exception:
        v = 60.0
    return max(5.0, min(v, 180.0))


def _short(v: Any, max_len: int = 160) -> str:
    try:
        s = str(v)
    except Exception:
        s = "<err>"
    s = " ".join(s.split())
    if len(s) > max_len:
        return s[: max_len - 3] + "..."
    return s
