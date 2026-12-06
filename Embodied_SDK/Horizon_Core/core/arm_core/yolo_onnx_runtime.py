# -*- coding: utf-8 -*-
"""Prepare onnxruntime import paths for source runs and PyInstaller bundles."""
from __future__ import annotations

import os
import sys
from typing import Any, Optional, Tuple

_ORT_IMPORT_ERROR: Optional[BaseException] = None
_ORT_MODULE: Any = None


def _runtime_base_dir() -> str:
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            return os.path.abspath(meipass)
        return os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "_internal")
    return ""


def _prepend_path(path: str, path_env: str) -> str:
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        return path_env
    if path.lower() in path_env.lower():
        return path_env
    return path + os.pathsep + path_env


def _preload_onnxruntime_native_libs(capi_dir: str) -> None:
    """Load onnxruntime DLLs before the pybind extension imports them (PyInstaller/frozen)."""
    if sys.platform != "win32" or not os.path.isdir(capi_dir):
        return
    import ctypes

    for name in ("DirectML.dll", "onnxruntime_providers_shared.dll", "onnxruntime.dll"):
        dll_path = os.path.join(capi_dir, name)
        if not os.path.isfile(dll_path):
            continue
        try:
            if sys.version_info >= (3, 8):
                ctypes.CDLL(dll_path, winmode=0x8)
            else:
                ctypes.CDLL(dll_path)
        except Exception:
            pass


def prepare_onnxruntime_dll_path() -> None:
    """Register onnxruntime DLL search paths before importing the extension module."""
    if sys.platform != "win32":
        return
    candidates = []
    capi_dir = ""
    base = _runtime_base_dir()
    if base:
        capi_dir = os.path.join(base, "onnxruntime", "capi")
        candidates.extend(
            [
                capi_dir,
                os.path.join(base, "onnxruntime"),
                base,
            ]
        )
    if not base:
        try:
            import importlib.util

            spec = importlib.util.find_spec("onnxruntime")
            if spec and spec.submodule_search_locations:
                package_dir = os.path.abspath(list(spec.submodule_search_locations)[0])
                capi_dir = os.path.join(package_dir, "capi")
                candidates.append(capi_dir)
                candidates.append(package_dir)
        except Exception:
            pass

    seen = set()
    for path in candidates:
        path = os.path.abspath(path)
        if path in seen or not os.path.isdir(path):
            continue
        seen.add(path)
        try:
            os.add_dll_directory(path)
        except Exception:
            pass
        os.environ["PATH"] = _prepend_path(path, os.environ.get("PATH", ""))

    if capi_dir:
        _preload_onnxruntime_native_libs(os.path.abspath(capi_dir))


def import_onnxruntime(force_reload: bool = False) -> Tuple[Any, Optional[BaseException]]:
    global _ORT_MODULE, _ORT_IMPORT_ERROR
    if _ORT_MODULE is not None and not force_reload:
        return _ORT_MODULE, _ORT_IMPORT_ERROR
    prepare_onnxruntime_dll_path()
    try:
        import onnxruntime as ort  # type: ignore

        _ORT_MODULE = ort
        _ORT_IMPORT_ERROR = None
        return ort, None
    except Exception as exc:
        _ORT_MODULE = None
        _ORT_IMPORT_ERROR = exc
        return None, exc


def create_yolo_session(ort, model_path, requested="auto", probe=None):
    """选择并试运行推理后端，返回真实运行状态；GPU失败后明确报告CPU回退原因。"""
    available = list(ort.get_available_providers())
    requested = str(requested or "auto").strip()
    auto = requested.casefold() in {"auto", "gpu"}
    gpu_order = [name for name in ("CUDAExecutionProvider", "DmlExecutionProvider") if name in available]
    failures = []
    if auto:
        candidates = gpu_order + ["CPUExecutionProvider"]
        if not gpu_order:
            failures.append("当前ONNX Runtime未提供CUDA或DirectML后端；Windows环境请使用onnxruntime-directml")
    elif requested == "CPUExecutionProvider":
        candidates = [requested]
    else:
        candidates = [requested] + [name for name in gpu_order if name != requested] + ["CPUExecutionProvider"]
    for candidate in candidates:
        if candidate not in available:
            failures.append(f"{candidate} 不可用")
            continue
        try:
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
            options.enable_mem_pattern = candidate != "DmlExecutionProvider"
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            chain = [candidate] if candidate == "CPUExecutionProvider" else [candidate, "CPUExecutionProvider"]
            session = ort.InferenceSession(model_path, sess_options=options, providers=chain)
            actual = list(session.get_providers())
            if candidate not in actual:
                raise RuntimeError(f"运行库未启用所请求后端，实际为 {actual}")
            session.disable_fallback()
            if probe is not None:
                probe(session)
            label = {"CUDAExecutionProvider": "GPU（CUDA）", "DmlExecutionProvider": "GPU（DirectML）",
                     "CPUExecutionProvider": "CPU"}[candidate]
            reason = "；".join(failures)
            if reason:
                label += f"；回退原因：{reason}"
            elif requested == "CPUExecutionProvider":
                label += "（手动选择）"
            return session, {"runtime_label": label, "requested_provider": requested,
                             "available_providers": available, "fallback_reason": reason}
        except Exception as exc:
            failures.append(f"{candidate} 初始化或试推理失败：{exc}")
    raise RuntimeError("YOLO推理后端均不可用：" + "；".join(failures))
