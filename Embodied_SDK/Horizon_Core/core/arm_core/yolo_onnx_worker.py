# -*- coding: utf-8 -*-
"""
YOLO/ONNX 子进程检测代理。

主 UI 进程不要直接 import onnxruntime。新电脑上 onnxruntime 的原生 DLL
一旦 access violation，Python try/except 接不住，会把整个 Qt 进程带崩。
这里把 ONNX session 放到独立进程里，主进程只通过 stdin/stdout 收发检测请求。
"""
from __future__ import annotations

import os
import pickle
import queue
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np


_MODULE_NAME = "Embodied_SDK.Horizon_Core.core.arm_core.yolo_onnx_worker"


def _write_packet(stream, payload: Dict[str, Any]) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">I", len(data)))
    stream.write(data)
    stream.flush()


def _read_exact(stream, size: int) -> bytes:
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("YOLO worker pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_packet(stream) -> Dict[str, Any]:
    header = _read_exact(stream, 4)
    size = struct.unpack(">I", header)[0]
    if size <= 0 or size > 64 * 1024 * 1024:
        raise ValueError(f"invalid YOLO worker packet size: {size}")
    return pickle.loads(_read_exact(stream, size))


def _worker_loop(model_path: str) -> int:
    # 默认优先可用 GPU；实际后端及回退原因通过模型状态返回界面。
    requested_provider = str(os.environ.get("HORIZON_ORT_PROVIDER", "")).strip()
    if not requested_provider:
        requested_provider = "auto"
        os.environ["HORIZON_ORT_PROVIDER"] = requested_provider

    from Embodied_SDK.Horizon_Core.core.arm_core.yolo_onnx_runtime import (
        import_onnxruntime,
        prepare_onnxruntime_dll_path,
    )

    prepare_onnxruntime_dll_path()
    _, ort_import_error = import_onnxruntime()
    if ort_import_error is not None:
        raise RuntimeError(
            "onnxruntime 未安装或原生库加载失败，请在 requirements 中启用 onnxruntime。"
            f" 详情: {ort_import_error!r}"
        ) from ort_import_error
    from Embodied_SDK.Horizon_Core.core.arm_core.yolo_onnx_detector import YOLOOnnxDetector

    providers = None if requested_provider.casefold() == "auto" else (requested_provider,)
    try:
        detector = YOLOOnnxDetector(model_path, providers=providers)
    except Exception as exc:
        print(f"[YOLO worker] detector init failed: {exc!r}", file=sys.stderr, flush=True)
        return 1
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        req = _read_packet(stdin)
        cmd = req.get("cmd")
        if cmd == "shutdown":
            _write_packet(stdout, {"ok": True})
            return 0
        if cmd == "ping":
            _write_packet(
                stdout,
                {
                    "ok": True,
                    "provider": detector.describe().get("providers", [""])[0],
                    "model": detector.describe(),
                },
            )
            continue
        if cmd == "validate":
            try:
                sample = np.zeros((480, 640, 3), dtype=np.uint8)
                detector.infer(sample, 0.25, 0.45)
                _write_packet(stdout, {"ok": True, "model": detector.describe()})
            except Exception as exc:
                _write_packet(stdout, {"ok": False, "error": repr(exc)})
            continue
        if cmd != "infer":
            _write_packet(stdout, {"ok": False, "error": f"unknown command: {cmd}"})
            continue

        try:
            frame_jpg = req.get("frame_jpg") or b""
            arr = np.frombuffer(frame_jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError("failed to decode frame")
            detections = detector.infer(
                frame,
                float(req.get("conf", 0.25)),
                float(req.get("iou", 0.45)),
            )
            _write_packet(stdout, {"ok": True, "detections": detections})
        except Exception as exc:
            _write_packet(stdout, {"ok": False, "error": repr(exc)})


class YoloOnnxSubprocessDetector:
    """与 YOLOOnnxDetector 同接口的进程隔离代理。"""

    def __init__(
        self,
        model_path: str,
        startup_timeout_s: float = 15.0,
        provider: str = "auto",
    ):
        self.model_path = os.path.abspath(model_path)
        self.startup_timeout_s = float(startup_timeout_s)
        requested = str(provider or "auto").strip()
        self.provider = "auto" if requested.casefold() == "auto" else requested
        self._process: Optional[subprocess.Popen] = None
        self._responses: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._io_lock = threading.Lock()
        self._reader_thread: Optional[threading.Thread] = None
        self._log_file = None
        self.model_info: Dict[str, Any] = {}
        self.class_names: List[str] = []

    def warmup(self) -> None:
        self._ensure_process()
        resp = self._request({"cmd": "ping"}, timeout_s=self.startup_timeout_s)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "YOLO worker warmup failed")
        self.model_info = dict(resp.get("model") or {})
        self.class_names = [
            str(value) for value in self.model_info.get("class_names", [])
        ]

    def describe(self) -> Dict[str, Any]:
        self._ensure_process()
        response = self._request({"cmd": "ping"}, timeout_s=self.startup_timeout_s)
        if not response.get("ok"):
            raise RuntimeError(response.get("error") or "YOLO worker describe failed")
        self.model_info = dict(response.get("model") or {})
        self.class_names = [
            str(value) for value in self.model_info.get("class_names", [])
        ]
        return dict(self.model_info)

    def validate(self) -> Dict[str, Any]:
        response = self._request({"cmd": "validate"}, timeout_s=self.startup_timeout_s)
        if not response.get("ok"):
            raise RuntimeError(response.get("error") or "YOLO model validation failed")
        return dict(response.get("model") or {})

    def infer(self, bgr: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.45) -> List[Dict[str, Any]]:
        if bgr is None or not isinstance(bgr, np.ndarray):
            raise ValueError("invalid frame for YOLO subprocess detector")
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise RuntimeError("failed to encode frame for YOLO worker")
        resp = self._request(
            {
                "cmd": "infer",
                "frame_jpg": encoded.tobytes(),
                "conf": float(conf_thres),
                "iou": float(iou_thres),
            },
            timeout_s=8.0,
        )
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error") or "YOLO worker inference failed")
        return list(resp.get("detections") or [])

    def close(self) -> None:
        proc = self._process
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    self._request({"cmd": "shutdown"}, timeout_s=1.0)
                except Exception:
                    pass
                if proc.poll() is None:
                    proc.terminate()
        finally:
            try:
                if self._log_file is not None:
                    self._log_file.close()
            except Exception:
                pass
            self._log_file = None
            self._process = None

    def _ensure_process(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        self.close()

        env = os.environ.copy()
        env["HORIZON_ORT_PROVIDER"] = self.provider
        worker_cwd = None
        if getattr(sys, "frozen", False):
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            worker_cwd = exe_dir
            internal_dir = getattr(sys, "_MEIPASS", "") or os.path.join(exe_dir, "_internal")
            if os.path.isdir(internal_dir):
                path_env = env.get("PATH", "")
                for sub in ("onnxruntime/capi", "onnxruntime", ""):
                    candidate = os.path.join(internal_dir, sub) if sub else internal_dir
                    candidate = os.path.abspath(candidate)
                    if os.path.isdir(candidate) and candidate.lower() not in path_env.lower():
                        path_env = candidate + os.pathsep + path_env
                env["PATH"] = path_env
        log_dir = os.path.join(
            os.environ.get("HORIZON_DATA_DIR", os.getcwd()),
            "logs",
        )
        os.makedirs(log_dir, exist_ok=True)
        self._log_file = open(os.path.join(log_dir, "yolo_onnx_worker.log"), "a", encoding="utf-8", errors="replace")

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        cmd = [sys.executable, "-m", _MODULE_NAME, "--worker", self.model_path]
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log_file,
            env=env,
            cwd=worker_cwd,
            creationflags=creationflags,
        )
        self._reader_thread = threading.Thread(target=self._reader_loop, name="YoloOnnxWorkerReader", daemon=True)
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        proc = self._process
        if proc is None or proc.stdout is None:
            return
        try:
            while proc.poll() is None:
                self._responses.put(_read_packet(proc.stdout))
        except Exception as exc:
            self._responses.put({"ok": False, "error": f"YOLO worker read failed: {exc}"})

    def _request(self, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
        with self._io_lock:
            self._ensure_process()
            proc = self._process
            if proc is None or proc.stdin is None:
                raise RuntimeError("YOLO worker not started")
            if proc.poll() is not None:
                raise RuntimeError(f"YOLO worker exited: {proc.returncode}")
            while True:
                try:
                    self._responses.get_nowait()
                except queue.Empty:
                    break
            _write_packet(proc.stdin, payload)
            deadline = time.time() + float(timeout_s)
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"YOLO worker exited: {proc.returncode}")
                remaining = deadline - time.time()
                if remaining <= 0:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    self._process = None
                    raise TimeoutError("YOLO worker timeout")
                try:
                    return self._responses.get(timeout=min(0.1, remaining))
                except queue.Empty:
                    continue


def main() -> int:
    try:
        if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
            return _worker_loop(sys.argv[2])
        print("Usage: python -m Embodied_SDK.Horizon_Core.core.arm_core.yolo_onnx_worker --worker <model.onnx>")
        return 2
    except Exception as exc:
        print(f"[YOLO worker] fatal: {exc!r}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
