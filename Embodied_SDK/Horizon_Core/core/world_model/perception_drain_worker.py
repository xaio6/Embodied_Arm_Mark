from __future__ import annotations

import queue
import threading
import os
import time
from typing import Any, Callable, Dict, List, Optional

from .active_perception_debug import ap_debug_kv, ap_debug_print, resolve_idle_vlm_timeout_sec
from .event_engine import EventEngine
from .multimodal_perception_engine import MultimodalPerceptionEngine
from .object_memory import ObjectMemory, default_world_model_db_path
from .scan_scheduler import ScanScheduler
from .self_model import SelfModel


class PerceptionDrainWorker:
    """后台消费已采集视点包，执行识别、落库与事件生成。"""

    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        multimodal_provider: str = "",
        result_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
        memory_db_path: Optional[str] = None,
    ) -> None:
        self.config_path = str(config_path or "").strip() or None
        self.multimodal_provider = str(multimodal_provider or "").strip()
        mp = str(memory_db_path or "").strip()
        self._memory_db_path = mp or default_world_model_db_path()
        self._result_callback = result_callback
        self._log_callback = log_callback
        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._accepting = False
        self._stop_when_empty = False
        self._force_stop = threading.Event()
        self._paused = threading.Event()
        self._running = False
        self._processing_task = False
        self.analysis_timeout_sec = float(resolve_idle_vlm_timeout_sec())

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._accepting = True
            self._stop_when_empty = False
            self._force_stop.clear()
            self._paused.clear()
            # 须在 thread.start() 前置 True，否则首包 submit 可能在 _run 入口前因 _running=False 被拒
            self._running = True
            self._thread = threading.Thread(
                target=self._run,
                name="idle_perception_drain_worker",
                daemon=True,
            )
            self._thread.start()

    def is_running(self) -> bool:
        with self._lock:
            return bool(self._running)

    def has_pending_tasks(self) -> bool:
        return self.pending_count() > 0

    def pending_count(self) -> int:
        try:
            return int(self._queue.qsize())
        except Exception:
            return 0

    def is_processing(self) -> bool:
        """当前是否正在执行某一轮的 process_captured_scan_round（队列已取出任务时 qsize 也会为 0）。"""
        with self._lock:
            return bool(self._processing_task)

    def busy(self) -> bool:
        """队列中仍有任务，或正在处理一轮识别。"""
        try:
            if self.is_processing():
                return True
            return self.pending_count() > 0
        except Exception:
            return False

    def submit_scan_result(
        self,
        *,
        captured_result: Dict[str, Any],
        result_metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        task = {
            "captured_result": dict(captured_result or {}),
            "result_metadata": dict(result_metadata or {}),
        }
        with self._lock:
            thread_alive = bool(self._thread is not None and self._thread.is_alive() and self._running)
            if (not self._accepting) or (not thread_alive):
                ap_debug_kv(
                    "perception_drain_worker.submit_rejected",
                    accepting=bool(self._accepting),
                    thread_alive=bool(thread_alive),
                    running=bool(self._running),
                )
                return False
            self._queue.put(task)
            ap_debug_kv(
                "perception_drain_worker.submit_ok",
                queue_after=self.pending_count(),
                scan_round_id=str((captured_result or {}).get("scan_round_id", "") or ""),
            )
            return True

    def drain_then_stop(self) -> None:
        with self._lock:
            self._accepting = False
            self._stop_when_empty = True
            self._paused.clear()

    def force_stop(self) -> None:
        with self._lock:
            self._accepting = False
            self._stop_when_empty = True
            self._force_stop.set()
            self._paused.clear()
            # 立即视为已停止，避免退出时 is_running() 仍为 True（工作线程可能仍卡在 VLM/落库数分钟）
            self._running = False
            try:
                while True:
                    self._queue.get_nowait()
                    self._queue.task_done()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(None)
            except Exception:
                pass

    def pause_processing(self) -> None:
        with self._lock:
            self._paused.set()

    def resume_processing(self) -> None:
        with self._lock:
            self._paused.clear()

    def is_paused(self) -> bool:
        with self._lock:
            return bool(self._paused.is_set())

    def wait_until_stopped(self, timeout: float = 0.0) -> bool:
        thread = None
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        try:
            thread.join(timeout=max(0.0, float(timeout or 0.0)) or None)
        except Exception:
            return False
        return not thread.is_alive()

    def _build_scheduler(self) -> ScanScheduler:
        memory = ObjectMemory(db_path=self._memory_db_path)
        perception = MultimodalPerceptionEngine(
            provider=self.multimodal_provider,
            config_path=self.config_path,
            perception_profile=MultimodalPerceptionEngine.PROFILE_ACTIVE_PERCEPTION,
        )
        self_model = SelfModel()
        event_engine = EventEngine(memory=memory)
        return ScanScheduler(
            memory=memory,
            perception=perception,
            self_model=self_model,
            event_engine=event_engine,
        )

    def _emit_log(self, message: str) -> None:
        if not callable(self._log_callback):
            return
        try:
            self._log_callback(str(message or ""))
        except Exception:
            pass

    def _emit_result(self, result: Dict[str, Any]) -> None:
        if not callable(self._result_callback):
            return
        try:
            self._result_callback(dict(result or {}))
        except Exception:
            pass

    def _run(self) -> None:
        scheduler: Optional[ScanScheduler] = None
        try:
            self._emit_log(
                f"ℹ️ 后台主动感知识别线程已启动（单视点多模态超时 {self.analysis_timeout_sec:.0f}s）"
            )
            scheduler = self._build_scheduler()
            try:
                ap_debug_kv(
                    "perception_drain_worker.scheduler_ready",
                    memory_db=str(getattr(scheduler.memory, "db_path", "") or ""),
                    vlm_timeout_sec=float(getattr(self, "analysis_timeout_sec", 0.0) or 0.0),
                )
            except Exception:
                pass
            while not self._force_stop.is_set():
                if self._paused.is_set():
                    time.sleep(0.05)
                    continue
                if self._stop_when_empty and self._queue.empty():
                    break
                try:
                    task = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if task is None:
                    self._queue.task_done()
                    break
                if self._paused.is_set():
                    try:
                        self._queue.put(task)
                    finally:
                        self._queue.task_done()
                    time.sleep(0.05)
                    continue
                try:
                    captured_result = dict(task.get("captured_result", {}) or {})
                    metadata = dict(task.get("result_metadata", {}) or {})
                    packets = list(captured_result.get("packets", []) or [])
                    records = list(captured_result.get("records", []) or [])
                    ap_debug_kv(
                        "perception_drain_worker.task_begin",
                        scan_round_id=str(captured_result.get("scan_round_id", "") or ""),
                        session_id=str(captured_result.get("session_id", "") or ""),
                        task_session_id=str(captured_result.get("task_session_id", "") or ""),
                        packets=len(packets),
                        records=len(records),
                        paused=bool(self._paused.is_set()),
                    )
                    self._emit_log(
                        f"🧠 后台主动感知识别开始处理：{len(packets)} 个视点"
                    )
                    with self._lock:
                        self._processing_task = True
                    try:
                        processed = scheduler.process_captured_scan_round(
                            scan_round_id=str(captured_result.get("scan_round_id", "") or ""),
                            packets=packets,
                            records=records,
                            session_id=str(captured_result.get("session_id", "") or ""),
                            task_session_id=str(captured_result.get("task_session_id", "") or ""),
                            analysis_packet_budget=int(captured_result.get("analysis_viewpoints_budget", 0) or 0),
                            analysis_packet_max_total=int(captured_result.get("analysis_viewpoints_max_total", 0) or 0),
                        )
                    finally:
                        with self._lock:
                            self._processing_task = False
                    if metadata:
                        for _k in (
                            "idle_scan_mode",
                            "idle_scan_mode_label",
                            "idle_scan_phase",
                            "local_revisit_rounds",
                            "captured_viewpoints_total",
                            "analysis_viewpoints_budget",
                            "analysis_viewpoints_selected",
                            "analysis_viewpoint_ids",
                        ):
                            if _k in metadata:
                                processed[_k] = metadata[_k]
                    processed["analysis_viewpoints_selected"] = int(processed.get("processed_viewpoints", 0) or 0)
                    self._emit_log(
                        f"✅ 后台主动感知识别完成：processed={int(processed.get('processed_viewpoints', 0) or 0)} "
                        f"detections={int(processed.get('total_detections', 0) or 0)} "
                        f"events={int(processed.get('event_count', 0) or 0)}"
                    )
                    ap_debug_kv(
                        "perception_drain_worker.task_done",
                        scan_round_id=str(processed.get("scan_round_id", "") or ""),
                        session_id=str(processed.get("session_id", "") or ""),
                        processed_viewpoints=int(processed.get("processed_viewpoints", 0) or 0),
                        total_detections=int(processed.get("total_detections", 0) or 0),
                        event_count=int(processed.get("event_count", 0) or 0),
                    )
                    self._emit_result(processed)
                except Exception as e:
                    import traceback

                    ap_debug_print(f"perception_drain_worker.task FAILED: {e!r}\n{traceback.format_exc()}")
                    self._emit_log(f"⚠️ 后台主动感知识别落库失败: {e}")
                finally:
                    self._queue.task_done()
        except Exception as e:
            self._emit_log(f"⚠️ 后台主动感知识别线程异常退出: {e}")
        finally:
            if scheduler is not None:
                try:
                    scheduler.memory.close()
                except Exception:
                    pass
            with self._lock:
                self._running = False
                self._thread = None
