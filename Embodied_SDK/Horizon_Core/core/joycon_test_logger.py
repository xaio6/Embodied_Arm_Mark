"""Bounded asynchronous JSONL logger for Joy-Con hardware test sessions."""

from __future__ import annotations

import json
import math
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


def _json_safe(value: Any, depth: int = 0) -> Any:
    if depth > 8:
        return repr(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, dict):
        return {str(key): _json_safe(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item, depth + 1) for item in value]
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist(), depth + 1)
        except Exception:
            pass
    if hasattr(value, "value") and isinstance(getattr(value, "value", None), (str, int, float, bool)):
        return _json_safe(value.value, depth + 1)
    return repr(value)


class JoyconTestLogger:
    """Write test records outside the control thread using a bounded queue."""

    def __init__(
        self,
        *,
        queue_size: int = 20000,
        rotate_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=max(100, int(queue_size)))
        self._rotate_bytes = max(1024 * 1024, int(rotate_bytes))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._session_dir: Optional[Path] = None
        self._current_path: Optional[Path] = None
        self._paths = []
        self._written = 0
        self._dropped = 0
        self._writer_errors = 0
        self._started_wall_ns = 0
        self._started_monotonic_ns = 0

    @staticmethod
    def default_root() -> Path:
        return Path(__file__).resolve().parents[3] / "logs" / "joycon_tests"

    def start(self, *, root_dir: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            if self._active:
                return self.status()
            stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
            base = Path(root_dir).expanduser().resolve() if root_dir else self.default_root()
            session_dir = base / f"joycon_{stamp}"
            session_dir.mkdir(parents=True, exist_ok=False)
            self._session_dir = session_dir
            self._current_path = None
            self._paths = []
            self._written = 0
            self._dropped = 0
            self._writer_errors = 0
            self._started_wall_ns = time.time_ns()
            self._started_monotonic_ns = time.monotonic_ns()
            self._stop_event.clear()
            self._active = True
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="JoyconTestLogWriter",
                daemon=True,
            )
            self._thread.start()
        self.record(
            "session_start",
            schema_version=1,
            metadata=dict(metadata or {}),
        )
        return self.status()

    def record(self, event: str, **data: Any) -> bool:
        if not self._active:
            return False
        item = {
            "schema_version": 1,
            "event": str(event),
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.monotonic_ns(),
            "data": data,
        }
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self._dropped += 1
            return False

    def stop(self, *, reason: str = "user_stop") -> Dict[str, Any]:
        if not self._active:
            return self.status()
        self.record("session_stop", reason=str(reason))
        self._active = False
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=8.0)
        summary = self.status()
        summary.update({
            "reason": str(reason),
            "stopped_wall_ns": time.time_ns(),
            "duration_s": max(0.0, (time.monotonic_ns() - self._started_monotonic_ns) / 1e9),
        })
        session_dir = self._session_dir
        if session_dir is not None:
            try:
                with (session_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as handle:
                    json.dump(_json_safe(summary), handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
            except Exception:
                self._writer_errors += 1
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "active": bool(self._active),
            "session_dir": str(self._session_dir) if self._session_dir else "",
            "current_file": str(self._current_path) if self._current_path else "",
            "files": [str(path) for path in self._paths],
            "written_records": int(self._written),
            "dropped_records": int(self._dropped),
            "writer_errors": int(self._writer_errors),
            "queued_records": int(self._queue.qsize()),
            "started_wall_ns": int(self._started_wall_ns),
        }

    def _open_part(self, part_index: int):
        if self._session_dir is None:
            raise RuntimeError("test log session directory is unavailable")
        path = self._session_dir / f"records_{part_index:03d}.jsonl"
        handle = path.open("a", encoding="utf-8", newline="\n", buffering=1024 * 1024)
        self._current_path = path
        self._paths.append(path)
        return handle

    def _writer_loop(self) -> None:
        handle = None
        part_index = 1
        part_bytes = 0
        pending_flush = 0
        last_flush = time.monotonic()
        try:
            handle = self._open_part(part_index)
            while (not self._stop_event.is_set()) or (not self._queue.empty()):
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if handle is not None and pending_flush and time.monotonic() - last_flush >= 0.25:
                        handle.flush()
                        pending_flush = 0
                        last_flush = time.monotonic()
                    continue
                try:
                    line = json.dumps(_json_safe(item), ensure_ascii=False, separators=(",", ":")) + "\n"
                    encoded_size = len(line.encode("utf-8"))
                    if part_bytes and part_bytes + encoded_size > self._rotate_bytes:
                        handle.flush()
                        handle.close()
                        part_index += 1
                        handle = self._open_part(part_index)
                        part_bytes = 0
                    handle.write(line)
                    part_bytes += encoded_size
                    self._written += 1
                    pending_flush += 1
                    if pending_flush >= 100 or time.monotonic() - last_flush >= 0.25:
                        handle.flush()
                        pending_flush = 0
                        last_flush = time.monotonic()
                except Exception:
                    self._writer_errors += 1
                finally:
                    self._queue.task_done()
        except Exception:
            self._writer_errors += 1
        finally:
            if handle is not None:
                try:
                    handle.flush()
                    handle.close()
                except Exception:
                    self._writer_errors += 1
