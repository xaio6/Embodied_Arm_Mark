#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""无界面依赖的自动化配方执行器。

执行器只负责解析、校验和编排步骤；机械臂、视觉、夹爪等实际动作由用户提供的
provider 完成。这样同一份配方可以用于脚本、ROS2 节点或其他应用。
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable


class AutomationCancelled(RuntimeError):
    """用户主动取消自动化任务。"""


class AutomationExecutionError(RuntimeError):
    """配方或设备动作无法完成。"""


SUPPORTED_STEP_TYPES = {
    "action", "vision", "gripper_open", "gripper_close", "grasp_ready",
    "home", "initial", "wait", "place", "safe_retract",
}


def validate_recipe(recipe: dict[str, Any], config_dir: str | Path | None = None) -> list[str]:
    """检查配方结构及引用资源；空列表表示可以交给执行器。"""
    errors: list[str] = []
    if recipe.get("schema") != "horizon.mark.automation.recipe.v2":
        errors.append("schema 必须是 horizon.mark.automation.recipe.v2")
    steps = recipe.get("task_steps")
    if not isinstance(steps, list) or not steps:
        errors.append("task_steps 必须是非空数组")
        return errors
    base = Path(config_dir).resolve() if config_dir else None
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"第 {index} 步不是对象")
            continue
        step_type = str(step.get("type") or "")
        if step_type not in SUPPORTED_STEP_TYPES:
            errors.append(f"第 {index} 步类型不支持：{step_type or '<空>'}")
            continue
        resource_spec = {
            "action": ("teaching_program", "示教器任务"),
            "vision": ("vision_tasks", "视觉任务"),
            "place": ("teaching_program", "示教器任务"),
        }.get(step_type)
        if resource_spec:
            resource = str(step.get("resource") or "").strip()
            folder, resource_label = resource_spec
            if not resource:
                errors.append(f"第 {index} 步未选择{resource_label}")
            elif base is None:
                errors.append(
                    f"第 {index} 步引用了{resource_label}，校验和执行时必须提供 config_dir"
                )
            elif not (base / folder / resource).is_file():
                errors.append(
                    f"第 {index} 步选择的{resource_label}不存在：config/{folder}/{resource}"
                )
        if step_type == "wait":
            try:
                if float(step.get("seconds", 0)) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(f"第 {index} 步 seconds 必须是非负数")
    return errors


class AutomationExecutor:
    """按顺序执行 task_steps，并支持取消、状态回调和错误即停。

    provider 应按所用步骤实现这些方法：run_teaching_program、run_vision_task、
    open_gripper、close_gripper、move_grasp_ready、move_home、move_initial、
    run_place、safe_retract、emergency_stop。方法返回 bool、(bool, message) 或
    {"ok": bool, "message": str}。
    """

    METHOD_BY_TYPE = {
        "action": "run_teaching_program",
        "vision": "run_vision_task",
        "gripper_open": "open_gripper",
        "gripper_close": "close_gripper",
        "grasp_ready": "move_grasp_ready",
        "home": "move_home",
        "initial": "move_initial",
        "place": "run_place",
        "safe_retract": "safe_retract",
    }

    def __init__(self, provider: Any, status_callback: Callable[[str, dict], None] | None = None):
        self.provider = provider
        self.status_callback = status_callback
        self._cancel = threading.Event()

    def cancel(self, emergency: bool = False) -> None:
        self._cancel.set()
        if emergency:
            stop = getattr(self.provider, "emergency_stop", None)
            if callable(stop):
                stop()

    def _check_cancelled(self) -> None:
        if self._cancel.is_set():
            raise AutomationCancelled("自动化任务已停止")

    def _emit(self, stage: str, **payload: Any) -> None:
        if self.status_callback:
            self.status_callback(stage, payload)

    @staticmethod
    def _result(value: Any) -> tuple[bool, str]:
        if isinstance(value, tuple):
            return bool(value[0]), str(value[1] if len(value) > 1 else "")
        if isinstance(value, dict):
            return bool(value.get("ok", value.get("success", False))), str(value.get("message", ""))
        return bool(value), ""

    def _call(self, method_name: str, step: dict[str, Any]) -> None:
        method = getattr(self.provider, method_name, None)
        if not callable(method):
            raise AutomationExecutionError(f"provider 缺少方法：{method_name}")
        if method_name in {"run_teaching_program", "run_vision_task"}:
            result = method(str(step["resource"]), step)
        elif method_name in {"run_place", "safe_retract"}:
            result = method(step)
        else:
            result = method()
        ok, message = self._result(result)
        if not ok:
            raise AutomationExecutionError(message or f"{method_name} 执行失败")

    def run(self, recipe: dict[str, Any], config_dir: str | Path | None = None) -> dict[str, Any]:
        errors = validate_recipe(recipe, config_dir)
        if errors:
            raise AutomationExecutionError("；".join(errors))
        steps = recipe["task_steps"]
        self._cancel.clear()
        self._emit("started", name=recipe.get("name", ""), total=len(steps))
        for index, step in enumerate(steps, start=1):
            self._check_cancelled()
            step_type = str(step["type"])
            self._emit("step_started", index=index, total=len(steps), type=step_type)
            if step_type == "wait":
                deadline = time.monotonic() + float(step.get("seconds", 0))
                while time.monotonic() < deadline:
                    self._check_cancelled()
                    time.sleep(min(0.05, deadline - time.monotonic()))
            else:
                self._call(self.METHOD_BY_TYPE[step_type], step)
            self._emit("step_finished", index=index, total=len(steps), type=step_type)
        result = {"ok": True, "completed_steps": len(steps), "name": recipe.get("name", "")}
        self._emit("finished", **result)
        return result
