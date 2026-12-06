#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""演示任务相关的轻量配置读取。"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional


def get_project_root() -> str:
    current = os.path.abspath(__file__)
    for _ in range(5):
        current = os.path.dirname(current)
    return current


def get_embodied_config_dir() -> str:
    return os.path.join(get_project_root(), "config", "embodied_config")


def load_json_file(path: str, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def load_preset_actions() -> Dict[str, Dict[str, Any]]:
    path = os.path.join(get_embodied_config_dir(), "preset_actions.json")
    data = load_json_file(path, {})
    return data if isinstance(data, dict) else {}


def get_preset_action(name: str) -> Dict[str, Any]:
    actions = load_preset_actions()
    payload = actions.get(str(name or "").strip(), {})
    return dict(payload or {}) if isinstance(payload, dict) else {}


def get_preset_action_joints(name: str, fallback: Optional[List[float]] = None) -> List[float]:
    action = get_preset_action(name)
    joints = action.get("joints")
    if isinstance(joints, list) and joints and not isinstance(joints[0], list):
        try:
            return [float(v) for v in joints[:6]]
        except Exception:
            pass
    return list(fallback or [])


def get_preset_action_duration(name: str, fallback: float = 2.0) -> float:
    action = get_preset_action(name)
    try:
        return float(action.get("duration", fallback) or fallback)
    except Exception:
        return float(fallback)


def get_tutorial_knowledge_path() -> str:
    return os.path.join(get_embodied_config_dir(), "tutorial_knowledge.json")


def load_tutorial_knowledge() -> Dict[str, Any]:
    data = load_json_file(get_tutorial_knowledge_path(), {})
    return data if isinstance(data, dict) else {}
