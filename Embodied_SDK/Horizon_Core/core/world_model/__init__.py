# -*- coding: utf-8 -*-
"""
World Model System - 世界模型系统

在 Horizon 三层决策架构旁新增的环境驱动模块：
- PerceptionEngine: 感知引擎（复用 YOLO）
- MultimodalPerceptionEngine: 多模态感知引擎
- ObjectMemory: 物体记忆（SQLite）
- EventEngine: 事件引擎
- ScanScheduler: 主动观察策略
"""

from .object_memory import ObjectMemory, default_world_model_db_path
from .perception_engine import PerceptionEngine
from .multimodal_perception_engine import MultimodalPerceptionEngine
from .hybrid_perception_engine import HybridPerceptionEngine
from .self_model import SelfModel
from .scan_scheduler import ScanScheduler
from .perception_drain_worker import PerceptionDrainWorker
from .memory_query import MemoryQuery
from .event_engine import EventEngine, EventType
from .active_perception_debug import (
    ap_debug_enabled,
    ap_debug_kv,
    ap_debug_print,
    resolve_idle_vlm_timeout_sec,
)

__all__ = [
    "ObjectMemory",
    "default_world_model_db_path",
    "PerceptionEngine",
    "MultimodalPerceptionEngine",
    "HybridPerceptionEngine",
    "SelfModel",
    "ScanScheduler",
    "PerceptionDrainWorker",
    "MemoryQuery",
    "EventEngine",
    "EventType",
    "ap_debug_enabled",
    "ap_debug_kv",
    "ap_debug_print",
    "resolve_idle_vlm_timeout_sec",
]
