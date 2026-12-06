# -*- coding: utf-8 -*-
"""
Scan Scheduler - 主动观察调度器

阶段 0 目标：
- 使用一组前向观察点完成一轮扫描
- 每个视点采集当前帧
- 用 PerceptionEngine 检测物体
- 用 SelfModel 捕获自身姿态
- 将“物体 + 自身姿态 + 视点”一起写入 ObjectMemory
"""

from __future__ import annotations

import os
import queue
import random
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from ... import gateway as horizon_gateway

from .active_perception_debug import ap_debug_kv
from .event_engine import EventEngine, EventType
from .object_memory import ObjectMemory
from .perception_engine import PerceptionEngine
from .self_model import SelfModel


class ScanScheduler:
    """最小可用扫描调度器。"""

    DEFAULT_BASE_POSE = [0.0, -20.0, 20.0, 0.0, 60.0, 0.0]
    # 通用回退（非 small_world 专用）；小世界主动感知默认见下「ACTIVE_PERCEPTION」
    DEFAULT_J1_SCAN_ORDER = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
    DEFAULT_J5_SCAN_LEVELS = (60.0, 40.0, 20.0, 75.0, 85.0)
    # 主动感知小世界：J1∈[-90°,90°] 与 J5∈[0°,60°] 交叉网格，6×4=24 视点（行=J5 层，列=J1 扫掠）
    DEFAULT_ACTIVE_PERCEPTION_J1_VALUES = (-90.0, -54.0, -18.0, 18.0, 54.0, 90.0)
    DEFAULT_ACTIVE_PERCEPTION_J5_LEVELS = (60.0, 40.0, 20.0, 0.0)
    DEFAULT_GRASP_SEARCH_J1_VALUES = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
    DEFAULT_GRASP_SEARCH_J5_LEVELS = (60.0,)
    DEFAULT_CONTEXT_J1_VALUES = (-60.0, 0.0, 60.0)
    DEFAULT_CONTEXT_J5_LEVELS = (5.0, 15.0)

    def __init__(
        self,
        *,
        memory: Optional[ObjectMemory] = None,
        perception: Optional[PerceptionEngine] = None,
        self_model: Optional[SelfModel] = None,
        event_engine: Optional[EventEngine] = None,
        embodied_module: Any = None,
        embodied_internal_module: Any = None,
    ):
        self.memory = memory or ObjectMemory()
        self.perception = perception or PerceptionEngine()
        self.self_model = self_model or SelfModel(embodied_internal_module=embodied_internal_module)
        self.event_engine = event_engine or EventEngine(memory=self.memory)
        self.embodied = embodied_module
        self.embodied_internal = embodied_internal_module or horizon_gateway.get_embodied_internal_module()
        self._prev_detections: Optional[List[Dict]] = None

    def _get_embodied(self):
        """懒加载 embodied 模块，避免 dry-run 时引入不必要依赖。"""
        if self.embodied is None:
            self.embodied = horizon_gateway.get_embodied_module()
        return self.embodied

    def _get_current_camera_observation(self) -> Dict[str, Any]:
        """获取当前相机观测，兼容旧版只有 RGB 的状态。"""
        getter = getattr(self.embodied_internal, "_get_current_camera_observation", None)
        if callable(getter):
            observation = getter() or {}
            if isinstance(observation, dict):
                if observation.get("frame") is not None:
                    return observation
        return {
            "frame": self.embodied_internal._get_current_camera_frame(),
            "depth_frame": None,
            "intrinsics": None,
            "source": "opencv",
            "timestamp": None,
        }

    def _estimate_depth_mm(self, depth_frame: Any, bbox: Any) -> Optional[float]:
        """从检测框中心区域估计稳健深度值（毫米）。"""
        if not isinstance(depth_frame, np.ndarray) or depth_frame.ndim != 2:
            return None
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except Exception:
            return None

        h, w = depth_frame.shape[:2]
        x1 = max(0, min(int(round(x1)), w - 1))
        x2 = max(0, min(int(round(x2)), w))
        y1 = max(0, min(int(round(y1)), h - 1))
        y2 = max(0, min(int(round(y2)), h))
        if x2 <= x1 or y2 <= y1:
            return None

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        half_w = max(1, int((x2 - x1) * 0.15))
        half_h = max(1, int((y2 - y1) * 0.15))
        roi = depth_frame[max(0, cy - half_h):min(h, cy + half_h + 1), max(0, cx - half_w):min(w, cx + half_w + 1)]
        if roi.size == 0:
            return None

        valid = roi[(roi > 0) & np.isfinite(roi)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _normalize_intrinsics(self, intrinsics: Any) -> Optional[Dict[str, float]]:
        """统一读取内参字段。"""
        if intrinsics is None:
            return None
        fields = ("fx_depth", "fy_depth", "cx_depth", "cy_depth")
        if isinstance(intrinsics, dict):
            if all(k in intrinsics for k in fields):
                return {k: float(intrinsics[k]) for k in fields}
            return None
        try:
            return {k: float(getattr(intrinsics, k)) for k in fields}
        except Exception:
            return None

    def _camera_pixel_to_camera_point_mm(
        self,
        *,
        center: Any,
        depth_mm: Optional[float],
        intrinsics: Any,
    ) -> Optional[List[float]]:
        """像素中心 + 深度 -> 相机坐标系 3D 点（毫米）。"""
        if depth_mm is None or depth_mm <= 0:
            return None
        intr = self._normalize_intrinsics(intrinsics)
        if intr is None:
            return None
        try:
            u = float(center[0])
            v = float(center[1])
        except Exception:
            return None

        z = float(depth_mm)
        x = (u - intr["cx_depth"]) * z / intr["fx_depth"]
        y = (v - intr["cy_depth"]) * z / intr["fy_depth"]
        return [float(x), float(y), float(z)]

    def _camera_point_to_base_point_mm(
        self,
        *,
        camera_point_mm: Optional[List[float]],
        camera_pose_in_base: Dict[str, Any],
    ) -> Optional[List[float]]:
        """相机坐标点 -> 机械臂基座坐标点（毫米）。"""
        if not camera_point_mm or len(camera_point_mm) < 3:
            return None
        try:
            pose = [
                float(camera_pose_in_base.get("x", 0.0)),
                float(camera_pose_in_base.get("y", 0.0)),
                float(camera_pose_in_base.get("z", 0.0)),
                float(camera_pose_in_base.get("yaw", 0.0)),
                float(camera_pose_in_base.get("pitch", 0.0)),
                float(camera_pose_in_base.get("roll", 0.0)),
            ]
            rt_camera2base = self.embodied_internal._pose_to_homogeneous_matrix(pose)
            point = np.array([camera_point_mm[0], camera_point_mm[1], camera_point_mm[2], 1.0], dtype=np.float64).reshape(4, 1)
            base_point = rt_camera2base @ point
            return [
                float(base_point[0, 0]),
                float(base_point[1, 0]),
                float(base_point[2, 0]),
            ]
        except Exception:
            return None

    def _estimate_center_depth_mm(self, depth_frame: Any) -> Optional[float]:
        """估计当前画面中心区域的稳健深度值（毫米）。"""
        if not isinstance(depth_frame, np.ndarray) or depth_frame.ndim != 2:
            return None
        h, w = depth_frame.shape[:2]
        if h <= 0 or w <= 0:
            return None
        cx = w // 2
        cy = h // 2
        half_w = max(2, int(w * 0.04))
        half_h = max(2, int(h * 0.04))
        roi = depth_frame[max(0, cy - half_h):min(h, cy + half_h + 1), max(0, cx - half_w):min(w, cx + half_w + 1)]
        if roi.size == 0:
            return None
        valid = roi[(roi > 0) & np.isfinite(roi)]
        if valid.size == 0:
            return None
        return float(np.median(valid))

    def _scan_pose_cost(self, pose_a: Optional[List[float]], pose_b: Optional[List[float]]) -> float:
        """估计两组关节姿态间的运动代价，优先惩罚 J1/J5 大跨越。"""
        if not pose_a or not pose_b or len(pose_a) < 6 or len(pose_b) < 6:
            return float("inf")
        try:
            j1_cost = abs(float(pose_a[0]) - float(pose_b[0]))
            j5_cost = abs(float(pose_a[4]) - float(pose_b[4]))
            return j1_cost + j5_cost * 1.35
        except Exception:
            return float("inf")

    def _order_scan_points_by_motion_cost(
        self,
        points: List[Dict[str, Any]],
        *,
        start_pose: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        用贪心近邻法排序扫描点。

        目标：
        - 避免 J1 在 -90 / +90 间直接大跨越
        - 在固定范围内连续扫过相邻视点
        - 扫描完成后再统一回到全局 anchor
        """
        remaining = [dict(p) for p in points]
        ordered: List[Dict[str, Any]] = []
        current_pose = list(start_pose or self.DEFAULT_BASE_POSE)
        while remaining:
            best_idx = 0
            best_cost = float("inf")
            for idx, point in enumerate(remaining):
                pose = [float(v) for v in point.get("pose", [])[:6]]
                cost = self._scan_pose_cost(current_pose, pose)
                if cost < best_cost:
                    best_cost = cost
                    best_idx = idx
            picked = remaining.pop(best_idx)
            ordered.append(picked)
            current_pose = [float(v) for v in picked.get("pose", [])[:6]]
        return ordered

    def _build_scan_points_from_axes(
        self,
        *,
        layer_name: str,
        base_pose: Optional[List[float]] = None,
        j1_values: Optional[List[float]] = None,
        j5_values: Optional[List[float]] = None,
        viewpoint_prefix: Optional[str] = None,
        return_to_anchor: bool = False,
        order_mode: str = "motion_cost",
    ) -> List[Dict[str, Any]]:
        pose0 = list(base_pose or self.DEFAULT_BASE_POSE)
        yaw_values = list(j1_values or self.DEFAULT_J1_SCAN_ORDER)
        pitch_values = list(j5_values or self.DEFAULT_J5_SCAN_LEVELS)

        points: List[Dict[str, Any]] = []
        global_anchor_pose = list(pose0)
        prefix = str(viewpoint_prefix or layer_name).strip() or "scan"
        for row, j5_value in enumerate(pitch_values):
            layer_anchor = list(pose0)
            layer_anchor[0] = float(pose0[0])
            layer_anchor[4] = float(j5_value)
            row_pairs = list(enumerate(yaw_values))
            if str(order_mode or "").strip().lower() == "s_curve" and row % 2 == 1:
                row_pairs = list(reversed(row_pairs))
            for visit_col, (col, j1_value) in enumerate(row_pairs):
                pose = list(pose0)
                pose[0] = float(j1_value)
                pose[4] = float(j5_value)
                viewpoint_id = f"{prefix}_r{row}_c{visit_col}"
                points.append(
                    {
                        "viewpoint_id": viewpoint_id,
                        "pose": pose,
                        "row": row,
                        "col": visit_col,
                        "grid_col": col,
                        "scan_layer": str(layer_name),
                        "anchor_pose": list(layer_anchor) if visit_col == 0 else None,
                        "global_anchor_pose": list(global_anchor_pose),
                        "return_to_anchor": bool(return_to_anchor),
                        "visit_via_anchor": bool(visit_col == 0),
                    }
                )
        if str(order_mode or "").strip().lower() == "s_curve":
            return points
        return self._order_scan_points_by_motion_cost(points, start_pose=global_anchor_pose)

    def build_small_world_scan_points(
        self,
        *,
        base_pose: Optional[List[float]] = None,
        j1_values: Optional[List[float]] = None,
        j5_values: Optional[List[float]] = None,
        return_to_anchor: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        构建小世界模型扫描点。

        设计原则：
        - 以自然观察姿态作为全局基准位
        - 主动感知主要扫 J1 / J5：默认在 J1∈[-90°,90°]、J5∈[0°,60°] 上取 6×4=**24** 个交叉视点（曲面采样）
        - 每一层都先回层锚点，再去目标点，避免连续串姿态
        """
        j1 = list(j1_values) if j1_values is not None else list(self.DEFAULT_ACTIVE_PERCEPTION_J1_VALUES)
        j5 = list(j5_values) if j5_values is not None else list(self.DEFAULT_ACTIVE_PERCEPTION_J5_LEVELS)
        return self._build_scan_points_from_axes(
            layer_name="small_world",
            base_pose=base_pose,
            j1_values=j1,
            j5_values=j5,
            viewpoint_prefix="scan",
            return_to_anchor=return_to_anchor,
            order_mode="s_curve",
        )

    def build_grasp_search_scan_points(
        self,
        *,
        base_pose: Optional[List[float]] = None,
        j1_values: Optional[List[float]] = None,
        j5_values: Optional[List[float]] = None,
        return_to_anchor: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        构建抓取搜索扫描点。

        设计原则（近景安全）：
        - J5 固定约 60°，俯视近处桌面，避免大俯仰撞环境
        - 仅 J1 在 ±90° 内左右扫掠
        - 用于当前帧未检出目标时的局部补搜，非全机位主动感知
        """
        pose0 = list(base_pose or self.DEFAULT_BASE_POSE)
        _j5_list = list(j5_values or self.DEFAULT_GRASP_SEARCH_J5_LEVELS) or [60.0]
        pose0[4] = float(_j5_list[0])
        return self._build_scan_points_from_axes(
            layer_name="grasp_search",
            base_pose=pose0,
            j1_values=j1_values or list(self.DEFAULT_GRASP_SEARCH_J1_VALUES),
            j5_values=j5_values or list(self.DEFAULT_GRASP_SEARCH_J5_LEVELS),
            viewpoint_prefix="grasp",
            return_to_anchor=return_to_anchor,
        )

    def build_context_scan_points(
        self,
        *,
        base_pose: Optional[List[float]] = None,
        j1_values: Optional[List[float]] = None,
        j5_values: Optional[List[float]] = None,
        return_to_anchor: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        构建大环境上下文扫描点。

        设计原则：
        - 只做轻量补充，不追求密集覆盖
        - 主要为房间级方位、远处家具、人和大物体提供上下文
        - 默认点位少，避免显著拖慢整轮扫描
        """
        return self._build_scan_points_from_axes(
            layer_name="context",
            base_pose=base_pose,
            j1_values=j1_values or list(self.DEFAULT_CONTEXT_J1_VALUES),
            j5_values=j5_values or list(self.DEFAULT_CONTEXT_J5_LEVELS),
            viewpoint_prefix="context",
            return_to_anchor=return_to_anchor,
        )

    def build_layered_scan_points(
        self,
        *,
        include_small_world: bool = True,
        include_grasp_search: bool = True,
        include_context: bool = True,
        base_pose: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        构建分层扫描拓扑。

        默认顺序：
        1. small_world: 小世界近景
        2. grasp_search: 抓取搜索扇区
        3. context: 远景上下文补点
        """
        layers: List[Dict[str, Any]] = []
        if include_small_world:
            layers.extend(self.build_small_world_scan_points(base_pose=base_pose, return_to_anchor=False))
        if include_grasp_search:
            layers.extend(self.build_grasp_search_scan_points(base_pose=base_pose, return_to_anchor=True))
        if include_context:
            layers.extend(self.build_context_scan_points(base_pose=base_pose, return_to_anchor=True))
        return layers

    def build_grid_scan_points(
        self,
        *,
        base_pose: Optional[List[float]] = None,
        j1_offsets: Optional[List[float]] = None,
        j5_offsets: Optional[List[float]] = None,
        snake_order: bool = True,
    ) -> List[Dict[str, Any]]:
        """兼容旧接口，内部改为新的小世界模型扫描拓扑。"""
        del snake_order
        return self.build_small_world_scan_points(
            base_pose=base_pose,
            j1_values=j1_offsets,
            j5_values=j5_offsets,
            return_to_anchor=True,
        )

    def _is_pose_close(
        self,
        pose_a: Optional[List[float]],
        pose_b: Optional[List[float]],
        *,
        tol_deg: float = 1.0,
    ) -> bool:
        if not pose_a or not pose_b or len(pose_a) < 6 or len(pose_b) < 6:
            return False
        try:
            return all(abs(float(a) - float(b)) <= float(tol_deg) for a, b in zip(pose_a[:6], pose_b[:6]))
        except Exception:
            return False

    def _analyze_viewpoint_packet(
        self,
        packet: Dict[str, Any],
        prev_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """分析单个已采集视点，不直接写库，便于同步/异步共用。"""
        frame = packet.get("frame")
        if frame is None:
            return {
                "detections": [],
                "scene_summary": "",
                "attention_notes": [],
                "scene_change_hint": "",
                "detection_error": "frame_missing",
                "next_prev_detections": None,
            }

        detections: List[Dict[str, Any]] = []
        detection_error = ""
        scene_summary = ""
        attention_notes: List[str] = []
        scene_change_hint = ""
        auxiliary_detections: List[Dict[str, Any]] = []
        perception_mode = ""
        next_prev_detections: Optional[List[Dict[str, Any]]] = None
        try:
            analyze_scene = getattr(self.perception, "analyze_scene_with_stable_ids", None)
            if callable(analyze_scene):
                scene_result = analyze_scene(frame, prev_detections)
                detections = list(scene_result.get("objects", []) or [])
                scene_summary = str(scene_result.get("scene_summary", "") or "").strip()
                attention_notes = [str(x).strip() for x in (scene_result.get("attention_notes") or []) if str(x).strip()]
                scene_change_hint = str(scene_result.get("scene_change_hint", "") or "").strip()
                auxiliary_detections = list(scene_result.get("auxiliary_detections", []) or [])
                perception_mode = str(scene_result.get("perception_mode", "") or "").strip()
            else:
                detections = self.perception.detect_objects_with_stable_ids(frame, prev_detections)
            next_prev_detections = list(detections)
        except Exception as e:
            detections = []
            detection_error = str(e)
            next_prev_detections = None

        return {
            "detections": detections,
            "scene_summary": scene_summary,
            "attention_notes": attention_notes,
            "scene_change_hint": scene_change_hint,
            "auxiliary_detections": auxiliary_detections,
            "perception_mode": perception_mode,
            "detection_error": detection_error,
            "next_prev_detections": next_prev_detections,
        }

    @staticmethod
    def _infer_support_surface(relative_position: str) -> str:
        text = str(relative_position or "").strip()
        if not text:
            return ""
        if any(token in text for token in ("桌", "台面", "桌面")):
            return "table"
        if any(token in text for token in ("地面", "地上", "地板")):
            return "ground"
        return ""

    @staticmethod
    def _infer_landmark_hint(relative_position: str) -> str:
        text = str(relative_position or "").strip()
        if not text:
            return ""
        keywords = ("旁边", "附近", "靠近", "边缘", "前方", "后方", "左侧", "右侧")
        return text if any(k in text for k in keywords) else ""

    @staticmethod
    def _collect_semantic_text(det: Dict[str, Any]) -> str:
        parts: List[str] = []
        for value in (
            det.get("name"),
            det.get("canonical_name"),
            det.get("raw_name"),
            det.get("description"),
            det.get("relative_position"),
        ):
            text = str(value or "").strip()
            if text:
                parts.append(text)
        for alias in list(det.get("aliases", []) or []):
            text = str(alias or "").strip()
            if text:
                parts.append(text)
        return " ".join(parts)

    @classmethod
    def _infer_length_tag(cls, det: Dict[str, Any]) -> str:
        text = cls._collect_semantic_text(det)
        if not text:
            return ""
        if any(token in text for token in ("长条", "细长", "偏长", "长的", "长方")):
            return "long"
        if any(token in text for token in ("短的", "偏短", "小块", "短条")):
            return "short"
        return ""

    @classmethod
    def _infer_shape_tag(cls, det: Dict[str, Any]) -> str:
        text = cls._collect_semantic_text(det)
        if not text:
            return ""
        if any(token in text for token in ("长方体", "长方块", "长条块")):
            return "cuboid"
        if any(token in text for token in ("立方体", "方块", "方形块", "小方块")):
            return "cube"
        return ""

    def _apply_viewpoint_analysis(
        self,
        *,
        packet: Dict[str, Any],
        analysis: Dict[str, Any],
        record: Dict[str, Any],
        scan_round_id: str,
        session_id: Optional[str],
    ) -> int:
        """将单个视点分析结果写入 memory，并更新对应 record。"""
        timestamp = str(packet.get("timestamp", datetime.now().isoformat()) or datetime.now().isoformat())
        viewpoint_id = str(packet.get("viewpoint_id", "") or "")
        frame_size = list(packet.get("frame_size", []) or [])
        width = int(frame_size[0]) if len(frame_size) >= 1 else 0
        depth_frame = packet.get("depth_frame")
        intrinsics = packet.get("intrinsics")
        camera_source = str(packet.get("camera_source", "") or "")
        self_state = dict(packet.get("self_state", {}) or {})
        detections = list(analysis.get("detections", []) or [])
        scene_summary = str(analysis.get("scene_summary", "") or "").strip()
        attention_notes = [str(x).strip() for x in (analysis.get("attention_notes") or []) if str(x).strip()]
        scene_change_hint = str(analysis.get("scene_change_hint", "") or "").strip()
        auxiliary_detections = list(analysis.get("auxiliary_detections", []) or [])
        perception_mode = str(analysis.get("perception_mode", "") or "").strip()
        detection_error = str(analysis.get("detection_error", "") or "").strip()

        if scene_summary:
            self.memory.add_event(
                {
                    "event_type": EventType.SCENE_SUMMARY,
                    "object_id": "",
                    "object_name": "",
                    "viewpoint_id": viewpoint_id,
                    "scan_round_id": scan_round_id,
                    "session_id": str(session_id or ""),
                    "timestamp": timestamp,
                    "payload": {
                        "summary": scene_summary,
                        "attention_notes": attention_notes,
                        "scene_change_hint": scene_change_hint,
                        "source": f"{camera_source}_multimodal",
                    },
                }
            )

        viewpoint_details: List[Dict[str, Any]] = []
        detection_count = 0
        for det in detections:
            scene_sector = self._get_scene_sector(det["center"], width)
            depth_mm = self._estimate_depth_mm(depth_frame, det.get("bbox", []))
            camera_point_mm = self._camera_pixel_to_camera_point_mm(
                center=det["center"],
                depth_mm=depth_mm,
                intrinsics=intrinsics,
            )
            base_point_mm = self._camera_point_to_base_point_mm(
                camera_point_mm=camera_point_mm,
                camera_pose_in_base=dict(self_state.get("camera_pose_in_base", {})),
            )
            if base_point_mm is not None:
                obj_position = tuple(base_point_mm)
            elif camera_point_mm is not None:
                obj_position = tuple(camera_point_mm)
            else:
                obj_position = (float(det["center"][0]), float(det["center"][1]), 0.0)

            self.memory.update_object(
                obj_id=str(det["id"]),
                name=str(det["name"]),
                position=obj_position,
                timestamp=timestamp,
                scene_label=scene_sector,
                category=str(det.get("name", "")),
            )
            self.memory.add_observation(
                {
                    "timestamp": timestamp,
                    "object_id": str(det["id"]),
                    "object_name": str(det["name"]),
                    "confidence": float(det.get("score", 0.0)),
                    "image_center": [float(det["center"][0]), float(det["center"][1])],
                    "bbox": [float(v) for v in det.get("bbox", [])],
                    "scene_sector": scene_sector,
                    "viewpoint_id": viewpoint_id,
                    "scan_round_id": scan_round_id,
                    "session_id": str(session_id or ""),
                    "robot_joint_state": dict(self_state.get("joint_state", {})),
                    "camera_pose_in_base": dict(self_state.get("camera_pose_in_base", {})),
                    "depth_mm": depth_mm,
                    "camera_source": camera_source,
                    "object_position": list(obj_position),
                    "camera_point": list(camera_point_mm or []),
                    "semantic_attrs": {
                        "relative_hint": str(det.get("relative_position", "") or "").strip(),
                        "support_surface": self._infer_support_surface(det.get("relative_position", "")),
                        "length": self._infer_length_tag(det),
                        "shape": self._infer_shape_tag(det),
                        "risk_notes": str(det.get("risk_notes", "") or "").strip(),
                        "auxiliary_names": [
                            str(x.get("name", "") or "").strip()
                            for x in (det.get("auxiliary_yolo") or [])
                            if str(x.get("name", "") or "").strip()
                        ],
                        "auxiliary_names_en": [
                            str(x.get("name_en", "") or "").strip()
                            for x in (det.get("auxiliary_yolo") or [])
                            if str(x.get("name_en", "") or "").strip()
                        ],
                    },
                    "multimodal_payload": {
                        "raw_name": str(det.get("raw_name", "") or ""),
                        "aliases": list(det.get("aliases", []) or []),
                        "description": str(det.get("description", "") or ""),
                        "relative_position": str(det.get("relative_position", "") or ""),
                        "graspable": bool(det.get("graspable", False)),
                        "risk_notes": str(det.get("risk_notes", "") or ""),
                    },
                    "auxiliary_payload": {
                        "perception_mode": perception_mode,
                        "auxiliary_detections": list(det.get("auxiliary_yolo", []) or []),
                        "all_auxiliary_detections": auxiliary_detections,
                    },
                    "landmark_hint": self._infer_landmark_hint(det.get("relative_position", "")),
                    "support_surface": self._infer_support_surface(det.get("relative_position", "")),
                    "instance_label": str(det.get("canonical_name", "") or det.get("name", "") or ""),
                    "canonical_name": str(det.get("canonical_name", "") or det.get("name", "") or ""),
                }
            )
            viewpoint_details.append(
                {
                    "object_id": str(det["id"]),
                    "name": str(det["name"]),
                    "raw_name": str(det.get("raw_name", "") or ""),
                    "center": [float(det["center"][0]), float(det["center"][1])],
                    "depth_mm": depth_mm,
                    "position": list(obj_position),
                    "camera_source": camera_source,
                    "relative_position": str(det.get("relative_position", "") or ""),
                    "description": str(det.get("description", "") or ""),
                    "risk_notes": str(det.get("risk_notes", "") or ""),
                    "graspable": bool(det.get("graspable", False)),
                    "auxiliary_yolo_names": [
                        str(x.get("name", "") or "").strip()
                        for x in (det.get("auxiliary_yolo") or [])
                        if str(x.get("name", "") or "").strip()
                    ],
                    "auxiliary_yolo_names_en": [
                        str(x.get("name_en", "") or "").strip()
                        for x in (det.get("auxiliary_yolo") or [])
                        if str(x.get("name_en", "") or "").strip()
                    ],
                }
            )
            detection_count += 1

        record.update(
            {
                "success": True,
                "detections": len(detections),
                "detection_error": detection_error,
                "scene_summary": scene_summary,
                "attention_notes": attention_notes,
                "scene_change_hint": scene_change_hint,
                "detections_detail": viewpoint_details,
                "processing_status": "done" if not detection_error else "done_with_error",
            }
        )
        return detection_count

    def run_scan_cycle(
        self,
        *,
        scan_points: Optional[List[Dict[str, Any]]] = None,
        move_duration: float = 1.3,
        settle_sec: float = 0.6,
        jitter_j1_deg: float = 4.0,
        jitter_j5_deg: float = 3.0,
        enable_jitter: bool = True,
        dry_run: bool = False,
        refresh_observation: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        session_id: Optional[str] = None,
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        async_perception: bool = False,
        max_pending_perception: int = 3,
        async_worker_count: int = 1,
        return_to_anchor_before_perception_drain: bool = False,
        can_continue: Optional[Callable[[], bool]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        should_stop_capture: Optional[Callable[[], bool]] = None,
        should_stop_processing: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """
        执行一轮扫描。

        Args:
            scan_points: 自定义扫描点；为空则使用默认小世界扫描拓扑
            move_duration: 每个视点的运动时间
            settle_sec: 到位后等待稳定时间
            jitter_j1_deg: J1 拟人化微扰动范围
            jitter_j5_deg: J5 拟人化微扰动范围
            enable_jitter: 是否对主视点做小幅微扰动
            dry_run: True 时不实际转动，只采当前帧（便于调试）
            refresh_observation: 若提供，则在每个视点实时刷新一次当前相机观测
            progress_callback: 若提供，则每完成一个视点后回调一次当前进度
            async_perception: True 时边采集边后台排队做多模态识别
            max_pending_perception: 异步模式下最多保留多少个待分析视点
            async_worker_count: 异步模式下后台并行识别 worker 数量
            return_to_anchor_before_perception_drain: True 时采集结束先回到最终待机位，再继续后台识别/写库
            can_continue: 兼容旧接口；若返回 False，则**同时**停止采集与识别/写库（用于主动搜索急停等）
            should_stop: 若未拆分 capture/processing，则同时用于「停止采集」与「停止识别/写库」（旧行为）
            should_stop_capture: 为 True 时不再访问新视点、不再入队新帧；**已入队帧仍会识别并写库**
            should_stop_processing: 为 True 时中断识别与落库（强杀，慎用）；默认应恒为 False 以消化已采帧
        """
        if scan_points is None:
            scan_points = self.build_small_world_scan_points()
        scan_round_id = datetime.now().strftime("round_%Y%m%d_%H%M%S")

        try:
            self.embodied_internal.check_emergency_stop()
        except Exception as e:
            return {"success": False, "error": str(e), "scan_round_id": scan_round_id}

        original_silent = bool(self.embodied_internal.is_idle_silent_mode())
        self.embodied_internal.set_idle_silent_mode(True)

        records = []
        records_by_viewpoint: Dict[str, Dict[str, Any]] = {}
        total_detections = 0
        captured_viewpoints = 0
        processed_viewpoints = 0
        anchor_move_duration = max(0.75, float(move_duration) * 0.85)
        anchor_settle_sec = min(max(0.12, float(settle_sec) * 0.35), 0.35)
        final_return_pose: Optional[List[float]] = list(self.DEFAULT_BASE_POSE)
        use_async_perception = bool(async_perception)
        pending_perception = 0
        pending_limit = max(1, int(max_pending_perception or 1))
        returned_to_final_pose = False
        work_queue: Optional[queue.Queue] = None
        result_queue: Optional[queue.Queue] = None
        worker_threads: List[threading.Thread] = []
        stop_token = object()
        worker_count = max(1, int(async_worker_count or 1))
        parallel_lock = threading.Lock()
        parallel_busy = 0
        parallel_max_busy = 0
        worker_packet_counts: List[int] = [0] * worker_count
        hard_perception_abort = False

        def _parallel_enter() -> None:
            nonlocal parallel_busy, parallel_max_busy
            with parallel_lock:
                parallel_busy += 1
                parallel_max_busy = max(parallel_max_busy, parallel_busy)

        def _parallel_leave() -> None:
            nonlocal parallel_busy
            with parallel_lock:
                parallel_busy = max(0, parallel_busy - 1)

        def _should_stop_capture() -> bool:
            if callable(can_continue):
                try:
                    if not bool(can_continue()):
                        return True
                except Exception:
                    pass
            if callable(should_stop_capture):
                try:
                    return bool(should_stop_capture())
                except Exception:
                    return False
            if callable(should_stop):
                try:
                    return bool(should_stop())
                except Exception:
                    return False
            return False

        def _should_stop_processing() -> bool:
            if callable(can_continue):
                try:
                    if not bool(can_continue()):
                        return True
                except Exception:
                    pass
            if callable(should_stop_processing):
                try:
                    return bool(should_stop_processing())
                except Exception:
                    return False
            if callable(should_stop):
                try:
                    return bool(should_stop())
                except Exception:
                    return False
            return False

        def _emit_progress(last_viewpoint_id: str = "", last_record: Optional[Dict[str, Any]] = None, in_progress: bool = True) -> None:
            if not callable(progress_callback):
                return
            try:
                progress_callback(
                    {
                        "scan_round_id": scan_round_id,
                        "session_id": str(session_id or ""),
                        "completed_viewpoints": len(records),
                        "captured_viewpoints": captured_viewpoints,
                        "processed_viewpoints": processed_viewpoints,
                        "planned_viewpoints": len(scan_points),
                        "total_detections": total_detections,
                        "pending_perception": pending_perception,
                        "returned_to_final_pose": returned_to_final_pose,
                        "last_viewpoint_id": last_viewpoint_id,
                        "last_record": dict(last_record or {}),
                        "records": [dict(item) for item in records],
                        "in_progress": in_progress,
                    }
                )
            except Exception:
                pass

        def _drain_async_results(block_until_one: bool = False) -> None:
            nonlocal pending_perception, processed_viewpoints, total_detections, hard_perception_abort
            if result_queue is None:
                return
            need_one = bool(block_until_one)
            try:
                self.memory.begin_batch()
            except Exception:
                pass
            try:
                while pending_perception > 0:
                    if _should_stop_processing():
                        hard_perception_abort = True
                        break
                    try:
                        item = result_queue.get(timeout=0.1 if need_one else 0.0)
                    except queue.Empty:
                        break
                    packet = dict(item.get("packet", {}) or {})
                    analysis = dict(item.get("analysis", {}) or {})
                    analysis_started_at = float(item.get("analysis_started_at", 0.0) or 0.0)
                    analysis_finished_at = float(item.get("analysis_finished_at", 0.0) or 0.0)
                    viewpoint_id = str(packet.get("viewpoint_id", "") or "")
                    record = records_by_viewpoint.get(viewpoint_id)
                    if record is not None:
                        if _should_stop_processing():
                            hard_perception_abort = True
                            pending_perception = max(0, pending_perception - 1)
                            result_queue.task_done()
                            continue
                        captured_at_ts = 0.0
                        try:
                            captured_at_ts = datetime.fromisoformat(str(packet.get("timestamp", "") or "")).timestamp()
                        except Exception:
                            captured_at_ts = 0.0
                        if analysis_started_at > 0 and captured_at_ts > 0:
                            record["queue_wait_sec"] = max(0.0, analysis_started_at - captured_at_ts)
                        if analysis_finished_at > 0 and analysis_started_at > 0:
                            record["analysis_latency_sec"] = max(0.0, analysis_finished_at - analysis_started_at)
                        if analysis_finished_at > 0 and captured_at_ts > 0:
                            record["end_to_end_latency_sec"] = max(0.0, analysis_finished_at - captured_at_ts)
                        total_detections += self._apply_viewpoint_analysis(
                            packet=packet,
                            analysis=analysis,
                            record=record,
                            scan_round_id=scan_round_id,
                            session_id=session_id,
                        )
                        processed_viewpoints += 1
                        pending_perception = max(0, pending_perception - 1)
                        _emit_progress(last_viewpoint_id=viewpoint_id, last_record=record, in_progress=True)
                    result_queue.task_done()
                    need_one = False
            finally:
                try:
                    self.memory.end_batch()
                except Exception:
                    pass

        if use_async_perception:
            work_queue = queue.Queue()
            result_queue = queue.Queue()

            def _async_worker(worker_index: int) -> None:
                nonlocal hard_perception_abort
                prev_async_detections: Optional[List[Dict[str, Any]]] = None
                while True:
                    packet = work_queue.get()
                    try:
                        if packet is stop_token:
                            return
                        if _should_stop_processing():
                            hard_perception_abort = True
                            return
                        started_at = time.time()
                        _parallel_enter()
                        try:
                            analysis = self._analyze_viewpoint_packet(packet, prev_async_detections)
                        finally:
                            _parallel_leave()
                        if _should_stop_processing():
                            hard_perception_abort = True
                            return
                        prev_async_detections = analysis.get("next_prev_detections")
                        finished_at = time.time()
                        try:
                            worker_packet_counts[worker_index] += 1
                        except Exception:
                            pass
                        vp = str(packet.get("viewpoint_id", "") or "")
                        latency = max(0.0, finished_at - started_at)
                        ap_debug_kv(
                            "scan_async_vlm_done",
                            worker=worker_index,
                            viewpoint_id=vp,
                            latency_sec=f"{latency:.2f}",
                            max_concurrent=parallel_max_busy,
                        )
                        result_queue.put(
                            {
                                "packet": packet,
                                "analysis": analysis,
                                "analysis_started_at": started_at,
                                "analysis_finished_at": finished_at,
                                "worker_index": worker_index,
                            }
                        )
                    finally:
                        work_queue.task_done()

            for worker_index in range(worker_count):
                worker_thread = threading.Thread(
                    target=_async_worker,
                    args=(worker_index,),
                    name=f"scan_async_perception_{worker_index}",
                    daemon=True,
                )
                worker_thread.start()
                worker_threads.append(worker_thread)

        try:
            for idx, point in enumerate(scan_points):
                if _should_stop_capture():
                    break
                viewpoint_id = str(point.get("viewpoint_id", f"scan_p{idx:02d}"))
                pose = [float(v) for v in point.get("pose", [])[:6]]
                if len(pose) < 6:
                    continue
                anchor_pose = [float(v) for v in point.get("anchor_pose", [])[:6]] if point.get("anchor_pose") else None
                global_anchor_pose = [float(v) for v in point.get("global_anchor_pose", [])[:6]] if point.get("global_anchor_pose") else None
                if global_anchor_pose and len(global_anchor_pose) >= 6:
                    final_return_pose = list(global_anchor_pose)

                if enable_jitter:
                    pose[0] += random.uniform(-abs(jitter_j1_deg), abs(jitter_j1_deg))
                    pose[4] += random.uniform(-abs(jitter_j5_deg), abs(jitter_j5_deg))

                if not dry_run:
                    if _should_stop_capture():
                        break
                    if bool(point.get("visit_via_anchor", False)) and anchor_pose and (not self._is_pose_close(anchor_pose, pose)):
                        moved_anchor = self._get_embodied().c_a_j(anchor_pose, anchor_move_duration)
                        if not moved_anchor:
                            records.append(
                                {
                                    "viewpoint_id": viewpoint_id,
                                    "success": False,
                                    "error": "move_to_anchor_failed",
                                }
                            )
                            _emit_progress(last_viewpoint_id=viewpoint_id, last_record=records[-1], in_progress=True)
                            continue
                        time.sleep(anchor_settle_sec)
                        if _should_stop_capture():
                            break
                    moved = self._get_embodied().c_a_j(pose, move_duration)
                    if not moved:
                        records.append(
                            {
                                "viewpoint_id": viewpoint_id,
                                "success": False,
                                "error": "move_failed",
                            }
                        )
                        _emit_progress(last_viewpoint_id=viewpoint_id, last_record=records[-1], in_progress=True)
                        continue
                    time.sleep(max(0.0, float(settle_sec)))
                    if _should_stop_capture():
                        break

                observation = None
                if callable(refresh_observation):
                    try:
                        observation = refresh_observation()
                        if isinstance(observation, dict) and observation.get("frame") is not None:
                            setter = getattr(self.embodied_internal, "_set_current_camera_observation", None)
                            if callable(setter):
                                setter(
                                    frame=observation.get("frame"),
                                    depth_frame=observation.get("depth_frame"),
                                    intrinsics=observation.get("intrinsics"),
                                    source=observation.get("source"),
                                    timestamp=observation.get("timestamp"),
                                )
                    except Exception:
                        observation = None

                if not isinstance(observation, dict) or observation.get("frame") is None:
                    observation = self._get_current_camera_observation()
                frame = observation.get("frame")
                if frame is None:
                    records.append(
                        {
                            "viewpoint_id": viewpoint_id,
                            "success": False,
                            "error": "no_camera_frame",
                        }
                    )
                    _emit_progress(last_viewpoint_id=viewpoint_id, last_record=records[-1], in_progress=True)
                    continue

                timestamp = datetime.now().isoformat()
                self_state = self.self_model.capture_self_state(
                    viewpoint_id=viewpoint_id,
                    scan_round_id=scan_round_id,
                    timestamp=timestamp,
                )
                height, width = frame.shape[:2]
                depth_frame = observation.get("depth_frame")
                intrinsics = observation.get("intrinsics")
                camera_source = str(observation.get("source") or "opencv")
                center_depth_mm = self._estimate_center_depth_mm(depth_frame)
                packet = {
                    "viewpoint_id": viewpoint_id,
                    "timestamp": timestamp,
                    "frame": frame.copy() if hasattr(frame, "copy") else frame,
                    "depth_frame": depth_frame.copy() if hasattr(depth_frame, "copy") else depth_frame,
                    "intrinsics": intrinsics,
                    "camera_source": camera_source,
                    "frame_size": [width, height],
                    "center_depth_mm": center_depth_mm,
                    "planned_pose": list(point.get("pose", pose)),
                    "self_state": dict(self_state),
                }
                record = {
                    "viewpoint_id": viewpoint_id,
                    "success": True,
                    "timestamp": timestamp,
                    "detections": 0,
                    "detection_error": "",
                    "frame_size": [width, height],
                    "camera_source": camera_source,
                    "has_depth": isinstance(depth_frame, np.ndarray),
                    "center_depth_mm": center_depth_mm,
                    "planned_pose": list(point.get("pose", pose)),
                    "joint_state": dict(self_state.get("joint_state", {})),
                    "camera_pose_in_base": dict(self_state.get("camera_pose_in_base", {})),
                    "scene_summary": "",
                    "attention_notes": [],
                    "scene_change_hint": "",
                    "detections_detail": [],
                    "processing_status": "queued" if use_async_perception else "sync",
                }
                records.append(record)
                records_by_viewpoint[viewpoint_id] = record
                captured_viewpoints += 1

                if use_async_perception and work_queue is not None:
                    if _should_stop_capture():
                        break
                    work_queue.put(packet)
                    pending_perception += 1
                    _emit_progress(last_viewpoint_id=viewpoint_id, last_record=record, in_progress=True)
                    if pending_perception >= pending_limit:
                        _drain_async_results(block_until_one=True)
                else:
                    if _should_stop_capture():
                        break
                    analysis = self._analyze_viewpoint_packet(packet, self._prev_detections)
                    self._prev_detections = analysis.get("next_prev_detections")
                    if _should_stop_capture():
                        break
                    total_detections += self._apply_viewpoint_analysis(
                        packet=packet,
                        analysis=analysis,
                        record=record,
                        scan_round_id=scan_round_id,
                        session_id=session_id,
                    )
                    processed_viewpoints += 1
                    _emit_progress(last_viewpoint_id=viewpoint_id, last_record=record, in_progress=True)

                if use_async_perception:
                    _drain_async_results(block_until_one=False)
                    if _should_stop_capture():
                        break
                if (
                    (not _should_stop_capture())
                    and
                    not dry_run
                    and bool(point.get("return_to_anchor", False))
                    and anchor_pose
                    and (not self._is_pose_close(anchor_pose, pose))
                ):
                    try:
                        self._get_embodied().c_a_j(anchor_pose, anchor_move_duration)
                        time.sleep(anchor_settle_sec)
                    except Exception:
                        pass
            if (
                (not _should_stop_capture())
                and
                use_async_perception
                and return_to_anchor_before_perception_drain
                and (not dry_run)
                and final_return_pose
                and len(final_return_pose) >= 6
                and (not returned_to_final_pose)
            ):
                try:
                    self._get_embodied().c_a_j(final_return_pose, anchor_move_duration)
                    time.sleep(anchor_settle_sec)
                    returned_to_final_pose = True
                    _emit_progress(
                        last_viewpoint_id="return_to_final_pose",
                        last_record={"processing_status": "returned_to_anchor"},
                        in_progress=True,
                    )
                except Exception:
                    pass
            if use_async_perception:
                while pending_perception > 0:
                    _drain_async_results(block_until_one=True)
        finally:
            if use_async_perception and work_queue is not None:
                try:
                    for _ in range(worker_count):
                        work_queue.put(stop_token)
                    work_queue.join()
                except Exception:
                    pass
                for worker_thread in worker_threads:
                    worker_thread.join(timeout=2.0)
            if (not _should_stop_capture()) and (not returned_to_final_pose) and (not dry_run) and final_return_pose and len(final_return_pose) >= 6:
                try:
                    self._get_embodied().c_a_j(final_return_pose, anchor_move_duration)
                    time.sleep(anchor_settle_sec)
                except Exception:
                    pass
            self.embodied_internal.set_idle_silent_mode(original_silent)

        perception_parallel_stats: Dict[str, Any] = {
            "async_worker_count": int(worker_count) if use_async_perception else 0,
            "packets_per_worker": list(worker_packet_counts) if use_async_perception else [],
            "max_concurrent_vlm_calls": int(parallel_max_busy) if use_async_perception else 0,
            "captured_viewpoints": int(captured_viewpoints),
            "processed_viewpoints": int(processed_viewpoints),
        }
        if use_async_perception:
            try:
                ap_debug_kv(
                    "scan_round_parallel_summary",
                    workers=worker_count,
                    packets_per_worker=worker_packet_counts,
                    max_concurrent_vlm=parallel_max_busy,
                    captured=captured_viewpoints,
                    processed=processed_viewpoints,
                )
            except Exception:
                pass
            env_flag = str(os.environ.get("HORIZON_AP_PARALLEL_LOG", "") or "").strip().lower()
            if env_flag in ("1", "true", "yes", "on"):
                try:
                    print(
                        f"[ScanScheduler] 主动感知异步识别 workers={worker_count} per_worker={worker_packet_counts} "
                        f"max_concurrent_vlm={parallel_max_busy} captured={captured_viewpoints} processed={processed_viewpoints}",
                        flush=True,
                    )
                except Exception:
                    pass

        cancelled_capture = bool(captured_viewpoints < len(scan_points))
        if hard_perception_abort:
            result = {
                "success": False,
                "cancelled": True,
                "cancelled_capture": cancelled_capture,
                "hard_perception_abort": True,
                "perception_parallel_stats": perception_parallel_stats,
                "scan_round_id": scan_round_id,
                "session_id": str(session_id or ""),
                "viewpoints": len(scan_points),
                "completed_viewpoints": len(records),
                "captured_viewpoints": captured_viewpoints,
                "processed_viewpoints": processed_viewpoints,
                "total_detections": total_detections,
                "records": records,
                "returned_to_final_pose": returned_to_final_pose,
                "event_count": 0,
                "events": [],
                "in_progress": False,
            }
            if callable(progress_callback):
                try:
                    progress_callback(
                        {
                            **result,
                            "planned_viewpoints": len(scan_points),
                            "pending_perception": 0,
                        }
                    )
                except Exception:
                    pass
            return result

        event_result = self.event_engine.process_scan_round(scan_round_id, session_id=session_id)
        result = {
            "success": True,
            "cancelled_capture": cancelled_capture,
            "hard_perception_abort": False,
            "perception_parallel_stats": perception_parallel_stats,
            "scan_round_id": scan_round_id,
            "session_id": str(session_id or ""),
            "viewpoints": len(scan_points),
            "completed_viewpoints": len(records),
            "captured_viewpoints": captured_viewpoints,
            "processed_viewpoints": processed_viewpoints,
            "total_detections": total_detections,
            "records": records,
            "returned_to_final_pose": returned_to_final_pose,
            "event_count": int(event_result.get("event_count", 0) or 0),
            "events": list(event_result.get("events", []) or []),
            "in_progress": False,
        }
        if callable(progress_callback):
            try:
                progress_callback(
                    {
                        **result,
                        "planned_viewpoints": len(scan_points),
                        "pending_perception": 0,
                    }
                )
            except Exception:
                pass
        return result

    def _get_scene_sector(self, center: Any, width: int) -> str:
        try:
            cx = float(center[0])
        except Exception:
            return "front_unknown"
        if width <= 0:
            return "front_unknown"
        if cx < width / 3.0:
            return "front_left"
        if cx > (2.0 * width / 3.0):
            return "front_right"
        return "front_center"
