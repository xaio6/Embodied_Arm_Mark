# -*- coding: utf-8 -*-
"""
Event Engine - 世界模型事件引擎

把一轮扫描得到的 observations 转成结构化事件，作为：
- 主动提醒的前置层
- 规划器的近期环境变化上下文
- 后续冷却策略和事件融合的基础
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

from .object_memory import ObjectMemory


class EventType:
    OBJECT_APPEARED = "OBJECT_APPEARED"
    OBJECT_MOVED = "OBJECT_MOVED"
    OBJECT_LEFT_USUAL_LOCATION = "OBJECT_LEFT_USUAL_LOCATION"
    OBJECT_LOST = "OBJECT_LOST"
    SCENE_SUMMARY = "SCENE_SUMMARY"
    MEMORY_CONFIRMATION = "MEMORY_CONFIRMATION"
    # 单视点多模态已跑完（用于异步长轮次时增量落库，避免整轮结束才可见）
    PERCEPTION_VIEWPOINT_DONE = "PERCEPTION_VIEWPOINT_DONE"


class EventEngine:
    """基于 observations 的规则事件引擎。"""

    def __init__(
        self,
        memory: Optional[ObjectMemory] = None,
        *,
        move_threshold_mm: float = 80.0,
        move_threshold_px: float = 120.0,
        cooldown_sec: float = 90.0,
    ):
        self.memory = memory or ObjectMemory()
        self.move_threshold_mm = float(move_threshold_mm)
        self.move_threshold_px = float(move_threshold_px)
        self.cooldown_sec = float(cooldown_sec)

    def _location_hints_from_observation(self, row: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """从观测行提取地标/相对位置描述，供主动提醒优先于扇区展示。"""
        out = {"landmark_hint": "", "relative_hint": "", "support_surface": ""}
        if not row or not isinstance(row, dict):
            return out
        lm = str(row.get("landmark_hint") or "").strip()
        sup = str(row.get("support_surface") or "").strip()
        sem = row.get("semantic_attrs")
        if isinstance(sem, str):
            try:
                sem = json.loads(sem) if sem.strip() else {}
            except Exception:
                sem = {}
        if not isinstance(sem, dict):
            sem = {}
        rel = str(sem.get("relative_hint") or "").strip()
        if not sup:
            sup = str(sem.get("support_surface") or "").strip()
        out["landmark_hint"] = lm
        out["relative_hint"] = rel
        out["support_surface"] = sup
        return out

    @staticmethod
    def _brief_location_label(
        payload: Dict[str, Any],
        *,
        relative_key: str,
        landmark_key: str,
        support_key: str,
        sector_key: str,
    ) -> str:
        rel = str(payload.get(relative_key) or "").strip()
        if rel:
            return rel
        lm = str(payload.get(landmark_key) or "").strip()
        sup = str(payload.get(support_key) or "").strip()
        if sup and lm:
            return f"{sup}{lm}" if any(x in lm for x in ("旁", "侧", "上", "下", "里", "在")) else f"{sup}，{lm}"
        if lm:
            return lm
        if sup:
            return sup
        return str(payload.get(sector_key) or "未知区域")

    def process_scan_round(
        self,
        scan_round_id: str,
        *,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        处理一轮扫描，返回本轮产生的事件。
        """
        current_rows = self.memory.get_recent_observations(limit=500, scan_round_id=scan_round_id, session_id=session_id)
        latest_by_key = self._pick_latest_per_object(current_rows)
        events: List[Dict[str, Any]] = []

        for current in latest_by_key.values():
            self._try_learn_usual_location(current, session_id=session_id)
            previous = self._find_previous_observation(current, scan_round_id=scan_round_id, session_id=session_id)
            if previous is None:
                event = self._build_appeared_event(
                    current,
                    scan_round_id=scan_round_id,
                    session_id=session_id,
                    task_session_id=task_session_id,
                )
                if event:
                    events.append(event)
            else:
                event = self._build_moved_event(
                    current,
                    previous,
                    scan_round_id=scan_round_id,
                    session_id=session_id,
                    task_session_id=task_session_id,
                )
                if event:
                    events.append(event)

            event = self._build_left_usual_location_event(
                current,
                scan_round_id=scan_round_id,
                session_id=session_id,
                task_session_id=task_session_id,
            )
            if event:
                events.append(event)

        previous_round_id = self.memory.get_previous_scan_round_id(scan_round_id, session_id=session_id)
        if previous_round_id:
            current_names = {
                str(item.get("object_name", "") or "").strip().lower()
                for item in latest_by_key.values()
                if str(item.get("object_name", "") or "").strip()
            }
            previous_rows = self.memory.get_recent_observations(
                limit=500,
                scan_round_id=previous_round_id,
                session_id=session_id,
            )
            previous_latest = self._pick_latest_per_object(previous_rows)
            for previous in previous_latest.values():
                prev_name = str(previous.get("object_name", "") or "").strip().lower()
                if not prev_name or prev_name in current_names:
                    continue
                event = self._build_lost_event(
                    previous,
                    scan_round_id=scan_round_id,
                    session_id=session_id,
                    task_session_id=task_session_id,
                )
                if event:
                    events.append(event)

        saved_events: List[Dict[str, Any]] = []
        try:
            self.memory.begin_batch()
        except Exception:
            pass
        try:
            for event in events:
                if self._should_skip_by_cooldown(event):
                    continue
                self.memory.add_event(event)
                saved_events.append(event)
        finally:
            try:
                self.memory.end_batch()
            except Exception:
                pass

        return {
            "success": True,
            "scan_round_id": scan_round_id,
            "session_id": str(session_id or ""),
            "task_session_id": str(task_session_id or ""),
            "event_count": len(saved_events),
            "events": saved_events,
        }

    def _try_learn_usual_location(self, current: Dict[str, Any], *, session_id: Optional[str] = None) -> None:
        """
        根据近期重复观测，自动学习物体的常用位置。

        规则尽量保守：
        - 当前还没有 usual_location
        - 最近观测里同一 scene_sector 至少出现 3 次
        - 且占比不低于 60%
        """
        object_name = str(current.get("object_name", "") or "").strip()
        current_scene = str(current.get("scene_sector", "") or "").strip()
        if not object_name or not current_scene:
            return
        if self.memory.get_usual_location(object_name):
            return
        observations = self.memory.get_recent_observations(limit=12, object_name=object_name, session_id=session_id)
        if len(observations) < 3:
            return
        counts: Dict[str, int] = {}
        valid_total = 0
        for row in observations:
            scene = str(row.get("scene_sector", "") or "").strip()
            if not scene:
                continue
            counts[scene] = counts.get(scene, 0) + 1
            valid_total += 1
        if valid_total < 3:
            return
        best_scene = ""
        best_count = 0
        for scene, count in counts.items():
            if count > best_count:
                best_scene = scene
                best_count = count
        if not best_scene:
            return
        if best_count < 3:
            return
        if (float(best_count) / float(valid_total)) < 0.6:
            return
        self.memory.set_usual_location(object_name, best_scene)

    def build_recent_events_summary(
        self,
        *,
        object_name: Optional[str] = None,
        limit: int = 5,
    ) -> str:
        """生成供 prompt 或 UI 展示的近期事件摘要。"""
        events = self.memory.get_recent_events(limit=limit, object_name=object_name)
        if not events:
            return "（暂无近期事件）"
        lines = []
        for event in events:
            lines.append(self._event_to_text(event))
        return "\n".join(lines)

    def _pick_latest_per_object(self, observations: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        latest: Dict[str, Dict[str, Any]] = {}
        for row in observations:
            key = self._make_object_key(row)
            if not key:
                continue
            prev = latest.get(key)
            if prev is None or str(row.get("timestamp", "")) > str(prev.get("timestamp", "")):
                latest[key] = row
        return latest

    def _make_object_key(self, row: Dict[str, Any]) -> str:
        object_id = str(row.get("object_id", "") or "").strip()
        object_name = str(row.get("object_name", "") or "").strip().lower()
        return object_id or object_name

    def _find_previous_observation(
        self,
        current: Dict[str, Any],
        *,
        scan_round_id: str,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        object_id = str(current.get("object_id", "") or "").strip()
        object_name = str(current.get("object_name", "") or "").strip()
        if object_id:
            rows = self.memory.get_recent_observations(limit=20, object_id=object_id, session_id=session_id)
            for row in rows:
                if str(row.get("scan_round_id", "") or "") != str(scan_round_id):
                    return row
        if object_name:
            rows = self.memory.get_recent_observations(limit=20, object_name=object_name, session_id=session_id)
            for row in rows:
                if str(row.get("scan_round_id", "") or "") != str(scan_round_id):
                    return row
        return None

    def _build_appeared_event(
        self,
        current: Dict[str, Any],
        *,
        scan_round_id: str,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        object_name = str(current.get("object_name", "") or "").strip()
        if not object_name:
            return None
        h = self._location_hints_from_observation(current)
        return self._base_event(
            event_type=EventType.OBJECT_APPEARED,
            current=current,
            scan_round_id=scan_round_id,
            session_id=session_id,
            task_session_id=task_session_id,
            payload={
                "scene_sector": current.get("scene_sector"),
                "viewpoint_id": current.get("viewpoint_id"),
                "object_position": current.get("object_position"),
                "landmark_hint": h["landmark_hint"],
                "relative_hint": h["relative_hint"],
                "support_surface": h["support_surface"],
            },
        )

    def _build_moved_event(
        self,
        current: Dict[str, Any],
        previous: Dict[str, Any],
        *,
        scan_round_id: str,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        moved = self._is_significant_move(current, previous)
        if not moved["moved"]:
            return None
        fh = self._location_hints_from_observation(previous)
        th = self._location_hints_from_observation(current)
        return self._base_event(
            event_type=EventType.OBJECT_MOVED,
            current=current,
            scan_round_id=scan_round_id,
            session_id=session_id,
            task_session_id=task_session_id,
            payload={
                "from_scene_sector": previous.get("scene_sector"),
                "to_scene_sector": current.get("scene_sector"),
                "from_position": previous.get("object_position"),
                "to_position": current.get("object_position"),
                "distance": moved.get("distance"),
                "distance_unit": moved.get("unit"),
                "previous_timestamp": previous.get("timestamp"),
                "from_landmark_hint": fh["landmark_hint"],
                "from_relative_hint": fh["relative_hint"],
                "from_support_surface": fh["support_surface"],
                "to_landmark_hint": th["landmark_hint"],
                "to_relative_hint": th["relative_hint"],
                "to_support_surface": th["support_surface"],
            },
        )

    def _build_left_usual_location_event(
        self,
        current: Dict[str, Any],
        *,
        scan_round_id: str,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        object_name = str(current.get("object_name", "") or "").strip()
        if not object_name:
            return None
        usual = self.memory.get_usual_location(object_name)
        current_scene = str(current.get("scene_sector", "") or "").strip()
        if not usual or not current_scene or usual == current_scene:
            return None
        h = self._location_hints_from_observation(current)
        return self._base_event(
            event_type=EventType.OBJECT_LEFT_USUAL_LOCATION,
            current=current,
            scan_round_id=scan_round_id,
            session_id=session_id,
            task_session_id=task_session_id,
            payload={
                "usual_location": usual,
                "current_scene_sector": current_scene,
                "object_position": current.get("object_position"),
                "current_landmark_hint": h["landmark_hint"],
                "current_relative_hint": h["relative_hint"],
                "current_support_surface": h["support_surface"],
            },
        )

    def _build_lost_event(
        self,
        previous: Dict[str, Any],
        *,
        scan_round_id: str,
        session_id: Optional[str] = None,
        task_session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        object_name = str(previous.get("object_name", "") or "").strip()
        if not object_name:
            return None
        h = self._location_hints_from_observation(previous)
        return {
            "event_type": EventType.OBJECT_LOST,
            "object_id": str(previous.get("object_id", "") or ""),
            "object_name": object_name,
            "viewpoint_id": "",
            "scan_round_id": scan_round_id,
            "session_id": str(session_id or ""),
            "task_session_id": str(task_session_id or ""),
            "timestamp": datetime.now().isoformat(),
            "payload": {
                "last_scene_sector": previous.get("scene_sector"),
                "last_timestamp": previous.get("timestamp"),
                "last_position": previous.get("object_position"),
                "last_landmark_hint": h["landmark_hint"],
                "last_relative_hint": h["relative_hint"],
                "last_support_surface": h["support_surface"],
            },
        }

    def _base_event(
        self,
        *,
        event_type: str,
        current: Dict[str, Any],
        scan_round_id: str,
        session_id: Optional[str],
        task_session_id: Optional[str],
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "event_type": event_type,
            "object_id": str(current.get("object_id", "") or ""),
            "object_name": str(current.get("object_name", "") or ""),
            "viewpoint_id": str(current.get("viewpoint_id", "") or ""),
            "scan_round_id": scan_round_id,
            "session_id": str(session_id or ""),
            "task_session_id": str(task_session_id or ""),
            "timestamp": str(current.get("timestamp", datetime.now().isoformat()) or datetime.now().isoformat()),
            "payload": payload,
        }

    def _is_significant_move(self, current: Dict[str, Any], previous: Dict[str, Any]) -> Dict[str, Any]:
        current_pos = self._to_numeric_list(current.get("object_position"))
        previous_pos = self._to_numeric_list(previous.get("object_position"))
        current_depth = float(current.get("depth_mm", 0.0) or 0.0)
        previous_depth = float(previous.get("depth_mm", 0.0) or 0.0)
        current_camera_point = self._to_numeric_list(current.get("camera_point"))
        previous_camera_point = self._to_numeric_list(previous.get("camera_point"))
        has_metric_position = (
            (current_depth > 0.0 and previous_depth > 0.0)
            or (len(current_camera_point) >= 3 and len(previous_camera_point) >= 3)
            or (
                len(current_pos) >= 3
                and len(previous_pos) >= 3
                and abs(float(current_pos[2])) > 1e-6
                and abs(float(previous_pos[2])) > 1e-6
            )
        )
        if has_metric_position and len(current_pos) >= 3 and len(previous_pos) >= 3:
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(current_pos[:3], previous_pos[:3])))
            if dist >= self.move_threshold_mm:
                return {"moved": True, "distance": round(dist, 2), "unit": "mm"}
        current_center = self._to_numeric_list(current.get("image_center"))
        previous_center = self._to_numeric_list(previous.get("image_center"))
        if len(current_center) >= 2 and len(previous_center) >= 2:
            dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(current_center[:2], previous_center[:2])))
            scene_changed = str(current.get("scene_sector", "")) != str(previous.get("scene_sector", ""))
            if dist >= self.move_threshold_px or scene_changed:
                return {"moved": True, "distance": round(dist, 2), "unit": "px"}
        return {"moved": False, "distance": 0.0, "unit": ""}

    def _should_skip_by_cooldown(self, event: Dict[str, Any]) -> bool:
        object_name = str(event.get("object_name", "") or "").strip()
        event_type = str(event.get("event_type", "") or "").strip()
        if not object_name or not event_type:
            return False
        recent = self.memory.get_recent_events(
            limit=5,
            object_name=object_name,
            event_type=event_type,
            session_id=str(event.get("session_id", "") or "") or None,
        )
        event_ts = self._parse_iso_time(event.get("timestamp"))
        current_payload = dict(event.get("payload", {}) or {})
        for old in recent:
            old_ts = self._parse_iso_time(old.get("timestamp"))
            if event_ts is None or old_ts is None:
                continue
            if abs((event_ts - old_ts).total_seconds()) > self.cooldown_sec:
                continue
            old_payload = dict(old.get("payload", {}) or {})
            if old_payload == current_payload:
                return True
        return False

    def _event_to_text(self, event: Dict[str, Any]) -> str:
        event_type = str(event.get("event_type", "") or "")
        object_name = str(event.get("object_name", "") or "目标")
        payload = dict(event.get("payload", {}) or {})
        ts = str(event.get("timestamp", "") or "")[:19]
        if event_type == EventType.OBJECT_APPEARED:
            return f"- {object_name} 新出现于 {payload.get('scene_sector', '未知区域')}，时间 {ts}"
        if event_type == EventType.OBJECT_MOVED:
            from_l = self._brief_location_label(
                payload,
                relative_key="from_relative_hint",
                landmark_key="from_landmark_hint",
                support_key="from_support_surface",
                sector_key="from_scene_sector",
            )
            to_l = self._brief_location_label(
                payload,
                relative_key="to_relative_hint",
                landmark_key="to_landmark_hint",
                support_key="to_support_surface",
                sector_key="to_scene_sector",
            )
            return f"- {object_name} 从 {from_l} 移动到 {to_l}，时间 {ts}"
        if event_type == EventType.OBJECT_LEFT_USUAL_LOCATION:
            cur_l = self._brief_location_label(
                payload,
                relative_key="current_relative_hint",
                landmark_key="current_landmark_hint",
                support_key="current_support_surface",
                sector_key="current_scene_sector",
            )
            return (
                f"- {object_name} 不在常用位置 {payload.get('usual_location', '未知')}，"
                f"当前位于 {cur_l}，时间 {ts}"
            )
        if event_type == EventType.OBJECT_LOST:
            last_l = self._brief_location_label(
                payload,
                relative_key="last_relative_hint",
                landmark_key="last_landmark_hint",
                support_key="last_support_surface",
                sector_key="last_scene_sector",
            )
            return f"- {object_name} 在本轮扫描中未再次看到，上次位置 {last_l}，时间 {ts}"
        if event_type == EventType.SCENE_SUMMARY:
            summary = str(payload.get("summary", "") or "").strip()
            if summary:
                return f"- 场景摘要：{summary}"
            return f"- 场景摘要已更新，时间 {ts}"
        if event_type == EventType.MEMORY_CONFIRMATION:
            outcome = str(payload.get("outcome", "") or "").strip()
            if outcome == "updated_to_new_direction":
                conf_l = self._brief_location_label(
                    payload,
                    relative_key="confirmed_relative_hint",
                    landmark_key="confirmed_landmark_hint",
                    support_key="confirmed_support_surface",
                    sector_key="confirmed_scene_sector",
                )
                return (
                    f"- {object_name} 经复看后位置已更新为 {conf_l}，"
                    f"旧位置为 {payload.get('original_scene_sector', '未知区域')}，时间 {ts}"
                )
            if outcome == "not_seen_after_revisit":
                return f"- {object_name} 经复看后本轮未重新看到，旧记忆先保留，时间 {ts}"
            if outcome == "confirmed_and_refreshed":
                return f"- {object_name} 经复看后确认仍在原方向附近，记忆已刷新，时间 {ts}"
            return f"- {object_name} 已完成一次记忆复看确认，时间 {ts}"
        return f"- {object_name} 发生事件 {event_type}，时间 {ts}"

    def _to_numeric_list(self, value: Any) -> List[float]:
        if not isinstance(value, (list, tuple)):
            return []
        result: List[float] = []
        for item in value:
            try:
                result.append(float(item))
            except Exception:
                return []
        return result

    def _parse_iso_time(self, value: Any) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text)
        except Exception:
            return None
