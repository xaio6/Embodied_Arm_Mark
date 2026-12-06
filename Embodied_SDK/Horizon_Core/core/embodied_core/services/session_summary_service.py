#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务会话摘要与用户画像沉淀。"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Dict


class SessionSummaryService:
    """将任务会话归档为可读摘要，并维护轻量用户画像。"""

    def __init__(self, project_root: str) -> None:
        self.project_root = str(project_root or "").strip()
        self.output_dir = os.path.join(self.project_root, "config", "embodied_config")
        self.summary_path = os.path.join(self.output_dir, "session_memory_summary.md")
        self.profile_path = os.path.join(self.output_dir, "user_preference_profile.json")

    def persist_session(self, session: Any) -> Dict[str, Any]:
        if session is None:
            return {}
        summary = self._build_summary_payload(session)
        self._append_markdown_summary(summary)
        self._update_profile(summary)
        return summary

    def _build_summary_payload(self, session: Any) -> Dict[str, Any]:
        last_execution = dict(getattr(session, "last_execution_summary", {}) or {})
        ended_at = getattr(session, "ended_at", None) or time.time()
        return {
            "task_session_id": str(getattr(session, "task_session_id", "") or ""),
            "status": str(getattr(session, "status", "") or ""),
            "goal_type": str(getattr(session, "goal_type", "") or ""),
            "normalized_goal": str(getattr(session, "normalized_goal", "") or ""),
            "entry_instruction": str(getattr(session, "entry_instruction", "") or ""),
            "latest_instruction": str(getattr(session, "latest_instruction", "") or ""),
            "primary_object": str(getattr(session, "primary_object", "") or ""),
            "turn_count": int(getattr(session, "turn_count", 0) or 0),
            "blocked_reason": str(getattr(session, "blocked_reason", "") or ""),
            "summary_text": str(getattr(session, "summary_text", "") or ""),
            "related_observation_sessions": list(getattr(session, "related_observation_sessions", []) or []),
            "started_at": float(getattr(session, "created_at", time.time()) or time.time()),
            "ended_at": float(ended_at),
            "last_execution_summary": last_execution,
        }

    def _append_markdown_summary(self, summary: Dict[str, Any]) -> None:
        try:
            os.makedirs(self.output_dir, exist_ok=True)
        except Exception:
            return
        started = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(summary.get("started_at", time.time()))))
        ended = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(summary.get("ended_at", time.time()))))
        observation_text = "、".join(list(summary.get("related_observation_sessions", []) or [])) or "无"
        body = (
            f"\n## {summary.get('task_session_id', 'unknown')}\n"
            f"- 状态: {summary.get('status', 'unknown')}\n"
            f"- 目标类型: {summary.get('goal_type', 'unknown')}\n"
            f"- 归一化目标: {summary.get('normalized_goal', '')}\n"
            f"- 首条指令: {summary.get('entry_instruction', '')}\n"
            f"- 最后一条指令: {summary.get('latest_instruction', '')}\n"
            f"- 主要目标物: {summary.get('primary_object', '')}\n"
            f"- 轮次数: {summary.get('turn_count', 0)}\n"
            f"- 观测会话: {observation_text}\n"
            f"- 开始时间: {started}\n"
            f"- 结束时间: {ended}\n"
            f"- 阻塞原因: {summary.get('blocked_reason', '') or '无'}\n"
            f"- 摘要: {summary.get('summary_text', '') or '无'}\n"
        )
        try:
            with open(self.summary_path, "a", encoding="utf-8") as f:
                f.write(body)
        except Exception:
            pass

    def _update_profile(self, summary: Dict[str, Any]) -> None:
        profile = self._load_profile()
        goal_type = str(summary.get("goal_type", "") or "unknown")
        primary_object = str(summary.get("primary_object", "") or "").strip()

        goal_counts = dict(profile.get("goal_type_counts", {}) or {})
        goal_counts[goal_type] = int(goal_counts.get(goal_type, 0) or 0) + 1
        profile["goal_type_counts"] = goal_counts

        if primary_object:
            object_counts = dict(profile.get("object_focus_counts", {}) or {})
            object_counts[primary_object] = int(object_counts.get(primary_object, 0) or 0) + 1
            profile["object_focus_counts"] = object_counts

        recent_sessions = list(profile.get("recent_sessions", []) or [])
        recent_sessions.append(
            {
                "task_session_id": summary.get("task_session_id", ""),
                "goal_type": goal_type,
                "primary_object": primary_object,
                "status": summary.get("status", ""),
                "summary_text": summary.get("summary_text", ""),
            }
        )
        profile["recent_sessions"] = recent_sessions[-20:]

        try:
            os.makedirs(self.output_dir, exist_ok=True)
            with open(self.profile_path, "w", encoding="utf-8") as f:
                json.dump(profile, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _load_profile(self) -> Dict[str, Any]:
        try:
            with open(self.profile_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
                if isinstance(payload, dict):
                    return payload
        except Exception:
            pass
        return {
            "goal_type_counts": {},
            "object_focus_counts": {},
            "recent_sessions": [],
        }
