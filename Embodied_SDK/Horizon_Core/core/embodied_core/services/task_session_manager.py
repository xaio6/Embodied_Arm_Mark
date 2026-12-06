#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务会话管理器。"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


OPEN_STATUSES = {"active", "running", "waiting_user", "blocked"}
TERMINAL_STATUSES = {"completed", "cancelled", "archived"}


@dataclass
class TaskSession:
    task_session_id: str
    status: str
    created_at: float
    updated_at: float
    entry_instruction: str
    latest_instruction: str
    goal_type: str
    normalized_goal: str
    route_type: str
    current_phase: str = "routing"
    completion_criteria: List[str] = field(default_factory=list)
    pending_questions: List[str] = field(default_factory=list)
    blocked_reason: str = ""
    needs_user_confirmation: bool = False
    primary_object: str = ""
    turn_count: int = 0
    related_observation_sessions: List[str] = field(default_factory=list)
    last_execution_summary: Dict[str, Any] = field(default_factory=dict)
    last_result_snapshot: Dict[str, Any] = field(default_factory=dict)
    summary_text: str = ""
    ended_at: Optional[float] = None
    archived_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, Any]:
        selected_instance = dict(self.metadata.get("selected_instance", {}) or {})
        return {
            "task_session_id": self.task_session_id,
            "status": self.status,
            "goal_type": self.goal_type,
            "normalized_goal": self.normalized_goal,
            "route_type": self.route_type,
            "current_phase": self.current_phase,
            "completion_criteria": list(self.completion_criteria),
            "pending_questions": list(self.pending_questions),
            "blocked_reason": self.blocked_reason,
            "needs_user_confirmation": bool(self.needs_user_confirmation),
            "primary_object": self.primary_object,
            "turn_count": int(self.turn_count),
            "related_observation_sessions": list(self.related_observation_sessions),
            "last_execution_summary": dict(self.last_execution_summary or {}),
            "summary_text": self.summary_text,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "ended_at": self.ended_at,
            "selected_instance": selected_instance,
            "selected_instance_id": str(selected_instance.get("instance_id", "") or ""),
            "selected_instance_label": str(selected_instance.get("instance_label", "") or ""),
        }


class TaskSessionManager:
    """维护当前活跃任务会话及归档历史。"""

    _WAITING_TOKENS = (
        "请告诉我",
        "请再说一下",
        "你是要",
        "左边还是右边",
        "请明确",
        "请补充",
        "告诉我",
    )
    _BLOCKED_TOKENS = (
        "没找到",
        "没有找到",
        "暂时没",
        "暂时没有",
        "无法",
        "不能",
        "失败",
        "没能",
        "未成功",
        "需要再确认",
        "需要再看",
        "稍后再试",
        "超时",
        "异常",
        "中断",
        "没做完",
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._active_session: Optional[TaskSession] = None
        self._archived_sessions: List[TaskSession] = []

    def prepare_turn(
        self,
        *,
        instruction: str,
        route: Dict[str, Any],
        orchestrator: Any,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._active_session is not None and self._active_session.status in TERMINAL_STATUSES - {"archived"}:
                self._active_session.archived_at = time.time()
                self._active_session.status = "archived"
                self._active_session.current_phase = "archived"
                self._archived_sessions.append(self._active_session)
                self._active_session = None
            active = self._active_session if self._is_open(self._active_session) else None
            decision = orchestrator.decide(active_session=active, instruction=instruction, route=route)
            action = str(decision.get("action", "start_new") or "start_new")

            if action == "cancel_active" and active is not None:
                active.status = "cancelled"
                active.current_phase = "cancelled"
                active.blocked_reason = str(decision.get("reason", "cancelled_by_user") or "cancelled_by_user")
                active.updated_at = time.time()
                active.ended_at = active.updated_at
                return {"session": active, "decision": decision, "cancelled_only": True}

            if action == "start_new":
                superseded = None
                if active is not None:
                    active.status = "cancelled"
                    active.current_phase = "superseded"
                    active.blocked_reason = "superseded_by_new_instruction"
                    active.updated_at = time.time()
                    active.ended_at = active.updated_at
                    superseded = active
                session = self._create_session(instruction=instruction, route=route)
                self._active_session = session
                return {
                    "session": session,
                    "decision": decision,
                    "cancelled_only": False,
                    "superseded_session": superseded,
                }

            if active is None:
                session = self._create_session(instruction=instruction, route=route)
                self._active_session = session
                return {"session": session, "decision": decision, "cancelled_only": False}

            self._continue_session(active, instruction=instruction, route=route)
            return {"session": active, "decision": decision, "cancelled_only": False}

    def get_active_session(self) -> Optional[TaskSession]:
        with self._lock:
            if self._is_open(self._active_session):
                return self._active_session
            return None

    def get_binding_session(self, session_id: str) -> Optional[TaskSession]:
        """返回当前仍挂在 _active_session 上的会话（含刚置为 completed、尚未 archive 的终态），供归档前修正状态。"""
        sid = str(session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            s = self._active_session
            if s is not None and str(s.task_session_id or "") == sid:
                return s
            return None

    def has_active_session(self) -> bool:
        return self.get_active_session() is not None

    def is_busy(self) -> bool:
        session = self.get_active_session()
        if session is None:
            return False
        return session.status in {"active", "running"}

    def is_waiting_user(self) -> bool:
        session = self.get_active_session()
        if session is None:
            return False
        return session.status == "waiting_user"

    def is_blocked(self) -> bool:
        session = self.get_active_session()
        if session is None:
            return False
        return session.status == "blocked"

    def mark_running(self, session_id: str, *, phase: str = "executing") -> None:
        with self._lock:
            session = self._active_session
            if session is None or session.task_session_id != session_id:
                return
            session.status = "running"
            session.current_phase = phase
            session.updated_at = time.time()

    def attach_observation_session(self, session_id: str, observation_session_id: Optional[str]) -> None:
        obs = str(observation_session_id or "").strip()
        if not obs:
            return
        with self._lock:
            session = self._active_session
            if session is None or session.task_session_id != session_id:
                return
            if obs not in session.related_observation_sessions:
                session.related_observation_sessions.append(obs)
                session.updated_at = time.time()

    def update_after_result(
        self,
        *,
        session_id: str,
        instruction: str,
        route_type: str,
        result: Dict[str, Any],
    ) -> Optional[TaskSession]:
        with self._lock:
            session = self._active_session
            if session is None or session.task_session_id != session_id:
                return session

            execution_result = dict(result.get("execution_result", {}) or {})
            if bool(execution_result.get("task_session_cancelled", False)):
                session.last_result_snapshot = dict(result or {})
                session.last_execution_summary = self._extract_execution_summary(result)
                session.updated_at = time.time()
                session.status = "cancelled"
                session.current_phase = "cancelled"
                session.ended_at = session.updated_at
                session.summary_text = str(execution_result.get("message", "") or "当前会话已取消").strip()
                return session
            session.last_result_snapshot = dict(result or {})
            session.last_execution_summary = self._extract_execution_summary(result)
            session.latest_instruction = str(instruction or "").strip()
            session.route_type = str(route_type or session.route_type)
            session.updated_at = time.time()
            session.pending_questions = []
            session.needs_user_confirmation = False
            session.summary_text = str(
                result.get("execution_completion_summary", "")
                or execution_result.get("message", "")
                or result.get("llm_response", "")
                or ""
            ).strip()

            unresolved = self._infer_unresolved_kind(route_type=route_type, result=result)
            if unresolved == "waiting_user":
                session.status = "waiting_user"
                session.current_phase = "waiting_user"
                session.needs_user_confirmation = True
                session.pending_questions = self._extract_pending_questions(result)
                session.blocked_reason = ""
            elif unresolved == "blocked":
                session.status = "blocked"
                session.current_phase = "blocked"
                session.blocked_reason = self._extract_blocked_reason(result)
            else:
                session.status = "completed"
                session.current_phase = "completed"
                session.blocked_reason = ""
                session.ended_at = session.updated_at
            return session

    def archive_terminal_session(self) -> Optional[TaskSession]:
        with self._lock:
            session = self._active_session
            if session is None or session.status not in TERMINAL_STATUSES - {"archived"}:
                return None
            session.archived_at = time.time()
            session.status = "archived"
            session.current_phase = "archived"
            self._archived_sessions.append(session)
            self._active_session = None
            return session

    def clear_runtime(self) -> None:
        with self._lock:
            self._active_session = None

    def set_selected_instance(self, session_id: str, instance_payload: Dict[str, Any]) -> None:
        with self._lock:
            session = self._active_session
            if session is None or session.task_session_id != session_id:
                return
            payload = dict(instance_payload or {})
            if not payload:
                session.metadata.pop("selected_instance", None)
            else:
                session.metadata["selected_instance"] = payload
            session.updated_at = time.time()

    def build_active_payload(self) -> Dict[str, Any]:
        session = self.get_active_session()
        if session is None:
            return {
                "has_active_session": False,
                "status": "idle",
                "task_session_id": "",
            }
        payload = session.to_payload()
        payload["has_active_session"] = True
        return payload

    def get_archived_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [item.to_payload() for item in self._archived_sessions]

    def _create_session(self, *, instruction: str, route: Dict[str, Any]) -> TaskSession:
        now_ts = time.time()
        route_type = str(route.get("route_type", "task_instruction") or "task_instruction")
        goal_type = self._infer_goal_type(instruction=instruction, route=route)
        primary_object = self._infer_primary_object(route=route, instruction=instruction)
        return TaskSession(
            task_session_id=f"task_session_{uuid.uuid4().hex[:12]}",
            status="active",
            created_at=now_ts,
            updated_at=now_ts,
            entry_instruction=str(instruction or "").strip(),
            latest_instruction=str(instruction or "").strip(),
            goal_type=goal_type,
            normalized_goal=self._build_normalized_goal(instruction=instruction, goal_type=goal_type, primary_object=primary_object),
            route_type=route_type,
            current_phase="routing",
            completion_criteria=self._build_completion_criteria(goal_type),
            primary_object=primary_object,
            turn_count=1,
            metadata={"route_reason": str(route.get("reason", "") or "")},
        )

    def _continue_session(self, session: TaskSession, *, instruction: str, route: Dict[str, Any]) -> None:
        session.turn_count += 1
        session.latest_instruction = str(instruction or "").strip()
        session.updated_at = time.time()
        session.route_type = str(route.get("route_type", session.route_type) or session.route_type)
        session.status = "active"
        session.current_phase = "routing"
        session.metadata["route_reason"] = str(route.get("reason", "") or "")
        primary_object = self._infer_primary_object(route=route, instruction=instruction)
        if primary_object:
            session.primary_object = primary_object
        upgraded_goal = self._maybe_upgrade_goal_type(
            current_goal=session.goal_type,
            route=session.route_type,
            instruction=instruction,
        )
        if upgraded_goal != session.goal_type:
            session.goal_type = upgraded_goal
            session.completion_criteria = self._build_completion_criteria(upgraded_goal)
            session.normalized_goal = self._build_normalized_goal(
                instruction=session.entry_instruction,
                goal_type=upgraded_goal,
                primary_object=session.primary_object,
            )

    @staticmethod
    def _is_open(session: Optional[TaskSession]) -> bool:
        return session is not None and session.status in OPEN_STATUSES

    @staticmethod
    def _infer_goal_type(*, instruction: str, route: Dict[str, Any]) -> str:
        route_type = str(route.get("route_type", "task_instruction") or "task_instruction")
        text = str(instruction or "").strip()
        if route_type == "memory_query":
            return "find"
        if route_type == "weather_query":
            return "weather"
        if route_type == "tutorial_query":
            return "tutorial"
        if route_type in {"conversation", "current_camera_query", "project_qa", "execution_feedback"}:
            return "ask"
        if any(token in text for token in ("抓", "拿", "夹取", "拾取", "捡起", "递给我", "交给我", "拿给我", "给我")) and any(token in text for token in ("找", "找到", "看看", "确认")):
            return "find_then_grasp"
        if any(token in text for token in ("抓", "拿", "夹取", "拾取", "捡起", "递给我", "交给我", "拿给我", "给我")):
            return "grasp"
        if any(token in text for token in ("放到", "放在", "放回", "放下", "卸放")):
            return "place"
        if any(token in text for token in ("找", "找到", "看看", "确认", "在哪")):
            return "find"
        return "unknown"

    @staticmethod
    def _maybe_upgrade_goal_type(*, current_goal: str, route: str, instruction: str) -> str:
        text = str(instruction or "").strip()
        if current_goal == "find" and any(token in text for token in ("拿给我", "抓起来", "拿起来", "拿一下", "抓一下")):
            return "find_then_grasp"
        if current_goal == "ask" and route == "task_instruction":
            return TaskSessionManager._infer_goal_type(instruction=instruction, route={"route_type": route})
        return current_goal

    @staticmethod
    def _infer_primary_object(*, route: Dict[str, Any], instruction: str) -> str:
        for key in ("target_object", "object_name"):
            value = str(route.get(key, "") or "").strip()
            if value:
                return value
        text = str(instruction or "").strip()
        for token in ("找", "抓", "拿", "看看", "确认"):
            if token in text:
                tail = text.split(token, 1)[1].strip(" ，。?？!")
                if tail:
                    for suffix in ("在哪里", "在哪", "给我", "拿给我", "一下", "能不能抓", "还能不能抓"):
                        if suffix in tail:
                            tail = tail.split(suffix, 1)[0].strip(" ，。?？!")
                    return tail
        return ""

    @staticmethod
    def _build_completion_criteria(goal_type: str) -> List[str]:
        mapping = {
            "find": ["给出可靠位置或复看确认成功"],
            "grasp": ["完成视觉定位并成功夹持目标"],
            "find_then_grasp": ["找到目标并成功夹持或拿给用户"],
            "place": ["完成放置并确认释放"],
            "weather": ["完成天气查询并给出融合回答"],
            "tutorial": ["完成教程步骤检索并给出下一步说明"],
            "ask": ["给出完整回答且无未决动作"],
            "unknown": ["完成当前用户目标或给出最终收口答复"],
        }
        return list(mapping.get(goal_type, mapping["unknown"]))

    @staticmethod
    def _build_normalized_goal(*, instruction: str, goal_type: str, primary_object: str) -> str:
        if primary_object:
            return f"{goal_type}:{primary_object}"
        return f"{goal_type}:{str(instruction or '').strip()}"

    def _infer_unresolved_kind(self, *, route_type: str, result: Dict[str, Any]) -> str:
        execution_result = dict(result.get("execution_result", {}) or {})
        memory_query = dict(execution_result.get("memory_query", {}) or {})
        success = bool(execution_result.get("success", False))
        validation_failed = bool(execution_result.get("validation_failed", False))
        answer = " ".join(
            [
                str(execution_result.get("message", "") or "").strip(),
                str(result.get("execution_completion_summary", "") or "").strip(),
                str(result.get("llm_response", "") or "").strip(),
                str(execution_result.get("depth_suggested_next_step", "") or "").strip(),
            ]
        ).strip()

        if bool(execution_result.get("needs_user_clarification", False)):
            return "waiting_user"

        if bool(memory_query.get("ambiguous_instances", False)) or str(memory_query.get("confirmation_policy", "") or "").strip() == "clarify_instance":
            return "waiting_user"

        if any(token in answer for token in self._WAITING_TOKENS):
            return "waiting_user"

        if route_type == "mixed_intent":
            return "waiting_user"

        if validation_failed:
            return "blocked"

        if not success and any(token in answer for token in self._BLOCKED_TOKENS):
            return "blocked"

        if route_type in {"task_instruction", "task_instruction_stream", "memory_query"} and not success:
            return "blocked"

        if not success and any(token in answer for token in ("超时", "异常", "中断", "没做完")):
            return "blocked"

        if route_type in {"conversation", "current_camera_query", "project_qa", "memory_query", "execution_feedback"} and any(
            token in answer for token in ("需要再确认", "需要再看", "可以继续", "如果你愿意")
        ):
            return "waiting_user"

        return ""

    @staticmethod
    def _extract_pending_questions(result: Dict[str, Any]) -> List[str]:
        execution_result = dict(result.get("execution_result", {}) or {})
        memory_query = dict(execution_result.get("memory_query", {}) or {})
        direct_questions = [str(item or "").strip() for item in list(execution_result.get("pending_questions", []) or []) if str(item or "").strip()]
        candidates = [
            str(execution_result.get("message", "") or "").strip(),
            str(result.get("llm_response", "") or "").strip(),
            str(memory_query.get("answer", "") or "").strip(),
        ]
        questions = list(direct_questions)
        for item in candidates:
            if not item:
                continue
            if item not in questions and ("？" in item or "?" in item or "还是" in item or "告诉我是" in item):
                questions.append(item)
        return questions[:2]

    @staticmethod
    def _extract_blocked_reason(result: Dict[str, Any]) -> str:
        execution_result = dict(result.get("execution_result", {}) or {})
        return str(
            execution_result.get("error", "")
            or execution_result.get("message", "")
            or result.get("execution_completion_summary", "")
            or "task_blocked"
        ).strip()

    @staticmethod
    def _extract_execution_summary(result: Dict[str, Any]) -> Dict[str, Any]:
        execution_result = dict(result.get("execution_result", {}) or {})
        return {
            "success": bool(execution_result.get("success", False)),
            "message": str(execution_result.get("message", "") or ""),
            "error": str(execution_result.get("error", "") or ""),
            "route_type": str(execution_result.get("route_type", "") or result.get("task_plan", {}).get("route_type", "")),
            "execution_completion_summary": str(result.get("execution_completion_summary", "") or ""),
            "depth_suggested_next_step": str(execution_result.get("depth_suggested_next_step", "") or ""),
            "motion_feedback": dict(execution_result.get("motion_feedback", {}) or {}),
            "needs_user_clarification": bool(execution_result.get("needs_user_clarification", False)),
            "pending_questions": list(execution_result.get("pending_questions", []) or []),
        }
