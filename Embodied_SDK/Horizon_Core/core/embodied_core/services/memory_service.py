#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""记忆与 world model 兼容辅助。"""

from __future__ import annotations

import time
from typing import Any, Dict, List


class MemoryService:
    """负责记忆问答、主动确认结果拼装，以及 task session/world model 兼容附着。"""

    @staticmethod
    def is_instance_clarification_needed(memory_payload: Dict[str, Any]) -> bool:
        if not isinstance(memory_payload, dict):
            return False
        if bool(memory_payload.get("ambiguous_instances", False)):
            return True
        return str(memory_payload.get("confirmation_policy", "") or "").strip() == "clarify_instance"

    @staticmethod
    def extract_instance_pending_questions(memory_payload: Dict[str, Any]) -> List[str]:
        if not MemoryService.is_instance_clarification_needed(memory_payload):
            return []
        answer = str(memory_payload.get("answer", "") or "").strip()
        if answer:
            return [answer]
        object_name = str(memory_payload.get("object_name", "") or "目标").strip() or "目标"
        return [f"我现在记得不止一个{object_name}，请再告诉我是左边、右边、桌上、地上，还是长的或短的那个。"]

    @staticmethod
    def resolve_followup_instance_candidate(instruction: str, memory_payload: Dict[str, Any]) -> Dict[str, Any]:
        text = str(instruction or "").strip().lower()
        candidates = list(dict(memory_payload or {}).get("instance_candidates", []) or [])
        if not text or not candidates:
            return {"matched": False}
        referential_only = any(token in text for token in ("这些", "那些", "这几个", "那几个", "这堆", "那堆"))

        def _score(candidate: Dict[str, Any]) -> int:
            score = 0
            sector = str(candidate.get("scene_sector", "") or "").strip().lower()
            attrs = dict(candidate.get("semantic_attrs", {}) or {})
            label = str(candidate.get("instance_label", "") or "").strip().lower()
            if any(token in text for token in ("左边", "左侧", "左前", "left")) and "left" in sector:
                score += 3
            if any(token in text for token in ("右边", "右侧", "右前", "right")) and "right" in sector:
                score += 3
            if any(token in text for token in ("中间", "中央", "center")) and "center" in sector:
                score += 3
            if any(token in text for token in ("桌上", "桌面", "台面")) and str(attrs.get("support_surface", "") or "") == "table":
                score += 2
            if any(token in text for token in ("地上", "地面", "地板")) and str(attrs.get("support_surface", "") or "") == "ground":
                score += 2
            if "长" in text and str(attrs.get("length", "") or "") == "long":
                score += 2
            if "短" in text and str(attrs.get("length", "") or "") == "short":
                score += 2
            if "大" in text and str(attrs.get("size", "") or "") == "large":
                score += 1
            if "小" in text and str(attrs.get("size", "") or "") == "small":
                score += 1
            if label and any(token in label for token in ("左", "右", "长", "短", "桌", "地")):
                if any(token in text for token in ("左", "右", "长", "短", "桌", "地")):
                    score += 1
            return score

        ranked = sorted(((candidate, _score(candidate)) for candidate in candidates), key=lambda item: item[1], reverse=True)
        if referential_only:
            return {"matched": False, "ambiguous": True}
        if not ranked or ranked[0][1] <= 0:
            return {"matched": False}
        if len(ranked) >= 2 and ranked[0][1] == ranked[1][1]:
            return {"matched": False, "ambiguous": True}
        picked = dict(ranked[0][0] or {})
        return {
            "matched": True,
            "candidate": picked,
            "preferred_instance_id": str(picked.get("id", "") or ""),
            "target_object": str(picked.get("canonical_name", "") or picked.get("name", "") or memory_payload.get("object_name", "") or "").strip(),
        }

    @staticmethod
    def is_memory_where_eligible_for_fast_reply(memory_payload: Dict[str, Any]) -> bool:
        """「在哪」类：记忆时间/新鲜度足够时跳过主动复看 VLM，直接转向记忆角 + 短答。"""
        if not isinstance(memory_payload, dict) or not bool(memory_payload.get("found", False)):
            return False
        memory_joint_pose = memory_payload.get("memory_joint_pose")
        if not isinstance(memory_joint_pose, (list, tuple)) or len(memory_joint_pose) < 6:
            return False
        freshness = str(memory_payload.get("freshness_level", "") or "").strip().lower()
        if freshness in ("fresh", "stable_but_soft"):
            return True
        if freshness in ("stale", "aging"):
            return False
        try:
            age = float(memory_payload.get("age_sec"))
            return age >= 0.0 and age <= 180.0
        except (TypeError, ValueError):
            return False

    @staticmethod
    def build_compact_where_location_reply(memory_payload: Dict[str, Any]) -> str:
        """拟人、简短的「在哪」答复（与 DB 长模板解耦）。"""
        name = str(memory_payload.get("object_name") or "这个物体").strip() or "这个物体"
        sector = str(memory_payload.get("scene_sector", "") or "").strip().lower()
        mapping = {
            "front_left": "桌面左前方",
            "front_right": "桌面右前方",
            "front_center": "桌面正前方靠中间",
            "left": "左侧",
            "right": "右侧",
            "center": "中间",
            "desk": "桌面上",
        }
        where = mapping.get(sector, "工作区里")
        return f"{name}大概在{where}。具体在画面里偏哪一侧，看我刚转到的这个观察角就行。"

    @staticmethod
    def should_force_local_memory_answer(memory_payload: Dict[str, Any], factual_answer: str) -> bool:
        """命中记忆库且有结构化事实时，禁止交流模型改写坐标/扇区/是否存在。"""
        if not str(factual_answer or "").strip():
            return False
        if not bool(memory_payload.get("found", False)):
            return False
        return True

    @staticmethod
    def build_local_memory_query_result(
        *,
        instruction: str,
        factual_answer: str,
        memory_payload: Dict[str, Any],
        motion_feedback: Dict[str, Any],
        tts_result: Dict[str, Any],
        route_type: str = "memory_query",
    ) -> Dict[str, Any]:
        final_answer = str(factual_answer or "").strip()
        needs_clarification = MemoryService.is_instance_clarification_needed(memory_payload)
        pending_questions = MemoryService.extract_instance_pending_questions(memory_payload)
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "dialogue_response",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": {
                "success": bool(final_answer),
                "message": final_answer,
                "memory_query": dict(memory_payload or {}),
                "motion_feedback": dict(motion_feedback or {}),
                "dialogue_result": {
                    "success": bool(final_answer),
                    "message": final_answer,
                    "local_factual_answer": True,
                    "used_memory_fact": True,
                    "tts_result": dict(tts_result or {}),
                },
                "tts_result": dict(tts_result or {}),
                "local_handled": True,
                "route_type": route_type,
                "used_memory_fact": True,
                "needs_user_clarification": needs_clarification,
                "pending_questions": list(pending_questions),
                "defer_return_grasp_after_tts_ms": 4500,
            },
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    @staticmethod
    def build_memory_query_dialogue_result(
        *,
        instruction: str,
        final_answer: str,
        memory_payload: Dict[str, Any],
        motion_feedback: Dict[str, Any],
        dialogue_result: Dict[str, Any],
        dialogue_tts: Dict[str, Any],
        route_type: str = "memory_query",
    ) -> Dict[str, Any]:
        needs_clarification = MemoryService.is_instance_clarification_needed(memory_payload)
        pending_questions = MemoryService.extract_instance_pending_questions(memory_payload)
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "dialogue_response",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": {
                "success": bool(dialogue_result.get("success", False)),
                "message": str(final_answer or ""),
                "memory_query": dict(memory_payload or {}),
                "motion_feedback": dict(motion_feedback or {}),
                "dialogue_result": dict(dialogue_result or {}),
                "tts_result": dict(dialogue_tts or {}),
                "local_handled": True,
                "route_type": route_type,
                "needs_user_clarification": needs_clarification,
                "pending_questions": list(pending_questions),
            },
            "llm_response": str(final_answer or ""),
            "timestamp": time.time(),
        }

    @staticmethod
    def build_active_confirmation_dialogue_result(
        *,
        instruction: str,
        route_type: str,
        answer: str,
        success: bool,
        refreshed_memory: Dict[str, Any],
        motion_feedback: Dict[str, Any],
        tts_result: Dict[str, Any],
        voice_text: str,
        confirmation: Dict[str, Any],
        target_object: str,
        confirmation_mode: str,
    ) -> Dict[str, Any]:
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "dialogue_response",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": {
                "success": bool(success),
                "message": str(answer or ""),
                "memory_query": dict(refreshed_memory or {}),
                "motion_feedback": dict(motion_feedback or {}),
                "dialogue_result": {
                    "success": bool(success),
                    "message": str(answer or ""),
                    "local_factual_answer": True,
                    "used_active_confirmation": True,
                    "tts_result": dict(tts_result or {}),
                    "voice_summary": str(voice_text or "").strip(),
                    "voice_spoken_text": str(voice_text or "").strip(),
                },
                "tts_result": dict(tts_result or {}),
                "voice_summary": str(voice_text or "").strip(),
                "voice_spoken_text": str(voice_text or "").strip(),
                "active_confirmation": {
                    **dict(confirmation or {}),
                    "target_object": str(target_object or "").strip(),
                    "confirmation_mode": str(confirmation_mode or "").strip(),
                    "source_label": str(
                        dict(dict(confirmation or {}).get("hit", {}) or {}).get("source", "") or ""
                    ).strip(),
                },
                "local_handled": True,
                "route_type": route_type,
                "used_active_confirmation": True,
            },
            "llm_response": str(answer or ""),
            "timestamp": time.time(),
        }

    @staticmethod
    def attach_task_session_id(payload: Dict[str, Any], task_session_id: str) -> Dict[str, Any]:
        data = dict(payload or {})
        if task_session_id:
            data["task_session_id"] = str(task_session_id)
        return data

    @staticmethod
    def collect_related_observation_sessions(result: Dict[str, Any]) -> List[str]:
        execution_result = dict(result.get("execution_result", {}) or {})
        candidates = [
            execution_result.get("observation_session_id"),
            execution_result.get("session_id"),
        ]
        active_confirmation = dict(execution_result.get("active_confirmation", {}) or {})
        candidates.extend(
            [
                active_confirmation.get("observation_session_id"),
                active_confirmation.get("session_id"),
            ]
        )
        memory_query = dict(execution_result.get("memory_query", {}) or {})
        candidates.extend(
            [
                memory_query.get("session_id"),
            ]
        )
        out = []
        for item in candidates:
            sid = str(item or "").strip()
            if sid and sid not in out:
                out.append(sid)
        return out
