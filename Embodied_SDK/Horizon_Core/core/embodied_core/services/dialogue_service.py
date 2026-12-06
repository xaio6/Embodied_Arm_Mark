#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交流载荷与会话态摘要构建。"""

from __future__ import annotations

from typing import Any, Dict, Optional


class DialogueService:
    """统一构建交流 prompt 所需载荷。"""

    @staticmethod
    def build_local_dialogue_result(
        *,
        instruction: str,
        route_type: str,
        final_answer: str,
        success: bool = True,
        motion_feedback: Optional[Dict[str, Any]] = None,
        tts_result: Optional[Dict[str, Any]] = None,
        task_func: str = "dialogue_response",
        task_param: Optional[Dict[str, Any]] = None,
        dialogue_flags: Optional[Dict[str, Any]] = None,
        execution_flags: Optional[Dict[str, Any]] = None,
        extra_execution_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        motion_feedback = dict(motion_feedback or {})
        task_param = dict(task_param or {"query": instruction})
        dialogue_flags = dict(dialogue_flags or {})
        execution_flags = dict(execution_flags or {})
        extra_execution_fields = dict(extra_execution_fields or {})

        dialogue_result = {
            "success": bool(success),
            "message": str(final_answer or ""),
            **dialogue_flags,
        }
        execution_result = {
            "success": bool(success),
            "message": str(final_answer or ""),
            "motion_feedback": motion_feedback,
            "dialogue_result": dialogue_result,
            "local_handled": True,
            "route_type": route_type,
            **execution_flags,
            **extra_execution_fields,
        }
        if tts_result is not None:
            execution_result["tts_result"] = dict(tts_result or {})

        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": task_func,
                "param": task_param,
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": execution_result,
            "llm_response": str(final_answer or ""),
        }

    def build_dialogue_payload(
        self,
        *,
        instruction: str,
        route: Dict[str, Any],
        dialogue_mode: str,
        factual_answer: str,
        memory_payload: Optional[Dict[str, Any]],
        knowledge_service: Any,
        planner: Any,
        control_mode: str,
        dialogue_context: Any,
        provider: str,
        model: str,
        config_path: Optional[str],
        speaker_sample_rate: int,
        execution_summary: Dict[str, Any],
        task_session_payload: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        max_k_sections = 6 if self._looks_like_software_feature_overview_query(instruction) else 4
        knowledge_snippets = knowledge_service.get_relevant_knowledge(
            query=instruction,
            route_type=dialogue_mode,
            max_sections=max_k_sections,
        )
        runtime_knowledge = knowledge_service.build_runtime_knowledge(
            query=instruction,
            planner=planner,
            control_mode=control_mode,
        )
        validation_summary = self.build_validation_summary(execution_summary)
        suggested_next_step = self.build_suggested_next_step(dialogue_mode, execution_summary, task_session_payload=task_session_payload)
        return {
            "dialogue_mode": dialogue_mode,
            "route_reason": str(route.get("reason", "") or ""),
            "persona_profile": knowledge_service.get_persona_profile(),
            "knowledge_snippets": knowledge_snippets,
            "runtime_knowledge": runtime_knowledge,
            "world_model_brief": self._build_world_model_brief(instruction, planner),
            "conversation_history": dialogue_context.build_history_text(max_turns=6),
            "recent_state": dialogue_context.build_recent_state_text(),
            "factual_answer": factual_answer,
            "memory_payload": dict(memory_payload or {}),
            "execution_summary": dict(execution_summary or {}),
            "validation_summary": validation_summary,
            "suggested_next_step": suggested_next_step,
            "task_session_payload": dict(task_session_payload or {}),
            "session_id": dialogue_context.session_id,
            "use_context": True,
            "llm_provider": provider,
            "llm_model": model,
            "config_path": config_path,
            "speaker_sample_rate": int(speaker_sample_rate or 22050),
        }

    @staticmethod
    def build_llm_dialogue_result(
        *,
        instruction: str,
        route_type: str,
        final_answer: str,
        success: bool,
        motion_feedback: Optional[Dict[str, Any]] = None,
        dialogue_result: Optional[Dict[str, Any]] = None,
        extra_execution_fields: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        execution_result = {
            "success": bool(success),
            "message": str(final_answer or ""),
            "motion_feedback": dict(motion_feedback or {}),
            "dialogue_result": dict(dialogue_result or {}),
            "local_handled": True,
            "route_type": route_type,
            **dict(extra_execution_fields or {}),
        }
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "dialogue_response",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": execution_result,
            "llm_response": str(final_answer or ""),
        }

    @staticmethod
    def _build_world_model_brief(instruction: str, planner: Any) -> str:
        if planner is not None and hasattr(planner, "build_world_model_context"):
            try:
                return str(planner.build_world_model_context(instruction) or "").strip()
            except Exception:
                return ""
        return ""

    @staticmethod
    def build_validation_summary(execution_summary: Dict[str, Any]) -> str:
        if not execution_summary:
            return "暂无最近一次执行/校验摘要。"

        def _clean_tail(text: str) -> str:
            return str(text or "").strip().rstrip("。.!！?？")

        depth_feedback = _clean_tail(execution_summary.get("depth_feedback", "") or "")
        deep_thinking_reason = _clean_tail(execution_summary.get("deep_thinking_reason", "") or "")
        deep_thinking_decision = str(execution_summary.get("deep_thinking_decision", "") or "").strip()
        if execution_summary.get("validation_failed"):
            reason = _clean_tail(execution_summary.get("validation_reason", "") or "规则校验未通过")
            if deep_thinking_reason and deep_thinking_reason not in reason:
                reason = f"{reason}；深度思考判断：{deep_thinking_reason}"
            task_summary = str(execution_summary.get("task_summary", "") or "").strip()
            if task_summary:
                return f"最近一次任务在执行前被拦截。原因：{reason}。任务摘要：{task_summary}。"
            return f"最近一次任务在执行前被拦截。原因：{reason}。"
        if deep_thinking_decision in {"answer_only", "needs_confirmation"} and deep_thinking_reason:
            return f"最近一次任务在执行前经过深度思考，被判断为更适合先解释或先确认。原因：{deep_thinking_reason}。"
        if execution_summary.get("success"):
            task_summary = str(execution_summary.get("task_summary", "") or "").strip()
            message = _clean_tail(execution_summary.get("message", "") or "执行成功")
            if depth_feedback:
                message = f"{message}。{depth_feedback}"
            if task_summary:
                return f"最近一次任务执行成功。任务摘要：{task_summary}。结果：{message}。"
            return f"最近一次任务执行成功。结果：{message}。"
        error = _clean_tail(execution_summary.get("error", "") or execution_summary.get("message", "") or "执行失败")
        if depth_feedback:
            error = f"{error}。{depth_feedback}"
        task_summary = str(execution_summary.get("task_summary", "") or "").strip()
        if task_summary:
            return f"最近一次任务执行失败。任务摘要：{task_summary}。错误：{error}。"
        return f"最近一次任务执行失败。错误：{error}。"

    @staticmethod
    def build_suggested_next_step(
        dialogue_mode: str,
        execution_summary: Dict[str, Any],
        *,
        task_session_payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        depth_suggestion = str(execution_summary.get("depth_suggested_next_step", "") or "").strip()
        if depth_suggestion:
            return depth_suggestion
        task_session_payload = dict(task_session_payload or {})
        session_status = str(task_session_payload.get("status", "") or "").strip()
        blocked_reason = str(task_session_payload.get("blocked_reason", "") or "").strip()
        if session_status == "waiting_user":
            pending_questions = list(task_session_payload.get("pending_questions", []) or [])
            if pending_questions:
                return pending_questions[0]
            return "当前这一轮任务还没有结束，我正在等你补充条件后继续。"
        if session_status == "blocked":
            if blocked_reason:
                return f"当前这一轮任务还没有完成，卡住的原因是：{blocked_reason}。你补充条件后我可以继续。"
            return "当前这一轮任务还没有完成，但暂时被条件限制住了；你补充信息后我可以继续。"
        if dialogue_mode == "mixed_intent":
            return "当前输入同时包含交流/解释和动作诉求。此轮优先先解释、先澄清，不直接默认执行；如需执行动作，请再明确下达任务。"
        if dialogue_mode == "execution_feedback" and execution_summary.get("validation_failed"):
            return "如果你希望我继续执行，可以把目标和动作说得更明确一些；如果你只是想确认原因，我会优先解释被拦截的原因。"
        if dialogue_mode == "execution_feedback":
            return "如果需要，我可以根据刚才的结果继续解释下一步，或者在你确认后继续执行新的动作。"
        return "如有需要，我可以继续解释、继续确认目标，或在你明确下达任务后进入执行链。"

    @staticmethod
    def _looks_like_software_feature_overview_query(instruction: str) -> bool:
        text = str(instruction or "").strip()
        return any(
            key in text
            for key in (
                "有什么功能",
                "哪些功能",
                "功能模块",
                "软件功能",
                "系统功能",
                "支持哪些功能",
            )
        )
