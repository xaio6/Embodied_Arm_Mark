#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对话上下文管理。"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional


class DialogueContextManager:
    """维护独立于任务规划历史的对话上下文。"""

    def __init__(self, *, session_id: str = "embodied_dialogue", max_turns: int = 12) -> None:
        self.session_id = str(session_id or "embodied_dialogue")
        self.max_turns = max(1, int(max_turns))
        self.dialogue_history: List[Dict[str, Any]] = []
        self.last_memory_answer: Optional[Dict[str, Any]] = None
        self.last_execution_result: Optional[Dict[str, Any]] = None
        self.last_active_perception_result: Optional[Dict[str, Any]] = None

    def add_turn(
        self,
        *,
        user_query: str,
        assistant_answer: str,
        dialogue_mode: str = "conversation",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.dialogue_history.append(
            {
                "user": str(user_query or "").strip(),
                "assistant": str(assistant_answer or "").strip(),
                "dialogue_mode": str(dialogue_mode or "conversation"),
                "metadata": dict(metadata or {}),
                "timestamp": time.time(),
            }
        )
        if len(self.dialogue_history) > self.max_turns:
            self.dialogue_history = self.dialogue_history[-self.max_turns :]

    def set_last_memory_answer(self, payload: Dict[str, Any]) -> None:
        self.last_memory_answer = dict(payload or {})

    def set_last_execution_result(self, payload: Dict[str, Any]) -> None:
        self.last_execution_result = dict(payload or {})

    def set_last_active_perception_result(self, payload: Dict[str, Any]) -> None:
        self.last_active_perception_result = dict(payload or {})

    def clear(self) -> None:
        self.dialogue_history = []
        self.last_memory_answer = None
        self.last_execution_result = None
        self.last_active_perception_result = None

    def build_history_text(self, *, max_turns: int = 6) -> str:
        if not self.dialogue_history:
            return "暂无连续对话历史。"

        turns = self.dialogue_history[-max(1, int(max_turns)) :]
        lines = ["最近对话上下文："]
        for idx, item in enumerate(turns, 1):
            lines.append(f"第{idx}轮用户：{item.get('user', '')}")
            lines.append(f"第{idx}轮助手：{item.get('assistant', '')}")
        return "\n".join(lines)

    def build_recent_state_text(self) -> str:
        lines: List[str] = []
        if self.last_active_perception_result:
            lines.append("最近一次主动感知：")
            perception_summary = str(self.last_active_perception_result.get("summary", "") or "").strip()
            if perception_summary:
                lines.append(perception_summary)
            event_summary = str(self.last_active_perception_result.get("event_summary", "") or "").strip()
            if event_summary:
                lines.append(f"事件摘要：{event_summary}")
            natural_event_summary = str(self.last_active_perception_result.get("natural_event_summary", "") or "").strip()
            if natural_event_summary:
                lines.append(f"观察结论：{natural_event_summary}")
            scene_summary = str(self.last_active_perception_result.get("scene_summary", "") or "").strip()
            if scene_summary:
                lines.append(f"场景补充：{scene_summary}")
            scene_change_hint = str(self.last_active_perception_result.get("scene_change_hint", "") or "").strip()
            if scene_change_hint:
                lines.append(f"变化提示：{scene_change_hint}")
            memory_confirmation_summary = str(self.last_active_perception_result.get("memory_confirmation_summary", "") or "").strip()
            if memory_confirmation_summary:
                lines.append(memory_confirmation_summary)
            attention_notes = [str(item or "").strip() for item in list(self.last_active_perception_result.get("attention_notes", []) or []) if str(item or "").strip()]
            if attention_notes:
                lines.append(f"注意事项：{'；'.join(attention_notes[:3])}")
            if self.last_active_perception_result.get("changed_objects"):
                changed_preview = "、".join(
                    [str(item or "").strip() for item in list(self.last_active_perception_result.get("changed_objects", []) or []) if str(item or "").strip()][:4]
                )
                if changed_preview:
                    lines.append(f"变化目标：{changed_preview}")
            scan_round_id = str(self.last_active_perception_result.get("scan_round_id", "") or "").strip()
            if scan_round_id:
                lines.append(f"scan_round_id={scan_round_id}")
        if self.last_memory_answer:
            lines.append("最近一次记忆回答：")
            answer = str(self.last_memory_answer.get("answer", "") or self.last_memory_answer.get("message", "")).strip()
            if answer:
                lines.append(answer)
            mq = dict(self.last_memory_answer.get("memory_query", {}) or {})
            if mq.get("found"):
                lines.append("记忆库结构化要点（勿与口语回答矛盾）：")
                on = str(mq.get("object_name", "") or "").strip()
                if on:
                    lines.append(f"  物体: {on}")
                sec = str(mq.get("scene_sector", "") or "").strip()
                if sec:
                    lines.append(f"  扇区: {sec}")
                mjp = mq.get("memory_joint_pose")
                if isinstance(mjp, (list, tuple)) and len(mjp) >= 6:
                    try:
                        fmt = ",".join(f"{float(mjp[i]):.1f}" for i in range(6))
                        lines.append(f"  关节角(度): [{fmt}]")
                    except (TypeError, ValueError):
                        pass
                ts = str(mq.get("timestamp", "") or "").strip()
                if ts:
                    lines.append(f"  记录时间: {ts}")
                if bool(mq.get("ambiguous_instances", False)):
                    lines.append("  当前状态: 命中多个同名实例，正在等待用户澄清具体是哪个。")
                    for candidate in list(mq.get("instance_candidates", []) or [])[:3]:
                        if not isinstance(candidate, dict):
                            continue
                        label = str(candidate.get("instance_label", "") or candidate.get("name", "") or "").strip()
                        sector = str(candidate.get("scene_sector", "") or "").strip()
                        depth_text = ""
                        try:
                            depth_value = float(candidate.get("depth_mm", 0.0) or 0.0)
                            if depth_value > 0.0:
                                depth_text = f"，深度约{depth_value:.0f}毫米"
                        except Exception:
                            depth_text = ""
                        if label:
                            lines.append(f"  候选实例: {label}（扇区={sector or 'unknown'}{depth_text}）")
            confirmation_result = dict(self.last_memory_answer.get("confirmation_result", {}) or {})
            if confirmation_result:
                outcome = str(confirmation_result.get("outcome", "") or "").strip()
                if outcome:
                    lines.append(f"复看结论：{outcome}")
                memory_write_policy = str(confirmation_result.get("memory_write_policy", "") or "").strip()
                if memory_write_policy:
                    lines.append(f"记忆写回策略：{memory_write_policy}")
                original_scene_sector = str(confirmation_result.get("original_scene_sector", "") or "").strip()
                confirmed_scene_sector = str(confirmation_result.get("confirmed_scene_sector", "") or "").strip()
                if original_scene_sector or confirmed_scene_sector:
                    lines.append(
                        f"方向变化：{original_scene_sector or 'unknown'} -> {confirmed_scene_sector or 'unknown'}"
                    )
                confirmation_policy = str(confirmation_result.get("confirmation_policy", "") or "").strip()
                if confirmation_policy:
                    lines.append(f"确认等级：{confirmation_policy}")
                freshness_level = str(confirmation_result.get("freshness_level", "") or "").strip()
                if freshness_level:
                    lines.append(f"记忆新鲜度：{freshness_level}")
                reasons = [str(item or "").strip() for item in list(confirmation_result.get("reasons", []) or []) if str(item or "").strip()]
                if reasons:
                    lines.append(f"确认原因：{'、'.join(reasons[:4])}")
        if self.last_execution_result:
            lines.append("最近一次执行结果：")
            route_type = str(self.last_execution_result.get("route_type", "") or "").strip()
            if route_type:
                lines.append(f"route_type={route_type}")
            pre_execution_briefing = str(self.last_execution_result.get("pre_execution_briefing", "") or "").strip()
            if pre_execution_briefing:
                lines.append(f"执行前说明：{pre_execution_briefing}")
            message = str(self.last_execution_result.get("message", "") or self.last_execution_result.get("error", "")).strip()
            if message:
                lines.append(message)
            depth_feedback = str(self.last_execution_result.get("depth_feedback", "") or "").strip()
            if depth_feedback:
                lines.append(f"深度说明：{depth_feedback}")
            validation_failed = bool(self.last_execution_result.get("validation_failed", False))
            if validation_failed:
                lines.append("最近一次执行在规则校验阶段被拦截，没有真正下发动作。")
            validation_reason = str(self.last_execution_result.get("validation_reason", "") or "").strip()
            if validation_reason:
                lines.append(f"校验原因：{validation_reason}")
            task_summary = str(self.last_execution_result.get("task_summary", "") or "").strip()
            if task_summary:
                lines.append(f"任务摘要：{task_summary}")
            execution_stages = list(self.last_execution_result.get("execution_stage_briefings", []) or [])
            if execution_stages:
                stage_preview = " ".join(str(item or "").strip() for item in execution_stages[:3] if str(item or "").strip())
                if stage_preview:
                    lines.append(f"执行阶段：{stage_preview}")
            executed_stages = list(self.last_execution_result.get("executed_stage_briefings", []) or [])
            if executed_stages:
                executed_preview = " ".join(str(item or "").strip() for item in executed_stages[:3] if str(item or "").strip())
                if executed_preview:
                    lines.append(f"已执行阶段：{executed_preview}")
            completion_summary = str(self.last_execution_result.get("execution_completion_summary", "") or "").strip()
            if completion_summary:
                lines.append(f"执行后总结：{completion_summary}")
            state_for_dialogue = str(self.last_execution_result.get("state_summary_for_dialogue", "") or "").strip()
            if state_for_dialogue:
                lines.append(state_for_dialogue)
            depth_next_step = str(self.last_execution_result.get("depth_suggested_next_step", "") or "").strip()
            if depth_next_step:
                lines.append(f"深度建议：{depth_next_step}")
        return "\n".join(lines) if lines else "暂无最近状态补充。"
