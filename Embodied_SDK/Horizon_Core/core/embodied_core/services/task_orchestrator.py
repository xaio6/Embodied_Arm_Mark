#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""任务会话编排判定。"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional


class TaskOrchestrator:
    """决定一条新输入应继续当前会话、开启新会话，还是结束当前会话。"""

    _CANCEL_PATTERNS = (
        "取消",
        "算了",
        "不用了",
        "停止",
        "停下",
        "结束会话",
        "结束任务",
        "退出会话",
        "别找了",
        "别做了",
    )
    _EXPLICIT_NEW_PATTERNS = (
        "另外",
        "换一个",
        "换个",
        "新任务",
        "重新开始",
        "现在去",
        "改成",
    )
    _CONTINUE_PATTERNS = (
        "继续",
        "然后",
        "接着",
        "随后",
        "之后",
        "还没",
        "那就",
        "左边",
        "右边",
        "前面",
        "后面",
        "上面",
        "下面",
        "那个",
        "这个",
        "它",
        "找到后",
        "再找",
        "再看",
        "再确认",
        "再试",
    )

    def decide(
        self,
        *,
        active_session: Optional[Any],
        instruction: str,
        route: Dict[str, Any],
    ) -> Dict[str, Any]:
        text = str(instruction or "").strip()
        route_type = str(route.get("route_type", "task_instruction") or "task_instruction")
        normalized = text.replace("？", "?").replace("。", "").replace("，", ",").strip()
        lowered = normalized.lower()

        if active_session is None:
            return {"action": "start_new", "reason": "no_active_session"}

        if self._contains_any(text, self._CANCEL_PATTERNS):
            return {"action": "cancel_active", "reason": "cancel_keywords"}

        if self._contains_any(text, self._EXPLICIT_NEW_PATTERNS):
            return {"action": "start_new", "reason": "explicit_new_task"}

        if route_type in {"conversation", "current_camera_query", "execution_feedback", "memory_query", "mixed_intent", "weather_query", "tutorial_query"}:
            return {"action": "continue_active", "reason": f"route_continue:{route_type}"}

        if self._contains_any(text, self._CONTINUE_PATTERNS):
            return {"action": "continue_active", "reason": "continuation_keywords"}

        if len(normalized) <= 12 and re.search(r"(吗|呢|吧|啊|\?)$", normalized):
            return {"action": "continue_active", "reason": "short_followup_question"}

        target_object = self._extract_target_object(route=route, text=normalized, lowered=lowered)
        active_object = str(getattr(active_session, "primary_object", "") or "").strip().lower()
        if target_object and active_object and target_object == active_object:
            return {"action": "continue_active", "reason": "same_target_object"}

        if route_type == "task_instruction":
            if not target_object or active_object == target_object:
                return {"action": "continue_active", "reason": "task_instruction_without_new_target"}
            return {"action": "start_new", "reason": "task_instruction_new_target"}

        return {"action": "continue_active", "reason": "default_continue"}

    @staticmethod
    def _contains_any(text: str, patterns: tuple[str, ...]) -> bool:
        source = str(text or "").strip().lower()
        return any(str(item or "").strip().lower() in source for item in patterns)

    @staticmethod
    def _extract_target_object(*, route: Dict[str, Any], text: str, lowered: str) -> str:
        candidate = str(
            route.get("target_object")
            or route.get("memory_target")
            or route.get("object_name")
            or ""
        ).strip()
        if candidate:
            return candidate.lower()

        task_patterns = (
            r"(?:找|拿|抓|夹取|拾取|捡起|看看|确认)(.+?)(?:$|递给我|交给我|给我|拿给我|在哪|在哪里|能不能|还在不在)",
            r"(?:把)(.+?)(?:递给我|交给我|拿给我|抓起来|放到|放在|找出来)",
        )
        for pattern in task_patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            candidate = str(match.group(1) or "").strip(" ,，。?？!")
            if candidate:
                return candidate.lower()
        return ""
