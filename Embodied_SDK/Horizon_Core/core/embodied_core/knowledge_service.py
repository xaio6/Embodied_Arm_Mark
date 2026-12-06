#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""轻量项目知识服务。"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

from ... import gateway as horizon_gateway
from . import demo_config


class KnowledgeService:
    """加载静态知识并拼接少量动态运行态信息。"""

    def __init__(self, knowledge_path: Optional[str] = None) -> None:
        if knowledge_path:
            self.knowledge_path = knowledge_path
        else:
            project_root = os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            )
            self.knowledge_path = os.path.join(project_root, "config", "embodied_config", "dialogue_knowledge.json")
        self._knowledge: Optional[Dict[str, Any]] = None
        self.tutorial_knowledge_path = demo_config.get_tutorial_knowledge_path()
        self._tutorial_knowledge: Optional[Dict[str, Any]] = None

    def get_persona_profile(self) -> Dict[str, Any]:
        data = self._load_knowledge()
        return dict(data.get("persona", {}) or {})

    def get_relevant_knowledge(
        self,
        *,
        query: str,
        route_type: str = "conversation",
        max_sections: int = 4,
    ) -> List[Dict[str, Any]]:
        data = self._load_knowledge()
        sections = list(data.get("sections", []) or [])
        q = str(query or "").strip().lower()
        if not q:
            return sections[:max_sections]

        scored: List[tuple[int, Dict[str, Any]]] = []
        for section in sections:
            score = 0
            title = str(section.get("title", "")).lower()
            content = str(section.get("content", "")).lower()
            keywords = [str(item).lower() for item in section.get("keywords", [])]
            if route_type == "project_qa":
                score += 1
            if title and title in q:
                score += 3
            if any(keyword and keyword in q for keyword in keywords):
                score += 5
            if any(token in content for token in q.split() if token):
                score += 1
            if score > 0:
                scored.append((score, section))

        scored.sort(key=lambda item: item[0], reverse=True)
        if scored:
            return [section for _, section in scored[:max_sections]]
        return sections[:max_sections]

    def build_runtime_knowledge(
        self,
        *,
        query: str,
        planner: Any = None,
        control_mode: Optional[str] = None,
    ) -> List[str]:
        items: List[str] = []
        grasp_context = self._read_grasp_runtime()
        if grasp_context:
            items.append(
                "当前抓取运行态："
                f"grasp_mode={grasp_context.get('grasp_mode', 'fixed')}, "
                f"visual_profile={grasp_context.get('visual_profile', 'default')}, "
                f"visual_camera_mode={grasp_context.get('visual_camera_mode', 'stereo')}, "
                f"calibration_profile={grasp_context.get('calibration_profile', 'default')}, "
                f"grasp_depth_mm={grasp_context.get('grasp_depth', 'unknown')}, "
                f"depth_camera_provider={grasp_context.get('depth_camera_provider', 'unknown')}, "
                f"depth_invalid_fallback={grasp_context.get('depth_invalid_fallback', 'unknown')}"
            )
        if control_mode:
            items.append(f"当前控制模式：{control_mode}")
        return items

    def get_tutorial_guidance(self, query: str) -> Dict[str, Any]:
        data = self._load_tutorial_knowledge()
        tutorials = list(data.get("tutorials", []) or [])
        text = str(query or "").strip()
        if not text:
            return {"success": False, "message": "教程问题为空。"}

        fixed_demo_answer = self._match_fixed_tutorial_demo_answer(text)
        if fixed_demo_answer:
            return {
                "success": True,
                "answer": fixed_demo_answer,
                "tutorial": {"id": "fixed_demo_script", "title": "固定演示教程"},
                "current_step": {"step": 1},
                "next_step": {},
                "step_no": 1,
                "fixed_demo": True,
            }

        step_no = self._extract_step_number(text)
        if step_no is None:
            step_no = self._infer_assembly_step_one(text)
        if step_no is None:
            return {
                "success": False,
                "message": "我还不知道你现在进行到第几步。你可以直接说“我现在组装到第二步了，下一步是什么”。",
            }

        best_tutorial: Dict[str, Any] = {}
        best_score = -1
        lowered = text.lower()
        for tutorial in tutorials:
            score = 0
            title = str(tutorial.get("title", "") or "").strip().lower()
            keywords = [str(item or "").strip().lower() for item in list(tutorial.get("keywords", []) or [])]
            if title and title in lowered:
                score += 4
            if any(keyword and keyword in lowered for keyword in keywords):
                score += 3
            if any(token in lowered for token in ("组装", "装配", "教程", "步骤", "下一步", "后面的步骤")):
                score += 1
            if score > best_score:
                best_score = score
                best_tutorial = dict(tutorial or {})

        if not best_tutorial:
            return {
                "success": False,
                "message": "我暂时还没有可用的教程数据。你后续可以直接补充 tutorial_knowledge.json。",
            }

        steps = [dict(item or {}) for item in list(best_tutorial.get("steps", []) or []) if isinstance(item, dict)]
        current_step = next((item for item in steps if int(item.get("step", -1) or -1) == step_no), {})
        next_step = next((item for item in steps if int(item.get("step", -1) or -1) == step_no + 1), {})
        tutorial_title = str(best_tutorial.get("title", "") or "教程").strip()
        current_title = str(current_step.get("title", "") or "").strip()
        current_content = str(current_step.get("content", "") or "").strip()
        next_title = str(next_step.get("title", "") or "").strip()
        next_content = str(next_step.get("content", "") or "").strip()
        next_hint = str(current_step.get("next_hint", "") or next_step.get("next_hint", "") or "").strip()

        if current_step and next_step:
            answer = (
                f"根据{tutorial_title}，你现在在第{step_no}步“{current_title}”。"
                f"下一步是第{step_no + 1}步“{next_title}”，{next_content or next_hint}"
            ).strip()
        elif current_step:
            answer = (
                f"根据{tutorial_title}，你现在在第{step_no}步“{current_title}”。"
                f"这一阶段的要点是：{current_content or next_hint or '请继续按当前步骤完成检查。'}"
            ).strip()
        else:
            answer = f"我在{tutorial_title}里暂时没有找到第{step_no}步的内容。"

        return {
            "success": bool(current_step),
            "answer": answer,
            "tutorial": best_tutorial,
            "current_step": current_step,
            "next_step": next_step,
            "step_no": step_no,
        }

    @staticmethod
    def _match_fixed_tutorial_demo_answer(text: str) -> str:
        normalized = str(text or "").strip().replace("，", "").replace("。", "").replace(" ", "")
        asks_step1 = (
            "第一步要先干什么" in normalized
            or "第一步先干什么" in normalized
            or "第一步要干什么" in normalized
            or "第一步干什么" in normalized
            or "告诉我第一步" in normalized
            or "说下第一步" in normalized
        )
        mentions_brother = (
            "我现在开始组装你的机械臂兄弟了" in normalized
            or "我要组装你的机械臂兄弟了" in normalized
            or "我要组装你的机械臂兄弟" in normalized
            or "组装你的机械臂兄弟" in normalized
        )
        if mentions_brother and asks_step1:
            return (
                "根据组装教程第一步要先找出1轴电机安装法兰和减速机，"
                "减速机要求减速比50，需要用到两颗M4乘14毫米和两颗M4乘10毫米的螺丝，"
                "你先完成第一步我再告诉你下一步操作。"
            )
        return ""

    @staticmethod
    def _infer_assembly_step_one(text: str) -> Optional[int]:
        """未出现「第N步」但明确问组装类「第一步」时，推断为第1步。"""
        raw = str(text or "").strip().replace(" ", "")
        if "第一步" not in raw:
            return None
        if not any(k in raw for k in ("组装", "装配", "机械臂兄弟", "教程", "步骤")):
            return None
        return 1

    def _load_knowledge(self) -> Dict[str, Any]:
        if self._knowledge is not None:
            return self._knowledge
        try:
            with open(self.knowledge_path, "r", encoding="utf-8") as f:
                self._knowledge = json.load(f)
        except Exception:
            self._knowledge = {"persona": {}, "sections": []}
        return self._knowledge

    def _load_tutorial_knowledge(self) -> Dict[str, Any]:
        if self._tutorial_knowledge is not None:
            return self._tutorial_knowledge
        try:
            with open(self.tutorial_knowledge_path, "r", encoding="utf-8") as f:
                self._tutorial_knowledge = json.load(f)
        except Exception:
            self._tutorial_knowledge = {"tutorials": []}
        return self._tutorial_knowledge

    @staticmethod
    def _extract_step_number(text: str) -> Optional[int]:
        query = str(text or "").strip()
        if not query:
            return None
        match = re.search(r"第\s*([0-9]+)\s*步", query)
        if match:
            try:
                return int(match.group(1))
            except Exception:
                return None
        zh_match = re.search(r"第\s*([一二三四五六七八九十两]+)\s*步", query)
        if zh_match:
            return KnowledgeService._parse_simple_chinese_number(zh_match.group(1))
        return None

    @staticmethod
    def _parse_simple_chinese_number(text: str) -> Optional[int]:
        source = str(text or "").strip()
        if not source:
            return None
        mapping = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
        if source == "十":
            return 10
        if source.startswith("十"):
            tail = mapping.get(source[1:], 0)
            return 10 + tail
        if source.endswith("十"):
            head = mapping.get(source[0], 0)
            return head * 10
        if "十" in source:
            head, tail = source.split("十", 1)
            return mapping.get(head, 0) * 10 + mapping.get(tail, 0)
        return mapping.get(source)

    @staticmethod
    def _read_grasp_runtime() -> Dict[str, Any]:
        try:
            embodied_internal = horizon_gateway.get_embodied_internal_module()
            getter = getattr(embodied_internal, "_get_grasp_params", None)
            if callable(getter):
                return dict(getter() or {})
        except Exception:
            pass
        return {}
