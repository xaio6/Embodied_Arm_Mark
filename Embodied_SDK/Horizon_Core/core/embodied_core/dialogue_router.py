#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
具身交流输入路由器。

将用户输入粗分为：
- memory_query
- project_qa
- conversation
- task_instruction
- mixed_intent
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from .object_reference_normalize import normalize_object_reference_optional


class DialogueRouter:
    """轻量输入分类器，优先保证保守分流而不是过度智能。"""

    CAPABILITY_INTRO_KEYWORDS = (
        "你是谁", "你叫什么", "介绍一下你自己", "介绍下你自己", "自我介绍",
        "你能做什么", "你能干什么", "你会什么", "你会干什么", "你可以做什么",
        "你能帮我做什么", "你可以帮我做什么", "能帮我做什么", "支持什么",
        "有什么功能", "你有什么功能", "有哪些功能", "有什么本事",
    )

    MEMORY_PATTERNS = (
        # 「你有看到/看见 X 在哪吗」：须吃掉口语前缀，否则目标会变成「你有看到白色电风扇」
        r"(?:你|您)(?:有)?(?:看到|看见)(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
        # 「你帮我找一下X在哪」：可选前缀必须吃掉「你…找一下」，否则 group 会含整段口语而无法检索记忆库
        # 须含「找到」整词，否则「帮我找到X在哪」会只匹配到第一个「找」，目标变成「到X」
        r"(?:你|您)?(?:请)?(?:帮我)?(?:找一下|找找|找到|找)(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
        # 句尾「在哪」后常带 吗/呢/呀；否则「…在哪吗」整句无法命中，会误走 project_qa（含「机械臂」）再命中 identity 固定话术
        r"(?:请问|帮我看看|帮我找一下|帮我找找|告诉我)?(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
        r"(?:请告诉我|告诉我|我想知道)?(.+?)的位置\s*[吗呢呀]?\s*$",
        r"where is (.+)$",
        r"where's (.+)$",
    )

    # 句末无「在哪」的纯找物：走记忆复看/多模态确认，禁止落 task_instruction→v_r_o 抓取逼近链
    MEMORY_FIND_TAIL_PATTERNS = (
        r"(?:你|您)?(?:请)?(?:帮我)(?:找一下|找找|找到)(.+)\s*$",
        r"^找一下(.+)\s*$",
        r"^找找(.+)\s*$",
    )

    TASK_KEYWORDS = (
        "抓取", "抓住", "抓一下", "拿起", "拿一下", "夹取", "拾取", "捡起",
        "找到", "找一下", "找找", "帮我找", "看一下", "看下", "确认一下", "确认",
        "移动", "转到", "转向", "回到", "执行", "去到", "放到", "放进", "放在",
        "置于", "搁在", "放下", "放回", "放回桌上", "放回桌子", "取回", "还到", "松开", "卸下", "旁边", "边上", "左侧", "右侧", "左边", "右边", "抬起",
        "递给我", "交给我", "拿给我", "给我",
        "打开夹爪", "闭合夹爪", "张开夹爪",
    )

    # 含此类动词时视为「必须走任务/动作链」，不因「刚才/为什么」等解释词拐进混合对话或纯 execution_feedback
    STRONG_MANIPULATION_VERBS = (
        "放在", "放到", "放进", "置于", "搁在", "放下", "放回", "取回", "还到", "松开", "卸下",
        "拿起", "抓取", "抓住", "夹取", "拾取", "捡起", "抓到", "移到", "移动到", "挪到", "递给我", "交给我", "拿给我", "给我",
        "打开夹爪", "闭合夹爪", "张开夹爪",
    )

    PROJECT_KEYWORDS = (
        "项目", "sdk", "openclaw", "mark", "马克", "世界模型", "记忆系统", "主动感知",
        "深度抓取", "真实深度", "固定抓取", "orbbec", "模型", "apikey", "api key",
        "支持什么", "能做什么", "怎么用", "开源", "接口", "架构", "能力边界",
    )

    CONVERSATION_KEYWORDS = (
        "你好", "嗨", "hello", "hi", "介绍一下你自己", "你是谁", "你叫什么",
        "最近怎么样", "讲个笑话", "谢谢", "再见", "你在干嘛", "你好吗",
        "打个招呼", "打招呼", "问个好", "问好", "招呼一下", "说声你好",
    )

    ACTIVE_PERCEPTION_STATUS_KEYWORDS = (
        "最近有变化", "刚才有变化", "刚刚有变化", "最近看到", "刚才看到", "刚刚看到",
        "之前看到", "之前看到的", "你之前看到", "您之前看到",
        "扫描到了什么", "发现了什么", "最近状态", "桌上有什么变化",
    )

    CURRENT_CAMERA_QUERY_KEYWORDS = (
        "你看到了什么", "你看见了什么", "你面前有什么", "面前有什么",
        "当前画面", "现在画面", "看看前面", "看一下前面", "描述一下画面",
        "描述画面", "看看桌上", "看下桌上", "现在桌上有什么",
        "看一下你面前的环境", "看下你面前的环境", "看一下前面的环境", "看下前面的环境",
        "看一下当前画面", "看下当前画面", "看一下你面前有什么", "看下你面前有什么",
        "识别一下你现在看到的画面有什么东西", "识别一下当前画面", "识别当前画面",
        "识别一下你面前有什么", "识别一下你面前的东西", "识别一下现在看到的画面",
        "识别一下你现在看到的东西", "识别一下现在画面", "识别你面前有什么",
    )

    WEATHER_QUERY_KEYWORDS = (
        "天气", "今天天气", "天气怎么样", "天气如何", "外面天气", "窗外天气",
        "看看天气", "看下天气", "看一下天气",
    )

    TUTORIAL_QUERY_KEYWORDS = (
        "组装到第", "装配到第", "第几步", "下一步", "后面的步骤", "教程",
        "装配步骤", "组装步骤", "这一步要做什么",
        "第一步要先干什么", "第一步先干什么", "开始组装你的机械臂兄弟",
    )

    SHORT_CONVERSATION_PHRASES = (
        "你好", "您好", "嗨", "hi", "hello", "哈喽",
        "早上好", "中午好", "下午好", "晚上好",
        "谢谢", "谢谢你", "多谢", "再见", "拜拜",
        "你是谁", "你叫什么", "在吗", "在不在", "听得到吗",
        "好的", "好呀", "好啊", "嗯", "嗯嗯", "行", "可以",
    )

    EXPLANATION_KEYWORDS = (
        "为什么", "怎么回事", "刚才", "刚刚", "后来呢", "为什么没", "你怎么没",
    )

    # 机械臂/运动学类知识问答（无抓取/移动等任务动词时不应走 task_instruction → t_s_a 动作队列）
    ARM_KNOWLEDGE_KEYWORDS = (
        "六轴", "6轴", "关节", "自由度", "电机", "减速", "笛卡尔", "运动学",
        "正解", "逆解", "末端", "法兰", "坐标系", "机械臂", "示教", "插补",
    )

    def route(
        self,
        instruction: str,
        *,
        has_recent_execution: bool = False,
        has_recent_memory: bool = False,
        has_recent_perception: bool = False,
    ) -> Dict[str, Any]:
        text = str(instruction or "").strip()
        normalized = text.replace("？", "?").replace("。", "").replace("，", ",").strip()
        lowered = normalized.lower()
        if not normalized:
            return {
                "route_type": "conversation",
                "reason": "empty_input",
                "confidence": 0.4,
            }

        if self._contains_keywords(lowered, self.CAPABILITY_INTRO_KEYWORDS):
            return {
                "route_type": "conversation",
                "reason": "capability_intro_query",
                "confidence": 0.96,
            }

        if self._contains_keywords(normalized, self.WEATHER_QUERY_KEYWORDS):
            return {
                "route_type": "weather_query",
                "reason": "weather_keywords",
                "confidence": 0.95,
            }

        if self._contains_keywords(normalized, self.TUTORIAL_QUERY_KEYWORDS):
            return {
                "route_type": "tutorial_query",
                "reason": "tutorial_keywords",
                "confidence": 0.93,
            }

        memory_target = self._extract_memory_query_target(normalized, lowered)
        if memory_target:
            return {
                "route_type": "memory_query",
                "reason": "memory_query_pattern",
                "confidence": 0.95,
                "target_object": memory_target,
            }

        # 「整理/总结 + 之前看到…」是记忆/感知复述，不是视觉抓取任务；勿落入 fallback_to_task → v_r_o
        if self._looks_like_perception_memory_summary(normalized, lowered):
            return {
                "route_type": "conversation",
                "reason": "perception_memory_summary",
                "confidence": 0.92,
            }

        has_task = self._contains_keywords(normalized, self.TASK_KEYWORDS)
        has_project = self._contains_keywords(lowered, self.PROJECT_KEYWORDS)
        has_conversation = self._contains_keywords(lowered, self.CONVERSATION_KEYWORDS)
        has_explanation = self._contains_keywords(normalized, self.EXPLANATION_KEYWORDS)
        has_perception_status = self._contains_keywords(normalized, self.ACTIVE_PERCEPTION_STATUS_KEYWORDS)
        has_current_camera_query = self._contains_keywords(normalized, self.CURRENT_CAMERA_QUERY_KEYWORDS)

        if has_task and (has_project or has_explanation or has_conversation):
            if not self._contains_keywords(normalized, self.STRONG_MANIPULATION_VERBS):
                return {
                    "route_type": "mixed_intent",
                    "reason": "task_plus_project_or_explanation",
                    "confidence": 0.78,
                }

        if has_perception_status and has_recent_perception:
            return {
                "route_type": "execution_feedback",
                "reason": "active_perception_recent_status",
                "confidence": 0.84,
            }

        if has_current_camera_query:
            return {
                "route_type": "current_camera_query",
                "reason": "current_camera_visual_query",
                "confidence": 0.96,
            }

        if has_perception_status:
            return {
                "route_type": "conversation",
                "reason": "active_perception_status_question",
                "confidence": 0.76,
            }

        if has_explanation and (has_recent_execution or has_recent_memory):
            if not self._contains_keywords(normalized, self.STRONG_MANIPULATION_VERBS):
                return {
                    "route_type": "execution_feedback",
                    "reason": "explanation_with_recent_context",
                    "confidence": 0.86,
                }

        if has_task:
            return {
                "route_type": "task_instruction",
                "reason": "task_keywords",
                "confidence": 0.88,
            }

        if has_project:
            return {
                "route_type": "project_qa",
                "reason": "project_keywords",
                "confidence": 0.82,
            }

        # 无明显任务动词，但像机械臂/运动学知识问答 → project_qa（文档 13.6：项目知识注入 + 交流链，非任务链）
        if not has_task and self._looks_like_arm_knowledge_qa(normalized, lowered):
            return {
                "route_type": "project_qa",
                "reason": "arm_hardware_knowledge_qa",
                "confidence": 0.83,
            }

        if not has_task and self._looks_like_general_question_without_task(normalized):
            return {
                "route_type": "conversation",
                "reason": "question_like_without_task_verbs",
                "confidence": 0.71,
            }

        if has_conversation or has_explanation or normalized.endswith("?") or normalized.endswith("？"):
            return {
                "route_type": "conversation",
                "reason": "conversation_keywords_or_question",
                "confidence": 0.72,
            }

        if self._looks_like_short_conversation(normalized, lowered):
            return {
                "route_type": "conversation",
                "reason": "short_conversation_phrase",
                "confidence": 0.68,
            }

        return {
            "route_type": "task_instruction",
            "reason": "fallback_to_task",
            "confidence": 0.55,
        }

    @staticmethod
    def _looks_like_perception_memory_summary(normalized: str, lowered: str) -> bool:
        """用户要整理/总结「你之前看到的」，非「去找/去抓」。"""
        text = str(normalized or "").strip()
        low = str(lowered or "").strip()
        if not text:
            return False
        summary_verbs = (
            "整理",
            "归纳",
            "汇总",
            "总结",
            "梳理",
            "罗列",
            "列一下",
            "说一下",
            "讲讲",
            "描述一下",
            "回顾",
        )
        if not any(v in text for v in summary_verbs):
            return False
        perception_hints = (
            "之前看到",
            "刚才看到",
            "刚刚看到",
            "看到过",
            "看到的",
            "你看到的",
            "您看到的",
            "看到了什么",
            "看见了什么",
            "看到什么",
            "看见什么",
            "看到啥",
            "观察到",
            "注意到",
            "扫描",
            "发现",
            "主动感知",
            "世界模型",
            "记忆里",
            "记得的",
        )
        if not any(h in text for h in perception_hints):
            # 「总结…你刚才看到了什么」里是「看到了」而非「看到的」
            if ("看到" in text or "看见" in text) and "没看到" not in text and "看不见" not in text:
                pass
            else:
                return False
        # 明确要求动手时仍走任务链
        if DialogueRouter._contains_keywords(
            text,
            (
                "抓取",
                "抓住",
                "拿起",
                "夹取",
                "拾取",
                "捡起",
                "找到",
                "找一下",
                "移到",
                "移动到",
                "放到",
                "放在",
                "卸放",
                "放回桌面",
            ),
        ):
            return False
        return True

    @staticmethod
    def _is_pure_find_memory_intent(normalized: str) -> bool:
        """含「找」但非抓取长链：无抓/拿/夹执行语义，且无「然后…抓」类接续。"""
        t = str(normalized or "").strip()
        if not t:
            return False
        if any(
            k in t
            for k in (
                "抓取",
                "抓住",
                "抓起来",
                "拿起",
                "拿一下",
                "拿起来",
                "夹取",
                "夹起来",
                "拾取",
                "捡起",
            )
        ):
            return False
        if re.search(
            r"(?:然后|接着|随后|之后)[^。,，]{0,48}?(?:抓|拿起|夹取|拾取|捡起|取起)",
            t,
        ):
            return False
        return True

    def _extract_memory_query_target(self, normalized: str, lowered: str) -> Optional[str]:
        for pattern in self.MEMORY_PATTERNS:
            match = re.search(pattern, lowered if "where" in pattern else normalized)
            if not match:
                continue
            candidate = self._normalize_target(match.group(1))
            if candidate:
                return candidate
        if self._is_pure_find_memory_intent(normalized):
            for pattern in self.MEMORY_FIND_TAIL_PATTERNS:
                match = re.search(pattern, normalized)
                if not match:
                    continue
                candidate = self._normalize_target(match.group(1))
                if candidate:
                    return candidate
        return None

    @staticmethod
    def _contains_keywords(text: str, keywords: tuple[str, ...]) -> bool:
        haystack = str(text or "").lower()
        return any(keyword.lower() in haystack for keyword in keywords)

    def _looks_like_short_conversation(self, normalized: str, lowered: str) -> bool:
        text = str(normalized or "").strip()
        text_lower = str(lowered or "").strip()
        if not text:
            return False
        if text_lower in {item.lower() for item in self.SHORT_CONVERSATION_PHRASES}:
            return True
        if len(text) <= 4 and re.fullmatch(r"[a-zA-Z\s!?？。,.，]+", text):
            return text_lower in {"hi", "hello", "hey", "ok", "okay"}
        if len(text) <= 6 and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9]+", text):
            compact = text_lower.replace(" ", "")
            return compact in {"你好", "您好", "嗨", "谢谢", "再见", "拜拜", "在吗", "好的", "可以"}
        return False

    @staticmethod
    def _normalize_target(text: str) -> Optional[str]:
        return normalize_object_reference_optional(text)

    def _looks_like_arm_knowledge_qa(self, normalized: str, lowered: str) -> bool:
        """机械臂/运动学类知识问句（文档 13.6：项目知识 / 硬件原理），无抓取/移动任务动词时不应走任务规划链。"""
        hay = str(normalized or "")
        low = str(lowered or "")
        if not self._contains_keywords(hay, self.ARM_KNOWLEDGE_KEYWORDS) and not self._contains_keywords(
            low, self.ARM_KNOWLEDGE_KEYWORDS
        ):
            return False
        # 含任务动词时仍走任务链（如「转到关节2」）
        if self._contains_keywords(hay, self.TASK_KEYWORDS):
            return False
        return True

    def _looks_like_general_question_without_task(self, normalized: str) -> bool:
        """无明确任务关键词时，像「…吗 / …呢 / 什么 / 怎么 / 如何」等一般疑问（文档：交流层优先）。"""
        text = str(normalized or "").strip()
        if len(text) < 4:
            return False
        if self._contains_keywords(text, self.TASK_KEYWORDS):
            return False
        if re.search(r"(什么|怎么|如何|为什么|哪个|哪些|多少|几个|能否|会不会|是不是|可不可以)", text):
            return True
        if text.endswith("吗") or text.endswith("么") or text.endswith("呢"):
            return True
        return False
