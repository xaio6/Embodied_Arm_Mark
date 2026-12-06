#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
提示词路由（中英可切换）

说明：
- 具身智能核心会从本模块 import prompt 相关函数；
- 本模块根据当前语言选择 `prompt_Chinese.py` 或 `prompt_English.py` 的实现；
- UI 可通过 `set_prompt_language()` 动态切换（并可写入 aisdk_config.yaml 作为默认值）。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

_PROMPT_LANG = "zh"  # "zh" | "en"


def _normalize_lang(lang: str) -> str:
    s = str(lang or "").strip().lower()
    if not s:
        return "zh"
    if s in ("zh", "cn", "zh-cn", "zh_cn", "chinese", "中文", "汉语", "普通话"):
        return "zh"
    if s in ("en", "en-us", "en_us", "english", "英文"):
        return "en"
    # 兜底：看是否包含关键字
    if "en" in s:
        return "en"
    return "zh"


def set_prompt_language(lang: str) -> None:
    """设置提示词语言（影响任务规划/语音对话/视觉描述等提示词）。"""
    global _PROMPT_LANG
    _PROMPT_LANG = _normalize_lang(lang)


def get_prompt_language() -> str:
    """返回当前提示词语言：'zh' 或 'en'。"""
    return _PROMPT_LANG


def _get_impl():
    if get_prompt_language() == "en":
        from . import prompt_English as impl
        return impl
    from . import prompt_Chinese as impl
    return impl


# -----------------------------------------------------------------------------
# 以下函数保持与历史 prompt.py 相同的对外接口（供核心模块调用）
# -----------------------------------------------------------------------------


def discover_embodied_functions() -> Dict[str, str]:
    return _get_impl().discover_embodied_functions()


def discover_preset_actions() -> Dict[str, Dict]:
    return _get_impl().discover_preset_actions()


def format_preset_actions(actions_info: Dict[str, Dict]) -> str:
    return _get_impl().format_preset_actions(actions_info)


def get_available_function_names() -> List[str]:
    return _get_impl().get_available_function_names()


def validate_function_exists(func_name: str) -> bool:
    return _get_impl().validate_function_exists(func_name)


def format_function_list(functions_info: Dict[str, str]) -> str:
    return _get_impl().format_function_list(functions_info)


def parse_function_info(file_path: str) -> Dict[str, str]:
    return _get_impl().parse_function_info(file_path)


def generate_task_planner_prompt(func_source=None) -> str:
    return _get_impl().generate_task_planner_prompt(func_source)


def generate_multimodal_vision_prompt(user_query: str = "") -> str:
    return _get_impl().generate_multimodal_vision_prompt(user_query=user_query)


def generate_voice_conversation_prompt(
    user_query: str = "",
    dialogue_payload: Optional[Dict[str, Any]] = None,
) -> str:
    return _get_impl().generate_voice_conversation_prompt(
        user_query=user_query,
        dialogue_payload=dialogue_payload,
    )


def generate_object_detection_prompt(target_object: str) -> str:
    return _get_impl().generate_object_detection_prompt(target_object=target_object)


def generate_empty_table_place_prompt() -> str:
    impl = _get_impl()
    func = getattr(impl, "generate_empty_table_place_prompt", None)
    if callable(func):
        return func()
    from . import prompt_English as fallback_impl
    return fallback_impl.generate_empty_table_place_prompt()


def generate_container_place_prompt(target_container: str) -> str:
    impl = _get_impl()
    func = getattr(impl, "generate_container_place_prompt", None)
    if callable(func):
        return func(target_container=target_container)
    from . import prompt_English as fallback_impl
    return fallback_impl.generate_object_detection_prompt(target_object=target_container)


def generate_relative_place_prompt(anchor_object: str, relation: str = "旁边") -> str:
    impl = _get_impl()
    func = getattr(impl, "generate_relative_place_prompt", None)
    if callable(func):
        return func(anchor_object=anchor_object, relation=relation)
    from . import prompt_English as fallback_impl
    return fallback_impl.generate_object_detection_prompt(target_object=anchor_object)

