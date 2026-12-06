# -*- coding: utf-8 -*-
"""
口语里的物体指称归一：剥离前缀指代、尾部礼貌/交付类短语与复合句左半段，
避免「递给我」被当成以「给我」结尾而留下孤立的「递」字。

后缀表必须按长度降序匹配（长词优先），与业界槽位填充里「最长匹配切分」一致。
"""

from __future__ import annotations

import re
# 复合指令：保留左侧物体片段，右侧多为动作链
_COMPOUND_TOKENS: tuple[str, ...] = (
    "然后",
    "接着",
    "随后",
    "之后",
    "并且",
    "以及",
    "再",
)

# 前缀：源文件中条目合并后按长度降序，保证「帮我找到」先于「帮我」
_RAW_PREFIXES: tuple[str, ...] = (
    "您刚才抓到的",
    "你刚才抓到的",
    "刚才抓到的",
    "刚才那个",
    "刚才那只",
    "刚才那块",
    "刚才那瓶",
    "刚才那张",
    "之前那个",
    "之前那只",
    "之前那块",
    "之前那瓶",
    "之前那张",
    "你帮我找一下",
    "你帮我找找",
    "你帮我找到",
    "你帮我找",
    "帮我找到",
    "你还记得",
    "还记得",
    "记得",
    "找到",
    "请问",
    "帮我",
    "看看",
    "看下",
    "找一下",
    "找找",
    "我的",
    "那个",
    "这个",
    "那只",
    "那块",
    "那瓶",
    "那张",
    "这只",
    "这块",
    "这瓶",
    "这张",
    "那",
    "这",
    "一下下",
    "一下",
)

# 尾部：交付/礼貌/确认类；必须长优先（如「递给我」先于「给我」）
_RAW_SUFFIXES: tuple[str, ...] = (
    "可不可以",
    "好不好",
    "行不行",
    "可以吗",
    "好吗",
    "递给我",
    "递过来",
    "拿给我",
    "交给我",
    "带给我",
    "送给我",
    "取给我",
    "帮我递一下",
    "帮我拿一下",
    "帮我拿",
    "帮我递",
    "拿过来",
    "送过来",
    "拿一下",
    "给我吧",
    "给我",
    "给您",
    "给你",
    "确认一下",
    "看一下",
    "看看",
    "的位置",
    "位置",
    "一下下",
    "一下",
    "呢",
    "呀",
    "啊",
    "吗",
    "吧",
    "么",
    "嘛",
    "哦",
)

_PREFIXES_SORTED: tuple[str, ...] = tuple(sorted(set(_RAW_PREFIXES), key=len, reverse=True))
_SUFFIXES_SORTED: tuple[str, ...] = tuple(sorted(set(_RAW_SUFFIXES), key=len, reverse=True))

_COLOR_DE_PATTERN = re.compile(
    r"(深绿色|浅绿色|绿色|深红色|浅红色|红色|深蓝色|浅蓝色|蓝色|"
    r"深黄色|浅黄色|黄色|白色|黑色|紫色|橙色|粉色|灰色|金色|银色|青色|褐色|咖啡色)的"
)


def normalize_object_reference_for_memory_query(
    text: str,
    *,
    apply_color_departicle: bool = True,
) -> str:
    """
    将用户话里的物体指称收敛为稳定检索词；返回可能为空字符串。
    """
    candidate = str(text or "").strip()
    if not candidate:
        return ""

    changed = True
    while candidate and changed:
        changed = False

        for token in _COMPOUND_TOKENS:
            idx = candidate.find(token)
            if idx > 0:
                candidate = candidate[:idx].strip()
                changed = True
                break
        if changed:
            continue

        for prefix in _PREFIXES_SORTED:
            if candidate.startswith(prefix):
                candidate = candidate[len(prefix) :].strip()
                changed = True
                break
        if changed:
            continue

        for suffix in _SUFFIXES_SORTED:
            if candidate.endswith(suffix):
                candidate = candidate[: -len(suffix)].strip()
                changed = True
                break

    if candidate.startswith("到") and len(candidate) > 1:
        candidate = candidate[1:].strip()

    if apply_color_departicle:
        candidate = _COLOR_DE_PATTERN.sub(r"\1", candidate)

    return candidate.strip(" ,，。?？")


def normalize_object_reference_optional(
    text: str, *, apply_color_departicle: bool = True
) -> str | None:
    """与 normalize_object_reference_for_memory_query 相同，但空串转为 None。"""
    s = normalize_object_reference_for_memory_query(text, apply_color_departicle=apply_color_departicle)
    return s or None
