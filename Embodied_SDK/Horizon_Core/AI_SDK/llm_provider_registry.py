# -*- coding: utf-8 -*-
"""
LLM 厂商扩展注册表（运行期）。

第三方可在进程内调用 register_llm_provider，需与 aisdk_config.yaml 中 providers.<id> 配置块配合使用。
"""

from __future__ import annotations

from typing import Any, List, Tuple, Type

_EXTRA: List[Tuple[str, Type[Any]]] = []


def register_llm_provider(provider_id: str, provider_class: Type[Any]) -> None:
    """
    注册自定义 LLM 适配器类（需实现与 Alibaba/DeepSeek 相同的 chat(model, prompt, **kwargs) 等接口）。

    Args:
        provider_id: 与配置文件 providers 下节点名一致，例如 \"my_vendor\"
        provider_class: 适配器类，构造签名为 (api_key: str, config: dict | None)
    """
    pid = str(provider_id or "").strip()
    if not pid:
        raise ValueError("provider_id 不能为空")
    _EXTRA.append((pid, provider_class))


def get_extra_llm_providers() -> List[Tuple[str, Type[Any]]]:
    return list(_EXTRA)
