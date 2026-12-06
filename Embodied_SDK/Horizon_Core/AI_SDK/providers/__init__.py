"""
提供商模块
"""

from .alibaba import AlibabaLLMProvider
from .alibaba.multimodal_provider import AlibabaMultiModalProvider
from .deepseek import DeepSeekLLMProvider
from .openai_compatible.llm_provider import OpenAICompatibleLLMProvider
from .openai_compatible.multimodal_provider import OpenAICompatibleMultiModalProvider
from .anthropic.llm_provider import AnthropicLLMProvider
from ..llm_provider_registry import get_extra_llm_providers


def _llm_provider_map():
    m = {
        "alibaba": AlibabaLLMProvider,
        "deepseek": DeepSeekLLMProvider,
        "openai": OpenAICompatibleLLMProvider,
        "xiaomi_mimo": OpenAICompatibleLLMProvider,
        "gemini": OpenAICompatibleLLMProvider,
        "minimax_cn": OpenAICompatibleLLMProvider,
        "minimax_global": OpenAICompatibleLLMProvider,
        "minimax": OpenAICompatibleLLMProvider,
        "moonshot": OpenAICompatibleLLMProvider,
        "zhipu": OpenAICompatibleLLMProvider,
        "baidu": OpenAICompatibleLLMProvider,
        "volcengine": OpenAICompatibleLLMProvider,
        "vision_custom": OpenAICompatibleLLMProvider,
        "anthropic": AnthropicLLMProvider,
    }
    for pid, cls in get_extra_llm_providers():
        m[pid] = cls
    return m


def get_provider(provider_name: str, provider_type: str = 'llm', **kwargs):
    """
    获取指定的提供商实例
    
    Args:
        provider_name: 提供商名称
        provider_type: 提供商类型 ('llm', 'asr', 'tts', 'multimodal')
        **kwargs: 提供商初始化参数
        
    Returns:
        提供商实例
        
    Raises:
        ValueError: 不支持的提供商
    """
    if provider_type == 'llm':
        providers = _llm_provider_map()
    elif provider_type == 'asr':
        from .alibaba import AlibabaASRProvider

        providers = {
            'alibaba': AlibabaASRProvider,
        }
    elif provider_type == 'tts':
        from .alibaba import AlibabaTTSProvider

        providers = {
            'alibaba': AlibabaTTSProvider,
        }
    elif provider_type == 'multimodal':
        providers = {'alibaba': AlibabaMultiModalProvider}
        for provider_id, adapter_cls in _llm_provider_map().items():
            if provider_id in {'alibaba', 'anthropic', 'deepseek'}:
                continue
            providers[provider_id] = OpenAICompatibleMultiModalProvider
    else:
        raise ValueError(f"不支持的提供商类型: {provider_type}")
    
    if provider_name not in providers:
        available_providers = list(providers.keys())
        raise ValueError(f"不支持的{provider_type.upper()}提供商: {provider_name}，可用提供商: {available_providers}")
    
    return providers[provider_name](**kwargs)


def __getattr__(name):
    """保留原公开导入方式，同时把 ASR/TTS 实现延迟到真正访问时。"""
    if name in {'AlibabaASRProvider', 'AlibabaTTSProvider'}:
        from . import alibaba

        return getattr(alibaba, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    'AlibabaLLMProvider',
    'AlibabaASRProvider',
    'AlibabaTTSProvider',
    'AlibabaMultiModalProvider',
    'DeepSeekLLMProvider',
    'OpenAICompatibleLLMProvider',
    'OpenAICompatibleMultiModalProvider',
    'AnthropicLLMProvider',
    'get_provider',
]
