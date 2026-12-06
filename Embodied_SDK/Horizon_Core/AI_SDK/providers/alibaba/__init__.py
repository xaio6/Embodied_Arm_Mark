"""
阿里云提供商模块
"""

from .llm_provider import AlibabaLLMProvider

__all__ = ['AlibabaLLMProvider', 'AlibabaASRProvider', 'AlibabaTTSProvider']


def __getattr__(name):
    """按服务类型加载可选语音依赖，避免纯 LLM 调用强制依赖 pyaudio。"""
    if name == 'AlibabaASRProvider':
        from .asr_provider import AlibabaASRProvider

        return AlibabaASRProvider
    if name == 'AlibabaTTSProvider':
        from .tts_provider import AlibabaTTSProvider

        return AlibabaTTSProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
