# -*- coding: utf-8 -*-
"""
OpenAI Chat Completions 兼容 LLM 适配器。

适用于：OpenAI(ChatGPT)、Google Gemini（`base_url` 见官方 OpenAI 兼容说明）、Moonshot(Kimi)、
智谱 GLM、MiniMax 等。需在 aisdk_config.yaml 的对应 provider 下配置 base_url（无则回退 OpenAI 官方）。
"""

import json
import asyncio
import aiohttp
import requests
from typing import Dict, Any, Iterator, AsyncIterator

from ..base import BaseLLMProvider
from ...utils.helpers import merge_params


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """OpenAI /v1/chat/completions 兼容实现。"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        cfg = config if isinstance(config, dict) else {}
        raw_url = cfg.get("base_url")
        if not raw_url or not str(raw_url).strip():
            raw_url = "https://api.openai.com/v1"
        self.base_url = str(raw_url).strip().rstrip("/")
        token_param = str(cfg.get("completion_token_param") or "max_tokens").strip()
        self.completion_token_param = (
            token_param
            if token_param in {"max_tokens", "max_completion_tokens"}
            else "max_tokens"
        )
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _build_payload(self, model: str, prompt: str, stream: bool = False, **kwargs) -> Dict[str, Any]:
        default_params = {
            "temperature": 0.7,
            "max_tokens": 2000,
            "top_p": 0.8,
        }
        params = merge_params(default_params, kwargs)
        messages = []

        if "system_prompt" in params:
            messages.append({"role": "system", "content": params.pop("system_prompt")})

        if "history" in params:
            history = params.pop("history")
            if history and isinstance(history, list):
                for msg in history:
                    if isinstance(msg, dict) and "role" in msg and "content" in msg:
                        messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "temperature": params.get("temperature", 0.7),
            "top_p": params.get("top_p", 0.8),
        }
        payload[self.completion_token_param] = params.get("max_tokens", 2000)
        return payload

    def chat(self, model: str, prompt: str, **kwargs) -> str:
        try:
            payload = self._build_payload(model, prompt, stream=False, **kwargs)
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=120,
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            raise Exception(f"OpenAI兼容API调用失败: {str(e)}") from e

    async def chat_async(self, model: str, prompt: str, **kwargs) -> str:
        try:
            payload = self._build_payload(model, prompt, stream=False, **kwargs)
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=self.headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    response.raise_for_status()
                    result = await response.json()
                    return result["choices"][0]["message"]["content"]
        except Exception as e:
            raise Exception(f"OpenAI兼容API异步调用失败: {str(e)}") from e

    def chat_stream(self, model: str, prompt: str, **kwargs) -> Iterator[str]:
        try:
            payload = self._build_payload(model, prompt, stream=True, **kwargs)
            headers = {
                **self.headers,
                "Accept": "text/event-stream",
                "Cache-Control": "no-cache",
            }
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                stream=True,
                timeout=120,
            )
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            delta = chunk["choices"][0].get("delta", {})
                            if "content" in delta and delta["content"]:
                                yield delta["content"]
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            raise Exception(f"OpenAI兼容流式API调用失败: {str(e)}") from e

    async def chat_stream_async(self, model: str, prompt: str, **kwargs) -> AsyncIterator[str]:
        try:
            payload = self._build_payload(model, prompt, stream=True, **kwargs)
            headers = {
                **self.headers,
                "Accept": "text/event-stream",
                "Cache-Control": "no-cache",
            }
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        line = line.decode("utf-8").strip()
                        if line.startswith("data: "):
                            data = line[6:]
                            if data.strip() == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                if "choices" in chunk and len(chunk["choices"]) > 0:
                                    delta = chunk["choices"][0].get("delta", {})
                                    if "content" in delta and delta["content"]:
                                        yield delta["content"]
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            raise Exception(f"OpenAI兼容异步流式API调用失败: {str(e)}") from e

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        supported = {
            "temperature",
            "max_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "stream",
            "system_prompt",
            "history",
        }
        cleaned = {k: v for k, v in params.items() if k in supported}
        if "temperature" in cleaned:
            cleaned["temperature"] = max(0.0, min(2.0, float(cleaned["temperature"])))
        if "top_p" in cleaned:
            cleaned["top_p"] = max(0.0, min(1.0, float(cleaned["top_p"])))
        if "max_tokens" in cleaned:
            cleaned["max_tokens"] = max(1, min(128000, int(cleaned["max_tokens"])))
        return cleaned
