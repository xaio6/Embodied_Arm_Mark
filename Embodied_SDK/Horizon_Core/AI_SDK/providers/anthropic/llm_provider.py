# -*- coding: utf-8 -*-
"""Anthropic Claude Messages API 适配器。"""

import json
import asyncio
import aiohttp
import requests
from typing import Dict, Any, Iterator, AsyncIterator, List, Optional

from ..base import BaseLLMProvider
from ...utils.helpers import merge_params


class AnthropicLLMProvider(BaseLLMProvider):
    """Claude /v1/messages 非流式与流式。"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        cfg = config if isinstance(config, dict) else {}
        raw = cfg.get("base_url")
        if not raw or not str(raw).strip():
            raw = "https://api.anthropic.com"
        self.base_url = str(raw).strip().rstrip("/")
        self.api_version = str(cfg.get("anthropic_version") or "2023-06-01")
        self.headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.api_version,
            "Content-Type": "application/json",
        }

    def _build_body(self, model: str, prompt: str, stream: bool, **kwargs) -> Dict[str, Any]:
        default_params = {"temperature": 0.7, "max_tokens": 4096, "top_p": 0.9}
        params = merge_params(default_params, kwargs)
        system_text: Optional[str] = None
        msg_list: List[Dict[str, str]] = []

        if "system_prompt" in params:
            system_text = str(params.pop("system_prompt") or "").strip() or None

        if "history" in params:
            history = params.pop("history")
            if history and isinstance(history, list):
                for msg in history:
                    if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
                        continue
                    role = msg["role"]
                    if role == "system":
                        if system_text is None:
                            system_text = str(msg["content"] or "")
                        continue
                    if role in ("user", "assistant"):
                        msg_list.append({"role": role, "content": str(msg["content"] or "")})

        msg_list.append({"role": "user", "content": prompt})

        body: Dict[str, Any] = {
            "model": model,
            "max_tokens": int(params.get("max_tokens", 4096)),
            "messages": msg_list,
            "stream": stream,
        }
        if system_text:
            body["system"] = system_text
        if "temperature" in params:
            body["temperature"] = float(params["temperature"])
        if "top_p" in params:
            body["top_p"] = float(params["top_p"])
        return body

    @staticmethod
    def _text_from_response(data: Dict[str, Any]) -> str:
        parts = []
        for block in data.get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "") or ""))
        return "".join(parts)

    def chat(self, model: str, prompt: str, **kwargs) -> str:
        try:
            body = self._build_body(model, prompt, stream=False, **kwargs)
            response = requests.post(
                f"{self.base_url}/v1/messages",
                headers=self.headers,
                json=body,
                timeout=120,
            )
            response.raise_for_status()
            return self._text_from_response(response.json())
        except Exception as e:
            raise Exception(f"Anthropic API调用失败: {str(e)}") from e

    async def chat_async(self, model: str, prompt: str, **kwargs) -> str:
        try:
            body = self._build_body(model, prompt, stream=False, **kwargs)
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/v1/messages",
                    headers=self.headers,
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    response.raise_for_status()
                    data = await response.json()
                    return self._text_from_response(data)
        except Exception as e:
            raise Exception(f"Anthropic API异步调用失败: {str(e)}") from e

    def chat_stream(self, model: str, prompt: str, **kwargs) -> Iterator[str]:
        try:
            body = self._build_body(model, prompt, stream=True, **kwargs)
            headers = {**self.headers, "Accept": "text/event-stream"}
            response = requests.post(
                f"{self.base_url}/v1/messages",
                headers=headers,
                json=body,
                stream=True,
                timeout=120,
            )
            response.raise_for_status()
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8")
                if line.startswith("data: "):
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    try:
                        evt = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("type") == "content_block_delta":
                        delta = evt.get("delta") or {}
                        if delta.get("type") == "text_delta" and delta.get("text"):
                            yield str(delta["text"])
        except Exception as e:
            raise Exception(f"Anthropic流式API调用失败: {str(e)}") from e

    async def chat_stream_async(self, model: str, prompt: str, **kwargs) -> AsyncIterator[str]:
        try:
            body = self._build_body(model, prompt, stream=True, **kwargs)
            headers = {**self.headers, "Accept": "text/event-stream"}
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/v1/messages",
                    headers=headers,
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=120),
                ) as response:
                    response.raise_for_status()
                    text_buf = ""
                    while True:
                        chunk = await response.content.read(2048)
                        if not chunk:
                            break
                        text_buf += chunk.decode("utf-8", errors="ignore")
                        while "\n" in text_buf:
                            line, text_buf = text_buf.split("\n", 1)
                            line_s = line.strip()
                            if line_s.startswith("data: "):
                                raw = line_s[6:].strip()
                                if raw == "[DONE]":
                                    return
                                try:
                                    evt = json.loads(raw)
                                except json.JSONDecodeError:
                                    continue
                                if evt.get("type") == "content_block_delta":
                                    delta = evt.get("delta") or {}
                                    if delta.get("type") == "text_delta" and delta.get("text"):
                                        yield str(delta["text"])
        except Exception as e:
            raise Exception(f"Anthropic异步流式API调用失败: {str(e)}") from e

    def validate_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        supported = {"temperature", "max_tokens", "top_p", "stream", "system_prompt", "history"}
        cleaned = {k: v for k, v in params.items() if k in supported}
        if "temperature" in cleaned:
            cleaned["temperature"] = max(0.0, min(1.0, float(cleaned["temperature"])))
        if "top_p" in cleaned:
            cleaned["top_p"] = max(0.0, min(1.0, float(cleaned["top_p"])))
        if "max_tokens" in cleaned:
            cleaned["max_tokens"] = max(1, min(200000, int(cleaned["max_tokens"])))
        return cleaned
