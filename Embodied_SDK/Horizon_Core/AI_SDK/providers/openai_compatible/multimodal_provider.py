# -*- coding: utf-8 -*-
"""OpenAI Chat Completions 兼容多模态（图像）适配器。"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import mimetypes
import os
import time
from typing import Any, AsyncGenerator, Dict, Generator, List

import requests

from ..base import BaseMultiModalProvider

try:
    from openai import OpenAI

    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_SDK_AVAILABLE = False


class OpenAICompatibleMultiModalProvider(BaseMultiModalProvider):
    """通过 /v1/chat/completions 发送图文消息，适用于 MiMo、Kimi、OpenAI 等兼容端点。"""

    def __init__(self, api_key: str, **kwargs):
        super().__init__(api_key, **kwargs)
        cfg = kwargs if isinstance(kwargs, dict) else {}
        raw_url = cfg.get("base_url") or "https://api.openai.com/v1"
        self.base_url = str(raw_url).strip().rstrip("/")
        self.default_model = str(cfg.get("model") or "gpt-4o-mini")
        self.default_temperature = float(cfg.get("temperature", 0.7))
        self.default_max_tokens = int(cfg.get("max_tokens", 2048))
        token_param = str(cfg.get("completion_token_param") or "max_tokens").strip()
        self.completion_token_param = (
            token_param
            if token_param in {"max_tokens", "max_completion_tokens"}
            else "max_tokens"
        )
        self.openai_client = None
        if OPENAI_SDK_AVAILABLE and OpenAI is not None:
            self.openai_client = OpenAI(api_key=api_key, base_url=self.base_url)
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _encode_image_to_data_url(image_path: str) -> str:
        mime, _ = mimetypes.guess_type(image_path)
        mime = mime or "image/jpeg"
        with open(image_path, "rb") as fh:
            encoded = base64.b64encode(fh.read()).decode("utf-8")
        return f"data:{mime};base64,{encoded}"

    @staticmethod
    def _timeout_seconds(requested: Any = None) -> float:
        try:
            value = float(requested if requested is not None else os.environ.get("HORIZON_VLM_TIMEOUT_SEC", "90"))
        except Exception:
            value = 90.0
        return max(5.0, min(value, 180.0))

    def _build_openai_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        converted: List[Dict[str, Any]] = []
        for item in messages or []:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user")
            content = item.get("content")
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
                continue
            if not isinstance(content, list):
                converted.append({"role": role, "content": str(content or "")})
                continue
            parts: List[Dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = str(block.get("type") or "").strip().lower()
                if block_type == "text":
                    text = str(block.get("text") or "").strip()
                    if text:
                        parts.append({"type": "text", "text": text})
                    continue
                if block_type == "image_url":
                    image_url = block.get("image_url")
                    if isinstance(image_url, dict) and image_url.get("url"):
                        parts.append({"type": "image_url", "image_url": {"url": str(image_url.get("url"))}})
                    continue
                if block_type == "image":
                    image_value = str(block.get("image") or block.get("url") or "").strip()
                    if image_value:
                        parts.append({"type": "image_url", "image_url": {"url": image_value}})
            converted.append({"role": role, "content": parts or ""})
        return converted

    def _chat_completion(self, *, model: str, messages: List[Dict[str, Any]], stream: bool, **kwargs) -> Any:
        temperature = float(kwargs.get("temperature", self.default_temperature))
        max_tokens = int(kwargs.get("max_tokens", self.default_max_tokens))
        timeout_sec = self._timeout_seconds(kwargs.get("timeout"))
        payload_messages = self._build_openai_messages(messages)
        response_format = kwargs.get("response_format")
        if self.openai_client is not None:
            request_options: Dict[str, Any] = {}
            if response_format:
                request_options["response_format"] = response_format
            else:
                request_options[self.completion_token_param] = max_tokens
            return self.openai_client.chat.completions.create(
                model=model,
                messages=payload_messages,
                temperature=temperature,
                stream=stream,
                timeout=timeout_sec,
                **request_options,
            )
        body = {
            "model": model,
            "messages": payload_messages,
            "temperature": temperature,
            "stream": stream,
        }
        if response_format:
            body["response_format"] = response_format
        else:
            body[self.completion_token_param] = max_tokens
        response = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json=body,
            timeout=timeout_sec,
            stream=stream,
        )
        response.raise_for_status()
        return response

    @staticmethod
    def _wrap_response(response: Dict[str, Any], *, model: str, processing_time: float) -> Dict[str, Any]:
        return {
            "success": True,
            "response": response,
            "model": model,
            "processing_time": processing_time,
        }

    def _llm_call_kwargs(self, kwargs: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
        call_kwargs = dict(kwargs or {})
        model = str(call_kwargs.pop("model", None) or self.default_model)
        return model, call_kwargs

    def chat_with_image(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        try:
            model, call_kwargs = self._llm_call_kwargs(kwargs)
            start = time.time()
            completion = self._chat_completion(model=model, messages=messages, stream=False, **call_kwargs)
            if hasattr(completion, "choices"):
                content = str(completion.choices[0].message.content or "")
                payload = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": getattr(completion.choices[0], "finish_reason", "stop"),
                        }
                    ],
                    "usage": {
                        "prompt_tokens": getattr(getattr(completion, "usage", None), "prompt_tokens", 0),
                        "completion_tokens": getattr(getattr(completion, "usage", None), "completion_tokens", 0),
                        "total_tokens": getattr(getattr(completion, "usage", None), "total_tokens", 0),
                    },
                    "model": model,
                    "request_id": getattr(completion, "id", ""),
                }
            else:
                payload = completion.json()
            return self._wrap_response(payload, model=model, processing_time=time.time() - start)
        except Exception as exc:
            return {"success": False, "error": f"OpenAI兼容多模态失败: {exc}"}

    async def chat_with_image_async(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            return await loop.run_in_executor(executor, lambda: self.chat_with_image(messages, **kwargs))

    def chat_with_image_stream(self, messages: List[Dict[str, Any]], **kwargs) -> Generator[Dict[str, Any], None, None]:
        model, call_kwargs = self._llm_call_kwargs(kwargs)
        try:
            completion = self._chat_completion(model=model, messages=messages, stream=True, **call_kwargs)
            for chunk in completion:
                if hasattr(chunk, "choices"):
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        yield {"choices": [{"delta": {"content": str(delta)}}]}
                else:
                    for line in chunk.iter_lines(decode_unicode=True):
                        if not line or not str(line).startswith("data:"):
                            continue
                        text = str(line)[5:].strip()
                        if text in ("", "[DONE]"):
                            continue
                        import json

                        payload = json.loads(text)
                        choices = payload.get("choices") or []
                        if choices:
                            delta = (choices[0].get("delta") or {}).get("content")
                            if delta:
                                yield {"choices": [{"delta": {"content": str(delta)}}]}
        except Exception as exc:
            yield {"success": False, "error": str(exc)}

    async def chat_with_image_stream_async(self, messages: List[Dict[str, Any]], **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        for item in self.chat_with_image_stream(messages, **kwargs):
            yield item

    def chat_with_video(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        return {"success": False, "error": "当前 OpenAI 兼容通道未实现视频多模态，请使用阿里通义或专用模型。"}

    async def chat_with_video_async(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        return self.chat_with_video(messages, **kwargs)

    def analyze_image(self, image_path: str, prompt: str, **kwargs) -> Dict[str, Any]:
        try:
            data_url = self._encode_image_to_data_url(image_path)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": str(prompt or "")},
                    ],
                }
            ]
            return self.chat_with_image(messages, **kwargs)
        except Exception as exc:
            return {"success": False, "error": f"图像分析失败: {exc}"}

    def analyze_multiple_images(self, image_paths: List[str], prompt: str, **kwargs) -> Dict[str, Any]:
        try:
            content: List[Dict[str, Any]] = []
            for image_path in image_paths or []:
                content.append({"type": "image_url", "image_url": {"url": self._encode_image_to_data_url(image_path)}})
            content.append({"type": "text", "text": str(prompt or "")})
            return self.chat_with_image([{"role": "user", "content": content}], **kwargs)
        except Exception as exc:
            return {"success": False, "error": f"多图像分析失败: {exc}"}

    def analyze_video(self, video_path: str, prompt: str, **kwargs) -> Dict[str, Any]:
        return {"success": False, "error": "当前 OpenAI 兼容通道未实现视频分析。"}
