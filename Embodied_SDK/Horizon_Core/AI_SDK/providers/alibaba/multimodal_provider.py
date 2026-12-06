"""
阿里云多模态提供商
使用DashScope SDK实现多模态功能
支持通义千问VL模型的图像和视频理解
"""

import os
import time
import base64
import asyncio
import concurrent.futures
from typing import Dict, Any, List, Generator, AsyncGenerator, Union, Optional
from ..base import BaseMultiModalProvider

try:
    import dashscope
    from dashscope import MultiModalConversation
    DASHSCOPE_AVAILABLE = True
except ImportError:
    dashscope = None
    MultiModalConversation = None
    DASHSCOPE_AVAILABLE = False

try:
    from openai import OpenAI
    OPENAI_COMPAT_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_COMPAT_AVAILABLE = False


class AlibabaMultiModalProvider(BaseMultiModalProvider):
    """阿里云多模态提供商"""

    def _get_timeout_seconds(self, requested: Optional[float] = None) -> float:
        raw = requested
        if raw is None:
            # Web runner passes config/request.timeout explicitly. This 60s
            # fallback only covers direct SDK calls.
            raw = os.environ.get("HORIZON_VLM_TIMEOUT_SEC", "60")
        try:
            timeout_sec = float(raw)
        except Exception:
            timeout_sec = 60.0
        return max(5.0, min(timeout_sec, 120.0))

    def _should_use_openai_format(self, requested: Optional[bool]) -> bool:
        if requested is None:
            return bool(self.openai_client is not None)
        return bool(requested) and (self.openai_client is not None)
    
    def __init__(self, api_key: str, **kwargs):
        super().__init__(api_key, **kwargs)
        
        if not DASHSCOPE_AVAILABLE:
            raise ImportError("请安装 dashscope: pip install dashscope")
        
        # 设置API Key
        dashscope.api_key = api_key
        
        # OpenAI 兼容客户端可选；缺失时自动回退到 DashScope 原生接口。
        self.openai_client = None
        if OPENAI_COMPAT_AVAILABLE and OpenAI is not None:
            self.openai_client = OpenAI(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
            )
        
        # 默认参数
        self.default_model = kwargs.get('model', 'qwen3.7-plus')
        self.default_temperature = kwargs.get('temperature', 0.7)
        self.default_max_tokens = kwargs.get('max_tokens', 2048)
        
        # 支持的模型
        self.vl_models = [
            'qwen3.7-plus', 'qwen3.6-plus', 'qwen3.6-flash',
            'qwen3-vl-plus', 'qwen3-vl-flash',
            'qwen-vl-max', 'qwen-vl-max-latest', 'qwen-vl-max-2025-04-08',
            'qwen-vl-max-2025-04-02', 'qwen-vl-max-2025-01-25', 'qwen-vl-max-2024-12-30',
            'qwen-vl-max-2024-11-19', 'qwen-vl-max-2024-10-30', 'qwen-vl-max-2024-08-09',
            'qwen-vl-plus', 'qwen-vl-plus-latest', 'qwen-vl-plus-2025-05-07',
            'qwen-vl-plus-2025-01-25', 'qwen-vl-plus-2025-01-02', 'qwen-vl-plus-2024-08-09',
            'qwen-vl-plus-2023-12-01'
        ]
        
        # 支持的图像格式
        self.supported_image_formats = [
            '.bmp', '.dib', '.icns', '.ico', '.jfif', '.jpe', '.jpeg', '.jpg',
            '.j2c', '.j2k', '.jp2', '.jpc', '.jpf', '.jpx', '.apng', '.png',
            '.bw', '.rgb', '.rgba', '.sgi', '.tif', '.tiff', '.webp'
        ]
        
        # 支持的视频格式
        self.supported_video_formats = [
            '.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv'
        ]
    
    def _encode_image_to_base64(self, image_path: str) -> str:
        """将图像文件编码为Base64格式"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        except Exception as e:
            raise Exception(f"图像编码失败: {str(e)}")
    
    def _get_image_content_type(self, image_path: str) -> str:
        """根据文件扩展名获取Content Type"""
        ext = os.path.splitext(image_path)[1].lower()
        content_type_map = {
            '.bmp': 'image/bmp', '.dib': 'image/bmp', '.icns': 'image/icns',
            '.ico': 'image/x-icon', '.jfif': 'image/jpeg', '.jpe': 'image/jpeg',
            '.jpeg': 'image/jpeg', '.jpg': 'image/jpeg', '.j2c': 'image/jp2',
            '.j2k': 'image/jp2', '.jp2': 'image/jp2', '.jpc': 'image/jp2',
            '.jpf': 'image/jp2', '.jpx': 'image/jp2', '.apng': 'image/png',
            '.png': 'image/png', '.bw': 'image/sgi', '.rgb': 'image/sgi',
            '.rgba': 'image/sgi', '.sgi': 'image/sgi', '.tif': 'image/tiff',
            '.tiff': 'image/tiff', '.webp': 'image/webp'
        }
        return content_type_map.get(ext, 'image/jpeg')
    
    def _prepare_image_content(self, image_input: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """准备图像内容"""
        if isinstance(image_input, str):
            # 字符串输入，可能是URL或本地路径
            if image_input.startswith(('http://', 'https://')):
                # URL
                return {
                    "type": "image_url",
                    "image_url": {"url": image_input}
                }
            else:
                # 本地文件路径
                base64_image = self._encode_image_to_base64(image_input)
                content_type = self._get_image_content_type(image_input)
                return {
                    "type": "image_url",
                    "image_url": {"url": f"data:{content_type};base64,{base64_image}"}
                }
        elif isinstance(image_input, dict):
            # 字典输入，直接返回
            return image_input
        else:
            raise ValueError(f"不支持的图像输入类型: {type(image_input)}")
    
    def _prepare_video_content(self, video_input: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        """准备视频内容"""
        if isinstance(video_input, str):
            # 字符串输入，可能是URL或本地路径
            if video_input.startswith(('http://', 'https://')):
                # URL
                return {
                    "type": "video_url",
                    "video_url": {"url": video_input}
                }
            else:
                # 本地文件路径
                with open(video_input, "rb") as video_file:
                    base64_video = base64.b64encode(video_file.read()).decode("utf-8")
                return {
                    "type": "video_url",
                    "video_url": {"url": f"data:video/mp4;base64,{base64_video}"}
                }
        elif isinstance(video_input, dict):
            # 字典输入，直接返回
            return video_input
        else:
            raise ValueError(f"不支持的视频输入类型: {type(video_input)}")

    def _convert_messages_to_dashscope_format(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """将 OpenAI 兼容消息格式转换为 DashScope 原生多模态格式。"""
        converted_messages: List[Dict[str, Any]] = []
        for message in list(messages or []):
            role = str((message or {}).get("role", "user") or "user")
            content = (message or {}).get("content", "")

            if isinstance(content, str):
                converted_messages.append({
                    "role": role,
                    "content": content,
                })
                continue

            if not isinstance(content, list):
                converted_messages.append({
                    "role": role,
                    "content": str(content or ""),
                })
                continue

            converted_content: List[Dict[str, Any]] = []
            for item in content:
                if isinstance(item, str):
                    text = str(item or "").strip()
                    if text:
                        converted_content.append({"type": "text", "text": text})
                    continue

                if not isinstance(item, dict):
                    text = str(item or "").strip()
                    if text:
                        converted_content.append({"type": "text", "text": text})
                    continue

                item_type = str(item.get("type", "") or "").strip().lower()
                if item_type == "text":
                    text = str(item.get("text", "") or "").strip()
                    if text:
                        converted_content.append({"type": "text", "text": text})
                    continue

                if item_type == "image_url":
                    image_url = item.get("image_url", {})
                    if isinstance(image_url, dict):
                        image_value = str(image_url.get("url", "") or "").strip()
                    else:
                        image_value = str(image_url or "").strip()
                    if image_value:
                        converted_content.append({"type": "image", "image": image_value})
                    continue

                if item_type == "video_url":
                    video_url = item.get("video_url", {})
                    if isinstance(video_url, dict):
                        video_value = str(video_url.get("url", "") or "").strip()
                    else:
                        video_value = str(video_url or "").strip()
                    if video_value:
                        converted_content.append({"type": "video", "video": video_value})
                    continue

                if item_type in {"image", "video", "audio"}:
                    normalized_item = dict(item)
                    converted_content.append(normalized_item)
                    continue

                if "text" in item:
                    text = str(item.get("text", "") or "").strip()
                    if text:
                        converted_content.append({"type": "text", "text": text})

            converted_messages.append({
                "role": role,
                "content": converted_content if converted_content else "",
            })
        return converted_messages
    
    def chat_with_image(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """图像理解对话"""
        start_time = time.time()
        request_stage = "prepare_request"
        try:
            model = kwargs.get('model', self.default_model)
            temperature = kwargs.get('temperature', self.default_temperature)
            max_tokens = kwargs.get('max_tokens', self.default_max_tokens)
            response_format = kwargs.get('response_format')
            use_openai_format = self._should_use_openai_format(kwargs.get('use_openai_format', None))
            timeout_sec = self._get_timeout_seconds(kwargs.get('timeout', None))

            request_stage = "provider_request"
            if use_openai_format:
                # 使用OpenAI兼容格式
                request_options = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "timeout": timeout_sec,
                }
                if response_format:
                    request_options["response_format"] = response_format
                else:
                    request_options["max_tokens"] = max_tokens
                completion = self.openai_client.chat.completions.create(
                    **request_options,
                )
                
                response = {
                    'choices': [{
                        'message': {
                            'content': completion.choices[0].message.content,
                            'role': 'assistant'
                        },
                        'finish_reason': completion.choices[0].finish_reason
                    }],
                    'usage': {
                        'prompt_tokens': completion.usage.prompt_tokens,
                        'completion_tokens': completion.usage.completion_tokens,
                        'total_tokens': completion.usage.total_tokens
                    },
                    'model': model,
                    'request_id': completion.id
                }
            else:
                # DashScope SDK itself supports request_timeout. The caller runs
                # inside a disposable child process, so no non-cancellable helper
                # thread is needed here.
                native_messages = self._convert_messages_to_dashscope_format(messages)
                request_options = {
                    "api_key": self.api_key,
                    "model": model,
                    "messages": native_messages,
                    "temperature": temperature,
                    "request_timeout": timeout_sec,
                }
                if response_format:
                    request_options["response_format"] = response_format
                else:
                    request_options["max_tokens"] = max_tokens
                response = MultiModalConversation.call(
                    **request_options,
                )
                
                if response.status_code != 200:
                    response_message = str(getattr(response, 'message', '') or '')
                    response_timeout = (
                        int(response.status_code or 0) in {408, 504}
                        or "timeout" in response_message.lower()
                        or "timed out" in response_message.lower()
                        or "超时" in response_message
                    )
                    return {
                        'success': False,
                        'error': (
                            f'多模态确认超时（>{timeout_sec:.0f}s）'
                            if response_timeout
                            else f'API调用失败: {response_message}'
                        ),
                        'error_code': (
                            'multimodal_timeout'
                            if response_timeout
                            else 'provider_http_error'
                        ),
                        'status_code': response.status_code,
                        'request_id': getattr(response, 'request_id', ''),
                        'request_stage': 'provider_response',
                        'processing_time': time.time() - start_time,
                        'timeout_sec': timeout_sec,
                    }
                
                response = {
                    'choices': [{
                        'message': {
                            'content': response.output.choices[0].message.content[0]["text"],
                            'role': 'assistant'
                        },
                        'finish_reason': response.output.choices[0].finish_reason
                    }],
                    'usage': response.usage,
                    'model': model,
                    'request_id': response.request_id
                }
            
            processing_time = time.time() - start_time
            
            return {
                'success': True,
                'response': response,
                'model': model,
                'processing_time': processing_time,
                'request_stage': 'completed',
                'timeout_sec': timeout_sec,
            }
            
        except Exception as e:
            error_text = str(e)
            error_type = type(e).__name__
            is_timeout = (
                "timeout" in error_type.lower()
                or "timed out" in error_text.lower()
                or "超时" in error_text
            )
            return {
                'success': False,
                'error': (
                    f"多模态确认超时（>{self._get_timeout_seconds(kwargs.get('timeout', None)):.0f}s）"
                    if is_timeout
                    else f"多模态对话失败: {error_text}"
                ),
                'error_code': 'multimodal_timeout' if is_timeout else 'provider_exception',
                'exception_type': error_type,
                'request_id': str(getattr(e, 'request_id', '') or ''),
                'request_stage': request_stage,
                'processing_time': time.time() - start_time,
                'timeout_sec': self._get_timeout_seconds(kwargs.get('timeout', None)),
            }
    
    async def chat_with_image_async(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """异步图像理解对话"""
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(executor, self.chat_with_image, messages, **kwargs)
            return result
    
    def chat_with_image_stream(self, messages: List[Dict[str, Any]], **kwargs) -> Generator[Dict[str, Any], None, None]:
        """流式图像理解对话"""
        try:
            model = kwargs.get('model', self.default_model)
            temperature = kwargs.get('temperature', self.default_temperature)
            max_tokens = kwargs.get('max_tokens', self.default_max_tokens)
            use_openai_format = self._should_use_openai_format(kwargs.get('use_openai_format', None))
            timeout_sec = self._get_timeout_seconds(kwargs.get('timeout', None))

            if use_openai_format and self.openai_client is not None:
                completion = self.openai_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=True,
                    timeout=timeout_sec,
                )
                
                for chunk in completion:
                    if chunk.choices[0].delta.content is not None:
                        yield {
                            'choices': [{
                                'delta': {
                                    'content': chunk.choices[0].delta.content,
                                    'role': 'assistant'
                                },
                                'finish_reason': chunk.choices[0].finish_reason
                            }],
                            'model': model,
                            'id': chunk.id
                        }
                return

            # DashScope 原生接口当前走单块兜底，保证“当前画面问答”在缺少 openai 包时仍可返回结果。
            response = self.chat_with_image(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                use_openai_format=False,
                timeout=timeout_sec,
            )
            if not bool(response.get('success', False)):
                yield {
                    'success': False,
                    'error': str(response.get('error', '流式多模态对话失败') or '流式多模态对话失败')
                }
                return

            content = str(
                (((response.get('response') or {}).get('choices') or [{}])[0].get('message') or {}).get('content', '')
                or ''
            )
            if content:
                yield {
                    'choices': [{
                        'delta': {
                            'content': content,
                            'role': 'assistant'
                        },
                        'finish_reason': 'stop'
                    }],
                    'model': model,
                    'id': ((response.get('response') or {}).get('request_id') or '')
                }
                    
        except Exception as e:
            yield {
                'success': False,
                'error': f"流式多模态对话失败: {str(e)}"
            }
    
    async def chat_with_image_stream_async(self, messages: List[Dict[str, Any]], **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """异步流式图像理解对话"""
        # 在线程池中运行同步生成器
        loop = asyncio.get_running_loop()
        
        def sync_generator():
            return list(self.chat_with_image_stream(messages, **kwargs))
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = await loop.run_in_executor(None, sync_generator)
            
            for result in results:
                yield result
    
    def chat_with_video(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """视频理解对话"""
        try:
            model = kwargs.get('model', self.default_model)
            temperature = kwargs.get('temperature', self.default_temperature)
            max_tokens = kwargs.get('max_tokens', self.default_max_tokens)
            fps = kwargs.get('fps', 0.5)  # 抽帧频率
            use_openai_format = self._should_use_openai_format(kwargs.get('use_openai_format', None))
            
            start_time = time.time()
            
            if use_openai_format:
                # 使用OpenAI兼容格式
                completion = self.openai_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens
                )
                
                response = {
                    'choices': [{
                        'message': {
                            'content': completion.choices[0].message.content,
                            'role': 'assistant'
                        },
                        'finish_reason': completion.choices[0].finish_reason
                    }],
                    'usage': {
                        'prompt_tokens': completion.usage.prompt_tokens,
                        'completion_tokens': completion.usage.completion_tokens,
                        'total_tokens': completion.usage.total_tokens
                    },
                    'model': model,
                    'request_id': completion.id
                }
            else:
                # 使用DashScope原生格式，支持fps参数
                native_messages = self._convert_messages_to_dashscope_format(messages)
                response = MultiModalConversation.call(
                    api_key=self.api_key,
                    model=model,
                    messages=native_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    fps=fps
                )
                
                if response.status_code != 200:
                    return {
                        'success': False,
                        'error': f'API调用失败: {response.message}',
                        'status_code': response.status_code
                    }
                
                response = {
                    'choices': [{
                        'message': {
                            'content': response.output.choices[0].message.content[0]["text"],
                            'role': 'assistant'
                        },
                        'finish_reason': response.output.choices[0].finish_reason
                    }],
                    'usage': response.usage,
                    'model': model,
                    'request_id': response.request_id
                }
            
            processing_time = time.time() - start_time
            
            return {
                'success': True,
                'response': response,
                'model': model,
                'processing_time': processing_time,
                'fps': fps
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"视频理解对话失败: {str(e)}"
            }
    
    async def chat_with_video_async(self, messages: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        """异步视频理解对话"""
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(executor, self.chat_with_video, messages, **kwargs)
            return result
    
    def analyze_image(self, image_path: str, prompt: str, **kwargs) -> Dict[str, Any]:
        """分析单张图像"""
        try:
            # 准备消息
            image_content = self._prepare_image_content(image_path)
            
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."}]
                },
                {
                    "role": "user",
                    "content": [
                        image_content,
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            return self.chat_with_image(messages, **kwargs)
            
        except Exception as e:
            return {
                'success': False,
                'error': f"图像分析失败: {str(e)}"
            }
    
    def analyze_multiple_images(self, image_paths: List[str], prompt: str, **kwargs) -> Dict[str, Any]:
        """分析多张图像"""
        try:
            # 准备图像内容
            content = []
            for image_path in image_paths:
                content.append(self._prepare_image_content(image_path))
            
            # 添加文本提示
            content.append({"type": "text", "text": prompt})
            
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."}]
                },
                {
                    "role": "user",
                    "content": content
                }
            ]
            
            return self.chat_with_image(messages, **kwargs)
            
        except Exception as e:
            return {
                'success': False,
                'error': f"多图像分析失败: {str(e)}"
            }
    
    def analyze_video(self, video_path: str, prompt: str, **kwargs) -> Dict[str, Any]:
        """分析视频"""
        try:
            # 准备消息
            video_content = self._prepare_video_content(video_path)
            
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant."}]
                },
                {
                    "role": "user",
                    "content": [
                        video_content,
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            return self.chat_with_video(messages, **kwargs)
            
        except Exception as e:
            return {
                'success': False,
                'error': f"视频分析失败: {str(e)}"
            }
