"""
阿里云TTS提供商
使用DashScope SDK实现语音合成功能
支持CosyVoice和Sambert模型
"""

import os
import time
import asyncio
import threading
import concurrent.futures
import queue
import builtins
from typing import Dict, Any, Generator, AsyncGenerator, Optional
import pyaudio
from ..base import BaseTTSProvider

try:
    import dashscope
    from dashscope.audio.tts_v2 import AudioFormat as CosyVoiceAudioFormat
    from dashscope.audio.tts_v2 import SpeechSynthesizer as CosyVoiceSynthesizer
    from dashscope.audio.tts import SpeechSynthesizer as SambertSynthesizer, ResultCallback, SpeechSynthesisResult
    from dashscope.api_entities.dashscope_response import SpeechSynthesisResponse
    DASHSCOPE_AVAILABLE = True
except ImportError:
    DASHSCOPE_AVAILABLE = False


def _safe_print(*args, **kwargs) -> None:
    """安全输出日志，避免 GUI/音频线程里的 stdout 异常污染主流程。"""
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass


print = _safe_print


def _is_speaker_playback_error_text(error_text: Any) -> bool:
    text = str(error_text or "").strip().lower()
    if not text:
        return False
    keywords = (
        "winerror 1",
        "函数不正确",
        "speaker",
        "语音播放",
        "音频播放",
        "pyaudio",
        "portaudio",
        "invalid output device",
        "invalid device",
        "device unavailable",
        "unanticipated host error",
        "输出设备",
    )
    return any(token in text for token in keywords)

def _iter_output_device_indices(player: pyaudio.PyAudio):
    """优先返回系统默认输出设备，再返回其他可用输出设备。"""
    ordered = []
    try:
        default_info = player.get_default_output_device_info()
        default_index = int(default_info.get("index"))
        ordered.append(default_index)
    except Exception:
        pass

    try:
        for idx in range(player.get_device_count()):
            try:
                info = player.get_device_info_by_index(idx)
            except Exception:
                continue
            if int(info.get("maxOutputChannels", 0) or 0) <= 0:
                continue
            if idx not in ordered:
                ordered.append(idx)
    except Exception:
        pass
    return ordered


def _open_output_stream(sample_rate: int, channels: int = 1, audio_format: int = pyaudio.paInt16):
    """显式选择输出设备打开音频流，避免回调线程里依赖隐式默认设备。"""
    player = pyaudio.PyAudio()
    errors = []

    for device_index in _iter_output_device_indices(player):
        try:
            stream = player.open(
                format=audio_format,
                channels=channels,
                rate=int(sample_rate),
                output=True,
                output_device_index=int(device_index),
            )
            return player, stream, int(device_index)
        except Exception as open_error:
            errors.append(f"device={device_index}: {open_error}")

    try:
        stream = player.open(
            format=audio_format,
            channels=channels,
            rate=int(sample_rate),
            output=True,
        )
        return player, stream, None
    except Exception as open_error:
        errors.append(f"default: {open_error}")
        try:
            player = None
        except Exception:
            pass
        raise OSError(" | ".join(errors) if errors else "未找到可用输出设备")


def _close_output_stream(stream, player):
    """统一关闭输出流，尽量减少 WinError 1 清理异常。"""
    if stream:
        try:
            stream.stop_stream()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass
    if player:
        try:
            terminate = getattr(player, "terminate", None)
            if callable(terminate):
                terminate()
        except Exception:
            pass


class AlibabaTTSProvider(BaseTTSProvider):
    """阿里云TTS提供商"""

    # ------------------------------
    # Global barge-in support
    # ------------------------------
    # 用于“打断说话”：当检测到用户讲话时，外部可触发该中断事件，播放回调会尽快停止写入并关闭流
    _GLOBAL_INTERRUPT_EVENT = threading.Event()
    _GLOBAL_SPEAKING_EVENT = threading.Event()
    _GLOBAL_SPEAKER_DISABLED = False
    _GLOBAL_SPEAKER_DISABLE_REASON = ""

    @classmethod
    def request_interrupt(cls):
        """请求打断当前语音播放（仅影响播放，不影响LLM/动作执行）"""
        try:
            cls._GLOBAL_INTERRUPT_EVENT.set()
            # 保险：某些异常路径下回调可能无法及时触发 on_close，提前清理 speaking 标志
            cls._GLOBAL_SPEAKING_EVENT.clear()
            print("🛑 [TTS] 收到打断请求：已停止当前语音播报")
        except Exception:
            pass

    @classmethod
    def clear_interrupt(cls):
        """清除打断标志（通常在开始播放时调用）"""
        try:
            cls._GLOBAL_INTERRUPT_EVENT.clear()
        except Exception:
            pass

    @classmethod
    def is_interrupted(cls) -> bool:
        try:
            return bool(cls._GLOBAL_INTERRUPT_EVENT.is_set())
        except Exception:
            return False

    @classmethod
    def mark_speaking(cls, speaking: bool):
        """标记当前是否正在播报（用于barge-in判断）"""
        try:
            if speaking:
                cls._GLOBAL_SPEAKING_EVENT.set()
            else:
                cls._GLOBAL_SPEAKING_EVENT.clear()
        except Exception:
            pass

    @classmethod
    def is_speaking(cls) -> bool:
        try:
            return bool(cls._GLOBAL_SPEAKING_EVENT.is_set())
        except Exception:
            return False

    @classmethod
    def disable_speaker_output(cls, reason: str = "") -> None:
        """本进程内禁用后续扬声器播放，避免设备异常时反复触发 WinError。"""
        try:
            cls._GLOBAL_SPEAKER_DISABLED = True
            cls._GLOBAL_SPEAKER_DISABLE_REASON = str(reason or "").strip()
            if cls._GLOBAL_SPEAKER_DISABLE_REASON:
                print(f"⚠️ 检测到扬声器播放异常，已禁用后续 speaker 输出。原因: {cls._GLOBAL_SPEAKER_DISABLE_REASON}")
            else:
                print("⚠️ 检测到扬声器播放异常，已禁用后续 speaker 输出")
        except Exception:
            pass

    @classmethod
    def is_speaker_output_disabled(cls) -> bool:
        try:
            return bool(cls._GLOBAL_SPEAKER_DISABLED)
        except Exception:
            return False
    
    def __init__(self, api_key: str, **kwargs):
        super().__init__(api_key, **kwargs)
        
        if not DASHSCOPE_AVAILABLE:
            raise ImportError("请安装 dashscope: pip install dashscope")
        
        # 设置API Key
        dashscope.api_key = api_key
        
        # 默认参数
        self.default_model = kwargs.get('model', 'cosyvoice-v3-flash')
        self.default_voice = kwargs.get('voice', 'longhuhu_v3')
        self.default_sample_rate = kwargs.get('sample_rate', 22050)
        self.default_format = kwargs.get('format', 'mp3')
        
        # 支持的模型
        self.cosyvoice_models = ['cosyvoice-v1', 'cosyvoice-v2', 'cosyvoice-v3-flash']
        self.sambert_models = ['sambert-zhichu-v1', 'sambert-zhixiaoxia-v1', 'sambert-zhixiaoyun-v1']
        
        # 支持的音频格式
        self.supported_formats = ['mp3', 'wav', 'pcm']
    
    def _is_cosyvoice_model(self, model: str) -> bool:
        """判断是否为CosyVoice模型"""
        return str(model or "").lower() in {str(item).lower() for item in self.cosyvoice_models}

    def _normalize_model(self, model: str) -> str:
        raw = str(model or "").strip()
        if raw.lower() == "cosyvoice-v3-flash":
            return "cosyvoice-v3-flash"
        return raw

    def _prepare_cosyvoice_text(self, text: str, model: str) -> str:
        clean = str(text or "").strip()
        return clean
    
    def _is_sambert_model(self, model: str) -> bool:
        """判断是否为Sambert模型"""
        return model in self.sambert_models

    def _is_cosyvoice_v3_flash_model(self, model: str) -> bool:
        return str(model or "").strip().lower() == "cosyvoice-v3-flash"

    def _synthesize_cosyvoice_pcm_to_speaker(self, text: str, model: str, voice: str) -> Dict[str, Any]:
        try:
            sample_rate = 22050
            synthesizer = CosyVoiceSynthesizer(
                model=model,
                voice=voice,
                format=CosyVoiceAudioFormat.PCM_22050HZ_MONO_16BIT,
            )
            audio_data = synthesizer.call(self._prepare_cosyvoice_text(text, model))
            request_id = synthesizer.get_last_request_id()
            if not audio_data:
                return {
                    'success': False,
                    'error': 'audio data is empty',
                    'request_id': request_id,
                }
            self._play_audio_data(audio_data, sample_rate, 'pcm')
            return {
                'success': True,
                'model': model,
                'voice': voice,
                'request_id': request_id,
            }
        except Exception as e:
            if _is_speaker_playback_error_text(e):
                self.disable_speaker_output(str(e))
            return {
                'success': False,
                'error': f"cosyvoice pcm speaker fallback failed: {str(e)}",
                'request_id': '',
            }
    
    def synthesize_to_file(self, text: str, output_file: str, **kwargs) -> Dict[str, Any]:
        """合成语音并保存到文件"""
        try:
            model = self._normalize_model(kwargs.get('model', self.default_model))
            voice = kwargs.get('voice', self.default_voice)
            sample_rate = kwargs.get('sample_rate', self.default_sample_rate)
            format_type = kwargs.get('format', self.default_format)
            
            start_time = time.time()
            
            if self._is_cosyvoice_model(model):
                # 使用CosyVoice模型
                synthesizer = CosyVoiceSynthesizer(model=model, voice=voice)
                audio_data = synthesizer.call(self._prepare_cosyvoice_text(text, model))
                request_id = synthesizer.get_last_request_id()
                
                # 保存音频文件
                with open(output_file, 'wb') as f:
                    f.write(audio_data)
                
            elif self._is_sambert_model(model):
                # 使用Sambert模型
                result = SambertSynthesizer.call(
                    model=model,
                    text=text,
                    sample_rate=sample_rate,
                    format=format_type
                )
                
                request_id = result.get_response()['request_id']
                audio_data = result.get_audio_data()
                
                if audio_data is not None:
                    with open(output_file, 'wb') as f:
                        f.write(audio_data)
                else:
                    return {
                        'success': False,
                        'error': '音频数据为空',
                        'request_id': request_id
                    }
            else:
                return {
                    'success': False,
                    'error': f'不支持的模型: {model}',
                    'request_id': ''
                }
            
            processing_time = time.time() - start_time
            
            return {
                'success': True,
                'output_file': output_file,
                'model': model,
                'voice': voice,
                'text_length': len(text),
                'processing_time': processing_time,
                'request_id': request_id
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f"语音合成失败: {str(e)}",
                'request_id': ''
            }
    
    async def synthesize_to_file_async(self, text: str, output_file: str, **kwargs) -> Dict[str, Any]:
        """异步合成语音并保存到文件"""
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(executor, self.synthesize_to_file, text, output_file, **kwargs)
            return result
    
    def synthesize_to_speaker(self, text: str, **kwargs) -> Dict[str, Any]:
        """合成语音并通过扬声器播放"""
        try:
            model = self._normalize_model(kwargs.get('model', self.default_model))
            voice = kwargs.get('voice', self.default_voice)
            sample_rate = kwargs.get('sample_rate', 48000)  # 扬声器播放推荐48kHz
            if self.is_speaker_output_disabled():
                reason = str(getattr(self.__class__, "_GLOBAL_SPEAKER_DISABLE_REASON", "") or "").strip()
                message = "speaker disabled after previous playback failure"
                if reason:
                    message = f"{message}: {reason}"
                return {
                    'success': False,
                    'error': message,
                    'request_id': '',
                    'speaker_disabled': True,
                }
            
            start_time = time.time()
            
            if self._is_cosyvoice_model(model):
                if self._is_cosyvoice_v3_flash_model(model):
                    result = self._synthesize_cosyvoice_pcm_to_speaker(text, model, voice)
                    result.setdefault('processing_time', time.time() - start_time)
                    return result
                # 统一复用已经验证通过的 PCM 流式播放链，避免 speaker 路径落到 MP3 非解码分支。
                streaming_synthesizer = CosyVoiceStreamingSynthesizer(model, voice, int(sample_rate or 22050))
                request_id = ''
                try:
                    streaming_synthesizer.start()
                    streaming_synthesizer.add_text(text)
                    request_id = str(streaming_synthesizer.complete() or '')
                    callback = getattr(streaming_synthesizer, "callback", None)
                    error_message = str(getattr(callback, "error_message", "") or "").strip() if callback else ""
                    if error_message:
                        if _is_speaker_playback_error_text(error_message):
                            self.disable_speaker_output(error_message)
                        return {
                            'success': False,
                            'error': error_message,
                            'request_id': request_id
                        }
                finally:
                    try:
                        streaming_synthesizer.close()
                    except Exception:
                        pass
                
            elif self._is_sambert_model(model):
                # 使用Sambert的流式播放
                class SpeakerCallback(ResultCallback):
                    def __init__(self, sample_rate):
                        self.player = None
                        self.stream = None
                        self.sample_rate = sample_rate
                        self.error_message = None
                        self.request_id = None
                        self._stopped = False
                    
                    def on_open(self):
                        print('🔊 开始语音播放...')
                        AlibabaTTSProvider.clear_interrupt()
                        AlibabaTTSProvider.mark_speaking(True)
                        self.player, self.stream, _ = _open_output_stream(
                            sample_rate=self.sample_rate,
                            channels=1,
                            audio_format=pyaudio.paInt16,
                        )
                    
                    def on_complete(self):
                        print('✅ 语音播放完成')
                    
                    def on_error(self, response: SpeechSynthesisResponse):
                        self.error_message = f'语音合成失败: {str(response)}'
                        print(f'❌ {self.error_message}')
                    
                    def on_close(self):
                        AlibabaTTSProvider.mark_speaking(False)
                        _close_output_stream(self.stream, self.player)
                        self.stream = None
                        self.player = None
                        print('🔇 语音播放结束')
                    
                    def on_event(self, result: SpeechSynthesisResult):
                        if result.get_audio_frame() is not None:
                            # 支持打断：一旦外部请求interrupt，尽快停止写入并关闭流
                            if self._stopped or AlibabaTTSProvider.is_interrupted():
                                self._stopped = True
                                AlibabaTTSProvider.mark_speaking(False)
                                try:
                                    print("🛑 [TTS] 语音播报被打断")
                                except Exception:
                                    pass
                                try:
                                    if self.stream:
                                        self.stream.stop_stream()
                                        self.stream.close()
                                        self.stream = None
                                except Exception:
                                    pass
                                return
                            try:
                                if self.stream:
                                    self.stream.write(result.get_audio_frame())
                            except Exception:
                                # 写入失败时终止本次播放
                                self._stopped = True
                                return
                
                callback = SpeakerCallback(sample_rate)
                result = SambertSynthesizer.call(
                    model=model,
                    text=text,
                    sample_rate=sample_rate,
                    format='pcm',
                    callback=callback
                )
                
                request_id = result.get_response()['request_id']
                
                if callback.error_message:
                    if _is_speaker_playback_error_text(callback.error_message):
                        self.disable_speaker_output(callback.error_message)
                    return {
                        'success': False,
                        'error': callback.error_message,
                        'request_id': request_id
                    }
            else:
                return {
                    'success': False,
                    'error': f'不支持的模型: {model}',
                    'request_id': ''
                }
            
            processing_time = time.time() - start_time
            
            return {
                'success': True,
                'model': model,
                'voice': voice,
                'text_length': len(text),
                'processing_time': processing_time,
                'request_id': request_id
            }
            
        except Exception as e:
            if _is_speaker_playback_error_text(e):
                self.disable_speaker_output(str(e))
            return {
                'success': False,
                'error': f"语音播放失败: {str(e)}",
                'request_id': ''
            }
    
    def _play_audio_data(self, audio_data: bytes, sample_rate: int, format_type: str):
        """播放音频数据"""
        try:
            if format_type == 'mp3':
                # 对于MP3格式，需要先解码
                # 这里简化处理，实际应用中可能需要使用pydub等库
                print("⚠️ MP3格式播放需要额外处理，建议使用PCM格式")
                return
            
            # 对于PCM格式，直接播放
            player, stream, _ = _open_output_stream(
                sample_rate=sample_rate,
                channels=1,
                audio_format=pyaudio.paInt16,
            )
            
            print('🔊 开始播放音频...')
            stream.write(audio_data)
            print('✅ 音频播放完成')
            
            _close_output_stream(stream, player)
            stream = None
            player = None
            
        except Exception as e:
            print(f"❌ 音频播放失败: {e}")
    
    async def synthesize_to_speaker_async(self, text: str, **kwargs) -> Dict[str, Any]:
        """异步合成语音并通过扬声器播放"""
        loop = asyncio.get_running_loop()
        with concurrent.futures.ThreadPoolExecutor() as executor:
            result = await loop.run_in_executor(executor, self.synthesize_to_speaker, text, **kwargs)
            return result
    
    def synthesize_stream(self, text_stream, **kwargs) -> Generator[Dict[str, Any], None, None]:
        """流式文本转语音"""
        try:
            model = self._normalize_model(kwargs.get('model', self.default_model))
            voice = kwargs.get('voice', self.default_voice)
            sample_rate = kwargs.get('sample_rate', 48000)
            
            if not self._is_cosyvoice_model(model):
                yield {
                    'success': False,
                    'error': 'Sambert模型不支持流式输入，请使用CosyVoice模型',
                    'request_id': ''
                }
                return
            
            # CosyVoice流式合成（这里需要根据实际API实现）
            # 注意：当前示例代码可能需要根据最新的API文档调整
            print("🔄 开始流式语音合成...")
            
            for text_chunk in text_stream:
                if text_chunk.strip():
                    try:
                        synthesizer = CosyVoiceSynthesizer(model=model, voice=voice)
                        audio_data = synthesizer.call(self._prepare_cosyvoice_text(text_chunk, model))
                        request_id = synthesizer.get_last_request_id()
                        
                        yield {
                            'success': True,
                            'audio_data': audio_data,
                            'text_chunk': text_chunk,
                            'model': model,
                            'voice': voice,
                            'request_id': request_id
                        }
                        
                    except Exception as e:
                        yield {
                            'success': False,
                            'error': f"文本块合成失败: {str(e)}",
                            'text_chunk': text_chunk,
                            'request_id': ''
                        }
            
            print("✅ 流式语音合成完成")
            
        except Exception as e:
            yield {
                'success': False,
                'error': f"流式语音合成失败: {str(e)}",
                'request_id': ''
            }
    
    async def synthesize_stream_async(self, text_stream, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """异步流式文本转语音"""
        # 在线程池中运行同步生成器
        loop = asyncio.get_running_loop()
        
        def sync_generator():
            return list(self.synthesize_stream(text_stream, **kwargs))
        
        with concurrent.futures.ThreadPoolExecutor() as executor:
            results = await loop.run_in_executor(None, sync_generator)
            
            for result in results:
                yield result 

    def streaming_synthesize(self, **kwargs) -> 'StreamingSynthesizer':
        """创建流式语音合成器"""
        try:
            model = self._normalize_model(kwargs.get('model', self.default_model))
            voice = kwargs.get('voice', self.default_voice)
            sample_rate = kwargs.get('sample_rate', 22050)
            
            if self._is_cosyvoice_model(model):
                # 使用CosyVoice流式合成
                return CosyVoiceStreamingSynthesizer(model, voice, sample_rate)
            elif self._is_sambert_model(model):
                # Sambert暂不支持真正的流式，使用缓冲方式
                return SambertStreamingSynthesizer(model, voice, sample_rate)
            else:
                raise ValueError(f'不支持的模型: {model}')
                
        except Exception as e:
            raise Exception(f"创建流式合成器失败: {str(e)}")


class StreamingSynthesizer:
    """流式语音合成器基类"""
    
    def __init__(self, model: str, voice: str, sample_rate: int):
        self.model = model
        self.voice = voice
        self.sample_rate = sample_rate
        self.is_active = False
        
    def start(self):
        """开始流式合成"""
        raise NotImplementedError
        
    def add_text(self, text: str):
        """添加文本进行合成"""
        raise NotImplementedError
        
    def complete(self):
        """完成流式合成"""
        raise NotImplementedError
        
    def close(self):
        """关闭合成器"""
        raise NotImplementedError


class CosyVoiceStreamingSynthesizer(StreamingSynthesizer):
    """CosyVoice流式合成器"""
    
    def __init__(self, model: str, voice: str, sample_rate: int):
        super().__init__(model, voice, sample_rate)
        self.synthesizer = None
        self.callback = None
        self._stream_started = False
        
    def start(self):
        """开始流式合成"""
        try:
            from dashscope.audio.tts_v2 import SpeechSynthesizer, ResultCallback, AudioFormat
            
            class StreamingCallback(ResultCallback):
                def __init__(self, sample_rate):
                    self.player = None
                    self.stream = None
                    self.sample_rate = sample_rate
                    self.error_message = None
                    self._cleanup_needed = False  # 标记是否需要清理
                    self._sdk_closed = False
                    self.output_device_index = None
                    self._audio_queue = queue.Queue()
                    self._playback_stop = threading.Event()
                    self._playback_thread = None
                    self._stream_lock = threading.Lock()
                    self._pending_audio_bytes = 0
                    self._pending_audio_lock = threading.Lock()
                    self._playback_finished = threading.Event()

                def _bytes_per_second(self) -> float:
                    try:
                        return max(float(self.sample_rate) * 2.0, 1.0)
                    except Exception:
                        return 44100.0

                def _add_pending_audio_bytes(self, size: int):
                    try:
                        size = int(size or 0)
                    except Exception:
                        size = 0
                    if size <= 0:
                        return
                    with self._pending_audio_lock:
                        self._pending_audio_bytes += size

                def _consume_pending_audio_bytes(self, size: int):
                    try:
                        size = int(size or 0)
                    except Exception:
                        size = 0
                    if size <= 0:
                        return
                    with self._pending_audio_lock:
                        self._pending_audio_bytes = max(0, int(self._pending_audio_bytes) - size)

                def pending_audio_seconds(self) -> float:
                    try:
                        with self._pending_audio_lock:
                            pending = int(self._pending_audio_bytes)
                        return float(pending) / self._bytes_per_second()
                    except Exception:
                        return 0.0

                def wait_for_playback_drain(self, timeout: float = 8.0) -> bool:
                    try:
                        timeout = max(float(timeout or 0.0), 0.5)
                    except Exception:
                        timeout = 8.0
                    deadline = time.time() + timeout
                    while time.time() < deadline:
                        try:
                            with self._pending_audio_lock:
                                pending = int(self._pending_audio_bytes)
                            queue_empty = bool(self._audio_queue.empty())
                            playback_done = bool(self._playback_finished.is_set())
                        except Exception:
                            pending = 0
                            queue_empty = True
                            playback_done = True
                        if pending <= 0 and queue_empty and playback_done:
                            return True
                        if str(self.error_message or "").strip():
                            return False
                        time.sleep(0.05)
                    return False

                def _playback_loop(self):
                    self._playback_finished.clear()
                    try:
                        while True:
                            if self._playback_stop.is_set() and self._audio_queue.empty():
                                break
                            try:
                                data = self._audio_queue.get(timeout=0.1)
                            except queue.Empty:
                                continue
                            if not data:
                                continue
                            try:
                                with self._stream_lock:
                                    if self.stream:
                                        self.stream.write(data)
                            except Exception as write_error:
                                self.error_message = f"流式音频播放失败: {write_error}"
                                if _is_speaker_playback_error_text(self.error_message):
                                    AlibabaTTSProvider.disable_speaker_output(self.error_message)
                                print(f"❌ {self.error_message}")
                                self._playback_stop.set()
                                AlibabaTTSProvider.mark_speaking(False)
                                break
                            finally:
                                self._consume_pending_audio_bytes(len(data))
                    finally:
                        self._playback_finished.set()

                def _ensure_output_ready(self):
                    if self.stream is not None and self.player is not None:
                        return
                    self.player, self.stream, self.output_device_index = _open_output_stream(
                        sample_rate=self.sample_rate,
                        channels=1,
                        audio_format=pyaudio.paInt16,
                    )
                    self._playback_stop.clear()
                    self._playback_thread = threading.Thread(
                        target=self._playback_loop,
                        name="cosyvoice-tts-playback",
                        daemon=True,
                    )
                    self._playback_thread.start()
                
                def on_open(self):
                    print('🔊 开始流式语音播放...')
                    AlibabaTTSProvider.clear_interrupt()
                    AlibabaTTSProvider.mark_speaking(True)
                    self._ensure_output_ready()
                
                def on_complete(self):
                    print('✅ 流式语音播放完成')
                
                def on_error(self, message: str):
                    self.error_message = f'流式语音合成失败: {message}'
                    print(f'❌ {self.error_message}')
                
                def on_close(self):
                    # 标记需要清理，但不在回调中直接执行
                    self._sdk_closed = True
                    self._cleanup_needed = True
                    self._playback_stop.set()
                    AlibabaTTSProvider.mark_speaking(False)
                    print('🔇 流式语音播放结束')
                
                def cleanup_resources(self):
                    """在主线程中安全清理资源"""
                    if self._cleanup_needed:
                        try:
                            if self._playback_thread and self._playback_thread.is_alive():
                                wait_timeout = max(1.0, min(8.0, self.pending_audio_seconds() + 1.5))
                                self._playback_thread.join(timeout=wait_timeout)
                        except Exception as e:
                            print(f"⚠️ 等待播放线程结束时出错: {e}")

                        with self._stream_lock:
                            _close_output_stream(self.stream, self.player)
                            self.stream = None
                            self.player = None
                        self._cleanup_needed = False
                
                def on_event(self, message):
                    pass
                
                def on_data(self, data: bytes) -> None:
                    if not data:
                        return
                    # 支持打断：不再写入并尽快关闭流
                    if AlibabaTTSProvider.is_interrupted():
                        AlibabaTTSProvider.mark_speaking(False)
                        self._playback_stop.set()
                        try:
                            print("🛑 [TTS] 语音播报被打断")
                        except Exception:
                            pass
                        return
                    if self.error_message:
                        return
                    try:
                        self._ensure_output_ready()
                        self._add_pending_audio_bytes(len(data))
                        self._audio_queue.put(bytes(data))
                    except Exception as open_error:
                        self.error_message = f"流式音频输出初始化失败: {open_error}"
                        if _is_speaker_playback_error_text(self.error_message):
                            AlibabaTTSProvider.disable_speaker_output(self.error_message)
                        print(f"❌ {self.error_message}")
                        self._playback_stop.set()
            
            # 必须先与下行 PCM 对齐采样率，再创建回调；否则默认 48000 打开声卡而 API 只出 22050，会听起来快约一倍。
            if self.sample_rate == 22050:
                audio_format = AudioFormat.PCM_22050HZ_MONO_16BIT
            elif self.sample_rate == 16000:
                audio_format = AudioFormat.PCM_16000HZ_MONO_16BIT
            elif self.sample_rate == 8000:
                audio_format = AudioFormat.PCM_8000HZ_MONO_16BIT
            else:
                audio_format = AudioFormat.PCM_22050HZ_MONO_16BIT
                self.sample_rate = 22050

            self.callback = StreamingCallback(self.sample_rate)
            
            self.synthesizer = SpeechSynthesizer(
                model=self.model,
                voice=self.voice,
                format=audio_format,
                callback=self.callback
            )
            self.callback._ensure_output_ready()
            
            self.is_active = True
            self._stream_started = False
            
        except Exception as e:
            raise Exception(f"启动CosyVoice流式合成器失败: {str(e)}")
    
    def add_text(self, text: str):
        """添加文本进行流式合成"""
        if not self.is_active or not self.synthesizer:
            raise Exception("流式合成器未启动")
        
        try:
            if text.strip():  # 只处理非空文本
                self._stream_started = True
                self.synthesizer.streaming_call(text)
                if self.callback and self.callback.error_message:
                    raise OSError(self.callback.error_message)
        except Exception as e:
            if _is_speaker_playback_error_text(e):
                AlibabaTTSProvider.disable_speaker_output(str(e))
            print(f"⚠️ 流式合成文本失败: {e}")
            raise
    
    def complete(self):
        """完成流式合成"""
        if self.synthesizer and self.is_active:
            try:
                # 添加保护机制，避免streaming_complete()导致程序退出
                request_id = None
                if self._stream_started:
                    try:
                        self.synthesizer.streaming_complete()
                        request_id = self.synthesizer.get_last_request_id()
                        print(f'🎉 流式合成完成，请求ID: {request_id}')
                    except Exception as complete_error:
                        print(f"⚠️ streaming_complete()调用失败: {complete_error}")
                        # 尝试获取request_id，即使complete失败
                        try:
                            request_id = self.synthesizer.get_last_request_id()
                        except Exception:
                            pass
                
                # 强制标记为非活跃状态
                callback = getattr(self, "callback", None)
                if callback is not None:
                    wait_deadline = time.time() + 8.0
                    while time.time() < wait_deadline:
                        sdk_closed = bool(getattr(callback, "_sdk_closed", False))
                        playback_done = bool(getattr(callback, "_playback_finished", None) and callback._playback_finished.is_set())
                        if bool(getattr(callback, "error_message", "")):
                            break
                        if sdk_closed and playback_done and float(getattr(callback, "pending_audio_seconds", lambda: 0.0)() or 0.0) <= 0.02:
                            break
                        time.sleep(0.05)
                self.is_active = False
                self._stream_started = False
                return request_id
                
            except Exception as e:
                print(f"⚠️ 完成流式合成失败: {e}")
                self.is_active = False
                self._stream_started = False
                return None
        else:
            return None
    
    def close(self):
        """关闭合成器（尽量吞掉清理期异常，避免 GUI 线程/工作线程因 PyAudio 收尾闪退）。"""
        self.is_active = False
        self._stream_started = False
        try:
            try:
                if self.callback:
                    # 正常情况下由 SDK 回调 on_close 标记关闭；这里只做兜底等待与资源清理
                    base_wait = 3.0
                    try:
                        base_wait += min(6.0, float(self.callback.pending_audio_seconds()) + 0.5)
                    except Exception:
                        pass
                    wait_deadline = time.time() + base_wait
                    while time.time() < wait_deadline:
                        cleanup_needed = bool(getattr(self.callback, "_cleanup_needed", False))
                        playback_done = bool(
                            getattr(self.callback, "_playback_finished", None)
                            and self.callback._playback_finished.is_set()
                        )
                        pending_seconds = 0.0
                        try:
                            pending_seconds = float(self.callback.pending_audio_seconds())
                        except Exception:
                            pending_seconds = 0.0
                        if bool(getattr(self.callback, "error_message", "")):
                            break
                        if cleanup_needed and playback_done and pending_seconds <= 0.02:
                            break
                        time.sleep(0.05)
                    if not bool(getattr(self.callback, "_cleanup_needed", False)):
                        self.callback._cleanup_needed = True
                        self.callback._playback_stop.set()
                    try:
                        self.callback.wait_for_playback_drain(timeout=max(1.5, min(8.0, base_wait)))
                    except Exception:
                        pass
                    try:
                        self.callback.cleanup_resources()
                    except BaseException:
                        pass
            except BaseException as callback_error:
                try:
                    print(f"⚠️ 回调清理时出错: {callback_error}")
                except Exception:
                    pass

            try:
                if self.synthesizer:
                    self.synthesizer = None
            except BaseException as synthesizer_error:
                try:
                    print(f"⚠️ 清理合成器时出错: {synthesizer_error}")
                except Exception:
                    pass

            try:
                print("✅ 流式合成器已关闭")
            except Exception:
                pass
        except BaseException:
            pass


class SambertStreamingSynthesizer(StreamingSynthesizer):
    """Sambert流式合成器（缓冲模式）"""
    
    def __init__(self, model: str, voice: str, sample_rate: int):
        super().__init__(model, voice, sample_rate)
        self.text_buffer = ""
        self.player = None
        self.stream = None
        
    def start(self):
        """开始流式合成"""
        try:
            print('🔊 开始Sambert流式语音播放...')
            self.player, self.stream, _ = _open_output_stream(
                sample_rate=self.sample_rate,
                channels=1,
                audio_format=pyaudio.paInt16,
            )
            self.is_active = True
            
        except Exception as e:
            raise Exception(f"启动Sambert流式合成器失败: {str(e)}")
    
    def add_text(self, text: str):
        """添加文本进行合成（缓冲模式）"""
        if not self.is_active:
            raise Exception("流式合成器未启动")
        
        self.text_buffer += text
        
        # 检查是否有完整句子可以合成
        for punct in ['。', '！', '？', '.', '!', '?']:
            if punct in self.text_buffer:
                sentence_end = self.text_buffer.find(punct) + 1
                complete_sentence = self.text_buffer[:sentence_end].strip()
                
                if complete_sentence:
                    # 合成并播放这个句子
                    self._synthesize_and_play(complete_sentence)
                
                # 更新缓冲区
                self.text_buffer = self.text_buffer[sentence_end:].strip()
                break
    
    def _synthesize_and_play(self, text: str):
        """合成并播放文本"""
        try:
            result = SambertSynthesizer.call(
                model=self.model,
                text=text,
                sample_rate=self.sample_rate,
                format='pcm'
            )
            
            audio_data = result.get_audio_data()
            if audio_data and self.stream:
                self.stream.write(audio_data)
                
        except Exception as e:
            print(f"⚠️ Sambert合成播放失败: {e}")
    
    def complete(self):
        """完成流式合成"""
        # 处理剩余的文本
        if self.text_buffer.strip():
            self._synthesize_and_play(self.text_buffer.strip())
            self.text_buffer = ""
        
        print('✅ Sambert流式语音播放完成')
    
    def close(self):
        """关闭合成器"""
        self.is_active = False
        _close_output_stream(self.stream, self.player)
        self.stream = None
        self.player = None
        print('🔇 Sambert流式语音播放结束')
