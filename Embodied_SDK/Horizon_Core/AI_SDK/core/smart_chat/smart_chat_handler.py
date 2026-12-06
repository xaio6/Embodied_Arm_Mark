"""
Smart Chat 处理器
负责处理智能对话的内部逻辑
"""

import builtins
from typing import Dict, Any

from ...utils.helpers import strip_llm_thinking_artifacts


def _safe_print(*args, **kwargs) -> None:
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass


def _alibaba_tts_interrupt_cls():
    try:
        from Embodied_SDK.Horizon_Core.AI_SDK.providers.alibaba.tts_provider import (
            AlibabaTTSProvider,
        )

        return AlibabaTTSProvider
    except Exception:
        return None


def _first_sentence_break_end_index(text: str) -> int:
    """
    返回第一个可作为「整句 TTS」边界的标点之后的位置；无则 -1。

    修复：原先把英文句点 `.` 一律当句末，会把关节角数组里的 `-0.0`、`-20.0` 等小数点误断句，
    造成语音一段段念数字、且与其它线程 print 日志在终端交错成乱码。
    规则：
    - `[]` 方括号嵌套深度 > 0 时，内部标点不参与断句（数组/列表原样留给下一句或尾段）。
    - 仅当 `.` 两侧都是数字时视为小数点，不触发断句。
    """
    depth = 0
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif depth == 0:
            if ch in "。！？":
                return i + 1
            if ch in "!?":
                return i + 1
            if ch == ".":
                if i > 0 and i + 1 < n and text[i - 1].isdigit() and text[i + 1].isdigit():
                    pass
                else:
                    return i + 1
        i += 1
    return -1


class SmartChatHandler:
    """Smart Chat 功能处理器"""
    
    def __init__(self, sdk_instance):
        """
        初始化Smart Chat处理器
        
        Args:
            sdk_instance: AISDK实例
        """
        self.sdk = sdk_instance
    
    def handle_sync(self, prompt: str, llm_provider: str, llm_model: str, 
                   tts_provider: str, tts_mode: str, use_context: bool,
                   session_id: str, stream_chat: bool, llm_kwargs: dict, 
                   tts_kwargs: dict) -> Dict[str, Any]:
        """同步智能对话实现"""
        try:
            
            # 获取LLM回答
            if stream_chat and tts_mode == "speaker":
                # 当前 Windows 现场下 true realtime speaker 容易触发 TTS/音频链路崩溃。
                # 统一降级到已存在的“句子分割模式”，优先保住进程与回答。
                _safe_print("💬 AI回答（句子分割模式，已禁用真正实时语音播放）:")
                return self._handle_sentence_based_synthesis(
                    prompt, llm_provider, llm_model, tts_provider, tts_mode,
                    use_context, session_id, llm_kwargs, tts_kwargs
                )
                
            elif stream_chat:
                # 流式输出但不实时播放（用于文件模式等）
                _safe_print("💬 AI回答:")
                answer_parts = []
                
                for chunk in self.sdk.chat(
                    provider=llm_provider,
                    model=llm_model,
                    prompt=prompt,
                    stream=True,
                    use_context=use_context,
                    session_id=session_id,
                    **llm_kwargs
                ):
                    if 'choices' in chunk and chunk['choices']:
                        delta = chunk['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        if content:
                            _safe_print(content, end='', flush=True)
                            answer_parts.append(content)
                
                answer = strip_llm_thinking_artifacts(''.join(answer_parts))
                _safe_print()  # 换行
            else:
                # 普通输出
                response = self.sdk.chat(
                    provider=llm_provider,
                    model=llm_model,
                    prompt=prompt,
                    use_context=use_context,
                    session_id=session_id,
                    **llm_kwargs
                )
                
                if 'choices' in response and response['choices']:
                    answer = strip_llm_thinking_artifacts(
                        response['choices'][0]['message']['content']
                    )
                    _safe_print(f"💬 AI回答: {answer}")
                else:
                    return {
                        'success': False,
                        'error': '未获取到有效的LLM回答',
                        'llm_response': response
                    }
            
            # 非实时模式的语音合成（文件保存等）
            if not (stream_chat and tts_mode == "speaker"):
                if answer.strip():
                    _safe_print(f"\n🔄 正在将回答转换为语音...")
                    
                    tts_result = self.sdk.tts(
                        provider=tts_provider,
                        mode=tts_mode,
                        text=answer,
                        **tts_kwargs
                    )
                    
                    if tts_result['success']:
                        if tts_mode == "speaker":
                            _safe_print("🎉 语音播放完成!")
                        elif tts_mode == "file":
                            _safe_print(f"🎉 语音文件已保存: {tts_result.get('output_file', '未知')}")
                        else:
                            _safe_print("🎉 语音合成完成!")
                    else:
                        _safe_print(f"❌ 语音合成失败: {tts_result['error']}")
                    
                    return {
                        'success': True,
                        'answer': answer,
                        'llm_provider': llm_provider,
                        'llm_model': llm_model,
                        'tts_provider': tts_provider,
                        'tts_model': tts_kwargs.get('model'),
                        'tts_mode': tts_mode,
                        'tts_result': tts_result
                    }
                else:
                    return {
                        'success': False,
                        'error': 'LLM返回了空回答',
                        'answer': answer
                    }
            
            # 实时模式已经在上面处理并返回了
            return {
                'success': True,
                'answer': answer,
                'llm_provider': llm_provider,
                'llm_model': llm_model,
                'tts_provider': tts_provider,
                'tts_model': tts_kwargs.get('model'),
                'tts_mode': tts_mode,
                'tts_result': {'success': True, 'mode': 'realtime'}
            }
                
        except Exception as e:
            return {
                'success': False,
                'error': f"智能对话过程出错: {str(e)}"
            }
    
    def _handle_sentence_based_synthesis(self, prompt: str, llm_provider: str, llm_model: str,
                                       tts_provider: str, tts_mode: str, use_context: bool,
                                       session_id: str, llm_kwargs: dict, tts_kwargs: dict) -> Dict[str, Any]:
        """句子分割模式的实时合成（回退方案）"""
        _safe_print(
            "💬 AI回答（流式生成，整段播报）: 流式生成中终端不逐字打印；"
            "生成结束后一次性显示全文并只调用一次语音播报，避免用户听到多段重复感。"
        )
        _atp = _alibaba_tts_interrupt_cls()
        if _atp is not None:
            try:
                _atp.clear_interrupt()
            except Exception:
                pass
        answer_parts = []
        for chunk in self.sdk.chat(
            provider=llm_provider,
            model=llm_model,
            prompt=prompt,
            stream=True,
            use_context=use_context,
            session_id=session_id,
            **llm_kwargs
        ):
            if 'choices' in chunk and chunk['choices']:
                delta = chunk['choices'][0].get('delta', {})
                content = delta.get('content', '')
                if content:
                    answer_parts.append(content)

        answer = strip_llm_thinking_artifacts(''.join(answer_parts))
        if answer:
            _safe_print(f"\n💬 AI回答（全文）:\n{answer}\n")
            max_single = 1200
            if len(answer) <= max_single:
                try:
                    if _atp is not None and _atp.is_interrupted():
                        _safe_print("\n🛑 播报前检测到用户打断（如对话模式唤醒），跳过本次扬声器播放")
                    else:
                        self.sdk.tts(
                            provider=tts_provider,
                            mode="speaker",
                            text=answer,
                            **tts_kwargs
                        )
                except Exception as tts_error:
                    _safe_print(f"\n⚠️ TTS播放出错: {tts_error}")
            else:
                rest = answer
                while rest:
                    if _atp is not None and _atp.is_interrupted():
                        _safe_print("\n🛑 用户已打断，跳过后续语音片段")
                        break
                    piece = rest[:max_single].strip()
                    rest = rest[max_single:].strip()
                    if piece:
                        try:
                            self.sdk.tts(
                                provider=tts_provider,
                                mode="speaker",
                                text=piece,
                                **tts_kwargs
                            )
                        except Exception as tts_error:
                            _safe_print(f"\n⚠️ TTS播放出错: {tts_error}")
        _safe_print("🎉 句子分割模式语音播放完成!")
        
        return {
            'success': True,
            'answer': answer,
            'llm_provider': llm_provider,
            'llm_model': llm_model,
            'tts_provider': tts_provider,
            'tts_model': tts_kwargs.get('model'),
            'tts_mode': 'sentence_based_speaker',
            'tts_result': {'success': True, 'mode': 'sentence_based'}
        }
    
    async def handle_async(self, prompt: str, llm_provider: str, llm_model: str,
                          tts_provider: str, tts_mode: str, use_context: bool,
                          session_id: str, stream_chat: bool, llm_kwargs: dict,
                          tts_kwargs: dict) -> Dict[str, Any]:
        """异步智能对话实现"""
        try:
            # 获取LLM回答
            if stream_chat and tts_mode == "speaker":
                # 当前 Windows 现场下 true realtime speaker 容易触发 TTS/音频链路崩溃。
                # 统一降级到已存在的“句子分割模式”，优先保住进程与回答。
                _safe_print("💬 AI回答（异步句子分割模式，已禁用真正实时语音播放）:")
                return await self._handle_sentence_based_synthesis_async(
                    prompt, llm_provider, llm_model, tts_provider, tts_mode,
                    use_context, session_id, llm_kwargs, tts_kwargs
                )
                
            elif stream_chat:
                # 异步流式输出但不实时播放（用于文件模式等）
                _safe_print("💬 AI回答:")
                answer_parts = []
                
                async for chunk in self.sdk.chat(
                    provider=llm_provider,
                    model=llm_model,
                    prompt=prompt,
                    stream=True,
                    async_mode=True,
                    use_context=use_context,
                    session_id=session_id,
                    **llm_kwargs
                ):
                    if 'choices' in chunk and chunk['choices']:
                        delta = chunk['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        if content:
                            _safe_print(content, end='', flush=True)
                            answer_parts.append(content)
                
                answer = strip_llm_thinking_artifacts(''.join(answer_parts))
                _safe_print()  # 换行
            else:
                # 异步普通输出
                response = await self.sdk.chat(
                    provider=llm_provider,
                    model=llm_model,
                    prompt=prompt,
                    async_mode=True,
                    use_context=use_context,
                    session_id=session_id,
                    **llm_kwargs
                )
                
                if 'choices' in response and response['choices']:
                    answer = strip_llm_thinking_artifacts(
                        response['choices'][0]['message']['content']
                    )
                    _safe_print(f"💬 AI回答: {answer}")
                else:
                    return {
                        'success': False,
                        'error': '未获取到有效的LLM回答',
                        'llm_response': response
                    }
            
            # 非实时模式的异步语音合成（文件保存等）
            if not (stream_chat and tts_mode == "speaker"):
                if answer.strip():
                    _safe_print(f"\n🔄 正在将回答转换为语音...")
                    
                    tts_result = await self.sdk.tts(
                        provider=tts_provider,
                        mode=tts_mode,
                        text=answer,
                        async_mode=True,
                        **tts_kwargs
                    )
                    
                    if tts_result['success']:
                        if tts_mode == "speaker":
                            _safe_print("🎉 异步语音播放完成!")
                        elif tts_mode == "file":
                            _safe_print(f"🎉 异步语音文件已保存: {tts_result.get('output_file', '未知')}")
                        else:
                            _safe_print("🎉 异步语音合成完成!")
                    else:
                        _safe_print(f"❌ 异步语音合成失败: {tts_result['error']}")
                    
                    return {
                        'success': True,
                        'answer': answer,
                        'llm_provider': llm_provider,
                        'llm_model': llm_model,
                        'tts_provider': tts_provider,
                        'tts_model': tts_kwargs.get('model'),
                        'tts_mode': tts_mode,
                        'tts_result': tts_result
                    }
                else:
                    return {
                        'success': False,
                        'error': 'LLM返回了空回答',
                        'answer': answer
                    }
            
            # 异步实时模式已经在上面处理并返回了
            return {
                'success': True,
                'answer': answer,
                'llm_provider': llm_provider,
                'llm_model': llm_model,
                'tts_provider': tts_provider,
                'tts_model': tts_kwargs.get('model'),
                'tts_mode': tts_mode,
                'tts_result': {'success': True, 'mode': 'async_realtime'}
            }
                
        except Exception as e:
            return {
                'success': False,
                'error': f"异步智能对话过程出错: {str(e)}"
            }
    
    async def _handle_sentence_based_synthesis_async(self, prompt: str, llm_provider: str, llm_model: str,
                                                   tts_provider: str, tts_mode: str, use_context: bool,
                                                   session_id: str, llm_kwargs: dict, tts_kwargs: dict) -> Dict[str, Any]:
        """异步句子分割模式的实时合成（回退方案）"""
        _safe_print(
            "💬 AI回答（异步流式生成，整段播报）: 终端不逐字打印；"
            "生成结束后一次性显示全文并只调用一次语音播报。"
        )
        _atp = _alibaba_tts_interrupt_cls()
        if _atp is not None:
            try:
                _atp.clear_interrupt()
            except Exception:
                pass
        answer_parts = []
        async for chunk in self.sdk.chat(
            provider=llm_provider,
            model=llm_model,
            prompt=prompt,
            stream=True,
            async_mode=True,
            use_context=use_context,
            session_id=session_id,
            **llm_kwargs
        ):
            if 'choices' in chunk and chunk['choices']:
                delta = chunk['choices'][0].get('delta', {})
                content = delta.get('content', '')
                if content:
                    answer_parts.append(content)

        answer = strip_llm_thinking_artifacts(''.join(answer_parts))
        if answer:
            _safe_print(f"\n💬 AI回答（全文）:\n{answer}\n")
            max_single = 1200
            if len(answer) <= max_single:
                try:
                    if _atp is not None and _atp.is_interrupted():
                        _safe_print("\n🛑 播报前检测到用户打断，跳过本次异步扬声器播放")
                    else:
                        await self.sdk.tts(
                            provider=tts_provider,
                            mode="speaker",
                            text=answer,
                            async_mode=True,
                            **tts_kwargs
                        )
                except Exception as tts_error:
                    _safe_print(f"\n⚠️ 异步TTS播放出错: {tts_error}")
            else:
                rest = answer
                while rest:
                    if _atp is not None and _atp.is_interrupted():
                        _safe_print("\n🛑 用户已打断，跳过后续异步语音片段")
                        break
                    piece = rest[:max_single].strip()
                    rest = rest[max_single:].strip()
                    if piece:
                        try:
                            await self.sdk.tts(
                                provider=tts_provider,
                                mode="speaker",
                                text=piece,
                                async_mode=True,
                                **tts_kwargs
                            )
                        except Exception as tts_error:
                            _safe_print(f"\n⚠️ 异步TTS播放出错: {tts_error}")
        _safe_print("🎉 异步句子分割模式语音播放完成!")
        
        return {
            'success': True,
            'answer': answer,
            'llm_provider': llm_provider,
            'llm_model': llm_model,
            'tts_provider': tts_provider,
            'tts_model': tts_kwargs.get('model'),
            'tts_mode': 'async_sentence_based_speaker',
            'tts_result': {'success': True, 'mode': 'async_sentence_based'}
        } 