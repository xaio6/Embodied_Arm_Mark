#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
具身智能分层决策系统
实现高层任务规划、中层任务解析、底层功能执行的三层架构
"""

import sys
import os
import json
import re
import time
from typing import Dict, List, Any, Optional, Union, Tuple

# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from . import prompt as prompt_router
from . import embodied_func
from . import embodied_internal
from .object_reference_normalize import normalize_object_reference_optional
from ... import gateway as horizon_gateway
from ...AI_SDK import AISDK


def _safe_print(*args, **kwargs) -> None:
    """GUI/子线程环境下 stdout 句柄偶发失效时，避免 print 直接打断主链。"""
    try:
        print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass

class HighLevelPlanner:
    """
    高层决策器：与LLM交互，进行任务规划
    支持传统模式和流式模式的统一接口
    """
    
    def __init__(self, provider="alibaba", model="qwen-turbo", config_path=None):
        """
        初始化高层决策器
        
        Args:
            provider: LLM提供商
            model: LLM模型名称
            config_path: 配置文件路径
        """
        self.provider = provider
        self.model = model
        self.last_llm_response = None  # 保存LLM的原始回复
        self.task_prompt = prompt_router.generate_task_planner_prompt("auto")  # 生成任务规划提示词
        
        # 历史记录功能
        self.conversation_history = []  # 保存对话历史
        self.max_history = 20
        
        # 流式处理相关
        self.stream_buffer = ""  # 流式输出缓冲区
        self.current_full_response = ""  # 当前完整响应
        self._stream_actions_parsed = 0  # 本次流式调用已解析动作数
        self._memory_query = None
        self._event_engine = None
        
        try:
            # 如果指定了配置文件路径，则使用指定路径
            if config_path:
                self.sdk = AISDK(config_path=config_path)
            else:
                self.sdk = AISDK()
        except Exception as e:
            print(f"❌ LLM连接失败: {e}")
            raise Exception(f"无法连接到LLM服务: {e}")

    def refresh_task_prompt(self) -> None:
        """根据当前提示词语言刷新任务规划提示词（UI切换语言时调用）。"""
        try:
            self.task_prompt = prompt_router.generate_task_planner_prompt("auto")
        except Exception:
            # 兜底：不影响主流程
            pass
    
    def plan_task(self, user_instruction: str) -> Dict[str, Any]:
        """
        根据用户指令生成任务规划
        
        Args:
            user_instruction: 用户的自然语言指令
            
        Returns:
            dict: LLM返回的任务规划JSON，支持单个动作或动作序列
        """
        try:        
            # 获取历史记录上下文
            history_context = self.get_history_context()
            world_model_context = self.build_world_model_context(user_instruction)
            task_session_context = ""
            try:
                payload = dict(getattr(self, "_task_session_prompt_context", {}) or {})
                if payload:
                    task_session_context = (
                        "当前任务会话上下文:\n"
                        f"- task_session_id={payload.get('task_session_id', '')}\n"
                        f"- status={payload.get('status', '')}\n"
                        f"- goal_type={payload.get('goal_type', '')}\n"
                        f"- normalized_goal={payload.get('normalized_goal', '')}\n"
                        f"- current_phase={payload.get('current_phase', '')}\n"
                        f"- blocked_reason={payload.get('blocked_reason', '')}\n"
                        f"- pending_questions={payload.get('pending_questions', [])}\n"
                        f"- selected_instance_id={payload.get('selected_instance_id', '')}\n"
                        f"- selected_instance_label={payload.get('selected_instance_label', '')}\n"
                        f"- selected_instance={payload.get('selected_instance', {})}\n"
                    )
            except Exception:
                task_session_context = ""
            
            # 构建完整的prompt
            full_prompt = f"""
            {self.task_prompt}
            {history_context}
            {world_model_context}
            {task_session_context}

            决策补充规则:
            1. 如果 Briefing 为位置问答且记忆较新：任务规划不要输出 v_r_o/c_c_g；口述须与简报事实一致。转向记忆关节角由交流层单独执行，不写入本规划。
            2. 如果 World Model Briefing 显示“needs_confirmation=True”，只表示**记忆可信度不足需复核**，不是“当前相机一定没有目标”；抓取时仍以本次 v_r_o 的**当前画面实测**为准，不要用记忆状态反推物体不存在。
            3. 如果用户要找/抓某个目标，请把 world model 的最近位置当作搜索先验，不要完全忽略它。
            4. 如果 World Model Briefing 提供了 grasp_mode / grasp_mode_policy，抓取规划必须遵守当前抓取路线，不要假设未启用的另一条抓取方式。
            5. 同一轮规划里不要输出两个完全相同的动作（func 与 param 一致），尤其是对同一 obj 的重复 v_r_o。
            6. 若用户仅说「找到/看见」而未要求闭合夹爪，规划到 v_r_o 即可，不要无故重复定位。
            7. **卸放/放回桌面**：禁止仅 `e_p_a` + `c_c_g(1)` 悬空张开；首次张开前须有落点逼近。无桌面小参照物时优先 `e_p_a(抓取准备位)`→`v_r_o(obj="桌面空旷卸放点")`（走多模态选空旷像素 + 深度卸放链）→`c_c_g(1)`；有明确小参照物时对参照物 `v_r_o` 再张开。**勿**把「整张桌子」当普通 `v_r_o` bbox 目标（易满框失败），应使用上述固定 obj 文案触发专用卸放链。
            8. **长任务不是固定六步模板**。如果用户要求连续处理多个目标、依次找多个物体、或“找完A再找B再放到C旁边”，sequence 必须按用户子任务逐项展开；前一子任务成功后再进入下一子任务。任一关键定位/抓取失败时，必须停止该链后续夹爪/放置动作并向用户说明，不得硬继续。

            用户指令: {user_instruction}

            """
            
            # 调用LLM
            response = self.sdk.chat(
                provider=self.provider,
                model=self.model,
                prompt=full_prompt,
                temperature=0.3,  # 低温度，更准确
                max_tokens=500    # 增加token限制以支持动作序列
            )
            
            # 提取LLM的回复内容
            llm_response = response['choices'][0]['message']['content']
            self.last_llm_response = llm_response  # 保存原始回复
            print(f"🤖 LLM原始回复: {llm_response}")
            
            # 尝试解析JSON
            try:
                # 清理回复中的多余内容，只保留JSON部分
                json_content = self._extract_json_from_response(llm_response)
                task_json = json.loads(json_content)
                print(f"✅ JSON解析成功: {task_json}")
                
                # 检查是单个动作还是动作序列
                if "sequence" in task_json:
                    # 动作序列格式
                    sequence = task_json["sequence"]
                    if not isinstance(sequence, list) or len(sequence) == 0:
                        raise Exception("动作序列格式错误：sequence必须是非空数组")
                    
                    # 验证序列中的每个动作
                    for i, action in enumerate(sequence):
                        if not isinstance(action, dict) or "func" not in action or "param" not in action:
                            raise Exception(f"动作序列第{i+1}个动作格式错误：必须包含func和param字段")
                    
                    print(f"📋 识别到动作序列，包含 {len(sequence)} 个动作")
                    
                    # 任务规划成功后，保存到历史记录
                    self.add_to_history(user_instruction, llm_response)
                    
                    return task_json
                    
                elif "func" in task_json and "param" in task_json:
                    # 单个动作格式（向后兼容）
                    print("📋 识别到单个动作")
                    
                    # 任务规划成功后，保存到历史记录
                    self.add_to_history(user_instruction, llm_response)
                    
                    return task_json
                    
                else:
                    raise Exception("JSON格式错误：必须包含'func'和'param'字段或'sequence'字段")
                    
            except json.JSONDecodeError as e:
                print(f"❌ JSON解析失败: {e}")
                print(f"❌ 原始回复: {llm_response}")
                raise Exception(f"LLM返回格式错误，无法解析JSON: {e}")
                
        except Exception as e:
            print(f"❌ LLM调用失败: {e}")
            raise Exception(f"LLM任务规划失败: {e}")
    
    def _extract_json_from_response(self, response: str) -> str:
        """
        从LLM回复中提取JSON部分
        
        Args:
            response: LLM的原始回复
            
        Returns:
            str: 提取的JSON字符串
        """
        # 查找JSON开始和结束的位置
        start_idx = response.find('{')
        end_idx = response.rfind('}')
        
        if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
            return response[start_idx:end_idx+1]
        else:
            # 如果没有找到完整的JSON，返回原始回复
            return response.strip()
    
    def add_to_history(self, user_instruction: str, ai_response: str):
        """
        添加对话到历史记录
        
        Args:
            user_instruction: 用户指令
            ai_response: AI回答
        """
        # 添加新的对话记录
        self.conversation_history.append({
            "user": user_instruction,
            "assistant": ai_response,
            "timestamp": time.time()
        })
        
        # 保持历史记录数量不超过最大值
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def clear_history(self):
        """清空对话历史记录"""
        self.conversation_history = []
    
    def get_history_context(self) -> str:
        """
        获取历史记录的上下文字符串
        
        Returns:
            str: 格式化的历史记录上下文
        """
        if not self.conversation_history:
            return ""
        
        history_lines = ["历史对话记录:"]
        for i, record in enumerate(self.conversation_history, 1):
            history_lines.append(f"第{i}轮:")
            history_lines.append(f"用户: {record['user']}")
            history_lines.append(f"助手: {record['assistant']}")
            history_lines.append("")  # 空行分隔
        
        return "\n".join(history_lines)
    
    def plan_task_stream(self, user_instruction: str, 
                        action_callback=None, 
                        chunk_callback=None,
                        completion_callback=None) -> None:
        """
        流式任务规划 - 支持实时输出和动作解析
        
        Args:
            user_instruction: 用户的自然语言指令
            action_callback: 当解析到完整动作时的回调函数 func(action_dict)
            chunk_callback: 接收到流式chunk时的回调函数 func(chunk_text)
            completion_callback: 流式完成时的回调函数 func(full_response)
        """
        
        try:
            # 重置流式处理状态
            self.stream_buffer = ""
            self.current_full_response = ""
            self._stream_actions_parsed = 0
            
            # 获取历史记录上下文
            history_context = self.get_history_context()
            world_model_context = self.build_world_model_context(user_instruction)
            task_session_context = ""
            try:
                payload = dict(getattr(self, "_task_session_prompt_context", {}) or {})
                if payload:
                    task_session_context = (
                        "当前任务会话上下文:\n"
                        f"- task_session_id={payload.get('task_session_id', '')}\n"
                        f"- status={payload.get('status', '')}\n"
                        f"- goal_type={payload.get('goal_type', '')}\n"
                        f"- normalized_goal={payload.get('normalized_goal', '')}\n"
                        f"- current_phase={payload.get('current_phase', '')}\n"
                        f"- blocked_reason={payload.get('blocked_reason', '')}\n"
                        f"- pending_questions={payload.get('pending_questions', [])}\n"
                        f"- selected_instance_id={payload.get('selected_instance_id', '')}\n"
                        f"- selected_instance_label={payload.get('selected_instance_label', '')}\n"
                        f"- selected_instance={payload.get('selected_instance', {})}\n"
                    )
            except Exception:
                task_session_context = ""
            
            # 构建完整的prompt（与传统模式一致）
            full_prompt = f"""
            {self.task_prompt}
            {history_context}
            {world_model_context}
            {task_session_context}

            决策补充规则:
            1. 如果 Briefing 为位置问答且记忆较新：任务规划不要输出 v_r_o/c_c_g；口述须与简报事实一致。转向记忆关节角由交流层单独执行，不写入本规划。
            2. 如果 World Model Briefing 显示“needs_confirmation=True”，只表示**记忆可信度不足需复核**，不是“当前相机一定没有目标”；抓取时仍以本次 v_r_o 的**当前画面实测**为准，不要用记忆状态反推物体不存在。
            3. 如果用户要找/抓某个目标，请把 world model 的最近位置当作搜索先验，不要完全忽略它。
            4. 如果 World Model Briefing 提供了 grasp_mode / grasp_mode_policy，抓取规划必须遵守当前抓取路线，不要假设未启用的另一条抓取方式。
            5. 同一轮流式输出里**禁止**输出两个完全相同的动作（func 与 param 一致），尤其是对同一 obj 的重复 v_r_o；一次 v_r_o 即可完成当前帧定位与后续局部搜索。
            6. 若用户仅说「找到/看见」而未要求闭合夹爪，规划到 v_r_o 即可，不要无故重复定位。
            7. **卸放/放回桌面**（用户已持物）：**禁止**仅 `e_p_a` + `c_c_g(1)`。无小参照物时优先 **`e_p_a(抓取准备位)`→`v_r_o(obj="桌面空旷卸放点")`→`c_c_g(1)`**；有小参照物时对参照物 `v_r_o` 再 `c_c_g(1)`。需要笛卡尔落点时可加 `m_t_p`/`m_a_p`。**勿**用「整桌/桌子」作普通检测 bbox 的 `v_r_o` 目标。
            8. **长任务不是固定六步模板**。如果用户要求连续处理多个目标、依次找多个物体、或“找完A再找B再放到C旁边”，动作流必须按用户子任务逐项展开；前一子任务成功后再进入下一子任务。任一关键定位/抓取失败时，必须停止该链后续夹爪/放置动作并说明原因，不得硬继续输出。

            用户指令: {user_instruction}

            请注意：为了支持流式输出，请在每个动作周围加上<ACTION>和</ACTION>标签，格式如下：

            <ACTION>
            {{
            "func": "函数名",
            "param": {{
                "参数名1": 参数值1,
                "参数名2": 参数值2
            }}
            }}
            </ACTION>

            如果是动作序列，请为每个动作都加上<ACTION>标签。

            现在开始处理用户指令：
            """
            
            _safe_print(f"🌊 开始流式LLM调用: {self.provider}/{self.model}")
            
            # 流式调用LLM
            for chunk in self.sdk.chat(
                provider=self.provider,
                model=self.model,
                prompt=full_prompt,
                stream=True,
                temperature=0.3,  # 与传统模式一致
                max_tokens=1500
            ):
                # 获取流式内容
                content = chunk['choices'][0]['delta']['content']
                self.stream_buffer += content
                self.current_full_response += content
                
                # 如果有chunk回调，调用它
                if chunk_callback and content:
                    chunk_callback(content)
                
                # 尝试从缓冲区解析动作
                self._parse_actions_from_buffer(action_callback)
            
            # 处理最后的缓冲区内容
            self._parse_actions_from_buffer(action_callback, final=True)

            # 兜底：如果没有解析到任何动作，尝试从完整响应中提取一次JSON
            if action_callback and self._stream_actions_parsed == 0:
                try:
                    fallback_json = self._extract_json_from_response(self.current_full_response or "")
                    if fallback_json:
                        fallback_data = json.loads(fallback_json)
                        dispatched = self._dispatch_action_data(fallback_data, action_callback)
                        if dispatched > 0:
                            self._stream_actions_parsed += dispatched
                            _safe_print(f"🎯 兜底解析成功，补充解析到 {dispatched} 个动作")
                except Exception as e:
                    _safe_print(f"⚠️ 兜底解析失败: {e}")

            if action_callback and self._stream_actions_parsed == 0:
                _safe_print("⚠️ 流式回复未解析到任何可执行动作（可能是输出格式不符合要求）")
            
            # 保存完整响应
            self.last_llm_response = self.current_full_response
            
            # 添加到历史记录
            if self.current_full_response.strip():
                self.add_to_history(user_instruction, self.current_full_response)
                _safe_print(f"✅ 流式任务规划完成，已保存到历史记录")
            
            # 调用完成回调
            if completion_callback:
                completion_callback(self.current_full_response)
                
        except Exception as e:
            _safe_print(f"❌ 流式LLM调用失败: {e}")
            raise Exception(f"流式任务规划失败: {e}")
    
    def _parse_actions_from_buffer(self, action_callback, final=False):
        """
        从缓冲区解析ACTION标签中的动作
        
        Args:
            action_callback: 动作回调函数
            final: 是否是最后一次解析
        """
        if not action_callback:
            return
            
        import re
        import json
        
        # 查找完整的ACTION标签
        action_pattern = r'<ACTION>(.*?)</ACTION>'
        matches = re.findall(action_pattern, self.stream_buffer, re.DOTALL)
        
        for match in matches:
            try:
                # 清理JSON字符串（兼容代码块/前后说明）
                raw_text = (match or "").strip()
                json_str = self._extract_json_from_response(raw_text)
                if not json_str:
                    continue

                action_data = json.loads(json_str)
                dispatched = self._dispatch_action_data(action_data, action_callback)
                if dispatched > 0:
                    self._stream_actions_parsed += dispatched
                    _safe_print(f"🎯 解析到动作: {dispatched} 个")
                    
            except json.JSONDecodeError as e:
                if final:
                    _safe_print(f"⚠️ JSON解析失败: {e}")
                # 非最终解析时忽略错误，可能数据不完整
                continue
            except Exception as e:
                if final:
                    _safe_print(f"⚠️ 解析ACTION失败: {e}")
                continue
        
        # 清理已处理的ACTION标签
        for match in matches:
            self.stream_buffer = self.stream_buffer.replace(f"<ACTION>{match}</ACTION>", "", 1)

    def try_handle_memory_query(self, user_instruction: str) -> Optional[Dict[str, Any]]:
        """
        对“某物体在哪”类问题做本地记忆直答，避免总是进入完整 LLM 规划链。
        """
        object_name = self._extract_memory_query_target(user_instruction)
        if not object_name:
            return None

        try:
            memory_query = self._get_memory_query()
            selected_instance = self._get_selected_instance_context()
            preferred_instance_id = str(selected_instance.get("instance_id", "") or "").strip()
            result = memory_query.query_object_location(
                object_name,
                preferred_instance_id=preferred_instance_id or None,
            )
        except Exception:
            return None

        answer = str(result.get("answer", "") or "")
        self.last_llm_response = answer

        return {
            "user_instruction": user_instruction,
            "task_plan": {
                "func": "memory_query",
                "param": {"object_name": object_name},
                "local_handled": True,
            },
            "execution_result": {
                "success": bool(result.get("success", False)),
                "message": answer,
                "memory_query": result,
                "local_handled": True,
            },
            "llm_response": answer,
            "timestamp": time.time(),
        }

    @staticmethod
    def _instruction_asks_global_seen_summary(text: str) -> bool:
        """「总结一下你刚才看到了什么」等：要复述 world model，而非单物体检索。"""
        t = str(text or "").strip().replace("？", "?")
        if not t or "没看到" in t or "看不见" in t:
            return False
        summary_verbs = (
            "总结",
            "归纳",
            "汇总",
            "梳理",
            "回顾",
            "说说",
            "讲讲",
            "描述一下",
            "列一下",
            "罗列",
        )
        if not any(v in t for v in summary_verbs):
            return False
        return any(
            x in t
            for x in (
                "看到",
                "看见",
                "观察到",
                "注意到",
                "扫描",
                "发现",
                "主动感知",
                "世界模型",
                "记忆",
            )
        )

    def build_world_model_context(self, user_instruction: str) -> str:
        """
        为高层规划器构建 world model 上下文。

        作用：
        - 让 LLM 规划时不再对环境状态“失明”
        - 给出记忆是否新鲜、是否建议确认、目标最近方位等信息
        """
        text = str(user_instruction or "").strip()
        if not text:
            return ""

        if self._instruction_asks_global_seen_summary(text):
            try:
                mq = self._get_memory_query()
                ee = self._get_event_engine()
                digest = mq.build_global_memory_brief_for_dialogue(event_engine=ee)
                return f"""
        ## World Model Briefing
        - status: available
        - scope: global_environment_memory
        - instruction_intent: summarize_recent_perception
        - policy: 用户要总结环境里「看到/记录过」的内容。请只根据下列摘要口语化回答，不要编造摘要中不存在的物体。若摘要连续为空或写「暂无」，才可说明近期库内还没有观测并建议开启主动感知或看当前画面。

        {digest}
        """

            except Exception as e:
                return f"""
        ## World Model Briefing
        - status: unavailable
        - reason: {e}
        """

        selected_instance = self._get_selected_instance_context()
        target_object = self._extract_referenced_object(text)
        preferred_instance_id = str(selected_instance.get("instance_id", "") or "").strip()
        if not target_object:
            target_object = str(selected_instance.get("canonical_name", "") or "").strip()
        if not target_object:
            return ""

        try:
            memory_query = self._get_memory_query()
            result = memory_query.query_object_location(
                target_object,
                preferred_instance_id=preferred_instance_id or None,
            )
            event_engine = self._get_event_engine()
            recent_events_summary = event_engine.build_recent_events_summary(object_name=target_object, limit=5)
        except Exception as e:
            return f"""
            ## World Model Briefing
            - status: unavailable
            - reason: {e}
            """

        intent = self._classify_instruction_intent(text)
        found = bool(result.get("found", False))
        needs_confirmation = bool(result.get("needs_confirmation", False))
        should_revisit = bool(result.get("should_revisit", False))
        confirmation_policy = str(result.get("confirmation_policy", "none") or "none")
        freshness_level = str(result.get("freshness_level", "unknown") or "unknown")
        confirmation_reasons = list(result.get("reasons", []) or [])
        grasp_runtime = self._get_grasp_runtime_context()
        grasp_mode = str(grasp_runtime.get("grasp_mode", "fixed") or "fixed")
        grasp_mode_label = "真实深度抓取" if grasp_mode == "depth" else "固定深度抓取"
        visual_profile = str(grasp_runtime.get("visual_profile", "default") or "default")
        visual_camera_mode = str(grasp_runtime.get("visual_camera_mode", "stereo") or "stereo")
        calibration_profile = str(grasp_runtime.get("calibration_profile", "default") or "default")
        visual_route_label = "真实深度视觉链路" if visual_profile == "depth" else "常规视觉链路"

        if intent == "location_query":
            if found and not needs_confirmation:
                policy = (
                    "这是位置问答，且记忆较新。回答必须与简报中的 last_answer、scene_sector、viewpoint、时间戳、"
                    "memory_joint_pose_deg 等字段一致，禁止编造库内不存在的细节。"
                    "机械臂转向记忆视角由记忆问答链路的 motion_orientation 触发，不要与任务规划里的动作 JSON 混为一谈；"
                    "任务规划侧不要输出 v_r_o/c_c_g。若仅需语音说明，用 t_s_a。"
                )
            elif found and needs_confirmation:
                if confirmation_policy == "required":
                    policy = "这是位置问答，且当前记忆已明确要求复看确认。不要把旧记忆当成强事实，应优先先确认，再给用户最终结论。"
                else:
                    policy = "这是位置问答，但记忆开始变旧或置信度偏软。优先给出保守的记忆回答，并说明可以继续确认；若用户要求确认，则应按记忆方向复看。"
            else:
                policy = "这是位置问答，但当前没有可用记忆。优先用 t_s_a 告诉用户暂时没有记录，并可建议稍后帮用户再看。"
        elif intent in ("check_query", "find_task"):
            no_grasp_chain = (
                "若用户**仅**表达找/有没有/看一下（未出现抓、拿、夹、取、拿起等）：动作规划须**短**，"
                "**禁止** `c_c_g`；**不要**默认套用抓取前置长链（抓取准备位→大幅关节到记忆角→`v_r_o`），"
                "记忆关节角主要用于语音说明方位，不必为纯找人把臂摆成抓取逼近姿态。"
            )
            if found and not needs_confirmation:
                policy = (
                    "用户在找/确认目标。可以把 world model 记忆当作强先验，用于缩小搜索方向；若需要函数规划，优先参考该目标最近所在扇区。"
                    + no_grasp_chain
                )
            elif found and needs_confirmation:
                policy = (
                    "用户在找/确认目标，但当前记忆需要复核。规划时应把记忆当作弱先验，优先先确认，再给出结论或执行后续动作。"
                    + no_grasp_chain
                )
            else:
                policy = (
                    "用户在找/确认目标，但目前没有记忆记录。规划时不要假设已知位置，应把条件视为不满足，需要先重新获取目标位置。"
                    + no_grasp_chain
                )
        elif intent == "grasp_task":
            if found and not needs_confirmation:
                policy = f"用户要抓取/拿起目标。可以把记忆位置作为抓取先验，但实际执行前仍应进行视觉定位。当前抓取模式为{grasp_mode_label}，规划时不要假设另一条抓取路线。"
            elif found and needs_confirmation:
                policy = f"用户要抓取/拿起目标，但当前记忆已经不足以直接抓。条件不满足，必须先重新获取目标位置：先结合当前画面确认；若当前画面仍不能确认，再在抓取姿态附近做局部搜索，然后才能决定是否继续抓取。当前抓取模式为{grasp_mode_label}。"
            else:
                policy = f"用户要抓取/拿起目标，但目前没有记忆记录。条件不满足，必须先重新获取目标位置：先看当前画面；若当前画面没有目标，再在抓取姿态附近做局部搜索，不要直接规划夹爪闭合。当前抓取模式为{grasp_mode_label}。"
        elif intent == "place_task":
            if found:
                policy = f"用户在卸放/放回。可参考记忆中的扇区与关节角先对准工作区再规划落点，避免只在准备位悬空张嘴。当前抓取模式为{grasp_mode_label}。"
            else:
                policy = f"卸放任务但记忆无稳定落点：用当前画面或小步移动找台面空旷处再张开。当前抓取模式为{grasp_mode_label}。"
        else:
            policy = "如该指令涉及目标物体，请参考 world model 记忆作为环境上下文，不要忽略时间与方位信息。"

        grasp_memory_condition = "memory_ready"
        if intent == "grasp_task":
            grasp_memory_condition = "memory_ready" if (found and not needs_confirmation) else "relocalization_required"

        mjp = result.get("memory_joint_pose")
        mjp_line = ""
        motion_sequencing_hint = ""
        if isinstance(mjp, (list, tuple)) and len(mjp) >= 6:
            try:
                fmt = ",".join(f"{float(mjp[i]):.2f}" for i in range(6))
                mjp_line = f"\n        - memory_joint_pose_deg: [{fmt}]"
            except (TypeError, ValueError):
                mjp_line = ""
        if mjp_line.strip() and intent in ("find_task", "grasp_task", "place_task", "general"):
            if intent == "find_task":
                motion_sequencing_hint = (
                    "\n        - motion_sequencing_hint: 上表 memory_joint_pose_deg 为「上次看到该目标时」的六轴角（度），"
                    "**仅作口头方位参考**。本意图为**纯找物/确认**（非抓取）：**禁止** `c_c_g`；"
                    "**不要**默认输出 `e_p_a(抓取准备位)`→大幅 `c_a_j` 逼近该角→`v_r_o` 的抓取前置链；"
                    "优先在**当前姿态**或**单次** `e_p_a(抓取准备位)` 后直出 `v_r_o(target_object)` 完成检测与说明。"
                    "仅当 Briefing/画面表明当前完全看不到工作区时，才允许 1～2 步**小幅** `c_a_j` 扫视后再 `v_r_o`。"
                )
            else:
                motion_sequencing_hint = (
                    "\n        - motion_sequencing_hint: 上表 memory_joint_pose_deg 为「上次看到该目标时」的六轴角（度）。"
                    "若指令含「抓取/拿起/拿回抓取准备位」等**抓取类**长链：建议 `e_p_a(抓取准备位)` → 用 `c_a_j` 逼近上述角度（可拆多步、单次勿超安全幅值）→ `v_r_o(target_object)` → 必要时 `c_c_g`；"
                    "若当帧 `v_r_o` 未检出，在近景可抓取工作区内用小幅 `c_a_j` 左右/俯仰扫 1～3 个邻近姿态后再 `v_r_o`，成功后更新记忆；收尾再 `e_p_a(抓取准备位)`。"
                )

        if grasp_mode == "depth":
            grasp_mode_policy = "当前抓取路线是“真实深度抓取”。规划抓取时，应默认 v_r_o 会优先使用深度相机进行像素到3D定位；不要再把固定 grasp_depth 当成主路线。"
        else:
            grasp_mode_policy = "当前抓取路线是“固定深度抓取”。规划抓取时，应默认 v_r_o 走固定深度/固定工作平面路线；不要假设已经具备真实深度定位。"

        return f"""
        ## World Model Briefing
        - status: available
        - instruction_intent: {intent}
        - target_object: {target_object}
        - selected_instance_id: {preferred_instance_id or "none"}
        - selected_instance_label: {selected_instance.get("instance_label", "") or "none"}
        - memory_found: {found}
        - needs_confirmation: {needs_confirmation}
        - should_revisit: {should_revisit}
        - confirmation_policy: {confirmation_policy}
        - freshness_level: {freshness_level}
        - confirmation_reasons: {confirmation_reasons}
        - last_answer: {result.get("answer", "无")}
        - source: {result.get("source", "unknown")}
        - instance_id: {result.get("instance_id", "unknown")}
        - instance_label: {result.get("instance_label", "unknown")}
        - scene_sector: {result.get("scene_sector", "unknown")}
        - scene_label: {result.get("scene_label", "unknown")}
        - viewpoint_id: {result.get("viewpoint_id", "unknown")}
        {mjp_line}
        {motion_sequencing_hint}
        - timestamp: {result.get("timestamp", "unknown")}
        - confidence: {result.get("confidence", "unknown")}
        - grasp_mode: {grasp_mode}
        - grasp_mode_label: {grasp_mode_label}
        - visual_profile: {visual_profile}
        - visual_camera_mode: {visual_camera_mode}
        - calibration_profile: {calibration_profile}
        - visual_route_label: {visual_route_label}
        - grasp_depth_mm: {grasp_runtime.get("grasp_depth", "unknown")}
        - depth_camera_provider: {grasp_runtime.get("depth_camera_provider", "unknown")}
        - depth_invalid_fallback: {grasp_runtime.get("depth_invalid_fallback", "unknown")}
        - recent_events:
        {recent_events_summary}
        - grasp_memory_condition: {grasp_memory_condition}
        - suggested_policy: {policy}
        - grasp_mode_policy: {grasp_mode_policy}
        - perception_priority: 一旦发生 v_r_o 或当前相机分析，**以本轮实测画面与执行结果为准**；needs_confirmation 仅描述记忆是否需复核，不得用来否定「检测已成功但电机下发失败」等情况。
        """

    def _get_grasp_runtime_context(self) -> Dict[str, Any]:
        """读取当前运行态抓取模式，供高层规划注入 prompt。"""
        try:
            embodied_internal = horizon_gateway.get_embodied_internal_module()
            getter = getattr(embodied_internal, "_get_grasp_params", None)
            if callable(getter):
                params = dict(getter() or {})
                return {
                    "grasp_mode": str(params.get("grasp_mode", "fixed") or "fixed"),
                    "grasp_depth": float(params.get("grasp_depth", 300.0) or 300.0),
                    "visual_profile": str(params.get("visual_profile", "default") or "default"),
                    "visual_camera_mode": str(params.get("visual_camera_mode", "stereo") or "stereo"),
                    "calibration_profile": str(params.get("calibration_profile", "default") or "default"),
                    "depth_camera_provider": str(params.get("depth_camera_provider", "orbbec") or "orbbec"),
                    "depth_invalid_fallback": str(params.get("depth_invalid_fallback", "fixed") or "fixed"),
                }
        except Exception:
            pass
        return {
            "grasp_mode": "fixed",
            "grasp_depth": 300.0,
            "visual_profile": "default",
            "visual_camera_mode": "stereo",
            "calibration_profile": "default",
            "depth_camera_provider": "orbbec",
            "depth_invalid_fallback": "fixed",
        }

    def _get_memory_query(self):
        if self._memory_query is None:
            world_model_module = horizon_gateway.get_world_model_module()
            self._memory_query = world_model_module.MemoryQuery()
        return self._memory_query

    def _get_event_engine(self):
        if self._event_engine is None:
            world_model_module = horizon_gateway.get_world_model_module()
            self._event_engine = world_model_module.EventEngine()
        return self._event_engine

    def _is_gripper_open_only_instruction(self, text: str) -> bool:
        """
        仅控制夹爪张开、不涉及「卸放到桌面某点」的短指令。
        必须与 place_task 区分：否则本地规则会在 c_c_g(1) 前强插 v_r_o(桌面空旷卸放点)，
        用户说「松开假爪 / 松开夹爪」也会被迫走一整条视觉逼近链。
        """
        raw = str(text or "").strip()
        if not raw:
            return False
        s = raw.replace(" ", "").replace("　", "")
        for ch in " ，,。．？?!！、；;\"'「」":
            s = s.replace(ch, "")
        low = s.lower()
        if low in ("opengripper", "openclaw", "releasegripper", "openclawplease"):
            return True
        prefixes = ("请", "麻烦你", "麻烦", "你帮我", "帮我", "你")
        changed = True
        while changed and s:
            changed = False
            for p in prefixes:
                if s.startswith(p):
                    s = s[len(p) :]
                    changed = True
        exact = {
            "松开夹爪",
            "松开假爪",
            "松开手爪",
            "松开爪子",
            "张开夹爪",
            "张开假爪",
            "打开夹爪",
            "打开假爪",
            "夹爪张开",
            "夹爪松开",
            "假爪松开",
            "松夹爪",
            "张夹爪",
        }
        if s in exact:
            return True
        # 松开/张开/打开 + 可选「了」+ 夹爪|假爪|手爪|爪子
        if re.match(r"^(松开|张开|打开)了?(夹爪|假爪|手爪|爪子)$", s):
            return True
        if re.match(r"^(松|张|开)了?(夹爪|假爪|手爪)$", s):
            return True
        return False

    def _instruction_has_embodied_locate_intent(self, s: str) -> bool:
        """
        是否含「到现场找/搜寻」语义（区别于仅问记忆坐标的纯位置问答）。
        「帮我找…在哪」「找一下…然后看一下…」等必须能走 v_r_o，不可判成 location_query。
        """
        t = str(s or "").strip().lower()
        if not t:
            return False
        markers = (
            "帮我找",
            "找一下",
            "找找",
            "再帮我找",
            "再找一下",
            "重新找",
            "去找一下",
            "去找个",
        )
        if any(m in t for m in markers):
            return True
        if re.search(r"找.{0,140}?(在哪|在哪里|在哪儿)", t):
            return True
        if re.search(r"(帮我)?找到.{0,140}?(在哪|在哪里|在哪儿)", t):
            return True
        return False

    def _classify_instruction_intent(self, text: str) -> str:
        s = str(text or "").strip().lower()
        if not s:
            return "general"
        if self._is_gripper_open_only_instruction(text):
            return "gripper_open_only"
        motion_position_keywords = (
            "回到", "移动到", "去到", "转到", "放到", "设为", "设置到", "转到", "回初始", "回到初始"
        )
        embodied_locate = self._instruction_has_embodied_locate_intent(s)
        if any(k in s for k in ("在哪里", "在哪", "在哪儿", "where is", "where's")):
            if not embodied_locate:
                return "location_query"
        if ("位置" in s) and (not any(k in s for k in motion_position_keywords)):
            if not embodied_locate:
                return "location_query"
        if any(k in s for k in ("看一下", "看下", "确认", "还在不在")):
            if not embodied_locate:
                return "check_query"
        if "看看" in s:
            # 避免「找到X然后看看Y是否…」因含「看看」被判成纯 check_query，抢在 find_task 之前
            if embodied_locate:
                pass
            elif ("然后" in s or "接着" in s or "之后" in s) and ("找" in s or "找到" in s):
                pass
            else:
                return "check_query"
        # 卸放/放回：优先于「抓取」类关键词，避免「把抓到的…放回去」被误判成纯抓取链
        # 勿用单独「松开」「release」等过宽词，易把「松开假爪」误判成卸放；夹爪类短句交给 gripper_open_only
        place_markers = (
            "放回桌面",
            "放回桌上",
            "放回桌子",
            "放回到桌面",
            "放回到桌上",
            "放回到桌子",
            "放到桌面",
            "放到桌上",
            "放到桌子",
            "放进",
            "放入",
            "放到",
            "放在",
            "放下去",
            "放下来",
            "卸下",
            "卸放",
            "摆上",
            "搁在",
            "里面",
            "旁边",
            "边上",
            "松手放下",
            "松手放",
            "放手放到",
            "放到地上",
            "putdown",
            "placeon",
            "placeonthe",
        )
        if any(k in s for k in place_markers):
            return "place_task"
        if any(k in s for k in ("抓取", "抓住", "抓起来", "拿起", "拿一下", "拿起来", "夹取", "夹起来", "拾取", "捡起", "递给我", "交给我", "拿给我")):
            return "grasp_task"
        if any(k in s for k in ("找到", "找一下", "找找", "帮我找")):
            return "find_task"
        return "general"

    @staticmethod
    def _is_pure_find_memory_intent_text(normalized: str) -> bool:
        t = str(normalized or "").strip()
        if not t:
            return False
        if any(
            k in t
            for k in (
                "抓取",
                "抓住",
                "抓起来",
                "拿起",
                "拿一下",
                "拿起来",
                "夹取",
                "夹起来",
                "拾取",
                "捡起",
                "递给我",
                "交给我",
                "拿给我",
            )
        ):
            return False
        if re.search(
            r"(?:然后|接着|随后|之后)[^。,，]{0,48}?(?:抓|拿起|夹取|拾取|捡起|取起|递给我|交给我|拿给我)",
            t,
        ):
            return False
        return True

    def _extract_memory_query_target(self, instruction: str) -> Optional[str]:
        text = str(instruction or "").strip()
        if not text:
            return None

        normalized = text.replace("？", "?").replace("。", "").replace("，", ",").strip()
        lowered = normalized.lower()

        cn_patterns = [
            r"(?:你|您)(?:有)?(?:看到|看见)(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
            r"(?:你|您)?(?:请)?(?:帮我)?(?:找一下|找找|找到|找)(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
            r"(?:请问|帮我看看|帮我找一下|帮我找找|告诉我)?(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
            r"(?:请告诉我|告诉我|我想知道)?(.+?)的位置\s*[吗呢呀]?\s*$",
        ]
        cn_tail_patterns = [
            r"(?:你|您)?(?:请)?(?:帮我)(?:找一下|找找|找到)(.+)\s*$",
            r"^找一下(.+)\s*$",
            r"^找找(.+)\s*$",
        ]
        en_patterns = [
            r"where is (.+)$",
            r"where's (.+)$",
        ]

        for pattern in cn_patterns:
            match = re.search(pattern, normalized)
            if match:
                target = self._normalize_object_name(match.group(1))
                if target:
                    return target

        if self._is_pure_find_memory_intent_text(normalized):
            for pattern in cn_tail_patterns:
                match = re.search(pattern, normalized)
                if match:
                    target = self._normalize_object_name(match.group(1))
                    if target:
                        return target

        for pattern in en_patterns:
            match = re.search(pattern, lowered)
            if match:
                target = self._normalize_object_name(match.group(1))
                if target:
                    return target

        return None

    def _trim_compound_task_tail(self, fragment: str) -> str:
        """「找到X然后抓取…」类复合句：物体名只取第一个子任务片段。"""
        raw = str(fragment or "").strip()
        if not raw:
            return ""
        for tok in ("然后", "接着", "随后", "之后", "再", "最后", "并且", "以及", ","):
            idx = raw.find(tok)
            if idx > 0:
                raw = raw[:idx].strip()
        return raw.strip(" ，。,.")

    def _extract_referenced_object(self, instruction: str) -> Optional[str]:
        memory_target = self._extract_memory_query_target(instruction)
        if memory_target:
            return memory_target

        text = str(instruction or "").strip()
        if not text:
            return None

        compound_find = re.search(
            r"(?:找到|找一下|找找|帮我找)(.+?)(?:然后|接着|随后|之后|再|并且|以及)",
            text,
        )
        if compound_find:
            frag = self._trim_compound_task_tail(compound_find.group(1))
            target = self._normalize_object_name(frag)
            if target:
                return target

        patterns = [
            r"(?:抓取|抓住|拿起|拿一下|夹取|拾取|捡起|找到|找一下|找找|帮我找|看看|确认一下|确认|检查一下)(.+?)(?:吧|呀|啊|呢|。|，|,|$)",
            r"(?:把)(.+?)(?:拿起来|抓起来|找到|看一下|确认一下|递给我|交给我|拿给我|给我)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text)
            if match:
                frag = self._trim_compound_task_tail(match.group(1))
                target = self._normalize_object_name(frag)
                if target:
                    return target

        selected = self._get_selected_instance_context()
        if selected and self._looks_like_selected_instance_followup(text):
            fallback = str(selected.get("canonical_name", "") or selected.get("instance_label", "") or "").strip()
            if fallback:
                return fallback

        return None

    def _get_selected_instance_context(self) -> Dict[str, Any]:
        try:
            payload = dict(getattr(self, "_task_session_prompt_context", {}) or {})
        except Exception:
            payload = {}
        selected = dict(payload.get("selected_instance", {}) or {})
        if not selected:
            return {}
        instance_id = str(selected.get("instance_id", "") or payload.get("selected_instance_id", "") or "").strip()
        if instance_id:
            selected["instance_id"] = instance_id
        canonical_name = str(selected.get("canonical_name", "") or payload.get("primary_object", "") or "").strip()
        if canonical_name:
            selected["canonical_name"] = canonical_name
        label = str(selected.get("instance_label", "") or payload.get("selected_instance_label", "") or "").strip()
        if label:
            selected["instance_label"] = label
        return selected

    @staticmethod
    def _looks_like_selected_instance_followup(text: str) -> bool:
        t = str(text or "").strip()
        if not t:
            return False
        return any(
            token in t
            for token in (
                "那个", "这个", "它", "该", "刚才", "刚刚", "之前", "继续", "再",
                "拿给我", "拿起来", "抓起来", "抓一下", "再确认", "确认一下", "看看", "看一下",
            )
        )

    def _normalize_object_name(self, text: str) -> Optional[str]:
        return normalize_object_reference_optional(text)
    
    def _validate_action(self, action_data: dict) -> bool:
        """
        验证动作数据格式
        
        Args:
            action_data: 动作数据字典
            
        Returns:
            bool: 是否有效
        """
        required_fields = ['func', 'param']
        return all(field in action_data for field in required_fields)

    def _dispatch_action_data(self, action_data: dict, action_callback) -> int:
        """
        将解析出的JSON分发为动作回调，兼容单动作和sequence动作序列。

        Args:
            action_data: 解析后的动作数据
            action_callback: 动作回调函数

        Returns:
            int: 成功分发的动作数量
        """
        if not action_callback or not isinstance(action_data, dict):
            return 0

        dispatched = 0

        # 单动作：{"func": "...", "param": {...}}
        if self._validate_action(action_data):
            action_callback(action_data)
            print(f"🎯 解析到动作: {action_data.get('func', '未知')}")
            return 1

        # 序列动作：{"sequence":[{"func":"...","param":{...}}, ...]}
        sequence = action_data.get("sequence", None)
        if isinstance(sequence, list):
            for idx, action in enumerate(sequence):
                if isinstance(action, dict) and self._validate_action(action):
                    action_callback(action)
                    dispatched += 1
                else:
                    print(f"⚠️ 忽略非法序列动作[{idx}]: {action}")
            return dispatched

        return 0


class MiddleLevelTaskParser:
    """
    中层任务解析器：解析LLM返回的函数调用JSON，直接执行对应函数
    """
    
    def __init__(self, control_mode="real_only"):
        """
        初始化中层任务解析器
        
        Args:
            control_mode: 控制模式 ("real_only", "simulation_only", "both")
        """
        self.control_mode = control_mode
        
        # 根据控制模式导入相应的函数模块
        if control_mode == "real_only":
            from . import embodied_func
            self.real_func = embodied_func
            self.mujoco_func = None
            _safe_print("[REAL] 中层解析器: 仅使用真实机械臂控制")
            
        elif control_mode == "simulation_only":
            from . import embodied_mujoco_func
            self.real_func = None
            self.mujoco_func = embodied_mujoco_func
            _safe_print("[SIM] 中层解析器: 仅使用MuJoCo仿真控制")
            
        elif control_mode == "both":
            from . import embodied_func
            from . import embodied_mujoco_func
            self.real_func = embodied_func
            self.mujoco_func = embodied_mujoco_func
            _safe_print("[REAL+SIM] 中层解析器: 同时使用真实机械臂和MuJoCo仿真")
            
        else:
            raise ValueError(f"不支持的控制模式: {control_mode}")
        self._last_function_error = ""
        self._last_function_diagnostic = {}

    def _reset_last_function_state(self):
        self._last_function_error = ""
        self._last_function_diagnostic = {}

    def _extract_runtime_diagnostic(self, func_module, function_name: str) -> Dict[str, Any]:
        if function_name not in {"e_p_a", "c_a_j"}:
            return {}
        try:
            internal_mod = getattr(func_module, "embodied_internal", None)
            getter = getattr(internal_mod, "_get_last_motion_execution_report", None)
            if callable(getter):
                return dict(getter() or {})
        except Exception:
            pass
        return {}

    def _format_runtime_diagnostic_text(self, diagnostic: Dict[str, Any]) -> str:
        if not isinstance(diagnostic, dict) or not diagnostic:
            return ""
        stage = str(diagnostic.get("stage", "") or "").strip()
        error = str(diagnostic.get("error", "") or "").strip()
        exception_type = str(diagnostic.get("exception_type", "") or "").strip()
        exception_message = str(diagnostic.get("exception_message", "") or "").strip()
        motion_report = diagnostic.get("motion_report")
        if isinstance(motion_report, dict) and motion_report:
            nested = self._format_runtime_diagnostic_text(motion_report)
            if nested:
                return nested
        parts = []
        if stage:
            parts.append(f"阶段={stage}")
        if error:
            parts.append(error)
        if exception_type and exception_message:
            parts.append(f"{exception_type}: {exception_message}")
        elif exception_message:
            parts.append(exception_message)
        return "；".join(parts)
    
    def parse_and_execute(
        self,
        function_call_json: Dict[str, Any],
        before_action_callback=None,
    ) -> Dict[str, Any]:
        """
        解析函数调用JSON并执行对应函数，支持单个动作和动作序列
        
        Args:
            function_call_json: 高层决策器返回的函数调用JSON
            
        Returns:
            dict: 执行结果，包含序列执行的详细信息
        """
        if "error" in function_call_json:
            return {"success": False, "error": function_call_json["error"]}
        
        # 检查是单个动作还是动作序列
        if "sequence" in function_call_json:
            # 动作序列执行
            return self._execute_action_sequence(
                function_call_json["sequence"],
                before_action_callback=before_action_callback,
            )
        elif "func" in function_call_json and "param" in function_call_json:
            # 单个动作执行（向后兼容）
            function_name = function_call_json.get("func", "")
            parameters = function_call_json.get("param", {})
            if before_action_callback:
                try:
                    before_action_callback(
                        {
                            "func": function_name,
                            "param": parameters,
                            "action_index": 1,
                            "total_actions": 1,
                        }
                    )
                except Exception:
                    pass
            return self._execute_single_action(function_name, parameters)
        else:
            return {"success": False, "error": "JSON格式错误：缺少必要字段"}
    
    def _execute_action_sequence(self, action_sequence: list, before_action_callback=None) -> Dict[str, Any]:
        """
        执行动作序列（基于实际到位检测）
        
        Args:
            action_sequence: 动作序列列表
            
        Returns:
            dict: 序列执行结果
        """
        total_actions = len(action_sequence)
        print(f"🎯 开始执行动作序列，共 {total_actions} 个动作（基于实际到位检测）")
        
        sequence_results = []
        overall_success = True
        executed_count = 0
        
        for i, action in enumerate(action_sequence):
            action_index = i + 1
            function_name = action.get("func", "")
            parameters = action.get("param", {})
            
            print(f"\n📋 [{action_index}/{total_actions}] 执行动作: {function_name}")
            print(f"📋 动作参数: {parameters}")

            if before_action_callback:
                try:
                    before_action_callback(
                        {
                            "func": function_name,
                            "param": parameters,
                            "action_index": action_index,
                            "total_actions": total_actions,
                        }
                    )
                except Exception:
                    pass
            
            # 执行单个动作（函数内部会等待到位）
            action_result = self._execute_single_action(function_name, parameters)
            action_result["action_index"] = action_index
            action_result["total_actions"] = total_actions
            sequence_results.append(action_result)
            executed_count += 1
            
            if action_result["success"]:
                print(f"✅ [{action_index}/{total_actions}] 动作执行完成并到位")
            else:
                print(f"❌ [{action_index}/{total_actions}] 动作执行失败: {action_result.get('error', '未知错误')}")
                overall_success = False
                # 如果某个动作失败，停止执行后续动作
                print(f"⚠️ 由于动作失败，停止执行剩余 {total_actions - executed_count} 个动作")
                break
            
            # 动作完成后立即开始下一个（基于实际到位检测，无需额外等待）
            if action_index < total_actions:
                print(f"➡️ [{action_index}/{total_actions}] 动作已到位，立即开始下一动作")
        
        # 构建序列执行结果
        result = {
            "success": overall_success,
            "sequence_type": "action_sequence",
            "total_actions": total_actions,
            "executed_actions": executed_count,
            "sequence_results": sequence_results,
            "message": f"动作序列{'执行完成' if overall_success else '执行失败'}，完成 {executed_count}/{total_actions} 个动作"
        }
        
        print(f"\n🎯 动作序列{'执行完成' if overall_success else '执行失败'}：{executed_count}/{total_actions}")
        return result
    
    def _execute_single_action(self, function_name: str, parameters: dict) -> Dict[str, Any]:
        """
        执行单个动作
        
        Args:
            function_name: 函数名
            parameters: 函数参数
            
        Returns:
            dict: 单个动作执行结果
        """
        _safe_print(f"🎯 中层解析器收到函数调用: {function_name}")
        _safe_print(f"📋 函数参数: {parameters}")
        
        try:
            results = {}
            overall_success = False
            target_label = "真实机械臂"
            if str(function_name or "").strip() in {"t_s_a", "v_s_a"}:
                target_label = "交流/语音（非机械臂运动）"
            
            # 根据控制模式执行函数
            if self.control_mode == "real_only" and self.real_func:
                success = self._execute_function(self.real_func, function_name, parameters, target_label)
                results["real_arm"] = success
                overall_success = success
                
            elif self.control_mode == "simulation_only" and self.mujoco_func:
                success = self._execute_function(self.mujoco_func, function_name, parameters, "MuJoCo仿真")
                results["simulation"] = success
                overall_success = success
                
            elif self.control_mode == "both":
                # 同时控制模式
                real_success = False
                sim_success = False
                
                if self.real_func:
                    real_success = self._execute_function(self.real_func, function_name, parameters, target_label)
                    results["real_arm"] = real_success
                
                if self.mujoco_func:
                    sim_success = self._execute_function(self.mujoco_func, function_name, parameters, "MuJoCo仿真")
                    results["simulation"] = sim_success
                
                # 同时控制模式下，只要真实机械臂成功就算成功
                overall_success = real_success
                
                if real_success and sim_success:
                    _safe_print("✅ 真实机械臂和MuJoCo仿真都执行成功")
                elif real_success:
                    _safe_print("✅ 真实机械臂执行成功，MuJoCo仿真执行失败")
                elif sim_success:
                    _safe_print("⚠️ MuJoCo仿真执行成功，但真实机械臂执行失败")
                else:
                    _safe_print("❌ 真实机械臂和MuJoCo仿真都执行失败")
            
            result = {
                "success": overall_success,
                "func": function_name,
                "param": parameters,
                "results": results,
                "message": f"函数 {function_name} 在{self._get_mode_text()}执行{'成功' if overall_success else '失败'}"
            }
            if not overall_success and str(self._last_function_error or "").strip():
                result["error"] = str(self._last_function_error or "").strip()
            if isinstance(self._last_function_diagnostic, dict) and self._last_function_diagnostic:
                result["runtime_diagnostic"] = dict(self._last_function_diagnostic)
            if function_name == "v_r_o":
                try:
                    embodied_internal = horizon_gateway.get_embodied_internal_module()
                    getter = getattr(embodied_internal, "_get_last_grasp_conversion_report", None)
                    if callable(getter):
                        depth_diagnostics = dict(getter() or {})
                        if depth_diagnostics:
                            result["depth_diagnostics"] = depth_diagnostics
                except Exception:
                    pass
            return result
            
        except Exception as e:
            return {
                "success": False,
                "func": function_name,
                "param": parameters,
                "error": f"函数执行异常: {str(e)}"
            }
    
    def _execute_function(self, func_module, function_name, parameters, target_name):
        """
        执行单个函数模块中的函数
        
        Args:
            func_module: 函数模块
            function_name: 函数名
            parameters: 函数参数
            target_name: 目标名称（用于日志）
            
        Returns:
            bool: 执行是否成功
        """
        self._reset_last_function_state()
        try:
            # 检查函数是否存在
            if not hasattr(func_module, function_name):
                self._last_function_error = f"{target_name}: 未找到函数 {function_name}"
                _safe_print(f"❌ {self._last_function_error}")
                return False
            
            # 获取函数对象
            func = getattr(func_module, function_name)
            
            # 调用函数
            _safe_print(f"🚀 执行{target_name}函数: {function_name}({parameters})")
            success = func(**parameters)
            
            if success:
                _safe_print(f"✅ {target_name}: 函数 {function_name} 执行成功")
            else:
                diagnostic = self._extract_runtime_diagnostic(func_module, function_name)
                diagnostic_text = self._format_runtime_diagnostic_text(diagnostic)
                self._last_function_diagnostic = diagnostic
                self._last_function_error = f"{target_name}: 函数 {function_name} 执行失败"
                if diagnostic_text:
                    self._last_function_error = f"{self._last_function_error}，{diagnostic_text}"
                _safe_print(f"❌ {self._last_function_error}")
                
            return success
            
        except TypeError as e:
            self._last_function_error = f"{target_name}: 函数参数错误 - {str(e)}"
            _safe_print(f"❌ {self._last_function_error}")
            return False
        except Exception as e:
            diagnostic = self._extract_runtime_diagnostic(func_module, function_name)
            self._last_function_diagnostic = diagnostic
            self._last_function_error = f"{target_name}: 函数执行异常 - {str(e)}"
            diagnostic_text = self._format_runtime_diagnostic_text(diagnostic)
            if diagnostic_text:
                self._last_function_error = f"{self._last_function_error}；底层诊断：{diagnostic_text}"
            _safe_print(f"❌ {self._last_function_error}")
            return False
    
    def _get_mode_text(self):
        """获取控制模式的中文描述"""
        mode_map = {
            "real_only": "真实机械臂",
            "simulation_only": "MuJoCo仿真",
            "both": "真实机械臂和仿真"
        }
        return mode_map.get(self.control_mode, "未知模式")


class HierarchicalDecisionSystem:
    """
    分层决策系统主控制器
    整合高层、中层、底层的完整决策流程
    """
    
    def __init__(self, provider="alibaba", model="qwen-turbo", control_mode="real_only", config_path=None):
        """
        初始化分层决策系统
        
        Args:
            provider: LLM提供商
            model: LLM模型名称
            control_mode: 控制模式 ("real_only", "simulation_only", "both")
            config_path: 配置文件路径
        """
        self.control_mode = control_mode
        self.high_level_planner = HighLevelPlanner(provider=provider, model=model, config_path=config_path)
        self.middle_level_parser = MiddleLevelTaskParser(control_mode=control_mode)
        
    
    def _get_mode_description(self, mode):
        """获取控制模式描述"""
        mode_map = {
            "real_only": "仅真实机械臂",
            "simulation_only": "仅MuJoCo仿真", 
            "both": "同时控制真实机械臂和仿真"
        }
        return mode_map.get(mode, "未知模式")

    def _flatten_task_plan_actions(self, task_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
        """统一提取单动作/动作序列中的动作列表。"""
        if not isinstance(task_plan, dict):
            return []
        if isinstance(task_plan.get("sequence"), list):
            return [a for a in task_plan["sequence"] if isinstance(a, dict)]
        if "func" in task_plan and "param" in task_plan:
            return [task_plan]
        return []

    @staticmethod
    def _is_desktop_like_vro_target(obj: Any) -> bool:
        """整桌/空旷卸放类目标；不误伤「桌面上的某小物体」等带参照物的描述。"""
        raw = str(obj or "").strip()
        if not raw:
            return False
        t = raw.lower()
        compact = "".join(t.split())

        table_whole = {"桌子", "桌面", "桌板", "台面", "table", "desk"}
        if compact in table_whole or t in table_whole:
            return True

        phrases = (
            "桌面空旷",
            "桌面空旷处",
            "桌面空旷卸放点",
            "空旷卸放点",
            "桌面卸放空旷",
            "整桌",
            "整张桌子",
            "整张桌",
            "empty_table_place",
            "table_place_empty",
        )
        return any(p in t for p in phrases)

    def _extract_place_target_spec(self, user_instruction: str) -> Dict[str, str]:
        text = str(user_instruction or "").strip()
        if not text:
            return {}
        compact = (
            text.replace(" ", "")
            .replace("\t", "")
            .replace("，", "")
            .replace("。", "")
            .replace(",", "")
            .replace(".", "")
        )
        if any(token in compact for token in ("桌面空白", "桌面空旷", "桌上空白", "桌上空旷", "空白的地方", "空旷的地方")):
            return {"mode": "empty_table", "target": ""}

        container_match = re.search(r"(?:放到|放进|放入|放回到|放回进)(.+?)(?:里面|里)", text)
        if container_match:
            target = self._normalize_object_name(container_match.group(1))
            if target:
                return {"mode": "container", "target": target}

        beside_match = re.search(r"(?:放到|放在|放回到)(.+?)(?:旁边|边上|旁)", text)
        if beside_match:
            target = self._normalize_object_name(beside_match.group(1))
            if target:
                return {"mode": "beside", "target": target}

        if any(token in compact for token in ("桌面", "桌上", "桌子")):
            return {"mode": "empty_table", "target": ""}
        return {}

    def _build_place_target_vro_label(self, spec: Dict[str, str]) -> str:
        mode = str((spec or {}).get("mode", "") or "").strip()
        target = str((spec or {}).get("target", "") or "").strip()
        if mode == "empty_table":
            return str(getattr(embodied_func, "PLACE_EMPTY_TABLE_VRO_LABEL", "") or "桌面空旷卸放点").strip()
        if mode == "container" and target:
            prefix = str(getattr(embodied_func, "PLACE_IN_CONTAINER_PREFIX", "__place_in_container__:") or "__place_in_container__:").strip()
            return f"{prefix}{target}"
        if mode == "beside" and target:
            prefix = str(getattr(embodied_func, "PLACE_BESIDE_OBJECT_PREFIX", "__place_beside_object__:") or "__place_beside_object__:").strip()
            return f"{prefix}{target}"
        return ""

    def _inject_place_release_approach_if_needed(
        self, user_instruction: str, task_plan: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool]:
        """
        卸放/放回类：若首次张开前缺少落点逼近，在首次 c_c_g(1) 前插入
        「抓取准备位 → v_r_o(放置目标)」，走 embodied_func 内放置像素链，
        而不是关节增量在准备位附近「假装卸放」。
        """
        planner = self.high_level_planner
        try:
            intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            intent = "general"
        if intent == "gripper_open_only":
            return task_plan, False
        if intent != "place_task":
            return task_plan, False
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False
        open_idx = self._first_c_c_g_action_index(actions, 1)
        if open_idx is None:
            return task_plan, False
        spec = self._extract_place_target_spec(user_instruction)
        place_obj = self._build_place_target_vro_label(spec)
        if not place_obj:
            return task_plan, False
        close_idx = self._first_c_c_g_action_index(actions[:open_idx], 0)
        segment_start = (close_idx + 1) if close_idx is not None else 0
        place_segment = actions[segment_start:open_idx]
        prefix_funcs = [str(a.get("func", "") or "").strip() for a in place_segment]
        if any(f in ("v_r_o", "m_t_p", "m_a_p") for f in prefix_funcs):
            return task_plan, False
        if open_idx > segment_start and str(actions[open_idx - 1].get("func", "") or "").strip() == "v_r_o":
            return task_plan, False

        prefix = actions[:segment_start]
        mid = actions[segment_start:open_idx]
        injected: List[Dict[str, Any]] = []
        has_epa_ready = any(
            str(a.get("func", "") or "").strip() == "e_p_a"
            and str((dict(a.get("param") or {}).get("a_n", "") or "")).strip() == "抓取准备位"
            for a in mid
        )
        if not has_epa_ready:
            injected.append({"func": "e_p_a", "param": {"a_n": "抓取准备位"}})
        injected.append({"func": "v_r_o", "param": {"obj": place_obj}})

        new_actions = prefix + mid + injected + actions[open_idx:]
        if len(new_actions) == 1:
            rebuilt: Dict[str, Any] = dict(new_actions[0])
        else:
            rebuilt = {"sequence": new_actions}
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    def _sanitize_place_desktop_vro_plan(
        self, user_instruction: str, task_plan: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool]:
        """将卸放链中的放置目标统一规范为内部放置标签，触发对应放置像素链。"""
        planner = self.high_level_planner
        try:
            intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            intent = "general"
        if intent == "gripper_open_only" or intent != "place_task":
            return task_plan, False
        spec = self._extract_place_target_spec(user_instruction)
        place_obj = self._build_place_target_vro_label(spec)
        if not place_obj:
            return task_plan, False
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False
        open_idx = self._first_c_c_g_action_index(actions, 1)
        if open_idx is None:
            return task_plan, False
        close_idx = self._first_c_c_g_action_index(actions[:open_idx], 0)
        segment_start = (close_idx + 1) if close_idx is not None else 0

        changed = False
        new_prefix: List[Dict[str, Any]] = []
        i = 0
        while i < open_idx:
            a = dict(actions[i] or {})
            fn = str(a.get("func", "") or "").strip()
            param = dict(a.get("param") or {})
            if i >= segment_start and fn == "v_r_o":
                cur = str(param.get("obj", "") or "").strip()
                should_replace = False
                mode = str(spec.get("mode", "") or "").strip()
                target = str(spec.get("target", "") or "").strip()
                if mode == "empty_table":
                    should_replace = self._is_desktop_like_vro_target(cur)
                elif mode in {"container", "beside"}:
                    should_replace = bool(target) and (cur == target or target in cur)
                if should_replace and cur != place_obj:
                    param = {**param, "obj": place_obj}
                    a["param"] = param
                    changed = True
                new_prefix.append(a)
                i += 1
                continue
            new_prefix.append(a)
            i += 1
        if not changed:
            return task_plan, False
        new_actions = new_prefix + actions[open_idx:]
        if len(new_actions) == 1:
            rebuilt = dict(new_actions[0])
        else:
            rebuilt = {"sequence": new_actions}
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    def _inject_memory_orientation_before_vro_if_needed(
        self, user_instruction: str, task_plan: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], bool]:
        """
        仅抓取类：若库里有该目标 memory_joint_pose，则在首次 v_r_o 前用**记忆六轴角**做一次 c_a_j。
        大模型常在 v_r_o 前乱写 c_a_j（左右反、角度不对）；若已有 c_a_j 也会删掉并改为记忆位姿。
        纯「找物」意图不注入，避免把臂拉到抓取逼近姿态。
        若前缀里已有笛卡尔逼近 m_t_p/m_a_p，则不覆盖（保留显式笛卡尔链）。
        """
        planner = self.high_level_planner
        try:
            intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            intent = "general"
        if intent not in {"grasp_task", "place_task"}:
            return task_plan, False

        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False
        if intent == "place_task" and self._first_c_c_g_action_index(actions, 0) is None:
            return task_plan, False
        vro_idx = self._first_action_func_index(actions, "v_r_o")
        if vro_idx is None:
            return task_plan, False

        prefix_funcs = [str(a.get("func", "") or "").strip() for a in actions[:vro_idx]]
        if any(f in ("m_t_p", "m_a_p") for f in prefix_funcs):
            return task_plan, False

        try:
            target_object = str(planner._extract_referenced_object(user_instruction) or "").strip()
        except Exception:
            target_object = ""
        if not target_object:
            return task_plan, False

        selected_instance = {}
        preferred_instance_id = ""
        try:
            selected_instance = dict(planner._get_selected_instance_context() or {})
            preferred_instance_id = str(selected_instance.get("instance_id", "") or "").strip()
        except Exception:
            selected_instance = {}
            preferred_instance_id = ""
        if selected_instance:
            selected_name = str(selected_instance.get("canonical_name", "") or "").strip()
            if selected_name and selected_name == target_object:
                preferred_instance_id = str(selected_instance.get("instance_id", "") or "").strip()

        try:
            memory_payload = dict(
                self.high_level_planner._get_memory_query().query_object_location(
                    target_object,
                    preferred_instance_id=preferred_instance_id or None,
                ) or {}
            )
        except Exception:
            memory_payload = {}

        mjp = memory_payload.get("memory_joint_pose")
        if not isinstance(mjp, (list, tuple)) or len(mjp) < 6:
            return task_plan, False
        try:
            pose = [float(mjp[i]) for i in range(6)]
        except (TypeError, ValueError):
            return task_plan, False

        new_prefix: List[Dict[str, Any]] = []
        for a in actions[:vro_idx]:
            fn = str(a.get("func", "") or "").strip()
            if fn == "c_a_j":
                continue
            new_prefix.append(dict(a))
        new_prefix.append({"func": "c_a_j", "param": {"j_a": pose, "du": 1.35}})
        new_actions = new_prefix + actions[vro_idx:]
        rebuilt: Dict[str, Any]
        if len(new_actions) == 1:
            rebuilt = dict(new_actions[0])
        else:
            rebuilt = {"sequence": new_actions}
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    def _annotate_task_plan_with_selected_instance(
        self,
        user_instruction: str,
        task_plan: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], bool]:
        planner = self.high_level_planner
        selected = dict(getattr(planner, "_get_selected_instance_context", lambda: {})() or {})
        preferred_instance_id = str(selected.get("instance_id", "") or "").strip()
        canonical_name = str(selected.get("canonical_name", "") or "").strip()
        instance_label = str(selected.get("instance_label", "") or "").strip()
        if not preferred_instance_id or not canonical_name:
            return task_plan, False
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False
        changed = False
        new_actions: List[Dict[str, Any]] = []
        referenced_object = str(planner._extract_referenced_object(user_instruction) or "").strip()
        for action in actions:
            item = dict(action or {})
            func_name = str(item.get("func", "") or "").strip()
            param = dict(item.get("param", {}) or {})
            if func_name == "v_r_o":
                obj = str(param.get("obj", "") or "").strip()
                if (not obj) or obj == canonical_name or obj == referenced_object or instance_label == obj:
                    if str(param.get("preferred_instance_id", "") or "").strip() != preferred_instance_id:
                        param["preferred_instance_id"] = preferred_instance_id
                        changed = True
                    if instance_label and str(param.get("instance_label", "") or "").strip() != instance_label:
                        param["instance_label"] = instance_label
                        changed = True
                    if not obj:
                        param["obj"] = canonical_name
                        changed = True
                    item["param"] = param
            new_actions.append(item)
        if not changed:
            return task_plan, False
        rebuilt = {"sequence": new_actions} if len(new_actions) > 1 else dict(new_actions[0])
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    def _repair_referential_grasp_plan_if_needed(
        self,
        user_instruction: str,
        task_plan: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], bool]:
        planner = self.high_level_planner
        try:
            intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            intent = "general"
        if intent != "grasp_task":
            return task_plan, False
        selected = dict(getattr(planner, "_get_selected_instance_context", lambda: {})() or {})
        preferred_instance_id = str(selected.get("instance_id", "") or "").strip()
        canonical_name = str(selected.get("canonical_name", "") or "").strip()
        instance_label = str(selected.get("instance_label", "") or "").strip()
        if not preferred_instance_id or not canonical_name:
            return task_plan, False
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False
        close_idx = self._first_c_c_g_action_index(actions, 0)
        if close_idx is None:
            return task_plan, False
        first_vro_idx = self._first_action_func_index(actions, "v_r_o")
        if first_vro_idx is not None and first_vro_idx < close_idx:
            return task_plan, False

        prefix = [dict(item or {}) for item in actions[:close_idx]]
        suffix = [dict(item or {}) for item in actions[close_idx:]]
        relocated_vro: Optional[Dict[str, Any]] = None
        if first_vro_idx is not None and first_vro_idx >= close_idx:
            relocated_vro = dict(actions[first_vro_idx] or {})
            del suffix[first_vro_idx - close_idx]

        prefix_funcs = [str(item.get("func", "") or "").strip() for item in prefix]
        injected: List[Dict[str, Any]] = []
        if not any(func in {"e_p_a", "c_a_j", "m_t_p", "m_a_p"} for func in prefix_funcs):
            injected.append({"func": "e_p_a", "param": {"a_n": "抓取准备位"}})

        vro_action = relocated_vro or {"func": "v_r_o", "param": {"obj": canonical_name}}
        vro_param = dict(vro_action.get("param", {}) or {})
        if not str(vro_param.get("obj", "") or "").strip():
            vro_param["obj"] = canonical_name
        vro_param["preferred_instance_id"] = preferred_instance_id
        if instance_label:
            vro_param["instance_label"] = instance_label
        vro_action["param"] = vro_param
        injected.append(vro_action)

        new_actions = prefix + injected + suffix
        rebuilt: Dict[str, Any]
        if len(new_actions) == 1:
            rebuilt = dict(new_actions[0])
        else:
            rebuilt = {"sequence": new_actions}
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    @staticmethod
    def _looks_like_handover_instruction(user_instruction: str) -> bool:
        text = str(user_instruction or "").strip()
        if not text:
            return False
        if any(token in text for token in ("递给我", "交给我", "拿给我")):
            return True
        if "给我" in text and any(token in text for token in ("找", "拿", "抓", "夹", "取", "递", "交")):
            return True
        return False

    def _inject_handover_sequence_if_needed(
        self,
        user_instruction: str,
        task_plan: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], bool]:
        if not self._looks_like_handover_instruction(user_instruction):
            return task_plan, False
        planner = self.high_level_planner
        try:
            intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            intent = "general"
        if intent not in {"grasp_task", "place_task", "general"}:
            return task_plan, False

        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return task_plan, False

        referenced_object = str(planner._extract_referenced_object(user_instruction) or "").strip()
        close_idx = self._first_c_c_g_action_index(actions, 0)
        first_vro_idx = self._first_action_func_index(actions, "v_r_o")
        changed = False
        new_actions = [dict(item or {}) for item in actions]

        if first_vro_idx is None and referenced_object:
            insert_prefix: List[Dict[str, Any]] = []
            if not any(str(item.get("func", "") or "").strip() == "e_p_a" for item in new_actions):
                insert_prefix.append({"func": "e_p_a", "param": {"a_n": "抓取准备位"}})
            insert_prefix.append({"func": "v_r_o", "param": {"obj": referenced_object}})
            new_actions = insert_prefix + new_actions
            if close_idx is not None:
                close_idx += len(insert_prefix)
            first_vro_idx = self._first_action_func_index(new_actions, "v_r_o")
            changed = True

        if close_idx is None:
            close_action = {"func": "c_c_g", "param": {"action": 0, "retry_times": 2}}
            if first_vro_idx is not None:
                new_actions.insert(first_vro_idx + 1, close_action)
            else:
                new_actions.append(close_action)
            close_idx = self._first_c_c_g_action_index(new_actions, 0)
            changed = True

        if close_idx is None:
            return task_plan, changed

        fixed_suffix: List[Dict[str, Any]] = [
            {"func": "e_p_a", "param": {"a_n": "抓取准备位"}},
            {"func": "e_p_a", "param": {"a_n": "递交位"}},
            {"func": "w_s", "param": {"seconds": 2.0}},
            {"func": "c_c_g", "param": {"action": 1, "retry_times": 1}},
            {"func": "e_p_a", "param": {"a_n": "对话待机位"}},
        ]
        new_actions = new_actions[: close_idx + 1] + fixed_suffix
        changed = True

        if not changed:
            return task_plan, False
        rebuilt = {"sequence": new_actions} if len(new_actions) > 1 else dict(new_actions[0])
        normalized = self._normalize_task_plan_shape(rebuilt)
        if not normalized:
            return task_plan, False
        return dict(normalized), True

    def _first_c_c_g_action_index(self, actions: List[Dict[str, Any]], desired_action: int) -> Optional[int]:
        """返回首次出现 c_c_g 且 param.action==desired_action 的下标；无则 None。"""
        for i, action in enumerate(actions or []):
            if str(action.get("func", "") or "").strip() != "c_c_g":
                continue
            p = action.get("param") if isinstance(action.get("param"), dict) else {}
            raw = (p or {}).get("action")
            try:
                ai = int(raw)
            except (TypeError, ValueError):
                continue
            if ai == int(desired_action):
                return i
        return None

    def _first_action_func_index(self, actions: List[Dict[str, Any]], func_name: str) -> Optional[int]:
        fn = str(func_name or "").strip()
        if not fn:
            return None
        for i, action in enumerate(actions or []):
            if str(action.get("func", "") or "").strip() == fn:
                return i
        return None

    def _get_valid_epa_preset_names(self) -> set:
        """e_p_a 允许的 a_n：与 config/embodied_config/preset_actions.json 的键一致（本地硬规则，不依赖大模型）。"""
        try:
            info = prompt_router.discover_preset_actions()
            return set((info or {}).keys())
        except Exception:
            return set()

    def _collect_invalid_epa_preset_names(self, actions: List[Dict[str, Any]]) -> List[str]:
        valid = self._get_valid_epa_preset_names()
        if not valid:
            return []
        bad: List[str] = []
        for action in actions or []:
            if not isinstance(action, dict):
                continue
            if str(action.get("func", "") or "").strip() != "e_p_a":
                continue
            param = action.get("param") if isinstance(action.get("param"), dict) else {}
            an = str((param or {}).get("a_n") or "").strip()
            if not an:
                bad.append("(空)")
            elif an not in valid:
                bad.append(an)
        return bad

    def _task_plan_epa_presets_valid(self, task_plan: Dict[str, Any]) -> bool:
        return len(self._collect_invalid_epa_preset_names(self._flatten_task_plan_actions(task_plan))) == 0

    def _normalize_task_plan_shape(self, task_plan: Any) -> Optional[Dict[str, Any]]:
        """将规划统一收敛为可执行的单动作/序列格式。"""
        if not isinstance(task_plan, dict):
            return None
        if isinstance(task_plan.get("sequence"), list):
            sequence = []
            for item in task_plan.get("sequence", []):
                if not isinstance(item, dict):
                    continue
                if "func" not in item or "param" not in item:
                    continue
                sequence.append(
                    {
                        "func": str(item.get("func", "") or "").strip(),
                        "param": dict(item.get("param", {}) or {}),
                    }
                )
            if not sequence:
                return None
            return {"sequence": sequence}
        if "func" in task_plan and "param" in task_plan:
            return {
                "func": str(task_plan.get("func", "") or "").strip(),
                "param": dict(task_plan.get("param", {}) or {}),
            }
        return None

    def _plan_already_contains_confirmation_step(self, task_plan: Dict[str, Any]) -> bool:
        """规划里已在首次「闭合」夹爪前安排 v_r_o，则不应再被「需确认」拦截（允许先行 e_p_a / c_a_j 等到准备位）。"""
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return False
        first_func = str(actions[0].get("func", "") or "").strip()
        if first_func == "v_r_o":
            return True
        vro_i = self._first_action_func_index(actions, "v_r_o")
        if vro_i is None:
            return False
        close_i = self._first_c_c_g_action_index(actions, 0)
        if close_i is None:
            # 流式规划常先出 e_p_a/c_a_j/v_r_o，闭合尚未出现；已有 v_r_o 即视为「将走视觉确认链」，不得按缺确认拦截
            return True
        return vro_i < close_i

    def _default_deep_thinking_result(self) -> Dict[str, Any]:
        return {
            "enabled": True,
            "decision": "execute",
            "reason": "",
            "user_message": "",
            "confidence": 0.0,
            "revised_plan": None,
            "max_llm_rounds": 2,
            "llm_round_index": 2,
        }

    def run_deep_thinking_on_task_plan(self, user_instruction: str, task_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        在硬规则校验前增加一层“深度思考”。

        输出约定：
        - execute: 直接执行当前规划
        - answer_only: 不执行，转为解释/回答
        - needs_confirmation: 需要先确认/搜索
        - revise_plan: 使用修正后的规划继续走硬规则
        """
        result = self._default_deep_thinking_result()
        normalized_plan = self._normalize_task_plan_shape(task_plan)
        if normalized_plan is None:
            result.update(
                {
                    "decision": "answer_only",
                    "reason": "当前规划格式无效，无法进入动作执行。",
                    "user_message": "我这次没有形成可执行的动作规划，所以先不直接下发动作。",
                }
            )
            return result

        try:
            actions_flat = self._flatten_task_plan_actions(normalized_plan)
            action_funcs = [str(action.get("func", "") or "") for action in actions_flat]
            # 单步夹爪 / 单步合法预设位：无歧义，跳过第二轮「深度思考」以降延迟、减少无谓摆动触发
            if len(actions_flat) == 1:
                only = actions_flat[0]
                fn0 = str(only.get("func", "") or "").strip()
                if fn0 == "c_c_g":
                    result.update(
                        {
                            "enabled": False,
                            "reason": "单步夹爪控制，跳过深度思考。",
                            "user_message": "",
                        }
                    )
                    return result
                if fn0 == "e_p_a":
                    an0 = str(dict(only.get("param") or {}).get("a_n", "") or "").strip()
                    valid_epa = self._get_valid_epa_preset_names()
                    if valid_epa and an0 in valid_epa:
                        result.update(
                            {
                                "enabled": False,
                                "reason": "单步合法预设位动作，跳过深度思考。",
                                "user_message": "",
                            }
                        )
                        return result
            motion_funcs = {"c_a_j", "m_a_p", "m_t_p", "e_p_a", "v_r_o", "c_c_g"}
            if not any(func in motion_funcs for func in action_funcs):
                result.update(
                    {
                        "enabled": False,
                        "reason": "当前不是机械动作任务，跳过深度思考，直接进入后续常规链路。",
                        "user_message": "",
                    }
                )
                return result

            planner = self.high_level_planner
            world_model_context = ""
            try:
                world_model_context = str(planner.build_world_model_context(user_instruction) or "").strip()
            except Exception:
                world_model_context = ""
            try:
                history_context = str(planner.get_history_context() or "").strip()
            except Exception:
                history_context = ""
            try:
                runtime_context = planner._get_grasp_runtime_context()
            except Exception:
                runtime_context = {}
            deep_thinking_context = {}
            try:
                deep_thinking_context = dict(getattr(planner, "_latest_deep_thinking_context", {}) or {})
            except Exception:
                deep_thinking_context = {}
            recent_execution_summary = dict(deep_thinking_context.get("recent_execution_summary", {}) or {})
            recent_active_perception = dict(deep_thinking_context.get("recent_active_perception", {}) or {})
            recent_memory_answer = dict(deep_thinking_context.get("recent_memory_answer", {}) or {})
            recent_grasp_condition_precheck = dict(deep_thinking_context.get("recent_grasp_condition_precheck", {}) or {})

            prompt = f"""
你是机械臂动作任务执行前的“深度思考”模块。
注意：当前已经是第二轮也是最后一轮大模型调用。第一轮已经给出了初步任务规划；你现在只能基于“原始规划 + 补充上下文”做一次更稳的深度思考，不允许再要求进入第三轮。

你的任务不是重新自由发散规划，而是在最后这一轮判断当前动作任务是否应该直接执行。

请严格只输出 JSON，不要输出任何解释文本。JSON 格式如下：
{{
  "decision": "execute|answer_only|needs_confirmation|revise_plan",
  "reason": "一句话说明为什么这样判断",
  "user_message": "给用户看的自然语言说明，可为空",
  "confidence": 0.0,
  "revised_plan": null
}}

规则要求：
1. 保守优先，存在明显歧义、目标不清、需要先看一眼确认时，优先输出 needs_confirmation。
2. 如果当前更适合直接解释、回答、澄清，不应该让机械臂动作，输出 answer_only。
3. 只有在当前规划本身基本正确但动作结构需要修正时，才输出 revise_plan，并给 revised_plan。
4. 不要放宽安全边界；硬规则校验还会继续执行，你不要替代它。
5. 如果当前规划合理且可以继续执行，输出 execute。
6. 这一步只服务“动作任务”，不要把纯交流问题包装成机械动作。
7. 本轮是最后一轮，禁止输出任何需要再次调用大模型才能完成的方案。
8. 如果“抓取条件预检”显示 `condition_status=needs_local_search` 或 `not_visible`，说明旧记忆不足以直接抓，必须先重新获取目标位置；**只要动作序列里在第一次「闭合」`c_c_g(action=0)` 之前已经出现 `v_r_o`（前面允许仅有 `e_p_a`/`c_a_j` 等到准备位），就必须输出 `execute`**，由 `v_r_o` 完成当前画面确认与局部搜索，禁止再用 `needs_confirmation` 拦截整条任务链。（若当前规划**只有** `c_c_g(action=1)` 张开、无闭合，不适用本条。）
9. `needs_confirmation=True` 只表示记忆陈旧或需复看，**不**表示当前一定没有目标；不要用它与「单次 v_r_o 失败」混为一谈——若失败原因是电机/通信类错误，应视为执行层问题而非“物体不存在”。规划里若出现连续重复的相同 v_r_o，应 `revise_plan` 去掉重复项。
10. 若规划含**抓取闭合**（存在 `c_c_g` 且 `action=0`）且 `v_r_o` 已排在首次**闭合**之前，**必须** `execute`，**禁止** `answer_only`（不要把整句长任务误判成“只回答不动作”）。

用户指令：
{user_instruction}

当前任务规划 JSON：
{json.dumps(normalized_plan, ensure_ascii=False)}

当前运行态：
{json.dumps(runtime_context, ensure_ascii=False)}

最近执行摘要：
{json.dumps(recent_execution_summary, ensure_ascii=False)}

最近主动感知摘要：
{json.dumps(recent_active_perception, ensure_ascii=False)}

最近记忆问答摘要：
{json.dumps(recent_memory_answer, ensure_ascii=False)}

近期历史：
{history_context or "（无）"}

世界模型简报：
{world_model_context or "（无）"}

抓取条件预检：
{json.dumps(recent_grasp_condition_precheck, ensure_ascii=False)}

补充（硬规则，必须遵守）：
11. 若 `revised_plan` 中含 `e_p_a`，其 `param.a_n` **只能是**本地 `preset_actions.json` 里已有的键名（当前允许：{sorted(self._get_valid_epa_preset_names()) or ["（未能加载配置，勿输出 e_p_a 新名称）"]}）。
    禁止把用户口语（例如「左右转一下」）直接写成 `a_n`，除非该字符串**恰好**就是上表中的某一个键。
12. **卸放/放回类任务**：若规划只有 `e_p_a` 后接 `c_c_g(1)`、缺少落点逼近，应 `revise_plan` 补上 **`e_p_a(抓取准备位)`→`v_r_o(obj="<放置目标>")` 或 `m_t_p`/`m_a_p`/`c_a_j`** 再 `c_c_g(1)`。桌面空白处、容器内部、目标旁边都应规范成内部放置目标，不要悬空直接张开。
""".strip()

            response = planner.sdk.chat(
                provider=planner.provider,
                model=planner.model,
                prompt=prompt,
                temperature=0.15,
                max_tokens=500,
            )
            content = str(response["choices"][0]["message"]["content"] or "").strip()
            json_text = planner._extract_json_from_response(content)
            payload = json.loads(json_text)
            decision = str(payload.get("decision", "execute") or "execute").strip().lower()
            if decision not in {"execute", "answer_only", "needs_confirmation", "revise_plan"}:
                decision = "execute"
            revised_plan = self._normalize_task_plan_shape(payload.get("revised_plan"))
            result.update(
                {
                    "decision": decision,
                    "reason": str(payload.get("reason", "") or "").strip(),
                    "user_message": str(payload.get("user_message", "") or "").strip(),
                    "confidence": float(payload.get("confidence", 0.0) or 0.0),
                    "revised_plan": revised_plan,
                    "raw_response": content,
                }
            )
            if decision == "revise_plan" and revised_plan is None:
                result["decision"] = "execute"
                if not result["reason"]:
                    result["reason"] = "深度思考未给出有效修正规划，已回退为原规划继续。"
            return result
        except Exception as e:
            result.update(
                {
                    "decision": "execute",
                    "reason": f"深度思考异常，已回退原规划继续：{e}",
                    "error": str(e),
                }
            )
            return result

    def prepare_task_plan_for_execution(self, user_instruction: str, task_plan: Dict[str, Any]) -> Dict[str, Any]:
        """统一执行前准备：深度思考 -> 可选修正规划 -> 硬规则校验。"""
        normalized_plan = self._normalize_task_plan_shape(task_plan) or {}
        normalized_plan, selected_instance_annotated = self._annotate_task_plan_with_selected_instance(
            user_instruction,
            normalized_plan,
        )
        try:
            _hint_intent = str(self.high_level_planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            _hint_intent = ""
        # 纯「张开夹爪」类口语：不要走卸放注入，也不要再调一轮深度思考模型
        if _hint_intent == "gripper_open_only":
            deep_thinking = dict(self._default_deep_thinking_result())
            deep_thinking.update(
                {
                    "enabled": False,
                    "decision": "execute",
                    "reason": "仅张开夹爪类短指令：跳过深度思考与卸放链规则。",
                    "user_message": "",
                }
            )
            effective_plan = dict(normalized_plan)
            validation_result = self._validate_task_plan_before_execution(user_instruction, effective_plan)
            validation_result["deep_thinking"] = deep_thinking
            return {
                "ok": bool(validation_result.get("ok", False)),
                "task_plan": effective_plan,
                "validation_result": validation_result,
                "deep_thinking": deep_thinking,
            }

        deep_thinking = self.run_deep_thinking_on_task_plan(user_instruction, normalized_plan)
        effective_plan = dict(normalized_plan)
        if deep_thinking.get("decision") == "revise_plan" and isinstance(deep_thinking.get("revised_plan"), dict):
            revised = deep_thinking.get("revised_plan") or {}
            if isinstance(revised, dict) and revised and self._task_plan_epa_presets_valid(revised):
                effective_plan = dict(revised)
            elif isinstance(revised, dict) and revised:
                deep_thinking = dict(deep_thinking)
                deep_thinking["decision"] = "execute"
                r0 = str(deep_thinking.get("reason", "") or "").strip()
                extra = (
                    "修正规划中的 e_p_a 动作名不在本地 preset_actions.json；"
                    "a_n 仅允许配置文件中的键，已退回模型原始 <ACTION> 输出。"
                )
                deep_thinking["reason"] = f"{r0}；{extra}" if r0 else extra
                if not str(deep_thinking.get("user_message", "") or "").strip():
                    deep_thinking["user_message"] = "将按模型原始动作执行（修正方案与本地预设表不一致）。"
                effective_plan = dict(normalized_plan)

        effective_plan, selected_instance_reannotated = self._annotate_task_plan_with_selected_instance(
            user_instruction,
            effective_plan,
        )
        if selected_instance_annotated or selected_instance_reannotated:
            deep_thinking = dict(deep_thinking or {})
            note = "已把当前会话锁定的实例信息写入相关 v_r_o 动作参数，避免同名物体在执行阶段重新退化为泛化目标。"
            r0 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r0}；{note}" if r0 else note

        effective_plan, referential_grasp_repaired = self._repair_referential_grasp_plan_if_needed(
            user_instruction,
            effective_plan,
        )
        if referential_grasp_repaired:
            deep_thinking = dict(deep_thinking or {})
            note = "本地规则已为省略式抓取续问补齐准备位/视觉定位链，并绑定当前已锁定实例，避免直接闭合夹爪或把目标重新泛化。"
            r0 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r0}；{note}" if r0 else note

        effective_plan, handover_injected = self._inject_handover_sequence_if_needed(
            user_instruction,
            effective_plan,
        )
        if handover_injected:
            deep_thinking = dict(deep_thinking or {})
            note = "本地规则已把“递给我”收束为抓取成功后转递交位、等待2秒、松爪并回待机位的固定演示链。"
            r0 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r0}；{note}" if r0 else note

        effective_plan, place_injected = self._inject_place_release_approach_if_needed(
            user_instruction, effective_plan
        )
        if place_injected:
            deep_thinking = dict(deep_thinking or {})
            note = "本地规则已在首次卸放张开前插入 e_p_a(抓取准备位)+v_r_o(放置目标)，走多模态放置选点链。"
            r0 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r0}；{note}" if r0 else note

        effective_plan, place_vro_sanitized = self._sanitize_place_desktop_vro_plan(user_instruction, effective_plan)
        if place_vro_sanitized:
            deep_thinking = dict(deep_thinking or {})
            note2 = "已将放置阶段的不规范 v_r_o 目标统一为内部放置目标标签。"
            r1 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r1}；{note2}" if r1 else note2

        effective_plan, memory_pose_injected = self._inject_memory_orientation_before_vro_if_needed(
            user_instruction, effective_plan
        )
        if memory_pose_injected:
            deep_thinking = dict(deep_thinking or {})
            note = "本地规则已在首次 v_r_o 前用记忆六轴角下发 c_a_j（会覆盖模型在 v_r_o 前乱写的关节），再视觉定位。"
            r0 = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["reason"] = f"{r0}；{note}" if r0 else note

        action_funcs = [str(action.get("func", "") or "") for action in self._flatten_task_plan_actions(effective_plan)]
        blocked_decision = str(deep_thinking.get("decision", "execute") or "execute").strip().lower()
        if blocked_decision == "needs_confirmation" and self._plan_already_contains_confirmation_step(effective_plan):
            deep_thinking = dict(deep_thinking or {})
            original_reason = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["decision"] = "execute"
            deep_thinking["reason"] = (
                (original_reason + "；") if original_reason else ""
            ) + "当前规划已在夹爪动作前包含 v_r_o，继续按原计划执行视觉确认与后续抓取。"
            if not str(deep_thinking.get("user_message", "") or "").strip():
                deep_thinking["user_message"] = "我会先按当前规划去确认目标位置，再根据结果决定后续动作。"
            blocked_decision = "execute"
        if blocked_decision == "answer_only" and self._plan_already_contains_confirmation_step(effective_plan):
            deep_thinking = dict(deep_thinking or {})
            original_reason = str(deep_thinking.get("reason", "") or "").strip()
            deep_thinking["decision"] = "execute"
            deep_thinking["reason"] = (
                (original_reason + "；") if original_reason else ""
            ) + "规划为「准备位→视觉定位→抓取」链，纠正误拦截为直接执行。"
            if not str(deep_thinking.get("user_message", "") or "").strip():
                deep_thinking["user_message"] = "将按规划执行完整动作链。"
            blocked_decision = "execute"
        if blocked_decision in {"answer_only", "needs_confirmation"}:
            if blocked_decision == "needs_confirmation":
                default_reason = "深度思考认为当前指令还需要先确认目标或环境，再决定是否执行。"
                code = "deep_thinking_needs_confirmation"
            else:
                default_reason = "深度思考认为当前更适合先解释或回答，不应该直接执行机械动作。"
                code = "deep_thinking_answer_only"
            validation_result = {
                "ok": False,
                "reason": str(deep_thinking.get("user_message") or deep_thinking.get("reason") or default_reason),
                "code": code,
                "action_funcs": action_funcs,
                "deep_thinking": deep_thinking,
            }
            return {
                "ok": False,
                "task_plan": effective_plan,
                "validation_result": validation_result,
                "deep_thinking": deep_thinking,
            }

        validation_result = self._validate_task_plan_before_execution(user_instruction, effective_plan)
        validation_result["deep_thinking"] = deep_thinking
        return {
            "ok": bool(validation_result.get("ok", False)),
            "task_plan": effective_plan,
            "validation_result": validation_result,
            "deep_thinking": deep_thinking,
        }

    def _validate_task_plan_before_execution(self, user_instruction: str, task_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        在真正下发动作前做一层轻量规则校验，避免明显不合理的规划直接执行。
        当前先覆盖最容易出错的几类问题：
        - 位置问答却规划机械动作/抓取动作
        - 抓取任务直接闭夹爪，缺少视觉定位
        - 查找/确认任务却直接进入抓取
        """
        actions = self._flatten_task_plan_actions(task_plan)
        if not actions:
            return {
                "ok": False,
                "reason": "任务规划为空或格式无效，无法执行。",
                "code": "empty_plan",
            }

        invalid_epa = self._collect_invalid_epa_preset_names(actions)
        if invalid_epa:
            allowed = sorted(self._get_valid_epa_preset_names())
            return {
                "ok": False,
                "reason": (
                    f"预设动作 e_p_a 的名称必须来自 config/embodied_config/preset_actions.json 的键。"
                    f" 当前无效 a_n：{invalid_epa}。允许：{allowed}"
                ),
                "code": "invalid_preset_action_name",
                "invalid_preset_names": invalid_epa,
                "allowed_preset_names": allowed,
            }

        planner = self.high_level_planner
        intent = planner._classify_instruction_intent(user_instruction)
        referenced_object = planner._extract_referenced_object(user_instruction)
        grasp_runtime = planner._get_grasp_runtime_context()
        grasp_mode = str(grasp_runtime.get("grasp_mode", "fixed") or "fixed")

        action_funcs = [str(action.get("func", "") or "") for action in actions]
        motion_funcs = {"c_a_j", "m_a_p", "m_t_p", "e_p_a", "v_r_o", "c_c_g"}
        has_motion = any(func in motion_funcs for func in action_funcs)
        has_grasp = any(func in {"v_r_o", "c_c_g"} for func in action_funcs)

        if intent == "location_query" and has_motion:
            return {
                "ok": False,
                "reason": "这是位置问答，但当前规划包含机械动作或抓取动作。应优先直接回答，不要执行多余动作。",
                "code": "location_query_motion_conflict",
                "intent": intent,
                "action_funcs": action_funcs,
            }

        if intent in ("check_query", "find_task"):
            if "c_c_g" in action_funcs:
                return {
                    "ok": False,
                    "reason": "这是查找/确认任务，但当前规划已经直接包含夹爪动作。应先搜索/确认，再决定是否进入抓取链。",
                    "code": "find_task_grasp_conflict",
                    "intent": intent,
                    "action_funcs": action_funcs,
                }

        if intent == "place_task":
            open_idx = self._first_c_c_g_action_index(actions, 1)
            if open_idx is not None:
                prefix_funcs = [str(a.get("func", "") or "") for a in actions[:open_idx]]
                has_approach = any(f in ("v_r_o", "m_t_p", "m_a_p", "c_a_j") for f in prefix_funcs)
                if not has_approach:
                    return {
                        "ok": False,
                        "reason": (
                            "这是卸放/放回类任务：不能只在抓取准备位直接张开夹爪。"
                            "请在首次张开前增加 v_r_o(obj=\"放置目标\")、或对放置参照物 v_r_o，"
                            "或 m_t_p/m_a_p/c_a_j 做落点逼近。"
                        ),
                        "code": "place_without_approach",
                        "intent": intent,
                        "action_funcs": action_funcs,
                        "grasp_mode": grasp_mode,
                    }

        if intent == "grasp_task":
            close_idx = self._first_c_c_g_action_index(actions, 0)
            if close_idx is not None and "v_r_o" not in action_funcs:
                return {
                    "ok": False,
                    "reason": "这是抓取任务，但规划里存在闭合夹爪却没有先做 v_r_o 视觉定位，存在执行风险。",
                    "code": "grasp_without_localization",
                    "intent": intent,
                    "action_funcs": action_funcs,
                    "grasp_mode": grasp_mode,
                }

            if "sequence" in task_plan and close_idx is not None and "v_r_o" in action_funcs:
                first_locate_idx = self._first_action_func_index(actions, "v_r_o")
                if first_locate_idx is not None and close_idx < first_locate_idx:
                    return {
                        "ok": False,
                        "reason": "这是抓取任务，但动作顺序错误：闭合夹爪早于视觉定位。",
                        "code": "grasp_order_invalid",
                        "intent": intent,
                        "action_funcs": action_funcs,
                        "grasp_mode": grasp_mode,
                    }

        return {
            "ok": True,
            "intent": intent,
            "referenced_object": referenced_object,
            "grasp_mode": grasp_mode,
            "action_count": len(actions),
            "action_funcs": action_funcs,
        }
    
    def execute_instruction(self, user_instruction: str) -> Dict[str, Any]:
        """
        执行用户指令的完整流程，支持单个动作和动作序列
        
        Args:
            user_instruction: 用户的自然语言指令
            
        Returns:
            dict: 完整的执行结果，包含序列执行的详细信息
        """
        print(f"\n🎯 接收用户指令: {user_instruction}")
        print("=" * 50)
        
        try:
            # 高层决策：任务规划
            print("📊 [高层] 开始任务规划...")
            task_plan = self.high_level_planner.plan_task(user_instruction)
            print(f"📊 [高层] 任务规划完成")

            print("\n🧠 [深度思考] 开始最终一轮复核...")
            prepared = self.prepare_task_plan_for_execution(user_instruction, task_plan)
            task_plan = dict(prepared.get("task_plan", {}) or task_plan or {})
            deep_thinking = dict(prepared.get("deep_thinking", {}) or {})

            # 检查是单个动作还是动作序列
            if "sequence" in task_plan:
                print(f"📊 [高层] 规划类型: 动作序列 ({len(task_plan['sequence'])} 个动作)")
            else:
                print(f"📊 [高层] 规划类型: 单个动作 ({task_plan.get('func', '未知')})")
            print(f"🧠 [深度思考] 结论: {deep_thinking.get('decision', 'execute')}")
            if deep_thinking.get("reason"):
                print(f"🧠 [深度思考] 说明: {deep_thinking.get('reason')}")

            print("\n🛡️ [校验] 开始执行前规则校验...")
            validation_result = dict(prepared.get("validation_result", {}) or {})
            if not validation_result.get("ok", False):
                error_message = validation_result.get("reason", "执行前校验未通过")
                print(f"❌ [校验] {error_message}")
                print("=" * 50)
                return {
                    "user_instruction": user_instruction,
                    "task_plan": task_plan,
                    "execution_result": {
                        "success": False,
                        "error": error_message,
                        "validation_failed": True,
                        "validation_result": validation_result,
                        "deep_thinking": deep_thinking,
                    },
                    "validation_result": validation_result,
                    "deep_thinking": deep_thinking,
                    "llm_response": getattr(self.high_level_planner, 'last_llm_response', None),
                    "timestamp": time.time()
                }
            print("✅ [校验] 执行前规则校验通过")
            
            # 中层解析：任务分发
            print("\n⚙️ [中层] 开始任务解析和分发...")
            execution_result = self.middle_level_parser.parse_and_execute(task_plan)
            print(f"⚙️ [中层] 任务分发完成")
            
            # 整合结果
            final_result = {
                "user_instruction": user_instruction,
                "task_plan": task_plan,
                "execution_result": execution_result,
                "validation_result": validation_result,
                "deep_thinking": deep_thinking,
                "llm_response": getattr(self.high_level_planner, 'last_llm_response', None),
                "timestamp": time.time()
            }
            
            # 显示执行结果摘要
            if execution_result.get('sequence_type') == 'action_sequence':
                # 动作序列结果
                total_actions = execution_result.get('total_actions', 0)
                executed_actions = execution_result.get('executed_actions', 0)
                success = execution_result.get('success', False)
                
                print(f"\n✅ [系统] 动作序列执行完成")
                print(f"📊 [系统] 序列状态: {'全部完成' if success else '部分失败'}")
                print(f"📊 [系统] 完成进度: {executed_actions}/{total_actions} 个动作")
                print(f"🎯 [系统] 采用实际到位检测，确保动作精确完成")
                
                if execution_result.get('message'):
                    print(f"📝 [系统] 序列信息: {execution_result['message']}")
            else:
                # 单个动作结果
                success = execution_result.get('success', False)
                print(f"\n✅ [系统] 指令执行完成，成功: {success}")
                if execution_result.get('message'):
                    print(f"📝 [系统] 执行信息: {execution_result['message']}")
                if execution_result.get('error'):
                    print(f"❌ [系统] 错误信息: {execution_result['error']}")
            
            print("=" * 50)
            return final_result
            
        except Exception as e:
            # 如果高层决策失败，返回错误结果
            error_result = {
                "user_instruction": user_instruction,
                "task_plan": {"error": str(e)},
                "execution_result": {"success": False, "error": str(e)},
                "llm_response": getattr(self.high_level_planner, 'last_llm_response', None),
                "timestamp": time.time()
            }
            
            print(f"\n❌ [系统] 指令执行失败: {str(e)}")
            print("=" * 50)
            return error_result
    
    def get_available_functions(self) -> Dict[str, str]:
        """
        获取系统支持的所有函数
        
        Returns:
            dict: 函数名和函数描述的字典
        """
        from .prompt import discover_embodied_functions
        return discover_embodied_functions()
    
    # 保持向后兼容
    def get_available_actions(self) -> Dict[str, List[str]]:
        """
        获取系统支持的所有动作（向后兼容）
        
        Returns:
            dict: 各模式支持的动作列表
        """
        functions = self.get_available_functions()
        return {
            "available_functions": list(functions.keys())
        }
    
    # 历史记录管理方法
    def clear_history(self):
        """清空对话历史记录"""
        self.high_level_planner.clear_history()
    
    def get_history(self) -> List[Dict[str, Any]]:
        """获取对话历史记录列表"""
        return self.high_level_planner.conversation_history
    
    def get_history_count(self) -> int:
        """获取历史记录数量"""
        return len(self.high_level_planner.conversation_history)

    def try_handle_memory_query(self, user_instruction: str) -> Optional[Dict[str, Any]]:
        """向外暴露本地记忆问答能力，便于 UI / SDK 统一复用。"""
        try:
            return self.high_level_planner.try_handle_memory_query(user_instruction)
        except Exception:
            return None
    
    def execute_instruction_stream(self, user_instruction: str, 
                                  action_handler=None,
                                  progress_handler=None,
                                  completion_handler=None) -> None:
        """
        流式执行用户指令 - 支持实时动作执行
        
        Args:
            user_instruction: 用户的自然语言指令
            action_handler: 处理单个动作的函数 func(action_dict) -> result_dict
            progress_handler: 进度更新函数 func(message)
            completion_handler: 完成时的回调函数 func(results)
        """
        print(f"\n🌊 [流式] 接收用户指令: {user_instruction}")
        print("=" * 50)
        
        # 动作执行结果收集
        action_results = []
        action_counter = 0
        stream_blocked = False
        stream_followup_injected = False
        planner = self.high_level_planner
        try:
            stream_intent = str(planner._classify_instruction_intent(user_instruction) or "").strip()
        except Exception:
            stream_intent = "general"
        stream_force_handover = bool(self._looks_like_handover_instruction(user_instruction))

        def _execute_stream_action(action_data: Dict[str, Any]) -> Dict[str, Any]:
            if action_handler:
                return action_handler(action_data)
            return self.middle_level_parser._execute_single_action(
                action_data.get('func', ''),
                action_data.get('param', {})
            )

        def _append_stream_result(action_data: Dict[str, Any], result: Dict[str, Any]) -> None:
            nonlocal action_counter, stream_blocked
            action_counter += 1
            action_data['_sequence_number'] = action_counter
            action_results.append({
                'action': action_data,
                'result': result,
                'sequence_number': action_counter
            })
            if not result.get('success', False):
                stream_blocked = True
            if progress_handler:
                if result.get('success'):
                    progress_handler(f"✅ 动作 #{action_counter} 执行成功")
                else:
                    progress_handler(f"❌ 动作 #{action_counter} 执行失败: {result.get('error', '未知错误')}")

        def _inject_stream_handover_suffix() -> None:
            nonlocal stream_blocked, stream_followup_injected
            if stream_followup_injected:
                return
            stream_followup_injected = True
            injected_actions = [
                {"func": "e_p_a", "param": {"a_n": "抓取准备位"}},
                {"func": "e_p_a", "param": {"a_n": "递交位"}},
                {"func": "w_s", "param": {"seconds": 2.0}},
                {"func": "c_c_g", "param": {"action": 1, "retry_times": 1}},
                {"func": "e_p_a", "param": {"a_n": "对话待机位"}},
            ]
            if progress_handler:
                progress_handler("📦 已触发固定递交链：先回抓取准备位，再转递交位")
            for injected in injected_actions:
                if stream_blocked:
                    break
                result = _execute_stream_action(injected)
                _append_stream_result(dict(injected or {}), dict(result or {}))
            stream_blocked = True
        
        def on_action_parsed(action_data):
            """当解析到新动作时的回调"""
            nonlocal stream_blocked
            if stream_blocked:
                return
            func_name = str(action_data.get('func', '') or '').strip()
            if stream_intent in ("check_query", "find_task") and func_name == "c_c_g":
                result = {
                    "success": False,
                    "func": func_name,
                    "param": action_data.get('param', {}) or {},
                    "error": "这是查找/确认任务，当前不允许直接执行夹爪动作。",
                    "validation_failed": True,
                }
                _append_stream_result(action_data, result)
                stream_blocked = True
                if progress_handler:
                    progress_handler("❌ 动作已拦截: 查找/确认任务禁止直接夹爪动作")
                return
            
            print(f"\n📋 [流式] 解析到动作 #{action_counter + 1}: {action_data.get('func', '未知')}")
            print(f"📋 [流式] 动作参数: {action_data.get('param', {})}")
            
            # 执行动作
            result = _execute_stream_action(action_data)
            _append_stream_result(action_data, result)

            if (
                stream_force_handover
                and func_name == "c_c_g"
                and str(dict(action_data.get('param', {}) or {}).get("action", "")) in {"0", "0.0", ""}
            ):
                try:
                    numeric_action = int(dict(action_data.get('param', {}) or {}).get("action", 0))
                except Exception:
                    numeric_action = 0
                if numeric_action == 0 and bool(result.get('success', False)):
                    _inject_stream_handover_suffix()
        
        def on_chunk_received(chunk):
            """接收到流式chunk时的回调（可选）"""
            # 可以用于显示实时输出，这里暂不处理
            pass
        
        def on_stream_complete(full_response):
            """流式完成时的回调"""
            print(f"\n✅ [流式] 执行完成")
            print(f"📊 [流式] 共执行 {action_counter} 个动作")
            print(f"📝 [流式] AI完整响应长度: {len(full_response)} 字符")
            print("=" * 50)
            
            # 构建最终结果
            final_result = {
                'user_instruction': user_instruction,
                'total_actions': action_counter,
                'action_results': action_results,
                'llm_response': full_response,
                'success': all(r['result'].get('success', False) for r in action_results) if action_results else True,
                'timestamp': time.time()
            }
            
            # 调用完成handler
            if completion_handler:
                completion_handler(final_result)
        
        try:
            # 调用高层决策器的流式方法
            self.high_level_planner.plan_task_stream(
                user_instruction=user_instruction,
                action_callback=on_action_parsed,
                chunk_callback=on_chunk_received,
                completion_callback=on_stream_complete
            )
            
        except Exception as e:
            error_msg = f"流式执行失败: {str(e)}"
            print(f"\n❌ [流式] {error_msg}")
            print("=" * 50)
            
            # 错误时也调用完成handler
            if completion_handler:
                completion_handler({
                    'user_instruction': user_instruction,
                    'total_actions': action_counter,
                    'action_results': action_results,
                    'error': error_msg,
                    'success': False,
                    'timestamp': time.time()
                })


# 使用示例
if __name__ == "__main__":
    # 创建分层决策系统（使用真实LLM）
    print("🚀 启动分层决策系统（使用真实LLM）")
    decision_system = HierarchicalDecisionSystem(provider="alibaba", model="qwen-turbo")
    
    try:
        # 测试关节角度控制
        test_instruction = "关节角度设置为[0, 30, -45, 0, 15, 0]"
        print(f"\n📝 测试指令: {test_instruction}")
        
        result = decision_system.execute_instruction(test_instruction)
        
        if result['execution_result']['success']:
            print("✅ 系统运行正常")
        else:
            print(f"❌ 系统运行异常: {result['execution_result'].get('error', '未知错误')}")
        
        print("\n📋 系统支持的函数:")
        functions = decision_system.get_available_functions()
        for func_name, func_doc in functions.items():
            # 只显示函数名和第一行描述
            first_line = func_doc.split('\n')[0] if func_doc else "无描述"
            print(f"  {func_name}: {first_line}")
    
    except Exception as e:
        print(f"❌ 系统初始化或运行失败: {e}")
    
    finally:
        # 清理资源，避免线程问题
        print("\n🧹 正在清理系统资源...")
        try:
            controller = embodied_func._get_controller()
            if controller and hasattr(controller, 'controller'):
                if hasattr(controller.controller, 'stop_viewer'):
                    controller.controller.stop_viewer()
                    print("✅ MuJoCo viewer已停止")
            embodied_func._arm_controller = None
            print("✅ 资源清理完成")
        except Exception as e:
            print(f"⚠️ 清理过程中出现错误: {e}") 
