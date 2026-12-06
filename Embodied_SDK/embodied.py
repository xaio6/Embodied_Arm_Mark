#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
具身智能 SDK 封装
================

目标：
- 将现有 `core.embodied_core.hierarchical_decision_system.HierarchicalDecisionSystem`
  以及 `embodied_func` 中的高层函数，封装为一个无界面依赖的 SDK；
- 对外提供**简单的自然语言接口**，用于一键触发理解指令  规划  执行动作。
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, List, Optional

from .Horizon_Core import gateway as horizon_gateway
from .Horizon_Core.core.embodied_core import demo_config
from .Horizon_Core.core.embodied_core import prompt as embodied_core_prompt
from .Horizon_Core.core.embodied_core.conversation_context import DialogueContextManager
from .Horizon_Core.core.embodied_core.dialogue_router import DialogueRouter
from .Horizon_Core.core.embodied_core.object_reference_normalize import (
    normalize_object_reference_optional,
)
from .Horizon_Core.core.embodied_core.knowledge_service import KnowledgeService
from .Horizon_Core.core.embodied_core.services.session_summary_service import SessionSummaryService
from .Horizon_Core.core.embodied_core.services.task_orchestrator import TaskOrchestrator
from .Horizon_Core.core.embodied_core.services.task_session_manager import TaskSessionManager
from .Horizon_Core.core.embodied_core.services.weather_service import WeatherService


DEFAULT_CONVERSATION_READY_JOINTS = [0.0, -80.0, 60.0, 0.0, 50.0, 0.0]
DEFAULT_GRASP_READY_JOINTS = [0.0, 0.0, 0.0, 0.0, 90.0, 0.0]
DEFAULT_HANDOVER_HOLD_SECONDS = 2.0

# 对话「当前画面」与 MultimodalPerceptionEngine（主动感知写库）分离；视觉提示词以本仓库 embodied_core.prompt（prompt_Chinese / prompt_English）为准，勿依赖外部备份目录。
CURRENT_CAMERA_FALLBACK_VISION_PROMPT = (
    "你现在是机械臂当前画面描述助手。请直接用简短中文回答这张图里当前主要看到了什么，"
    "优先说桌面上的目标物、容器、工具、盒子、线缆，不要输出 JSON，不要解释推理，不要编造。"
    "如果画面主要拍到地面、桌腿或遮挡，也请如实简短说明。"
)


class EmbodiedSDK:
    """
    具身智能高层 SDK。

    - 内部直接使用现有的 HierarchicalDecisionSystem，不改动原有逻辑；
    - 面向 Web / ROS2 / Python 脚本等环境，提供统一的自然语言调用入口。
    """

    def __init__(
        self,
        *,
        provider: str = "alibaba",
        model: str = "qwen-turbo",
        control_mode: str = "real_only",
        config_path: Optional[str] = None,
    ) -> None:
        """
        Args:
            provider: LLM 提供商（与项目当前配置保持一致，如 "alibaba"）
            model:    LLM 模型名（如 "qwen-turbo"；UI 初始化时会传入下拉框所选模型）
            control_mode: 控制模式 ("real_only" / "simulation_only" / "both")
            config_path: 可选 AISDK 配置文件路径
        """
        HDS_cls = horizon_gateway.get_hierarchical_decision_system_class()
        self._hds = HDS_cls(
            provider=provider,
            model=model,
            control_mode=control_mode,
            config_path=config_path,
        )
        self.provider = provider
        self.model = model
        self.control_mode = control_mode
        self.config_path = config_path
        self._memory_query = None
        self._dialogue_router = DialogueRouter()
        self._knowledge_service = KnowledgeService()
        self._weather_service = WeatherService()
        self._dialogue_context = DialogueContextManager(
            session_id=f"embodied_dialogue_{int(time.time() * 1000)}",
            max_turns=12,
        )
        self._task_session_manager = TaskSessionManager()
        self._task_orchestrator = TaskOrchestrator()
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._session_summary_service = SessionSummaryService(project_root=project_root)
        self._sync_task_session_prompt_context()

    # ------------------------------------------------------------------
    # 自然语言任务接口
    # ------------------------------------------------------------------

    def run_nl_instruction(self, instruction: str) -> Dict[str, Any]:
        """
        执行一条自然语言指令（完整的理解  规划  执行流程）。

        直接复用 `HierarchicalDecisionSystem.execute_instruction`。
        """
        route = self._route_instruction(instruction)
        route_type = str(route.get("route_type", "task_instruction") or "task_instruction")
        turn = self._prepare_task_session_turn(instruction, route)
        if bool(turn.get("cancelled_only", False)):
            result = {
                "user_instruction": instruction,
                "task_plan": {
                    "func": "cancel_task_session",
                    "param": {"instruction": instruction},
                    "local_handled": True,
                    "route_type": route_type,
                },
                "execution_result": {
                    "success": True,
                    "message": "当前会话已结束。",
                    "task_session_cancelled": True,
                    "local_handled": True,
                    "route_type": route_type,
                },
                "llm_response": "当前会话已结束。",
                "timestamp": time.time(),
            }
            self._dialogue_context.set_last_execution_result(self._extract_execution_summary(result))
            return result
        task_session_id = str(getattr(turn.get("session", None), "task_session_id", "") or "")

        if route_type == "memory_query":
            result = self._handle_memory_query_route(instruction, route)
            result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=result,
            )
            self._record_dialogue_from_result(instruction, route_type, result)
            return result

        if route_type == "weather_query":
            result = self._handle_weather_query_route(instruction, route)
            result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=result,
            )
            self._record_dialogue_from_result(instruction, route_type, result)
            return result

        if route_type == "current_camera_query":
            result = self._handle_current_camera_query_route(instruction, route)
            result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=result,
            )
            self._record_dialogue_from_result(instruction, route_type, result)
            return result

        if route_type == "tutorial_query":
            result = self._handle_tutorial_query_route(instruction, route)
            result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=result,
            )
            self._record_dialogue_from_result(instruction, route_type, result)
            return result

        # 组装教程类问题路由到 project_qa，但必须优先走 tutorial_knowledge.json，避免 LLM 编造步骤
        if route_type == "project_qa":
            tutorial_try = self._knowledge_service.get_tutorial_guidance(instruction)
            if bool(tutorial_try.get("fixed_demo")) or bool(tutorial_try.get("success")):
                result = self._handle_tutorial_query_route(instruction, route)
                result = self._finalize_task_session_turn(
                    task_session_id=task_session_id,
                    instruction=instruction,
                    route_type=route_type,
                    result=result,
                )
                self._record_dialogue_from_result(instruction, route_type, result)
                return result

        if route_type in {"project_qa", "conversation", "mixed_intent", "execution_feedback"}:
            result = self._handle_dialogue_route(instruction, route)
            result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=result,
            )
            self._record_dialogue_from_result(instruction, route_type, result)
            return result

        result = self._execute_task_instruction_with_briefing(instruction)
        result = self._finalize_task_session_turn(
            task_session_id=task_session_id,
            instruction=instruction,
            route_type=route_type,
            result=result,
        )
        self._dialogue_context.set_last_execution_result(self._extract_execution_summary(result))
        return result

    def run_nl_instruction_stream(
        self,
        instruction: str,
        *,
        action_handler=None,
        progress_handler=None,
        completion_handler=None,
    ) -> None:
        """
        以流式方式执行一条自然语言指令（直接转发 execute_instruction_stream）。

        说明：
        - action_handler(action_dict)      每解析到一个动作时回调；
        - progress_handler(message: str)   执行过程中的简单进度文案；
        - completion_handler(result: dict) 全部动作执行完后的最终结果。
        """
        route = self._route_instruction(instruction)
        route_type = str(route.get("route_type", "task_instruction") or "task_instruction")
        if route_type != "task_instruction":
            result = self.run_nl_instruction(instruction)
            answer = str(
                result.get("execution_result", {}).get("message", "")
                or result.get("llm_response", "")
                or ""
            )
            if progress_handler:
                progress_handler(f"🗣️ 已通过统一交流入口处理: {route_type}")
            if completion_handler:
                er = dict(result.get("execution_result", {}) or {})
                completion_handler(
                    {
                        "user_instruction": instruction,
                        "total_actions": 0,
                        "action_results": [],
                        "llm_response": answer,
                        "full_ai_response": answer,
                        "success": bool(er.get("success", False)),
                        "local_handled": True,
                        "route_type": route_type,
                        "skip_ui_repeat_tts": bool(er.get("skip_ui_repeat_tts", False)),
                        "timestamp": time.time(),
                    }
                )
            return

        turn = self._prepare_task_session_turn(instruction, route)
        if bool(turn.get("cancelled_only", False)):
            result = {
                "user_instruction": instruction,
                "total_actions": 0,
                "action_results": [],
                "llm_response": "当前会话已结束。",
                "full_ai_response": "当前会话已结束。",
                "success": True,
                "local_handled": True,
                "route_type": route_type,
                "timestamp": time.time(),
                "execution_result": {
                    "success": True,
                    "message": "当前会话已结束。",
                    "task_session_cancelled": True,
                    "local_handled": True,
                    "route_type": route_type,
                },
            }
            if progress_handler:
                progress_handler("🛑 当前会话已结束")
            if completion_handler:
                completion_handler(result)
            return
        task_session_id = str(getattr(turn.get("session", None), "task_session_id", "") or "")

        def _wrapped_completion_handler(result: Dict[str, Any]) -> None:
            final_result = dict(result or {})
            final_result = self._finalize_task_session_turn(
                task_session_id=task_session_id,
                instruction=instruction,
                route_type=route_type,
                result=final_result,
            )
            if completion_handler:
                completion_handler(final_result)

        self._hds.execute_instruction_stream(
            instruction,
            action_handler=action_handler,
            progress_handler=progress_handler,
            completion_handler=_wrapped_completion_handler,
        )

    def get_available_functions(self) -> Dict[str, str]:
        """
        查询当前系统支持的函数及其说明。
        """
        return self._hds.get_available_functions()

    def get_available_actions(self) -> Dict[str, List[str]]:
        """
        获取系统支持的动作列表（向后兼容接口，直接转发 HierarchicalDecisionSystem.get_available_actions）。
        """
        return self._hds.get_available_actions()

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------

    def clear_history(self) -> None:
        """清空具身智能对话/任务历史。"""
        self._hds.clear_history()
        self._dialogue_context.clear()
        self._task_session_manager.clear_runtime()
        self._sync_task_session_prompt_context()

    def get_history(self) -> List[Dict[str, Any]]:
        """获取历史记录列表。"""
        return self._hds.get_history()

    def get_history_count(self) -> int:
        """获取历史记录条目数量。"""
        return self._hds.get_history_count()

    def get_dialogue_history(self) -> List[Dict[str, Any]]:
        """获取交流层独立对话历史。"""
        return list(self._dialogue_context.dialogue_history)

    def get_dialogue_history_count(self) -> int:
        """获取交流层独立对话历史数量。"""
        return len(self._dialogue_context.dialogue_history)

    # ------------------------------------------------------------------
    # 兼容旧接口 & 深度控制接口（供 GUI 等高阶调用）
    # ------------------------------------------------------------------

    def execute_instruction(self, instruction: str) -> Dict[str, Any]:
        """
        兼容旧接口：直接转发到 HierarchicalDecisionSystem.execute_instruction。
        """
        return self.run_nl_instruction(instruction)

    def try_handle_memory_query(self, instruction: str) -> Optional[Dict[str, Any]]:
        """
        尝试将指令作为“记忆问答”在本地处理。

        返回：
        - dict: 命中记忆问答并已构造结果
        - None: 不是记忆问答，继续走原有 LLM 主链
        """
        if hasattr(self._hds, "try_handle_memory_query"):
            delegated = self._hds.try_handle_memory_query(instruction)
            if delegated is not None:
                return delegated

        target = self._extract_memory_query_target(instruction)
        if not target:
            return None

        try:
            memory_query = self._get_memory_query()
            result = memory_query.query_object_location(
                target,
                preferred_instance_id=self._get_preferred_instance_id_from_active_session() or None,
            )
            answer = str(result.get("answer", "") or "")
        except Exception:
            return None

        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "memory_query",
                "param": {"object_name": target},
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

    def _handle_memory_query_route(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        if bool(route.get("force_memory_confirmation", False)):
            followup_result = self._handle_pending_memory_confirmation_followup(instruction, route)
            if followup_result is not None:
                return followup_result

        raw_memory_result = self.try_handle_memory_query(instruction)
        if raw_memory_result is None:
            # 路由层已解析出 target（如「帮我找一下X」无「在哪」）时，必须查库，禁止未查询就报「今天没有」
            fallback_target = str(route.get("target_object", "") or self._extract_memory_query_target(instruction) or "").strip()
            if fallback_target:
                try:
                    memory_query = self._get_memory_query()
                    result = memory_query.query_object_location(
                        fallback_target,
                        preferred_instance_id=self._get_preferred_instance_id_from_active_session() or None,
                    )
                    answer = str(result.get("answer", "") or "")
                    raw_memory_result = {
                        "user_instruction": instruction,
                        "task_plan": {
                            "func": "memory_query",
                            "param": {"object_name": fallback_target},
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
                except Exception:
                    raw_memory_result = None

        if raw_memory_result is None:
            target = str(route.get("target_object", "") or self._extract_memory_query_target(instruction) or "目标").strip()
            final_answer = f"今天的记忆里没有找到{target}。"
            self._dialogue_context.set_last_memory_answer(
                {
                    "query": instruction,
                    "answer": final_answer,
                    "memory_query": {"found": False, "object_name": target},
                }
            )
            return {
                "user_instruction": instruction,
                "task_plan": {
                    "func": "memory_query",
                    "param": {"query": instruction},
                    "local_handled": True,
                    "route_type": "memory_query",
                },
                "execution_result": {
                    "success": True,
                    "message": final_answer,
                    "memory_query": {"found": False, "object_name": target},
                    "local_handled": True,
                    "route_type": "memory_query",
                },
                "llm_response": final_answer,
                "timestamp": time.time(),
            }

        memory_payload = raw_memory_result.get("execution_result", {}).get("memory_query", {}) or {}
        factual_answer = str(raw_memory_result.get("execution_result", {}).get("message", "") or "")
        execution_result = dict(raw_memory_result.get("execution_result", {}) or {})
        if self._should_run_memory_confirmation(instruction, memory_payload):
            factual_answer, confirmation_payload = self._run_memory_confirmation_flow(
                instruction=instruction,
                memory_payload=memory_payload,
                fallback_answer=factual_answer,
            )
            execution_result["memory_confirmation"] = confirmation_payload
            execution_result["message"] = factual_answer
        final_answer = factual_answer
        self._dialogue_context.set_last_memory_answer(
            {
                "query": instruction,
                "answer": final_answer,
                "memory_query": memory_payload,
                "confirmation_result": execution_result.get("memory_confirmation", {}),
            }
        )
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "memory_query",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": "memory_query",
            },
            "execution_result": {
                **execution_result,
                "success": bool(execution_result.get("success", False)),
                "message": final_answer,
                "memory_query": memory_payload,
                "local_handled": True,
                "route_type": "memory_query",
            },
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    def _handle_pending_memory_confirmation_followup(
        self,
        instruction: str,
        route: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        last_memory_answer = dict(self._dialogue_context.last_memory_answer or {})
        memory_payload = dict(last_memory_answer.get("memory_query", {}) or {})
        if not bool(memory_payload.get("found", False)):
            return None
        pose = memory_payload.get("memory_joint_pose")
        if not isinstance(pose, (list, tuple)) or len(pose) < 6:
            return None

        fallback_answer = str(last_memory_answer.get("answer", "") or "").strip()
        final_answer, confirmation_payload = self._run_memory_confirmation_flow(
            instruction=instruction,
            memory_payload=memory_payload,
            fallback_answer="",
        )
        result = {
            "user_instruction": instruction,
            "task_plan": {
                "func": "memory_query",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": "memory_query",
            },
            "execution_result": {
                "success": True,
                "message": final_answer,
                "memory_query": memory_payload,
                "memory_confirmation": confirmation_payload,
                "local_handled": True,
                "route_type": "memory_query",
            },
            "llm_response": final_answer,
            "timestamp": time.time(),
        }
        self._dialogue_context.set_last_memory_answer(
            {
                "query": instruction,
                "answer": final_answer,
                "memory_query": memory_payload,
                "confirmation_result": confirmation_payload,
            }
        )
        return result

    def _should_run_memory_confirmation(self, instruction: str, memory_payload: Dict[str, Any]) -> bool:
        if not isinstance(memory_payload, dict):
            return False
        if not bool(memory_payload.get("found", False)):
            return False
        if bool(memory_payload.get("ambiguous_instances", False)):
            return False
        pose = memory_payload.get("memory_joint_pose")
        if not isinstance(pose, (list, tuple)) or len(pose) < 6:
            return False
        return True

    def _run_memory_confirmation_flow(
        self,
        *,
        instruction: str,
        memory_payload: Dict[str, Any],
        fallback_answer: str,
    ) -> tuple[str, Dict[str, Any]]:
        payload: Dict[str, Any] = {
            "attempted": False,
            "moved_to_memory_pose": False,
            "confirmation_ran": False,
            "confirmed": False,
            "returned_to_standby": False,
            "error": "",
            "scene_summary": "",
            "matched_object": {},
        }
        answer = str(fallback_answer or "").strip()
        pose = memory_payload.get("memory_joint_pose")
        if not isinstance(pose, (list, tuple)) or len(pose) < 6:
            payload["error"] = "memory_pose_missing"
            return answer, payload

        payload["attempted"] = True
        embodied_module = horizon_gateway.get_embodied_module()
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        world_model_module = horizon_gateway.get_world_model_module()

        try:
            moved = bool(embodied_module.c_a_j([float(v) for v in list(pose)[:6]], 1.35))
            payload["moved_to_memory_pose"] = moved
            if not moved:
                answer = "我刚才没有成功转到记忆位置，这次确认没完成。"
                return answer, payload

            time.sleep(0.45)
            observation = {}
            getter = getattr(embodied_internal, "_get_current_camera_observation", None)
            if callable(getter):
                observation = dict(getter() or {})
            frame = observation.get("frame")
            if frame is None:
                payload["error"] = "camera_frame_missing"
                answer = "我已经转到记忆位置了，但这次没有拿到相机画面，暂时没法确认。"
                return answer, payload

            perception = world_model_module.MultimodalPerceptionEngine(
                provider=self.provider,
                config_path=self.config_path,
                perception_profile=world_model_module.MultimodalPerceptionEngine.PROFILE_LIGHT_STRUCTURED,
            )
            scene_result = perception.analyze_scene_with_stable_ids(frame, prev_detections=None) or {}
            payload["confirmation_ran"] = True
            payload["scene_summary"] = str(scene_result.get("scene_summary", "") or "").strip()
            matched_object = self._pick_best_confirmation_object(
                target_name=str(memory_payload.get("object_name", "") or ""),
                memory_payload=memory_payload,
                scene_result=scene_result,
            )
            if matched_object:
                payload["confirmed"] = True
                payload["matched_object"] = dict(matched_object)
                answer = self._build_memory_confirmation_success_answer(memory_payload, matched_object)
            else:
                answer = self._build_memory_confirmation_miss_answer(memory_payload, payload["scene_summary"])
            return answer, payload
        except Exception as e:
            payload["error"] = str(e)
            answer = f"我刚才去记忆位置确认时出了点问题：{e}。"
            return answer, payload
        finally:
            try:
                standby_joints = demo_config.get_preset_action_joints("对话待机位", fallback=DEFAULT_CONVERSATION_READY_JOINTS)
                returned = bool(embodied_module.c_a_j(list(standby_joints), 1.8))
                payload["returned_to_standby"] = returned
                if returned:
                    time.sleep(0.35)
            except Exception as return_error:
                payload["returned_to_standby"] = False
                if not payload.get("error"):
                    payload["error"] = f"return_to_standby_failed: {return_error}"

    def _pick_best_confirmation_object(
        self,
        *,
        target_name: str,
        memory_payload: Dict[str, Any],
        scene_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        objects = list(scene_result.get("objects", []) or [])
        if not objects:
            return {}
        query = str(target_name or "").strip().lower()
        landmark_hint = str(memory_payload.get("landmark_hint", "") or "").strip().lower()
        relative_hint = str(memory_payload.get("relative_hint", "") or "").strip().lower()
        instance_label = str(memory_payload.get("instance_label", "") or "").strip().lower()

        def _score(item: Dict[str, Any]) -> tuple[int, float]:
            names = [
                str(item.get("name", "") or "").strip().lower(),
                str(item.get("canonical_name", "") or "").strip().lower(),
            ]
            names.extend([str(x).strip().lower() for x in (item.get("aliases") or []) if str(x).strip()])
            text_blob = " ".join(
                [
                    *names,
                    str(item.get("description", "") or "").strip().lower(),
                    str(item.get("relative_position", "") or "").strip().lower(),
                ]
            )
            exact = 0
            for candidate in names:
                if not candidate:
                    continue
                if candidate == query or candidate == instance_label:
                    exact = max(exact, 4)
                elif query and (query in candidate or candidate in query):
                    exact = max(exact, 3)
                elif instance_label and (instance_label in candidate or candidate in instance_label):
                    exact = max(exact, 2)
            ref_bonus = 0
            if landmark_hint and landmark_hint in text_blob:
                ref_bonus += 2
            if relative_hint and relative_hint in text_blob:
                ref_bonus += 1
            conf = float(item.get("score", item.get("confidence", 0.0)) or 0.0)
            return (exact + ref_bonus, conf)

        best = max(objects, key=_score)
        best_score = _score(best)
        if best_score[0] <= 0:
            return {}
        return dict(best)

    def _build_memory_confirmation_success_answer(
        self,
        memory_payload: Dict[str, Any],
        matched_object: Dict[str, Any],
    ) -> str:
        label = str(
            matched_object.get("canonical_name", "")
            or matched_object.get("name", "")
            or memory_payload.get("instance_label", "")
            or memory_payload.get("object_name", "")
            or "目标"
        ).strip()
        current_location = str(matched_object.get("relative_position", "") or "").strip()
        memory_location = self._build_memory_location_text(memory_payload)
        if current_location:
            return f"我已经找到{label}位置了，它在{current_location}。"
        if memory_location:
            return f"我已经找到{label}位置了，它在{memory_location}。"
        return f"我已经找到{label}位置了。"

    def _build_memory_confirmation_miss_answer(self, memory_payload: Dict[str, Any], scene_summary: str) -> str:
        label = str(memory_payload.get("instance_label", "") or memory_payload.get("object_name", "") or "目标").strip()
        memory_location = self._build_memory_location_text(memory_payload)
        if memory_location:
            return f"我这次在{memory_location}没有重新看到{label}。"
        return f"我这次没有重新看到{label}。"

    def _build_memory_location_text(self, memory_payload: Dict[str, Any]) -> str:
        landmark = str(memory_payload.get("landmark_hint", "") or "").strip()
        relative = str(memory_payload.get("relative_hint", "") or "").strip()
        support_surface = str(memory_payload.get("support_surface", "") or "").strip()
        if landmark and relative:
            return f"{landmark}{relative}"
        if landmark:
            return landmark
        if relative and support_surface == "table":
            return f"桌面{relative}位置"
        if relative:
            return relative
        scene_sector = str(memory_payload.get("scene_sector", "") or "").strip().lower()
        sector_map = {
            "front_left": "桌面左前区域",
            "front_center": "桌面中前区域",
            "front_right": "桌面右前区域",
            "left": "桌面左侧区域",
            "center": "桌面中间区域",
            "right": "桌面右侧区域",
        }
        return sector_map.get(scene_sector, "")

    def _handle_weather_query_route(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        day_offset = self._infer_weather_day_offset(instruction)
        if day_offset > 0:
            weather_info = self._weather_service.get_forecast_weather("东莞", day_offset=day_offset)
        else:
            weather_info = self._weather_service.get_current_weather("东莞")
        weather_summary = str(weather_info.get("summary", "") or "").strip()
        if weather_info.get("success"):
            if day_offset > 0:
                final_answer = f"东莞明天天气我帮您查好了。{weather_summary}"
            else:
                final_answer = f"东莞今天天气我帮您查好了。{weather_summary}"
        else:
            if day_offset > 0:
                final_answer = "我这次没有查到东莞明天的天气预报，您稍后可以再问我一次。"
            else:
                final_answer = "我这次没有查到东莞实时天气，您稍后可以再问我一次。"
        execution_payload = {
            "success": bool(weather_info.get("success", False)),
            "message": final_answer,
            "local_handled": True,
            "route_type": "weather_query",
            "weather": dict(weather_info or {}),
        }
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "weather_query",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": "weather_query",
            },
            "execution_result": execution_payload,
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    @staticmethod
    def _infer_weather_day_offset(instruction: str) -> int:
        text = str(instruction or "").strip()
        if not text:
            return 0
        if "明天" in text:
            return 1
        if "后天" in text:
            return 2
        return 0

    def _handle_tutorial_query_route(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        tutorial_result = self._knowledge_service.get_tutorial_guidance(instruction)
        if bool(tutorial_result.get("fixed_demo", False)):
            time.sleep(5.0)
        final_answer = str(
            tutorial_result.get("answer")
            or tutorial_result.get("message")
            or "我暂时没有找到对应的教程步骤。"
        ).strip()
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "tutorial_query",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": "tutorial_query",
            },
            "execution_result": {
                "success": bool(tutorial_result.get("success", False)),
                "message": final_answer,
                "local_handled": True,
                "route_type": "tutorial_query",
                "tutorial_result": dict(tutorial_result or {}),
            },
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    def _move_to_named_preset(
        self,
        embodied_module: Any,
        preset_name: str,
        *,
        fallback: Optional[List[float]] = None,
        duration: float = 2.5,
    ) -> bool:
        try:
            if embodied_module is not None and hasattr(embodied_module, "e_p_a"):
                if bool(embodied_module.e_p_a(str(preset_name or ""), "normal")):
                    return True
        except Exception:
            pass
        joints = demo_config.get_preset_action_joints(preset_name, fallback=fallback or [])
        if not joints:
            return False
        try:
            return bool(embodied_module.c_a_j(list(joints), float(duration or 2.5)))
        except Exception:
            return False

    def _capture_current_camera_dialogue_multimodal(self, user_instruction: str = "") -> Dict[str, Any]:
        """
        对话型「当前画面」：短文本多模态；prompt 使用本仓库 generate_multimodal_vision_prompt（与旧版 v_s_a 文案同一路由），不用 MultimodalPerceptionEngine。
        """
        result: Dict[str, Any] = {
            "brief_answer": "",
            "scene_summary": "",
            "objects": [],
            "attention_notes": [],
            "raw_answer": "",
            "camera_source": "",
            "timestamp": None,
            "error": "",
            "perception_mode": "dialogue_vision_short",
        }
        try:
            embodied_internal = horizon_gateway.get_embodied_internal_module()
            getter = getattr(embodied_internal, "_get_current_camera_observation", None)
            if not callable(getter):
                result["error"] = "camera_getter_missing"
                return result
            observation = dict(getter() or {})
            frame = observation.get("frame")
            result["camera_source"] = str(observation.get("source", "") or "")
            result["timestamp"] = observation.get("timestamp")
            if frame is None:
                result["error"] = "camera_frame_missing"
                return result
            vision_prompt = embodied_core_prompt.generate_multimodal_vision_prompt(
                str(user_instruction or "").strip()
            )
            brief = str(
                self._describe_current_frame_fallback(
                    frame=frame,
                    embodied_internal=embodied_internal,
                    prompt=vision_prompt,
                )
                or ""
            ).strip()
            result["brief_answer"] = brief
            result["raw_answer"] = brief
            result["scene_summary"] = brief
            if not brief:
                result["error"] = result.get("error") or "multimodal_empty"
            return result
        except Exception as exc:
            result["error"] = str(exc)
            return result

    def _describe_current_frame_fallback(
        self,
        *,
        frame: Any,
        embodied_internal: Any,
        prompt: Optional[str] = None,
    ) -> str:
        temp_image_path = ""
        try:
            saver = getattr(embodied_internal, "_save_frame_to_temp_file", None)
            if not callable(saver):
                return ""
            temp_image_path = str(saver(frame) or "").strip()
            if not temp_image_path:
                return ""
            sdk = horizon_gateway.create_aisdk(config_path=self.config_path)
            provider = str(self.provider or "").strip()
            if not provider:
                config = getattr(sdk, "config", {}) or {}
                providers = config.get("providers", {}) if isinstance(config, dict) else {}
                for name in ("alibaba", "deepseek"):
                    info = providers.get(name, {})
                    if isinstance(info, dict) and info.get("enabled", True) and info.get("api_key"):
                        provider = name
                        break
            if not provider:
                return ""
            vision_prompt = str(prompt or "").strip() or CURRENT_CAMERA_FALLBACK_VISION_PROMPT
            result = sdk.multimodal(
                provider=provider,
                mode="image",
                prompt=vision_prompt,
                image_path=temp_image_path,
            )
            return self._extract_multimodal_text(result)
        except Exception:
            return ""
        finally:
            try:
                if temp_image_path and os.path.exists(temp_image_path):
                    os.unlink(temp_image_path)
            except Exception:
                pass

    @staticmethod
    def _extract_multimodal_text(result: Any) -> str:
        try:
            content = result["response"]["choices"][0]["message"]["content"]
            if content is not None:
                return str(content).strip()
        except Exception:
            pass
        return str(result or "").strip()

    def _handle_current_camera_query_route(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        scene_result = self._capture_current_camera_dialogue_multimodal(instruction)
        got_vision = bool(str(scene_result.get("brief_answer") or scene_result.get("raw_answer") or "").strip())
        final_answer = str(scene_result.get("brief_answer") or scene_result.get("raw_answer") or "").strip()
        if not final_answer:
            final_answer = "我这次没有稳定拿到当前画面的有效识别结果。"
        execution_payload = {
            "success": bool(got_vision),
            "message": final_answer,
            "local_handled": True,
            "route_type": "current_camera_query",
            "scene_result": dict(scene_result or {}),
        }
        self._dialogue_context.set_last_execution_result(
            {
                "route_type": "current_camera_query",
                "message": final_answer,
                "success": bool(got_vision),
            }
        )
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "current_camera_query",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": "current_camera_query",
            },
            "execution_result": execution_payload,
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    @staticmethod
    def _dialogue_chain_already_spoke(dialogue_result: Dict[str, Any]) -> bool:
        """
        t_s_a / smart_chat 已在扬声器链路完成播报时，具身 UI 侧不要再 sdk.tts 整段复读一遍。
        文本回退（无扬声器）时须由 UI 补播。
        """
        dr = dict(dialogue_result or {})
        if bool(dr.get("fallback_text_only")):
            return False
        if not bool(dr.get("success")):
            return False
        if bool(dr.get("fallback_nonstream_speaker")):
            tr = dict(dr.get("tts_result") or {})
            return bool(tr.get("success", False))
        tr = dict(dr.get("tts_result") or {})
        if tr.get("fallback_text_only"):
            return False
        if bool(tr.get("success", False)):
            return True
        # 部分链路成功返回回答但未回填 tts_result：仍视为对话链已尝试扬声器模式，避免 UI 再整段叠播
        if not tr and str(dr.get("message", "") or "").strip():
            return True
        return False

    def _handle_dialogue_route(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        route_type = str(route.get("route_type", "conversation") or "conversation")
        dialogue_payload = self._build_dialogue_payload(
            instruction=instruction,
            route=route,
            dialogue_mode=route_type,
        )
        dialogue_result = self._run_dialogue_response(instruction, dialogue_payload)
        final_answer = str(dialogue_result.get("message", "") or "")
        skip_ui_repeat_tts = self._dialogue_chain_already_spoke(dialogue_result)
        self._dialogue_context.set_last_execution_result(
            {
                "route_type": route_type,
                "message": final_answer,
                "success": bool(dialogue_result.get("success", False)),
            }
        )
        return {
            "user_instruction": instruction,
            "task_plan": {
                "func": "dialogue_response",
                "param": {"query": instruction},
                "local_handled": True,
                "route_type": route_type,
            },
            "execution_result": {
                "success": bool(dialogue_result.get("success", False)),
                "message": final_answer,
                "dialogue_result": dialogue_result,
                "local_handled": True,
                "route_type": route_type,
                "skip_ui_repeat_tts": skip_ui_repeat_tts,
            },
            "llm_response": final_answer,
            "timestamp": time.time(),
        }

    def _build_dialogue_payload(
        self,
        *,
        instruction: str,
        route: Dict[str, Any],
        dialogue_mode: str,
        factual_answer: str = "",
        memory_payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        planner = getattr(self._hds, "high_level_planner", None)
        knowledge_snippets = self._knowledge_service.get_relevant_knowledge(
            query=instruction,
            route_type=dialogue_mode,
            max_sections=4,
        )
        runtime_knowledge = self._knowledge_service.build_runtime_knowledge(
            query=instruction,
            planner=planner,
            control_mode=self.control_mode,
        )
        latest_execution = dict(self._dialogue_context.last_execution_result or {})
        validation_summary = self._build_validation_summary(latest_execution)
        suggested_next_step = self._build_suggested_next_step(dialogue_mode, latest_execution)
        return {
            "dialogue_mode": dialogue_mode,
            "route_reason": str(route.get("reason", "") or ""),
            "persona_profile": self._knowledge_service.get_persona_profile(),
            "knowledge_snippets": knowledge_snippets,
            "runtime_knowledge": runtime_knowledge,
            "world_model_brief": self._build_world_model_brief(instruction),
            "conversation_history": self._dialogue_context.build_history_text(max_turns=6),
            "recent_state": self._dialogue_context.build_recent_state_text(),
            "factual_answer": factual_answer,
            "memory_payload": dict(memory_payload or {}),
            "execution_summary": latest_execution,
            "validation_summary": validation_summary,
            "suggested_next_step": suggested_next_step,
            "task_session_payload": self.get_active_task_session_payload(),
            "session_id": self._dialogue_context.session_id,
            "use_context": True,
            "llm_provider": self.provider,
            "llm_model": self.model,
            "config_path": self.config_path,
        }

    def _build_world_model_brief(self, instruction: str) -> str:
        planner = getattr(self._hds, "high_level_planner", None)
        if planner is not None and hasattr(planner, "build_world_model_context"):
            try:
                return str(planner.build_world_model_context(instruction) or "").strip()
            except Exception:
                return ""
        return ""

    def _run_dialogue_response(self, instruction: str, dialogue_payload: Dict[str, Any]) -> Dict[str, Any]:
        embodied_module = horizon_gateway.get_embodied_module()
        result = embodied_module.t_s_a(
            pr=instruction,
            dialogue_payload=dialogue_payload,
            return_result=True,
        )
        if isinstance(result, dict):
            return result
        return {"success": bool(result), "message": ""}

    def _execute_task_instruction_with_briefing(self, instruction: str) -> Dict[str, Any]:
        hds = self._hds
        print(f"\n🎯 接收用户指令: {instruction}")
        print("=" * 50)

        try:
            print("📊 [高层] 开始任务规划...")
            task_plan = hds.high_level_planner.plan_task(instruction)
            print("📊 [高层] 任务规划完成")

            validation_result = hds._validate_task_plan_before_execution(instruction, task_plan)
            pre_execution_briefing = self._build_pre_execution_briefing(
                instruction=instruction,
                task_plan=task_plan,
                validation_result=validation_result,
            )

            if not validation_result.get("ok", False):
                error_message = validation_result.get("reason", "执行前校验未通过")
                print(f"❌ [校验] {error_message}")
                print("=" * 50)
                return {
                    "user_instruction": instruction,
                    "task_plan": task_plan,
                    "execution_result": {
                        "success": False,
                        "error": error_message,
                        "validation_failed": True,
                        "validation_result": validation_result,
                        "message": "",
                    },
                    "validation_result": validation_result,
                    "pre_execution_briefing": pre_execution_briefing,
                    "llm_response": getattr(hds.high_level_planner, "last_llm_response", None),
                    "timestamp": time.time(),
                }

            print("✅ [校验] 执行前规则校验通过")
            execution_result = hds.middle_level_parser.parse_and_execute(task_plan)
            final_result = {
                "user_instruction": instruction,
                "task_plan": task_plan,
                "execution_result": execution_result,
                "validation_result": validation_result,
                "pre_execution_briefing": pre_execution_briefing,
                "llm_response": getattr(hds.high_level_planner, "last_llm_response", None),
                "timestamp": time.time(),
            }
            print("=" * 50)
            return final_result
        except Exception as e:
            print(f"\n❌ [系统] 指令执行失败: {str(e)}")
            print("=" * 50)
            return {
                "user_instruction": instruction,
                "task_plan": {"error": str(e)},
                "execution_result": {"success": False, "error": str(e)},
                "pre_execution_briefing": "",
                "llm_response": getattr(hds.high_level_planner, "last_llm_response", None),
                "timestamp": time.time(),
            }

    def _record_dialogue_from_result(self, instruction: str, route_type: str, result: Dict[str, Any]) -> None:
        answer = str(
            result.get("execution_result", {}).get("message", "")
            or result.get("llm_response", "")
            or ""
        ).strip()
        if answer:
            self._dialogue_context.add_turn(
                user_query=instruction,
                assistant_answer=answer,
                dialogue_mode=route_type,
                metadata={"route_type": route_type},
            )

    @staticmethod
    def _extract_execution_summary(result: Dict[str, Any]) -> Dict[str, Any]:
        execution_result = dict(result.get("execution_result", {}) or {})
        task_plan = dict(result.get("task_plan", {}) or {})
        validation_result = dict(result.get("validation_result", {}) or execution_result.get("validation_result", {}) or {})
        task_summary = EmbodiedSDK._build_task_summary(task_plan)
        pre_execution_briefing = str(result.get("pre_execution_briefing", "") or "").strip()
        return {
            "success": bool(execution_result.get("success", False)),
            "message": str(execution_result.get("message", "") or ""),
            "error": str(execution_result.get("error", "") or ""),
            "route_type": str(task_plan.get("route_type", "") or execution_result.get("route_type", "") or ""),
            "validation_failed": bool(execution_result.get("validation_failed", False)),
            "validation_reason": str(validation_result.get("reason", "") or execution_result.get("error", "") or ""),
            "validation_code": str(validation_result.get("code", "") or ""),
            "task_plan": task_plan,
            "task_summary": task_summary,
            "action_funcs": list(validation_result.get("action_funcs", []) or []),
            "pre_execution_briefing": pre_execution_briefing,
        }

    def _route_instruction(self, instruction: str) -> Dict[str, Any]:
        pending_memory_followup = self._build_pending_memory_confirmation_route(instruction)
        if pending_memory_followup is not None:
            return pending_memory_followup
        return self._dialogue_router.route(
            instruction,
            has_recent_execution=bool(self._dialogue_context.last_execution_result),
            has_recent_memory=bool(self._dialogue_context.last_memory_answer),
            has_recent_perception=bool(self._dialogue_context.last_active_perception_result),
        )

    def _build_pending_memory_confirmation_route(self, instruction: str) -> Optional[Dict[str, Any]]:
        text = str(instruction or "").strip()
        if not text:
            return None
        last_memory_answer = dict(self._dialogue_context.last_memory_answer or {})
        memory_payload = dict(last_memory_answer.get("memory_query", {}) or {})
        if not bool(memory_payload.get("found", False)):
            return None
        pose = memory_payload.get("memory_joint_pose")
        if not isinstance(pose, (list, tuple)) or len(pose) < 6:
            return None

        answer_text = str(last_memory_answer.get("answer", "") or "").strip()
        confirmation_requested = bool(memory_payload.get("needs_confirmation")) or str(memory_payload.get("confirmation_policy", "") or "").strip() == "required"
        confirmation_requested = confirmation_requested or any(token in answer_text for token in ("转过去确认", "再确认", "复看"))
        if not confirmation_requested:
            return None

        normalized = text.replace("？", "?").replace("。", "").replace("，", ",").strip().lower()
        affirmative_tokens = {
            "可以",
            "好",
            "好的",
            "行",
            "好啊",
            "好呀",
            "嗯",
            "嗯嗯",
            "去吧",
            "确认",
            "确认一下",
            "去确认",
            "再确认",
            "去看看",
            "看一下",
            "再看一下",
        }
        if normalized not in affirmative_tokens and not any(token in normalized for token in ("确认", "去看", "去找", "转过去")):
            return None

        return {
            "route_type": "memory_query",
            "reason": "memory_confirmation_followup",
            "confidence": 0.99,
            "force_memory_confirmation": True,
            "target_object": str(memory_payload.get("object_name", "") or "").strip(),
        }

    @staticmethod
    def _build_task_summary(task_plan: Dict[str, Any]) -> str:
        if not isinstance(task_plan, dict):
            return ""
        if isinstance(task_plan.get("sequence"), list):
            funcs = [str(item.get("func", "") or "") for item in task_plan.get("sequence", []) if isinstance(item, dict)]
            funcs = [item for item in funcs if item]
            if funcs:
                return f"sequence: {' -> '.join(funcs)}"
            return "sequence"
        func = str(task_plan.get("func", "") or "").strip()
        if func:
            return f"single_action: {func}"
        return ""

    @staticmethod
    def _build_pre_execution_briefing(
        *,
        instruction: str,
        task_plan: Dict[str, Any],
        validation_result: Dict[str, Any],
    ) -> str:
        if not isinstance(task_plan, dict):
            return ""

        actions: List[str] = []
        if isinstance(task_plan.get("sequence"), list):
            actions = [str(item.get("func", "") or "").strip() for item in task_plan.get("sequence", []) if isinstance(item, dict)]
        elif task_plan.get("func"):
            actions = [str(task_plan.get("func", "")).strip()]

        action_map = {
            "t_s_a": "先进行语音说明",
            "v_s_a": "先观察当前画面",
            "v_r_o": "先定位目标物体",
            "c_c_g": "再控制夹爪动作",
            "c_a_j": "执行关节运动",
            "e_p_a": "执行预设动作",
            "m_a_p": "移动到指定位置",
            "m_t_p": "移动 TCP 到目标点",
        }

        readable_steps = [action_map.get(item, item) for item in actions if item]
        steps_text = "，".join(readable_steps[:4]) if readable_steps else "先按当前规划执行任务"

        if validation_result and not validation_result.get("ok", True):
            reason = str(validation_result.get("reason", "") or "执行前校验未通过").strip().rstrip("。")
            return f"我刚才准备按你的要求执行，但在真正动作前做了安全校验，这一步被拦住了，原因是：{reason}。"

        if readable_steps:
            if steps_text.startswith("先"):
                return f"我准备{steps_text}。如果中途发现目标不明确或条件不满足，我会停下来并告诉你原因。"
            return f"我准备先{steps_text}。如果中途发现目标不明确或条件不满足，我会停下来并告诉你原因。"

        instruction_text = str(instruction or "").strip()
        if instruction_text:
            return f"我准备先按你的要求处理这条任务，并在执行前做一次规则校验。"
        return "我准备先处理这条任务，并在执行前做一次规则校验。"

    @staticmethod
    def _build_validation_summary(execution_summary: Dict[str, Any]) -> str:
        if not execution_summary:
            return "暂无最近一次执行/校验摘要。"
        def _clean_tail(text: str) -> str:
            return str(text or "").strip().rstrip("。.!！?？")
        if execution_summary.get("validation_failed"):
            reason = _clean_tail(execution_summary.get("validation_reason", "") or "规则校验未通过")
            task_summary = str(execution_summary.get("task_summary", "") or "").strip()
            if task_summary:
                return f"最近一次任务在执行前被拦截。原因：{reason}。任务摘要：{task_summary}。"
            return f"最近一次任务在执行前被拦截。原因：{reason}。"
        if execution_summary.get("success"):
            task_summary = str(execution_summary.get("task_summary", "") or "").strip()
            message = _clean_tail(execution_summary.get("message", "") or "执行成功")
            if task_summary:
                return f"最近一次任务执行成功。任务摘要：{task_summary}。结果：{message}。"
            return f"最近一次任务执行成功。结果：{message}。"
        error = _clean_tail(execution_summary.get("error", "") or execution_summary.get("message", "") or "执行失败")
        task_summary = str(execution_summary.get("task_summary", "") or "").strip()
        if task_summary:
            return f"最近一次任务执行失败。任务摘要：{task_summary}。错误：{error}。"
        return f"最近一次任务执行失败。错误：{error}。"

    @staticmethod
    def _build_suggested_next_step(dialogue_mode: str, execution_summary: Dict[str, Any]) -> str:
        if dialogue_mode == "mixed_intent":
            return "当前输入同时包含交流/解释和动作诉求。此轮优先先解释、先澄清，不直接默认执行；如需执行动作，请再明确下达任务。"
        if dialogue_mode == "execution_feedback" and execution_summary.get("validation_failed"):
            return "如果你希望我继续执行，可以把目标和动作说得更明确一些；如果你只是想确认原因，我会优先解释被拦截的原因。"
        if dialogue_mode == "execution_feedback":
            return "如果需要，我可以根据刚才的结果继续解释下一步，或者在你确认后继续执行新的动作。"
        return "如有需要，我可以继续解释、继续确认目标，或在你明确下达任务后进入执行链。"

    def _get_memory_query(self):
        if self._memory_query is None:
            world_model_module = horizon_gateway.get_world_model_module()
            self._memory_query = world_model_module.MemoryQuery()
        return self._memory_query

    def _prepare_task_session_turn(self, instruction: str, route: Dict[str, Any]) -> Dict[str, Any]:
        turn = self._task_session_manager.prepare_turn(
            instruction=instruction,
            route=route,
            orchestrator=self._task_orchestrator,
        )
        self._sync_task_session_prompt_context()
        return turn

    def _finalize_task_session_turn(
        self,
        *,
        task_session_id: str,
        instruction: str,
        route_type: str,
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        sid = str(task_session_id or "").strip()
        if not sid:
            return result

        memory_payload = dict(result.get("execution_result", {}).get("memory_query", {}) or {})
        selected_instance = self._extract_selected_instance_from_memory_payload(memory_payload)
        if selected_instance:
            self._task_session_manager.set_selected_instance(sid, selected_instance)

        session = self._task_session_manager.update_after_result(
            session_id=sid,
            instruction=instruction,
            route_type=route_type,
            result=result,
        )
        session_payload = session.to_payload() if session is not None else None
        archived = None
        if session is not None and str(getattr(session, "status", "") or "") in {"completed", "cancelled"}:
            archived = self._task_session_manager.archive_terminal_session()
            if archived is not None:
                try:
                    self._session_summary_service.persist_session(archived)
                except Exception:
                    pass

        self._sync_task_session_prompt_context()
        if session_payload is not None:
            result = dict(result or {})
            result["task_session"] = dict(session_payload)
        return result

    def _sync_task_session_prompt_context(self) -> None:
        planner = getattr(self._hds, "high_level_planner", None)
        if planner is None:
            return
        try:
            setattr(planner, "_task_session_prompt_context", dict(self.get_active_task_session_payload() or {}))
        except Exception:
            pass

    def _get_preferred_instance_id_from_active_session(self) -> str:
        payload = self.get_active_task_session_payload()
        if not isinstance(payload, dict):
            return ""
        return str(
            payload.get("selected_instance_id")
            or dict(payload.get("selected_instance", {}) or {}).get("instance_id")
            or ""
        ).strip()

    @staticmethod
    def _extract_selected_instance_from_memory_payload(memory_payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(memory_payload or {})
        instance_id = str(payload.get("instance_id", "") or payload.get("preferred_instance_id", "") or "").strip()
        if not instance_id:
            return {}
        return {
            "instance_id": instance_id,
            "instance_label": str(payload.get("instance_label", "") or "").strip(),
            "canonical_name": str(payload.get("object_name", "") or "").strip(),
            "scene_sector": str(payload.get("scene_sector", "") or "").strip(),
            "relative_hint": str(payload.get("relative_hint", "") or "").strip(),
            "support_surface": str(payload.get("support_surface", "") or "").strip(),
            "landmark_hint": str(payload.get("landmark_hint", "") or "").strip(),
        }

    def get_active_task_session_payload(self) -> Dict[str, Any]:
        return self._task_session_manager.build_active_payload()

    def has_active_task_session(self) -> bool:
        return bool(self._task_session_manager.has_active_session())

    def is_waiting_user_within_active_session(self) -> bool:
        return bool(self._task_session_manager.is_waiting_user())

    def cancel_active_task_session(self, reason: str = "") -> bool:
        payload = self.get_active_task_session_payload()
        sid = str(payload.get("task_session_id", "") or "").strip()
        if not sid:
            return False
        result = {
            "execution_result": {
                "success": True,
                "message": str(reason or "当前会话已取消").strip() or "当前会话已取消",
                "task_session_cancelled": True,
            },
            "llm_response": str(reason or "当前会话已取消").strip() or "当前会话已取消",
        }
        self._finalize_task_session_turn(
            task_session_id=sid,
            instruction=str(reason or "cancel_active_session"),
            route_type=str(payload.get("route_type", "") or "conversation"),
            result=result,
        )
        return True

    def _extract_memory_query_target(self, instruction: str) -> Optional[str]:
        text = str(instruction or "").strip()
        if not text:
            return None

        normalized = text.replace("？", "?").replace("。", "").replace("，", ",").strip()
        lowered = normalized.lower()

        cn_patterns = [
            r"(?:你|您)(?:有)?(?:看到|看见)(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
            r"(?:请问|帮我看看|帮我找一下|帮我找找|帮我看看一下|告诉我)?(.+?)(?:在哪里|在哪儿|在哪边|在哪)\s*[吗呢呀]?\s*$",
            r"(?:请告诉我|告诉我|我想知道)?(.+?)的位置\s*[吗呢呀]?\s*$",
            # 句尾无「在哪」的找物（须放在带「在哪」的模式之后，避免吞掉「绿色球在哪」整段）
            r"(?:你|您)?(?:请)?(?:帮我)?(?:找一下|找找|找到|找)(.+)$",
        ]
        en_patterns = [
            r"where is (.+)$",
            r"where's (.+)$",
        ]

        for pattern in cn_patterns:
            match = re.search(pattern, normalized)
            if match:
                candidate = self._normalize_memory_target(match.group(1))
                if candidate:
                    return candidate

        for pattern in en_patterns:
            match = re.search(pattern, lowered)
            if match:
                candidate = self._normalize_memory_target(match.group(1))
                if candidate:
                    return candidate

        return None

    def _normalize_memory_target(self, text: str) -> Optional[str]:
        return normalize_object_reference_optional(text)

    @property
    def high_level_planner(self) -> Any:
        """
        暴露内部的 HighLevelPlanner（只读属性，供流式/高级用法使用）。
        """
        return getattr(self._hds, "high_level_planner", None)

    @property
    def middle_level_parser(self) -> Any:
        """
        暴露内部的 MiddleLevelParser（只读属性，供单步动作执行等高级用法使用）。
        """
        return getattr(self._hds, "middle_level_parser", None)

    # ------------------------------------------------------------------
    # 全局紧急停止标志封装
    # ------------------------------------------------------------------

    def set_emergency_stop_flag(self, flag: bool) -> None:
        """
        设置全局紧急停止标志。

        Args:
            flag: True 表示触发紧急停止，False 表示清除紧急停止状态。
        """
        embodied_internal = horizon_gateway.get_embodied_internal_module()
        embodied_internal.set_emergency_stop_flag(flag)

    def clear_emergency_stop_flag(self) -> None:
        """清除全局紧急停止标志（等价于 set_emergency_stop_flag(False)）。"""
        self.set_emergency_stop_flag(False)

    def emergency_stop(self) -> None:
        """触发全局紧急停止（等价于 set_emergency_stop_flag(True)）。"""
        self.set_emergency_stop_flag(True)

