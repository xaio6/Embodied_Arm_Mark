#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
真实机械臂功能函数库
提供标准化的真实机械臂控制接口，供具身智能 / LLM 任务规划内部使用

本文件只包含给LLM使用的核心功能函数：
- c_a_j: 控制机械臂关节角度运动
- e_p_a: 执行预设的动作
- t_s_a: 语言对话与语音播报功能
- v_s_a: 视觉分析与语音播报功能
- v_r_o: 对指定物体进行抓取
- c_c_g: 控制夹爪

所有内部辅助函数已移至 embodied_internal.py / internal_motion_executor.py。
注意：本文件中的短名函数属于具身内部执行面，不是外部 SDK 业务接口。
"""

import sys
import os
import json
import time
import threading
import builtins
# 添加项目根目录到Python路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import numpy as np
from typing import List, Optional, Tuple, Dict, Any

# 导入内部辅助函数
from . import embodied_internal
from ...AI_SDK import AISDK
from ...AI_SDK.utils.helpers import strip_llm_thinking_artifacts
from ...AI_SDK.vision_coordinates import (
    CoordinateFormatError,
    normalize_bbox as normalize_vlm_bbox,
    normalize_point as normalize_vlm_point,
    resolve_coordinate_space,
)
from .prompt import (
    generate_container_place_prompt,
    generate_empty_table_place_prompt,
    generate_multimodal_vision_prompt,
    generate_object_detection_prompt,
    generate_relative_place_prompt,
    generate_voice_conversation_prompt,
)
from .internal_motion_executor import dispatch_claw_action, dispatch_joint_move, dispatch_preset_action


def _safe_print(*args, **kwargs) -> None:
    try:
        builtins.print(*args, **kwargs)
    except (OSError, UnicodeEncodeError, ValueError):
        pass


# 无桌面小参照物时，v_r_o 使用此 obj 触发 place_empty 多模态像素链（与 prompt / 规划注入一致）
PLACE_EMPTY_TABLE_VRO_LABEL = "桌面空旷卸放点"
PLACE_IN_CONTAINER_PREFIX = "__place_in_container__:"
PLACE_BESIDE_OBJECT_PREFIX = "__place_beside_object__:"


def _is_empty_table_place_vision_desc(object_desc: str) -> bool:
    """是否走「多模态选桌面空旷像素 + 与抓取相同深度/逆解链」的卸放定位。"""
    raw = str(object_desc or "").strip().lower()
    if not raw:
        return False
    compact = raw.replace(" ", "")
    if "__place_empty_table__" in compact:
        return True
    keys = (
        "桌面空旷卸放点",
        "桌面卸放空旷",
        "空旷卸放点",
        "桌面空旷处",
        "empty_table_place",
        "table_place_empty",
    )
    return any(k.lower() in raw for k in keys)


def _parse_place_target_desc(object_desc: str) -> Tuple[str, str]:
    raw = str(object_desc or "").strip()
    if not raw:
        return "", ""
    lowered = raw.lower()
    if _is_empty_table_place_vision_desc(raw):
        return "empty_table", ""
    if lowered.startswith(PLACE_IN_CONTAINER_PREFIX.lower()):
        return "container", raw[len(PLACE_IN_CONTAINER_PREFIX):].strip()
    if lowered.startswith(PLACE_BESIDE_OBJECT_PREFIX.lower()):
        return "beside", raw[len(PLACE_BESIDE_OBJECT_PREFIX):].strip()
    return "", ""


def _unwrap_place_anchor_name(object_desc: str) -> str:
    mode, target = _parse_place_target_desc(object_desc)
    if mode and target:
        return str(target).strip()
    return str(object_desc or "").strip()


print = _safe_print

# 公开内部函数供外部调用（保持向后兼容）
_set_real_motors = embodied_internal._set_real_motors
_set_motion_params = embodied_internal._set_motion_params
_get_motion_params = embodied_internal._get_motion_params
_set_grasp_params = embodied_internal._set_grasp_params
_get_grasp_params = embodied_internal._get_grasp_params
_set_claw_params = embodied_internal._set_claw_params
_get_claw_params = embodied_internal._get_claw_params
_set_claw_controller = embodied_internal._set_claw_controller
_get_claw_controller = embodied_internal._get_claw_controller
_wait_for_motors_to_position = embodied_internal._wait_for_motors_to_position
_get_motor_position = embodied_internal._get_motor_position
_calculate_movement_timeout = embodied_internal._calculate_movement_timeout
_is_y_board = embodied_internal._is_y_board
_extract_json_from_response = embodied_internal._extract_json_from_response
is_valid_solution = embodied_internal.is_valid_solution
select_best_solution = embodied_internal.select_best_solution
set_emergency_stop_flag = embodied_internal.set_emergency_stop_flag
is_emergency_stop_active = embodied_internal.is_emergency_stop_active
check_emergency_stop = embodied_internal.check_emergency_stop
_get_current_arm_pose = embodied_internal._get_current_arm_pose
_return_to_initial_and_stop = embodied_internal._return_to_initial_and_stop
_dialogue_speaker_disabled = False


def _coerce_grasp_bool(value: Any, default: bool = False) -> bool:
    """配置/YAML 中 use_dynamic_pose 可能为字符串 \"false\"，bool(\"false\") 在 Python 为 True，必须显式解析。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value) and float(value) != 0.0
    s = str(value).strip().lower()
    if s in ("0", "false", "no", "off", "", "none", "null"):
        return False
    if s in ("1", "true", "yes", "on"):
        return True
    return default


def _fast_no_tts_enabled() -> bool:
    flag = str(os.environ.get("HORIZON_FAST_NO_TTS", "") or "").strip().lower()
    return flag in {"1", "true", "yes", "on"}


def _normalize_search_query_text(text: str) -> str:
    candidate = _unwrap_place_anchor_name(str(text or "").strip()).lower()
    if not candidate:
        return ""
    for token in (
        "帮我", "找一下", "找找", "看一下", "看看", "确认一下",
        "抓取", "抓住", "拿起", "拿一下", "夹取", "拾取", "捡起",
        "把", "那个", "这个", "桌上的", "桌面上的", "桌上", "桌面上", "台面上的", "台面上",
    ):
        candidate = candidate.replace(token, "")
    candidate = candidate.replace("的", "").replace("一个", "").replace("一只", "").replace("一块", "")
    return candidate.strip(" ，。,.?？!")


def _score_search_name_match(query: str, candidate: str) -> int:
    q = _normalize_search_query_text(query)
    c = _normalize_search_query_text(candidate)
    if not q or not c:
        return 0
    if q == c:
        return 3
    if q in c or c in q:
        return 2
    return 0


def _pick_active_search_detection(
    query: str,
    scan_result: Dict[str, Any],
    scan_points: List[Dict[str, Any]],
    *,
    preferred_instance_id: str = "",
    instance_label: str = "",
) -> Optional[Dict[str, Any]]:
    records = list(dict(scan_result or {}).get("records", []) or [])
    pose_by_viewpoint = {}
    for item in list(scan_points or []):
        viewpoint_id = str(item.get("viewpoint_id", "") or "").strip()
        pose = list(item.get("pose", []) or [])
        if viewpoint_id and len(pose) >= 6:
            pose_by_viewpoint[viewpoint_id] = [float(v) for v in pose[:6]]

    best_hit = None
    best_score = (-1, -1, -1)
    for record in records:
        if not isinstance(record, dict):
            continue
        viewpoint_id = str(record.get("viewpoint_id", "") or "").strip()
        scene_summary = str(record.get("scene_summary", "") or "").strip()
        for det in list(record.get("detections_detail", []) or []):
            if not isinstance(det, dict):
                continue
            det_instance_id = str(det.get("instance_id", "") or det.get("object_id", "") or "").strip()
            det_instance_label = str(det.get("instance_label", "") or "").strip()
            candidates = [
                str(det.get("name", "") or ""),
                str(det.get("raw_name", "") or ""),
                str(det.get("description", "") or ""),
                det_instance_label,
            ]
            match_score = max((_score_search_name_match(query, item) for item in candidates), default=0)
            if match_score <= 0:
                continue
            graspable_score = 1 if bool(det.get("graspable", False)) else 0
            risk_score = 1 if not str(det.get("risk_notes", "") or "").strip() else 0
            instance_score = 0
            if preferred_instance_id and det_instance_id == str(preferred_instance_id).strip():
                instance_score = 2
            elif instance_label and det_instance_label and det_instance_label == str(instance_label).strip():
                instance_score = 1
            score = (instance_score, match_score, graspable_score, risk_score)
            if score <= best_score:
                continue
            best_score = score
            best_hit = {
                "viewpoint_id": viewpoint_id,
                "matched_pose": list(pose_by_viewpoint.get(viewpoint_id, []) or []),
                "scene_summary": scene_summary,
                "name": str(det.get("name", "") or det.get("raw_name", "") or query).strip(),
                "raw_name": str(det.get("raw_name", "") or "").strip(),
                "relative_position": str(det.get("relative_position", "") or "").strip(),
                "description": str(det.get("description", "") or "").strip(),
                "risk_notes": str(det.get("risk_notes", "") or "").strip(),
                "graspable": bool(det.get("graspable", False)),
                "position": list(det.get("position", []) or []),
                "depth_mm": det.get("depth_mm"),
                "instance_id": det_instance_id,
                "instance_label": det_instance_label,
            }
    return best_hit


def _merge_search_context_into_last_grasp_report(search_context: Optional[Dict[str, Any]]) -> None:
    if not isinstance(search_context, dict) or not search_context:
        return
    try:
        current = dict(embodied_internal._get_last_grasp_conversion_report() or {})
    except Exception:
        current = {}
    current.update(dict(search_context or {}))
    try:
        embodied_internal._set_last_grasp_conversion_report(current)
    except Exception:
        pass


def _memory_joint_pose_deg_from_world_model(object_desc: str, *, preferred_instance_id: str = "") -> Optional[List[float]]:
    """从小世界记忆解析该物体最近一次观测对应的六轴角（度），无则 None。"""
    raw = _unwrap_place_anchor_name(str(object_desc or "").strip())
    if not raw or _is_empty_table_place_vision_desc(raw):
        return None
    try:
        from Embodied_SDK.Horizon_Core import gateway as horizon_gateway

        wm = horizon_gateway.get_world_model_module()
        mq = wm.MemoryQuery()
        payload = dict(mq.query_object_location(raw, preferred_instance_id=str(preferred_instance_id or "").strip() or None) or {})
    except Exception:
        return None
    if not bool(payload.get("found", False)):
        return None
    mjp = payload.get("memory_joint_pose")
    if not isinstance(mjp, (list, tuple)) or len(mjp) < 6:
        return None
    try:
        return [float(mjp[i]) for i in range(6)]
    except (TypeError, ValueError):
        return None


def _arm_poses_close_deg(cur: Any, target: Any, tol_deg: float) -> bool:
    if not isinstance(cur, (list, tuple)) or not isinstance(target, (list, tuple)):
        return False
    if len(cur) < 6 or len(target) < 6:
        return False
    try:
        return all(abs(float(cur[i]) - float(target[i])) < float(tol_deg) for i in range(6))
    except (TypeError, ValueError):
        return False


def _try_move_to_memory_joint_for_vro(object_desc: str, *, preferred_instance_id: str = "") -> bool:
    """
    记忆中有观测关节角且与当前姿态差异足够大时，先 c_a_j 到该角再做多模态检测。
    首轮未检出时不再做二次记忆对位（已移除），有记忆关节时直接结束并提示用户。
    """
    raw = str(object_desc or "").strip()
    pose = _memory_joint_pose_deg_from_world_model(raw, preferred_instance_id=preferred_instance_id)
    if not pose:
        return False
    cur = _get_current_arm_pose()
    if _arm_poses_close_deg(cur, pose, 6.0):
        return False
    print(f"🧠 记忆中有「{raw}」的观测角度，先转到该关节角再视觉检测…")
    try:
        check_emergency_stop()
    except Exception as e:
        print(f"🛑 {e}")
        return False
    if not c_a_j(pose, 1.35):
        return False
    time.sleep(0.45)
    return True


def _vro_active_search_should_continue() -> bool:
    """急停或上层中止后不再继续主动搜索视点，避免线程空转与重复下发运动。"""
    try:
        if embodied_internal.is_global_motion_abort_requested():
            return False
        return not embodied_internal.is_emergency_stop_active()
    except Exception:
        return True


def _run_active_search_for_object(
    object_desc: str,
    base_pose: Optional[List[float]],
    *,
    preferred_instance_id: str = "",
    instance_label: str = "",
) -> Dict[str, Any]:
    grasp_mode = str(_get_grasp_params().get("grasp_mode", "fixed") or "fixed")
    default_report = {
        "grasp_mode": grasp_mode,
        "search_used": True,
        "search_target": str(object_desc or "").strip(),
        "search_viewpoint_count": 0,
    }
    try:
        from Embodied_SDK.Horizon_Core import gateway as horizon_gateway

        world_model_module = horizon_gateway.get_world_model_module()
        scheduler = world_model_module.ScanScheduler(
            perception=world_model_module.MultimodalPerceptionEngine(
                provider="",
                config_path=None,
                perception_profile=world_model_module.MultimodalPerceptionEngine.PROFILE_LIGHT_STRUCTURED,
            )
        )
        scan_points = []
        builder = getattr(scheduler, "build_grasp_search_scan_points", None)
        if callable(builder):
            scan_points = list(builder(base_pose=list(base_pose or []) or None, return_to_anchor=True) or [])
        if not scan_points:
            fallback_pose = list(base_pose or [])
            if len(fallback_pose) >= 6:
                scan_points = [{"viewpoint_id": "grasp_search_fallback", "pose": fallback_pose[:6]}]
        if not scan_points:
            reason = "主动搜索失败：没有可用的搜索视点"
            embodied_internal._set_last_grasp_conversion_report(
                {**default_report, "code": "active_search_no_scan_points", "reason": reason, "search_outcome": "no_scan_points"}
            )
            return {"success": False, "found": False, "reason": reason}

        default_report["search_viewpoint_count"] = len(scan_points)

        print(f"🔎 当前画面未直接看到目标，开始主动搜索: {object_desc}（{len(scan_points)} 个视点）")
        scan_result = scheduler.run_scan_cycle(
            scan_points=scan_points,
            move_duration=1.42,
            settle_sec=0.42,
            enable_jitter=False,
            dry_run=False,
            session_id=f"v_r_o_search_{int(time.time())}",
            can_continue=_vro_active_search_should_continue,
        )
        if not bool(dict(scan_result or {}).get("success", False)):
            err = str(dict(scan_result or {}).get("error", "") or "主动搜索扫描失败").strip()
            if bool(dict(scan_result or {}).get("interrupted", False)) or err == "scan_interrupted":
                reason = "主动搜索已中止（急停或系统停止），未扫完所有视点。"
            else:
                reason = err
            embodied_internal._set_last_grasp_conversion_report(
                {**default_report, "code": "active_search_scan_failed", "reason": reason, "search_outcome": "scan_failed"}
            )
            return {"success": False, "found": False, "reason": reason}

        hit = _pick_active_search_detection(
            object_desc,
            scan_result,
            scan_points,
            preferred_instance_id=preferred_instance_id,
            instance_label=instance_label,
        )
        if not hit:
            reason = f"当前画面没看到{object_desc}，我又主动搜索了一圈，还是没有确认到它。"
            embodied_internal._set_last_grasp_conversion_report(
                {
                    **default_report,
                    "code": "active_search_not_found",
                    "reason": reason,
                    "search_summary": reason,
                    "search_outcome": "not_found",
                    "target_visible": False,
                    "graspable": False,
                    "search_completed_viewpoints": int(dict(scan_result or {}).get("completed_viewpoints", 0) or 0),
                }
            )
            return {"success": True, "found": False, "reason": reason}

        risk_notes = str(hit.get("risk_notes", "") or "").strip()
        scene_summary = str(hit.get("scene_summary", "") or "").strip()
        relative_position = str(hit.get("relative_position", "") or "").strip()
        if not bool(hit.get("graspable", False)):
            reason = f"我已经主动找到了{object_desc}，但当前判断它暂时不适合直接抓取。"
            if risk_notes:
                reason = f"{reason} 主要风险是：{risk_notes}。"
            embodied_internal._set_last_grasp_conversion_report(
                {
                    **default_report,
                    "code": "active_search_found_not_graspable",
                    "reason": reason,
                    "search_summary": reason,
                    "search_outcome": "found_not_graspable",
                    "target_visible": True,
                    "graspable": False,
                    "risk_notes": risk_notes,
                    "viewpoint_id": str(hit.get('viewpoint_id', '') or ''),
                    "relative_position": relative_position,
                    "scene_summary": scene_summary,
                    "search_completed_viewpoints": int(dict(scan_result or {}).get("completed_viewpoints", 0) or 0),
                }
            )
            return {
                "success": True,
                "found": True,
                "graspable": False,
                "reason": reason,
                "hit": hit,
            }

        summary = f"我主动搜索后重新找到了{object_desc}"
        if relative_position:
            summary += f"，它现在更接近{relative_position}"
        summary += "，准备重新做视觉定位。"
        search_context = {
            "search_used": True,
            "search_target": str(object_desc or "").strip(),
            "search_summary": summary,
            "search_outcome": "found",
            "search_viewpoint_count": len(scan_points),
            "search_completed_viewpoints": int(dict(scan_result or {}).get("completed_viewpoints", 0) or 0),
            "target_visible": True,
            "graspable": True,
            "search_viewpoint_id": str(hit.get("viewpoint_id", "") or ""),
            "search_scene_summary": scene_summary,
            "search_relative_position": relative_position,
            "search_risk_notes": risk_notes,
        }
        embodied_internal._set_last_grasp_conversion_report(
            {**default_report, "code": "active_search_found", "reason": summary, **search_context}
        )
        return {
            "success": True,
            "found": True,
            "graspable": True,
            "reason": summary,
            "matched_pose": list(hit.get("matched_pose", []) or []),
            "search_context": search_context,
            "hit": hit,
        }
    except Exception as e:
        reason = f"主动搜索失败: {e}"
        embodied_internal._set_last_grasp_conversion_report(
            {**default_report, "code": "active_search_exception", "reason": reason}
        )
        return {"success": False, "found": False, "reason": reason}


def c_a_j(j_a: List[float], du: float = None) -> bool:
    """
    控制机械臂关节角度运动 (Control Arm Joints)

    注意：
    - `c_a_j` 属于具身智能内部短名函数，主要服务 HDS / world model / 视觉抓取内部链路；
    - 外部脚本、ROS、Web 等 SDK 调用请使用 `MotionSDK.move_joints()` /
      `MotionSDK.move_cartesian()`，不要直接把业务层指令转到本函数。
    
    Args:
        j_a: 6个关节的目标角度值，单位度 [J1, J2, J3, J4, J5, J6]
        du: 运动持续时间，单位秒，None则自动计算最优时间
        
    Returns:
        bool: 运动执行是否成功
    """
    return dispatch_joint_move(j_a, du)
    
def e_p_a(a_n: str, sp: str = "normal") -> bool:
    """
    执行预设的动作 (Execute Preset Action)
    
    Args:
        a_n: 动作名称，如"点头"、"摇头"等
        sp: 执行速度，"slow"/"normal"/"fast"
        
    Returns:
        bool: 动作执行是否成功
    """
    return dispatch_preset_action(a_n, sp)


def w_s(seconds: float = 1.0) -> bool:
    """
    等待指定秒数 (Wait Seconds)

    Args:
        seconds: 等待时长，单位秒

    Returns:
        bool: 等待完成后返回 True
    """
    try:
        wait_seconds = max(0.0, float(seconds or 0.0))
    except Exception:
        wait_seconds = 0.0
    time.sleep(wait_seconds)
    return True


def t_s_a(
    pr: str = "你好",
    dialogue_payload: Optional[Dict[str, Any]] = None,
    return_result: bool = False,
) -> Any:
    """
    语言对话与语音播报功能 (Text and Speak Action)
    通过LLM进行语言对话，并通过语音播报回答内容
    
    Args:
        pr: 用户的问题或对话内容
        
    Returns:
        bool: 对话和播报是否成功
    """
    # 检查紧急停止状态
    try:
        check_emergency_stop()
    except Exception as e:
        print(f"🛑 {e}")
        return False
    
    prompt = pr
    dialogue_payload = dict(dialogue_payload or {})
    config_path = dialogue_payload.get("config_path")
    llm_provider = str(dialogue_payload.get("llm_provider", "alibaba") or "alibaba")
    tts_provider = str(dialogue_payload.get("tts_provider", "alibaba") or "alibaba")
    voice = str(dialogue_payload.get("voice", "longhuhu_v3") or "longhuhu_v3")
    llm_model = str(dialogue_payload.get("llm_model", "qwen-turbo") or "qwen-turbo")
    tts_model = str(dialogue_payload.get("tts_model", "cosyvoice-v3-flash") or "cosyvoice-v3-flash")
    use_context = bool(dialogue_payload.get("use_context", True))
    session_id = str(dialogue_payload.get("session_id", "embodied_dialogue") or "embodied_dialogue")
    requested_tts_mode = str(dialogue_payload.get("tts_mode", "speaker") or "speaker").strip().lower() or "speaker"

    def _is_speaker_failure_text(error_text: Any) -> bool:
        text = str(error_text or "").strip().lower()
        if not text:
            return False
        keywords = (
            "winerror 1",
            "函数不正确",
            "speaker",
            "语音播放",
            "pyaudio",
            "invalid output device",
            "unanticipated host error",
        )
        return any(token in text for token in keywords)

    def _disable_dialogue_speaker(reason: str = "") -> None:
        global _dialogue_speaker_disabled
        _dialogue_speaker_disabled = True
        try:
            if reason:
                print(f"⚠️ 已禁用对话扬声器播放，后续交流将自动回退为仅文本回答。原因: {reason}")
            else:
                print("⚠️ 已禁用对话扬声器播放，后续交流将自动回退为仅文本回答")
        except Exception:
            pass

    def _run_text_only_dialogue_fallback(sdk_instance, *, fallback_reason: str = "") -> Any:
        """当 speaker 模式在本机播放失败时，回退为仅文本对话，避免整轮交流直接失败。"""
        try:
            print("⚠️ 检测到本地语音播放异常，回退为仅文本回答模式")
            if fallback_reason:
                print(f"⚠️ 回退原因: {fallback_reason}")
            if _is_speaker_failure_text(fallback_reason):
                _disable_dialogue_speaker(fallback_reason)

            response = sdk_instance.chat(
                provider=llm_provider,
                model=llm_model,
                prompt=enhanced_prompt,
                stream=False,
                use_context=use_context,
                session_id=session_id,
                temperature=float(dialogue_payload.get("temperature", 0.6) or 0.6),
            )

            answer = ""
            if isinstance(response, dict):
                try:
                    answer = strip_llm_thinking_artifacts(
                        str(response.get("choices", [{}])[0].get("message", {}).get("content", "") or "")
                    )
                except Exception:
                    answer = ""
            if not answer:
                raise RuntimeError("文本回退模式未获取到有效回答")

            print(f"✅ 文本回退回答: {answer[:80]}...")
            fallback_tts_result = {
                "success": False,
                "error": f"speaker_fallback: {fallback_reason or 'speaker playback unavailable'}",
                "fallback_text_only": True,
                "model": tts_model,
                "voice": voice,
            }
            if return_result:
                return {
                    "success": True,
                    "message": answer,
                    "answer": answer,
                    "dialogue_payload": dialogue_payload,
                    "tts_result": fallback_tts_result,
                    "fallback_text_only": True,
                    "raw_result": response,
                }
            return True
        except Exception as fallback_error:
            print(f"❌ 文本回退模式也失败: {type(fallback_error).__name__}: {fallback_error}")
            if return_result:
                return {
                    "success": False,
                    "error": f"{type(fallback_error).__name__}: {fallback_error}",
                    "dialogue_payload": dialogue_payload,
                    "fallback_text_only": False,
                }
            return False

    def _run_nonstream_speaker_dialogue_fallback(sdk_instance, *, fallback_reason: str = "") -> Any:
        """当 smart_chat 流式对话链异常时，退回“文本生成 + 非流式 speaker 播放”二次重试。"""
        try:
            print("⚠️ 检测到流式智能对话异常，尝试切换为非流式 speaker 重试")
            if fallback_reason:
                print(f"⚠️ 重试原因: {fallback_reason}")

            response = sdk_instance.chat(
                provider=llm_provider,
                model=llm_model,
                prompt=enhanced_prompt,
                stream=False,
                use_context=use_context,
                session_id=session_id,
                temperature=float(dialogue_payload.get("temperature", 0.6) or 0.6),
            )

            answer = ""
            if isinstance(response, dict):
                try:
                    answer = strip_llm_thinking_artifacts(
                        str(response.get("choices", [{}])[0].get("message", {}).get("content", "") or "")
                    )
                except Exception:
                    answer = ""
            if not answer:
                raise RuntimeError("非流式重试未获取到有效回答")

            retry_tts_model = tts_model
            if str(tts_model or "").strip().lower() in {"cosyvoice-v1", "cosyvoice-v2", "cosyvoice-v3-flash"}:
                retry_tts_model = "sambert-zhichu-v1"

            tts_result = sdk_instance.tts(
                provider=tts_provider,
                mode="speaker",
                text=answer,
                model=retry_tts_model,
                voice=voice,
                sample_rate=16000 if str(retry_tts_model).startswith("sambert-") else int(dialogue_payload.get("speaker_sample_rate", 22050) or 22050),
            )
            if not bool(dict(tts_result or {}).get("success", False)):
                error_text = str(dict(tts_result or {}).get("error", "") or "speaker playback failed").strip()
                if _is_speaker_failure_text(error_text):
                    return _run_text_only_dialogue_fallback(sdk_instance, fallback_reason=error_text)
                raise RuntimeError(error_text)

            print(f"✅ 非流式 speaker 重试成功: {answer[:80]}...")
            if return_result:
                return {
                    "success": True,
                    "message": answer,
                    "answer": answer,
                    "dialogue_payload": dialogue_payload,
                    "tts_result": tts_result,
                    "fallback_nonstream_speaker": True,
                    "raw_result": response,
                }
            return True
        except Exception as retry_error:
            print(f"❌ 非流式 speaker 重试失败: {type(retry_error).__name__}: {retry_error}")
            return _run_text_only_dialogue_fallback(
                sdk_instance,
                fallback_reason=f"{fallback_reason or 'stream smart_chat failed'} | retry={type(retry_error).__name__}: {retry_error}",
            )
    
    try:
        # 初始化AI SDK并进行语言对话
        try:
            if config_path:
                sdk = AISDK(config_path=str(config_path))
            else:
                sdk = AISDK()
            
            print(f"👤 用户问题: {prompt}")
            
            # 生成拟人化的对话prompt
            enhanced_prompt = generate_voice_conversation_prompt(prompt, dialogue_payload=dialogue_payload)

            if requested_tts_mode != "speaker":
                return _run_text_only_dialogue_fallback(
                    sdk,
                    fallback_reason=f"tts_mode={requested_tts_mode}",
                )
            if _dialogue_speaker_disabled:
                return _run_text_only_dialogue_fallback(
                    sdk,
                    fallback_reason="speaker disabled after previous playback failure",
                )
            
            # 调用智能对话（LLM + TTS）- 参考示例的写法
            _tts_sr = int(dialogue_payload.get("speaker_sample_rate", 22050) or 22050)
            result = sdk.smart_chat(
                prompt=enhanced_prompt,
                llm_provider=llm_provider,
                tts_provider=tts_provider,
                stream_chat=True,          # 🔑 启用流式输出
                tts_mode="speaker",        # 🔑 扬声器播放模式
                llm_model=llm_model,
                tts_model=tts_model,  # 使用 CosyVoice 支持真正的流式 TTS
                voice=voice,
                sample_rate=_tts_sr,
                temperature=float(dialogue_payload.get("temperature", 0.6) or 0.6),
                use_context=use_context,
                session_id=session_id,
            )
            
            # 检查结果
            if result.get('success', True):
                answer = strip_llm_thinking_artifacts(
                    str(result.get("answer", "无法生成回答") or "")
                ) or "无法生成回答"
                # 句子分割模式已在 smart_chat_handler 里整段打印「全文」，此处不再截断重复输出
                _smode = str(result.get("tts_mode") or "").strip()
                if _smode not in {"sentence_based_speaker", "async_sentence_based_speaker"}:
                    print(f"✅ AI回答: {answer[:80]}...")  # 显示前80个字符
                
                # 检查TTS结果
                tts_result = result.get('tts_result', {})
                if tts_result.get('success', True):
                    print(f"🔊 语音播报完成")
                else:
                    tts_error = str(tts_result.get('error', '') or tts_result.get('warning', '') or '未知错误').strip()
                    print(f"⚠️ 语音播报失败: {tts_error}")
                    if _is_speaker_failure_text(tts_error):
                        _disable_dialogue_speaker(tts_error)
                
                if return_result:
                    return {
                        "success": True,
                        "message": answer,
                        "answer": answer,
                        "dialogue_payload": dialogue_payload,
                        "tts_result": tts_result,
                        "raw_result": result,
                    }
                return True
            else:
                error_msg = result.get('error', '未知错误')
                print(f"❌ 语言对话失败: {error_msg}")
                error_text = str(error_msg or "")
                if any(token in error_text for token in ("WinError 1", "函数不正确", "语音播放", "speaker")):
                    return _run_text_only_dialogue_fallback(sdk, fallback_reason=error_text)
                if return_result:
                    return {
                        "success": False,
                        "error": error_msg,
                        "dialogue_payload": dialogue_payload,
                        "raw_result": result,
                    }
                return False
                
        except ImportError as e:
            print(f"❌ AI SDK导入失败: {e}")
            if return_result:
                return {"success": False, "error": str(e), "dialogue_payload": dialogue_payload}
            return False
        except Exception as e:
            print(f"❌ AI对话过程异常: {type(e).__name__}: {e}")
            import traceback
            print(f"详细错误信息:\n{traceback.format_exc()}")
            if isinstance(e, OSError) or any(token in str(e) for token in ("WinError 1", "函数不正确", "speaker", "语音播放")):
                return _run_nonstream_speaker_dialogue_fallback(sdk, fallback_reason=f"{type(e).__name__}: {e}")
            if return_result:
                return {
                    "success": False,
                    "error": f"{type(e).__name__}: {e}",
                    "dialogue_payload": dialogue_payload,
                }
            return False
            
    except Exception as e:
        print(f"❌ 语言对话主程序异常: {type(e).__name__}: {e}")
        import traceback
        print(f"详细错误信息:\n{traceback.format_exc()}")
        if return_result:
            return {
                "success": False,
                "error": f"{type(e).__name__}: {e}",
                "dialogue_payload": dialogue_payload,
            }
        return False


def v_s_a(
    pr: str = "请描述你看到的画面",
    vo: str = "longhuhu_v3",
    return_result: bool = False,
) -> Any:
    """
    视觉分析与语音播报功能 (Vision and Speak Action)
    获取当前摄像头画面，进行AI视觉分析，并通过语音播报结果
    
    Args:
        pr: 分析提示词，用户的问题"
        vo: 语音音色，默认"longhuhu_v3"
        
    Returns:
        bool: 分析和播报是否成功
    """
    prompt = pr
    voice = vo
    temp_image_path = None
    
    try:
        # 直接从embodied_internal获取当前摄像头画面
        current_frame = embodied_internal._get_current_camera_frame()
        if current_frame is None:
            print("❌ 无法获取摄像头画面，请确保摄像头已启动")
            if return_result:
                return {
                    "success": False,
                    "error": "无法获取摄像头画面，请确保摄像头已启动",
                    "message": "",
                    "vision_query": prompt,
                }
            return False
        
        # 保存当前帧为临时图片文件
        temp_image_path = embodied_internal._save_frame_to_temp_file(current_frame)
        if not temp_image_path:
            print("❌ 保存临时图片失败")
            if return_result:
                return {
                    "success": False,
                    "error": "保存临时图片失败",
                    "message": "",
                    "vision_query": prompt,
                }
            return False
        
        # 初始化AI SDK并进行多模态分析
        try:

            
            sdk = AISDK()
            grasp_vision_target = sdk.resolve_grounding_target()
            
            # 使用拟人化的视觉分析prompt，将用户问题作为参数传入
            enhanced_prompt = generate_multimodal_vision_prompt(prompt)
            
            print(f"🧠 开始AI视觉分析")
            print(f"👤 用户问题: {prompt}")
            
            # 调用智能多模态对话进行分析
            result = sdk.smart_multimodal_chat(
                prompt=enhanced_prompt,
                image_path=temp_image_path,
                multimodal_model="qwen-vl-max",
                tts_model="cosyvoice-v3-flash",
                tts_mode="file" if _fast_no_tts_enabled() else "speaker",
                stream_output=False,
                realtime_tts=False,
                temperature=0.7,
                voice=voice
            )
            
            # 检查结果
            if result.get('success', True):
                answer = str(result.get('answer', '无法分析画面内容') or '无法分析画面内容')
                print(f"✅ 视觉分析完成")
                print(f"🔊 AI回答: {answer[:100]}...")  # 只显示前100个字符
                
                # 检查TTS结果
                tts_result = result.get('tts_result', {})
                if _fast_no_tts_enabled():
                    print("🔇 快速模式：旧核心内部语音已跳过，交给 WebUI 统一播报")
                elif tts_result.get('success', True):
                    print(f"🔊 语音播报完成")
                else:
                    print(f"⚠️ 语音播报失败: {tts_result.get('error', '未知错误')}")
                
                if return_result:
                    return {
                        "success": True,
                        "message": answer,
                        "answer": answer,
                        "tts_result": dict(result.get("tts_result", {}) or {}),
                        "multimodal_result": dict(result or {}),
                        "vision_query": prompt,
                    }
                return True
            else:
                error_msg = str(result.get('error', '未知错误') or '未知错误')
                print(f"❌ 视觉分析失败: {error_msg}")
                # 智能多模态封装层失败时，尝试直接走一遍基础图片多模态，
                # 避免上层在“相机画面正常”场景下被包装层异常误判成完全失败。
                try:
                    fallback_result = sdk.multimodal(
                        provider="alibaba",
                        mode="image",
                        prompt=enhanced_prompt,
                        image_path=temp_image_path,
                    )
                    if fallback_result.get("success", True) and "response" in fallback_result:
                        fallback_answer = str(
                            fallback_result["response"]["choices"][0]["message"]["content"] or ""
                        ).strip()
                    else:
                        fallback_answer = ""
                except Exception as fallback_error:
                    fallback_result = {"success": False, "error": str(fallback_error)}
                    fallback_answer = ""
                if fallback_answer:
                    print("⚠️ 智能多模态链路失败，已回退到基础图片分析")
                    if _fast_no_tts_enabled():
                        fallback_tts_result = {
                            "success": True,
                            "status": "fast_mode_tts_skipped",
                            "text": fallback_answer,
                        }
                    else:
                        try:
                            fallback_tts_result = sdk.tts(
                                provider="alibaba",
                                mode="speaker",
                                text=fallback_answer,
                                model="cosyvoice-v3-flash",
                                voice=voice,
                            )
                        except Exception as tts_error:
                            fallback_tts_result = {
                                "success": False,
                                "error": str(tts_error),
                                "degraded_tts": True,
                            }
                    if return_result:
                        return {
                            "success": True,
                            "message": fallback_answer,
                            "answer": fallback_answer,
                            "tts_result": dict(fallback_tts_result or {}),
                            "multimodal_result": dict(fallback_result or {}),
                            "vision_query": prompt,
                            "used_basic_multimodal_fallback": True,
                        }
                    return True
                if return_result:
                    return {
                        "success": False,
                        "error": error_msg,
                        "message": "",
                        "multimodal_result": dict(result or {}),
                        "vision_query": prompt,
                    }
                return False
                
        except ImportError as e:
            print(f"❌ AI SDK导入失败: {e}")
            if return_result:
                return {"success": False, "error": str(e), "message": "", "vision_query": prompt}
            return False
        except Exception as e:
            print(f"❌ AI分析过程异常: {type(e).__name__}: {e}")
            import traceback
            print(f"详细错误信息:\n{traceback.format_exc()}")
            if return_result:
                return {
                    "success": False,
                    "error": f"{type(e).__name__}: {e}",
                    "message": "",
                    "vision_query": prompt,
                }
            return False
            
    except Exception as e:
        print(f"❌ 视觉分析主程序异常: {type(e).__name__}: {e}")
        import traceback
        print(f"详细错误信息:\n{traceback.format_exc()}")
        if return_result:
            return {
                "success": False,
                "error": f"{type(e).__name__}: {e}",
                "message": "",
                "vision_query": prompt,
            }
        return False
    finally:
        # 清理临时文件
        try:
            if temp_image_path and os.path.exists(temp_image_path):
                os.unlink(temp_image_path)
        except Exception as cleanup_error:
            print(f"⚠️ 清理临时文件失败: {cleanup_error}")


def v_r_o(
    obj: str,
    _allow_active_search: bool = True,
    _search_context: Optional[Dict[str, Any]] = None,
    preferred_instance_id: str = "",
    instance_label: str = "",
) -> bool:
    """
    视觉识别物体 (Vision Recognition Object)
    通过视觉识别找到指定物体，使用PCA计算物体旋转角度，
    并且机械臂TCP（夹爪）以最佳姿态去到物体上方
    物体抓取/松开需要配合c_c_g进行！
    
    Args:
        obj: 要抓取的物体描述，如"红色的球"、"蓝色杯子"等
        
    Returns:
        bool: 视觉抓取是否成功
        
    Note:
        - 自动使用AI检测物体位置
        - 基于PCA计算物体最佳抓取角度（短边方向）
        - 动态调整机械臂Yaw角以适应物体朝向
        - 根据当前 grasp_mode 自动选择抓取路线：
          - fixed: 固定深度 / 固定工作平面
          - depth: 真实深度相机优先定位
    """
    # 检查紧急停止状态
    try:
        check_emergency_stop()
    except Exception as e:
        print(f"🛑 {e}")
        return False
        
    object_desc = obj
    place_mode, place_target_name = _parse_place_target_desc(object_desc)
    place_empty_mode = place_mode == "empty_table"
    place_container_mode = place_mode == "container"
    place_beside_mode = place_mode == "beside"
    place_target_mode = bool(place_mode)
    search_query_desc = _unwrap_place_anchor_name(object_desc)
    preferred_instance_id = str(preferred_instance_id or "").strip()
    instance_label = str(instance_label or "").strip()

    # 从全局参数获取抓取设置
    grasp_params = embodied_internal._get_grasp_params()
    tcp_offset_x = grasp_params["tcp_offset_x"]
    tcp_offset_y = grasp_params["tcp_offset_y"] 
    tcp_offset_z = grasp_params["tcp_offset_z"]
    # 初始使用固定姿态参数，后续会根据检测结果更新
    orientation = [grasp_params["yaw"], grasp_params["pitch"], grasp_params["roll"]]
    
    real_motors = embodied_internal._get_real_motors()
    if not real_motors:
        print("❌ 未连接真实机械臂，无法执行视觉抓取")
        _return_to_initial_and_stop("未连接真实机械臂")
        return False
    
    temp_image_path = None
    
    try:
        if place_empty_mode:
            print(f"🎯 视觉卸放定位（多模态选桌面空旷点，深度/逆解链与抓取相同）: {object_desc}")
        elif place_container_mode:
            print(f"🎯 视觉放置定位（容器内部落点）: {place_target_name or object_desc}")
        elif place_beside_mode:
            print(f"🎯 视觉放置定位（目标旁边落点）: {place_target_name or object_desc}")
        else:
            print(f"🎯 视觉抓取物体: {object_desc}")
        print(f"🔧 TCP修正: ({tcp_offset_x:.1f}, {tcp_offset_y:.1f}, {tcp_offset_z:.1f}) mm")
        print(f"🎭 抓取姿态: ({orientation[0]:.1f}, {orientation[1]:.1f}, {orientation[2]:.1f})°")
        print(
            f"🧭 抓取模式: {str(grasp_params.get('grasp_mode', 'fixed') or 'fixed')} | "
            f"visual_profile={str(grasp_params.get('visual_profile', 'default') or 'default')} | "
            f"visual_camera_mode={str(grasp_params.get('visual_camera_mode', 'stereo') or 'stereo')} | "
            f"calibration_profile={str(grasp_params.get('calibration_profile', 'default') or 'default')} | "
            f"fallback={str(grasp_params.get('depth_invalid_fallback', 'fixed') or 'fixed')}"
        )

        # 世界模型中存在该物体的记忆关节观测时：本轮仅在记忆位姿做一次多模态；未检出则不再主动多点扫描。
        vro_has_memory_joint_hint = False
        if not place_empty_mode:
            try:
                vro_has_memory_joint_hint = (
                    _memory_joint_pose_deg_from_world_model(
                        str(search_query_desc or "").strip(),
                        preferred_instance_id=preferred_instance_id,
                    )
                    is not None
                )
            except Exception:
                vro_has_memory_joint_hint = False

        # 0. 记忆先验：库内有该物体且带观测关节角时，先到记忆视点再取图（避免当前姿态不对却直接检测+大扫）
        if not place_empty_mode:
            try:
                _try_move_to_memory_joint_for_vro(
                    search_query_desc,
                    preferred_instance_id=preferred_instance_id,
                )
            except Exception:
                pass
        
        # 1. 获取当前摄像头画面
        print("📷 获取摄像头画面...")
        current_frame = embodied_internal._get_current_camera_frame()
        if current_frame is None:
            print("❌ 无法获取摄像头画面，请确保摄像头已启动")
            _return_to_initial_and_stop("无法获取摄像头画面")
            return False
        
        # 2. 获取拍照时的机械臂姿态（必须在观察动作之前
        current_pose = _get_current_arm_pose()

        # 3. 保存临时图片文件用于AI分析
        temp_image_path = embodied_internal._save_frame_to_temp_file(current_frame)
        if not temp_image_path:
            print("❌ 保存临时图片失败")
            _return_to_initial_and_stop("保存临时图片失败")
            return False
        
        # 4. 使用AI进行物体检测 - 同时启动观察动作
        print(f"🤖 AI检测物体: {object_desc}")
        
        # 旧实现会并发启动“观察动作线程”，让机械臂在 AI 检测过程中额外摆动 J6。
        # 现场已经证明这条并发链容易和视觉抓取主链抢占同一套电机驱动，导致 WinError 1。
        # 这里先改为：优先使用当前稳定画面做检测；若没找到，再走主动搜索逻辑。
        observation_thread = None
        observation_stop_flag = None
        
        try:
            
            
            sdk = AISDK()
            if place_empty_mode:
                detection_prompt = generate_empty_table_place_prompt()
            elif place_container_mode:
                detection_prompt = generate_container_place_prompt(place_target_name or search_query_desc)
            elif place_beside_mode:
                detection_prompt = generate_relative_place_prompt(place_target_name or search_query_desc, relation="旁边")
            else:
                detection_prompt = generate_object_detection_prompt(object_desc)
            
            # 调用多模态分析进行物体检测 (参考simple_redball_test.py的调用方式)
            result = sdk.multimodal(
                provider=grasp_vision_target["provider"],
                mode="image",
                prompt=detection_prompt,
                image_path=temp_image_path,
                model=grasp_vision_target["model"],
            )
            
            if not result.get('success', False):
                print(f"❌ AI物体检测失败: {result}")
                _return_to_initial_and_stop("AI物体检测失败")
                return False
            
            # 4. 解析检测结果 (参考simple_redball_test.py的解析方式)
            try:
                # 提取AI返回的内容
                ai_content = result['response']['choices'][0]['message']['content']
                
                # 尝试解析JSON格式的检测结果
                try:
                    import json
                    
                    # 使用JSON提取方法
                    json_content = _extract_json_from_response(ai_content)
                    print(f"🔧 提取的JSON内容: {json_content}")
                    
                    # 解析JSON
                    detection_data = json.loads(json_content)
                    if isinstance(detection_data, list):
                        candidates = [dict(item) for item in detection_data if isinstance(item, dict)]
                        if not candidates:
                            raise ValueError("检测结果列表为空")

                        def _score_candidate(item):
                            label_text = str(item.get("label", "") or "").strip()
                            bbox_value = item.get("bbox", [])
                            score = 0
                            if label_text:
                                score += _score_search_name_match(object_desc, label_text)
                            if isinstance(bbox_value, (list, tuple)) and len(bbox_value) >= 4:
                                score += 1
                            return (score, len(label_text))

                        detection_data = max(candidates, key=_score_candidate)
                    img_h, img_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                    declared_coordinate_space = detection_data.get("coordinate_space")
                    configured_coordinate_space = grasp_vision_target.get("coordinate_space")

                    if place_target_mode:
                        label = str(detection_data.get("label", "") or "")
                        lab_l = label.lower()
                        pix = detection_data.get("pixel")
                        not_found = pix is None or (
                            isinstance(pix, (list, tuple))
                            and len(pix) >= 1
                            and pix[0] is None
                        )
                        if not not_found and isinstance(pix, (list, tuple)) and len(pix) < 2:
                            not_found = True
                        if (
                            "未找到" in label
                            or "no_feasible" in lab_l
                            or "not found" in lab_l
                        ):
                            not_found = True
                        if not_found:
                            if (not place_empty_mode) and _allow_active_search:
                                try:
                                    check_emergency_stop()
                                except Exception as e:
                                    print(f"🛑 {e}")
                                    _return_to_initial_and_stop("紧急停止")
                                    return False
                                search_result = _run_active_search_for_object(
                                    search_query_desc,
                                    current_pose,
                                    preferred_instance_id=preferred_instance_id,
                                    instance_label=instance_label,
                                )
                                if bool(search_result.get("found", False)):
                                    matched_pose = list(search_result.get("matched_pose", []) or [])
                                    if len(matched_pose) >= 6:
                                        print("🧭 已根据记忆/主动搜索转到更合适的放置参照视点，重新复看中...")
                                        if not c_a_j(matched_pose, None):
                                            reason = "主动搜索找到了放置参照物，但无法转到复看视点"
                                            _return_to_initial_and_stop(reason)
                                            return False
                                        time.sleep(0.45)
                                    return v_r_o(
                                        object_desc,
                                        _allow_active_search=False,
                                        _search_context=_search_context,
                                        preferred_instance_id=preferred_instance_id,
                                        instance_label=instance_label,
                                    )
                            if place_empty_mode:
                                try:
                                    pj = embodied_internal.get_place_release_joint_target()
                                    if isinstance(pj, (list, tuple)) and len(pj) >= 6:
                                        jt = [float(pj[i]) for i in range(6)]
                                        if c_a_j(jt, None):
                                            print("✅ 多模态未给出卸放点，已用内置保守卸放关节兜底到位")
                                            return True
                                except Exception:
                                    pass
                            fail_reason = (
                                "未得到可行桌面卸放点"
                                if place_empty_mode
                                else f"未得到可行放置点: {place_target_name or search_query_desc}"
                            )
                            print(f"❌ {fail_reason}: {label!r}")
                            _return_to_initial_and_stop(fail_reason)
                            return False
                        try:
                            coordinate_space = resolve_coordinate_space(
                                declared=declared_coordinate_space,
                                configured=configured_coordinate_space,
                            )
                            pixel_x, pixel_y = normalize_vlm_point(
                                pix,
                                width=img_w,
                                height=img_h,
                                coordinate_space=coordinate_space,
                            )
                        except (CoordinateFormatError, TypeError, ValueError, IndexError):
                            if place_empty_mode:
                                try:
                                    pj = embodied_internal.get_place_release_joint_target()
                                    if isinstance(pj, (list, tuple)) and len(pj) >= 6:
                                        jt = [float(pj[i]) for i in range(6)]
                                        if c_a_j(jt, None):
                                            print("✅ 卸放点坐标无效，已用内置保守卸放关节兜底到位")
                                            return True
                                except Exception:
                                    pass
                            print("❌ 放置点 pixel 格式无效")
                            _return_to_initial_and_stop("放置点 pixel 格式无效")
                            return False
                        place_tip = "桌面空旷卸放落点"
                        if place_container_mode:
                            place_tip = f"容器内部放置落点({place_target_name or search_query_desc})"
                        elif place_beside_mode:
                            place_tip = f"目标旁边放置落点({place_target_name or search_query_desc})"
                        print(f"✅ {place_tip}（多模态）: ({pixel_x}, {pixel_y}) label={label!r}")
                        margin = 8
                        x1 = max(0, pixel_x - margin)
                        y1 = max(0, pixel_y - margin)
                        x2 = min(img_w - 1, pixel_x + margin)
                        y2 = min(img_h - 1, pixel_y + margin)
                        bbox = [x1, y1, x2, y2]
                        rotation_angle = embodied_internal._calculate_object_rotation_pca(
                            current_frame, bbox, object_desc
                        )
                        print(f"🔄 参考旋转(小窗口 PCA): {rotation_angle:.1f}°")
                        grasp_params = embodied_internal._get_grasp_params()
                        use_dynamic_pose = _coerce_grasp_bool(grasp_params.get("use_dynamic_pose"), False)
                        if use_dynamic_pose:
                            orientation[0] = rotation_angle
                            print(
                                f"🎯 动态姿态模式: 使用检测角度 Yaw={orientation[0]:.1f}°, "
                                f"Pitch={orientation[1]:.1f}°, Roll={orientation[2]:.1f}°"
                            )
                        else:
                            print(
                                f"🔒 固定姿态模式: 使用设定角度 Yaw={orientation[0]:.1f}°, "
                                f"Pitch={orientation[1]:.1f}°, Roll={orientation[2]:.1f}° "
                                f"(忽略 PCA {rotation_angle:.1f}°)"
                            )
                    else:
                        bbox = detection_data.get('bbox', [])
                        label = detection_data.get('label', '')
                    
                    if not place_target_mode and (not bbox or bbox == [None, None, None, None]):
                        if _allow_active_search:
                            try:
                                check_emergency_stop()
                            except Exception as e:
                                print(f"🛑 {e}")
                                _return_to_initial_and_stop("紧急停止")
                                return False
                            if vro_has_memory_joint_hint:
                                reason = (
                                    f"已在记忆观察位完成一次多模态识别，画面中未检出「{object_desc}」。"
                                    f"物体可能已离开该位置或被遮挡；未再执行二次记忆对位或主动多点扫描。"
                                )
                                print(f"❌ {reason}")
                                try:
                                    gp = embodied_internal._get_grasp_params()
                                    embodied_internal._set_last_grasp_conversion_report(
                                        {
                                            "grasp_mode": str(gp.get("grasp_mode", "fixed") or "fixed"),
                                            "code": "vro_memory_view_single_shot_miss",
                                            "reason": reason,
                                            "object": str(object_desc or "").strip(),
                                        }
                                    )
                                except Exception:
                                    pass
                                _return_to_initial_and_stop(reason)
                                return False
                            # 已删：首轮未检出后再「记忆复看 → 递归 v_r_o」会与首轮「先到记忆角再识别」叠床架屋，
                            # 并易在流式链里触发大范围主动搜索。无记忆关节角时若仍允许搜索，仅走下方 _run_active_search_for_object。
                            try:
                                check_emergency_stop()
                            except Exception as e:
                                print(f"🛑 {e}")
                                _return_to_initial_and_stop("紧急停止")
                                return False
                            search_result = _run_active_search_for_object(
                                search_query_desc,
                                current_pose,
                                preferred_instance_id=preferred_instance_id,
                                instance_label=instance_label,
                            )
                            if bool(search_result.get("found", False)) and bool(search_result.get("graspable", False)):
                                search_context = dict(_search_context or {})
                                search_context.update(dict(search_result.get("search_context", {}) or {}))
                                matched_pose = list(search_result.get("matched_pose", []) or [])
                                if len(matched_pose) >= 6:
                                    print("🧭 主动搜索已确认目标，正在转到更合适的复看视点...")
                                    if not c_a_j(matched_pose, None):
                                        reason = "主动搜索找到了目标，但无法转到复看视点"
                                        embodied_internal._set_last_grasp_conversion_report(
                                            {
                                                "grasp_mode": str(grasp_params.get("grasp_mode", "fixed") or "fixed"),
                                                "code": "active_search_relocate_failed",
                                                "reason": reason,
                                                **search_context,
                                            }
                                        )
                                        _return_to_initial_and_stop(reason)
                                        return False
                                    time.sleep(0.45)
                                return v_r_o(
                                    object_desc,
                                    _allow_active_search=False,
                                    _search_context=search_context,
                                    preferred_instance_id=preferred_instance_id,
                                    instance_label=instance_label,
                                )
                            reason = str(search_result.get("reason", "") or f"未检测到目标物体: {object_desc}").strip()
                            print(f"❌ {reason}")
                            _return_to_initial_and_stop(reason)
                            return False
                        if _search_context:
                            embodied_internal._set_last_grasp_conversion_report(
                                {
                                    "grasp_mode": str(grasp_params.get("grasp_mode", "fixed") or "fixed"),
                                    "code": "active_search_relocated_but_detection_failed",
                                    "reason": f"主动搜索后仍未能稳定重新定位 {object_desc}",
                                    **dict(_search_context or {}),
                                }
                            )
                        print(f"❌ 未检测到目标物体: {object_desc}")
                        _return_to_initial_and_stop("未检测到目标物体")
                        return False

                    if not place_target_mode:
                        try:
                            coordinate_space = resolve_coordinate_space(
                                declared=declared_coordinate_space,
                                configured=configured_coordinate_space,
                            )
                            bbox = normalize_vlm_bbox(
                                bbox,
                                width=img_w,
                                height=img_h,
                                coordinate_space=coordinate_space,
                            )
                            print(
                                f"视觉坐标已标准化: {coordinate_space} -> pixel, "
                                f"model={grasp_vision_target.get('model')}"
                            )
                        except CoordinateFormatError as exc:
                            reason = f"视觉坐标格式无法安全转换: {exc}"
                            print(f"❌ {reason}")
                            _return_to_initial_and_stop(reason)
                            return False
                    
                    if not place_target_mode:
                        # 计算像素落点：整桌/大背景框占满画面时，用几何中心 + 抓取姿态易导致肘部后翻、关节打满
                        x1, y1, x2, y2 = bbox
                        try:
                            fx1, fy1, fx2, fy2 = float(x1), float(y1), float(x2), float(y2)
                        except (TypeError, ValueError):
                            fx1, fy1, fx2, fy2 = 0.0, 0.0, 0.0, 0.0
                        h, w = int(current_frame.shape[0]), int(current_frame.shape[1])
                        bw = max(0.0, abs(fx2 - fx1))
                        bh = max(0.0, abs(fy2 - fy1))
                        area_ratio = (bw * bh) / float(max(1, w * h))
                        label_blob = f"{label} {object_desc}".lower()

                        if area_ratio >= 0.58:
                            msg = (
                                "检测框占画面比例过大（疑似整面桌面/背景），不适合按当前视觉抓取链逼近，易触发异常姿态。"
                                "请改用桌面上的小参照物，或使用抓取准备位加小步移动再张开夹爪卸放。"
                            )
                            print(f"⛔ {msg} area_ratio={area_ratio:.2f}")
                            embodied_internal._set_last_grasp_conversion_report(
                                {
                                    "grasp_mode": str(grasp_params.get("grasp_mode", "fixed") or "fixed"),
                                    "code": "oversized_detection_bbox",
                                    "reason": msg,
                                    "area_ratio": round(area_ratio, 4),
                                    "label": str(label or ""),
                                }
                            )
                            _return_to_initial_and_stop(msg)
                            return False

                        if area_ratio >= 0.34 or any(
                            k in label_blob for k in ("桌", "台", "table", "desk", "surface", "台面")
                        ):
                            pixel_x = int((fx1 + fx2) / 2)
                            pixel_y = int(fy1 + bh * 0.70)
                            pixel_x = max(0, min(w - 1, pixel_x))
                            pixel_y = max(0, min(h - 1, pixel_y))
                            print(
                                f"✅ 检测到 {label}，大框/台面类：落点取框内偏下 ({pixel_x}, {pixel_y})，"
                                f"area_ratio={area_ratio:.2f}"
                            )
                        else:
                            pixel_x = int((fx1 + fx2) / 2)
                            pixel_y = int((fy1 + fy2) / 2)
                            print(f"✅ 检测到 {label}，中心位置: ({pixel_x}, {pixel_y})")
                        
                        # 使用PCA计算物体旋转角度
                        rotation_angle = embodied_internal._calculate_object_rotation_pca(
                            current_frame, bbox, object_desc
                        )
                        
                        print(f"🔄 物体旋转角度: {rotation_angle:.1f}°")
                        
                        # 根据姿态控制模式决定是否使用检测到的角度
                        grasp_params = embodied_internal._get_grasp_params()
                        use_dynamic_pose = _coerce_grasp_bool(grasp_params.get("use_dynamic_pose"), False)
                        
                        if use_dynamic_pose:
                            # 动态模式：使用检测到的旋转角度作为Yaw角
                            orientation[0] = rotation_angle  # 更新Yaw角
                            print(f"🎯 动态姿态模式: 使用检测角度 Yaw={orientation[0]:.1f}°, Pitch={orientation[1]:.1f}°, Roll={orientation[2]:.1f}°")
                        else:
                            # 固定模式：保持原有的固定姿态参数
                            print(f"🔒 固定姿态模式: 使用设定角度 Yaw={orientation[0]:.1f}°, Pitch={orientation[1]:.1f}°, Roll={orientation[2]:.1f}° (忽略检测角度 {rotation_angle:.1f}°)")

                    
                except (json.JSONDecodeError, ValueError, KeyError) as e:
                    print(f"❌ 检测结果解析失败: {e}")
                    print(f"原始结果: {ai_content}")
                    print(f"处理后内容: {json_content if 'json_content' in locals() else 'N/A'}")
                    _return_to_initial_and_stop("检测结果解析失败")
                    return False
                    
            except Exception as e:
                print(f"❌ 提取AI内容时出错: {e}")
                print(f"返回结果类型: {type(result)}")
                _return_to_initial_and_stop("提取AI内容失败")
                return False
                
        except Exception as e:
            print(f"❌ AI检测过程失败: {e}")
            _return_to_initial_and_stop("AI检测过程失败")
            return False
        
        # 5. 坐标转换：像素坐标 -> 基底坐标
        print(f"📐 坐标转换: 像素({pixel_x}, {pixel_y}) -> 世界坐标")
        
        try:
            # 获取标定参数
            calibration_params = embodied_internal._get_calibration_params()
            if not calibration_params:
                print("❌ 未找到相机标定参数")
                _return_to_initial_and_stop("未找到相机标定参数")
                return False
            
            # 转换像素坐标到基底坐标（含TCP修正）
            world_result = embodied_internal._convert_pixel_to_world_coords_ex(
                pixel_x, pixel_y, calibration_params, current_pose, tcp_offset_x, tcp_offset_y, tcp_offset_z
            )

            if world_result is None:
                current_grasp_mode = str(grasp_params.get("grasp_mode", "fixed") or "fixed")
                if current_grasp_mode == "depth":
                    print("❌ 坐标转换失败：深度路线无有效结果")
                    _return_to_initial_and_stop("坐标转换失败：深度无效、标定误差或回退策略失败")
                else:
                    print("❌ 坐标转换失败")
                    _return_to_initial_and_stop("坐标转换失败")
                return False

            world_coords = world_result.get("world_coords")
            if not world_coords:
                print("❌ 坐标转换结果为空")
                _return_to_initial_and_stop("坐标转换结果为空")
                return False

            target_x, target_y, target_z = world_coords
            depth_info = str(world_result.get("depth_info", "") or "").strip()
            if depth_info:
                print(f"📏 抓取深度模式: {depth_info}")
            print(f"🌍 世界坐标: ({target_x:.1f}, {target_y:.1f}, {target_z:.1f}) mm")
            _merge_search_context_into_last_grasp_report(_search_context)
            
        except Exception as e:
            print(f"❌ 坐标转换失败: {e}")
            _return_to_initial_and_stop(f"坐标转换失败: {e}")
            return False
        
        # 6. 逆运动学计算
        print("🧮 逆运动学计算...")
        try:
            from ..arm_core.kinematics_factory import create_configured_kinematics

            # 初始化运动学计算器
            kinematics = create_configured_kinematics()
            
            # 构建目标变换矩阵
            target_transform = embodied_internal._build_target_transform(
                [target_x, target_y, target_z], orientation
            )
            
            # 进行逆运动学计算
            solutions = kinematics.inverse_kinematics(target_transform, return_all=True)
            
            if not solutions:
                print("❌ 逆运动学求解失败")
                _return_to_initial_and_stop("逆运动学求解失败")
                return False
            
            # 使用带限位的选解逻辑（优先最近解 + 关节限位约束）
            if isinstance(solutions, list) and len(solutions) > 0:
                # 多个解的情况 - 选择最优解
                try:
                    ref = None
                    if hasattr(embodied_internal, "_get_current_joint_angles_output"):
                        ref = embodied_internal._get_current_joint_angles_output()
                except Exception:
                    ref = None
                target_joints = select_best_solution(solutions, reference_angles=ref)
                if target_joints is None:
                    try:
                        gp = embodied_internal._get_grasp_params()
                        embodied_internal._set_last_grasp_conversion_report(
                            {
                                "grasp_mode": str(gp.get("grasp_mode", "fixed") or "fixed"),
                                "code": "ik_no_feasible_without_joint_clamp",
                                "reason": "识别/深度链可能有效，但逆运动学无「无需限位裁切」的可行解；已拒绝裁切凑解，请改抓取姿态或重试规划。",
                                "world_coords_mm": [float(target_x), float(target_y), float(target_z)],
                                "orientation_deg": [float(orientation[0]), float(orientation[1]), float(orientation[2])],
                            }
                        )
                    except Exception:
                        pass
                    print("❌ 无合适逆运动学解（已拒绝限位裁切凑解；见上行详细说明）")
                    _return_to_initial_and_stop("逆运动学无可行解（拒绝限位裁切）")
                    return False
            elif isinstance(solutions, np.ndarray):
                # 单个解的情况 - 验证解的有效性
                candidate_angles = solutions.tolist()
                try:
                    ok, normalized, detail = embodied_internal._check_and_normalize_joint_angles(
                        candidate_angles,
                        reference_angles=None,
                        margin_deg=0.0,
                        strict=True,
                    )
                    if ok:
                        target_joints = normalized
                    else:
                        print(f"❌ 逆运动学解不满足关节限位: {detail}")
                        _return_to_initial_and_stop("逆运动学解不满足关节限位")
                        return False
                except Exception:
                    # 回退到旧校验（若没有限位工具函数）
                    if is_valid_solution(candidate_angles):
                        target_joints = candidate_angles
                    else:
                        print("❌ 逆运动学解不满足约束条件")
                        _return_to_initial_and_stop("逆运动学解不满足约束条件")
                        return False
            else:
                print("❌ 逆运动学计算返回格式异常")
                _return_to_initial_and_stop("逆运动学计算返回格式异常")
                return False
            
            print(f"🎯 关节角度: {[f'{angle:.2f}°' for angle in target_joints]}")
            
        except Exception as e:
            print(f"❌ 逆运动学计算失败: {e}")
            _return_to_initial_and_stop(f"逆运动学计算失败: {e}")
            return False
        
        # 7. 执行机械臂运动
        print("🤖 执行抓取运动...")
        
        # 观察动作已在AI检测完成后停止，直接执行抓取
        # 最后一次兜底限位检查（防止后续逻辑修改 target_joints）
        try:
            if hasattr(embodied_internal, "_check_and_normalize_joint_angles"):
                ok, normalized, detail = embodied_internal._check_and_normalize_joint_angles(
                    target_joints, reference_angles=None, margin_deg=0.0, strict=True
                )
                if not ok:
                    print(f"⛔ 目标关节角度超限，已拒绝执行: {detail}")
                    _return_to_initial_and_stop("目标关节角度超限")
                    return False
                target_joints = normalized
        except Exception:
            pass

        success = c_a_j(target_joints, None)
        
        if success:
            print(f"✅ 视觉抓取成功完成")
            print(f"📊 最终位置: 世界坐标({target_x:.1f}, {target_y:.1f}, {target_z:.1f}) mm")
            print(f"📊 抓取姿态: Yaw={orientation[0]:.1f}°, Pitch={orientation[1]:.1f}°, Roll={orientation[2]:.1f}°")
            print(f"📊 关节角度: {[f'{angle:.1f}°' for angle in target_joints]}")
            return True
        else:
            print(f"❌ 机械臂运动失败")
            _return_to_initial_and_stop("机械臂运动失败")
            return False
            
    except Exception as e:
        print(f"❌ 视觉抓取失败: {e}")
        import traceback
        print(f"详细错误信息:\n{traceback.format_exc()}")
        _return_to_initial_and_stop(f"视觉抓取异常: {e}")
        return False
        
    finally:
        # 清理观察动作线程
        try:
            if 'observation_thread' in locals() and observation_thread and observation_thread.is_alive():
                if 'observation_stop_flag' in locals():
                    observation_stop_flag.set()
                observation_thread.join(timeout=2.0)
        except Exception as cleanup_error:
            print(f"⚠️ 清理观察动作线程失败: {cleanup_error}")
        
        # 清理临时文件
        try:
            if temp_image_path and os.path.exists(temp_image_path):
                os.unlink(temp_image_path)
        except Exception as cleanup_error:
            print(f"⚠️ 清理临时文件失败: {cleanup_error}")

def c_c_g(action: int, retry_times: int = 2) -> bool:
    """
    控制夹爪抓取动作 (Control Claw Grasp) - 加强鲁棒性

    注意：
    - `c_c_g` 与 `c_a_j` 一样，属于具身内部短名函数；
    - 外部 SDK 调用请使用 `MotionSDK.control_claw()` 或专用夹爪 SDK。
    
    Args:
        action: 夹爪动作，1=张开，0=闭合
        retry_times: 失败后的最大重试次数（默认2次）
        
    Returns:
        bool: 夹爪控制是否成功
    """
    return dispatch_claw_action(action, retry_times=retry_times)
