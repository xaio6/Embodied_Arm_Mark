# -*- coding: utf-8 -*-
"""
Memory Query - 记忆查询与回答

阶段 0 先做规则型回答，不依赖 LLM：
- 从 observations / objects 中检索最近记忆
- 返回结构化结果
- 生成可直接播报或显示的中文回答
"""

from __future__ import annotations

from datetime import datetime
import json
import re
from typing import Any, Dict, List, Optional

from ..embodied_core.object_reference_normalize import normalize_object_reference_for_memory_query
from .object_memory import ObjectMemory


def _robot_joint_state_to_pose_list(state: Any) -> Optional[List[float]]:
    """observations.robot_joint_state → 6 轴关节角（度）。"""
    if isinstance(state, (list, tuple)) and len(state) >= 6:
        try:
            return [float(state[i]) for i in range(6)]
        except (TypeError, ValueError):
            return None
    if not isinstance(state, dict) or not state:
        return None
    keys = ("j1", "j2", "j3", "j4", "j5", "j6")
    if all(k in state for k in keys):
        try:
            return [float(state[k]) for k in keys]
        except (TypeError, ValueError):
            return None
    return None


def _normalize_memory_object_name(text: Any) -> str:
    """把“那/这个/刚才那个苹果”一类口语指代收敛到稳定检索词。"""
    return normalize_object_reference_for_memory_query(str(text or ""))


def _expand_object_lookup_names(*names: str) -> List[str]:
    """
    扩展记忆检索词，缓解库内 object_name 与口语不一致（如「梨」vs「绿色梨子」）。
    先做常见颜色前缀剥离，再补少量体词简称。
    """
    seen: set[str] = set()
    out: List[str] = []

    def add(s: str) -> None:
        t = str(s or "").strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)

    color_prefixes = (
        "深绿色",
        "浅绿色",
        "绿色",
        "深红色",
        "浅红色",
        "红色",
        "深蓝色",
        "浅蓝色",
        "蓝色",
        "深黄色",
        "浅黄色",
        "黄色",
        "白色",
        "黑色",
        "紫色",
        "橙色",
        "粉色",
        "灰色",
        "金色",
        "银色",
        "青色",
        "褐色",
        "咖啡色",
    )

    for raw in names:
        n = str(raw or "").strip()
        if not n:
            continue
        add(n)
        n_without_de = re.sub(
            r"^(深绿色|浅绿色|绿色|深红色|浅红色|红色|深蓝色|浅蓝色|蓝色|深黄色|浅黄色|黄色|白色|黑色|紫色|橙色|粉色|灰色|金色|银色|青色|褐色|咖啡色)的",
            r"\1",
            n,
        ).strip()
        if n_without_de and n_without_de != n:
            add(n_without_de)
        for p in sorted(color_prefixes, key=len, reverse=True):
            if n.startswith(p) and len(n) > len(p):
                add(n[len(p) :].lstrip("的").strip())
                break

    for stem in list(out):
        if stem == "梨":
            continue
        if "梨子" in stem:
            add("梨")
        if "西红柿" in stem and stem != "番茄":
            add("番茄")
        if "番茄" in stem and stem != "西红柿":
            add("西红柿")
        if "立方体" in stem:
            add("方块")
        if "方块" in stem:
            add("立方体")
        if stem.endswith("球") and not stem.endswith("小球") and len(stem) >= 2:
            add(stem[:-1] + "小球")

    # ASR 口语填充字插入词中（如「红色哦苹果」），去掉后便于命中库内「红色苹果」
    asr_fillers = ("哦", "呃", "额", "呀", "诶", "嗯", "唉")
    for stem in list(out):
        for f in asr_fillers:
            if f in stem:
                t = stem.replace(f, "").strip()
                if t and len(t) >= 2 and t != stem:
                    add(t)

    return out


class MemoryQuery:
    """基于 world model 的记忆查询器。"""

    def __init__(self, memory: Optional[ObjectMemory] = None):
        self.memory = memory or ObjectMemory()

    def build_global_memory_brief_for_dialogue(
        self,
        *,
        event_engine: Any,
        obs_limit: int = 40,
        events_limit: int = 12,
    ) -> str:
        """无具体物体名时，为「总结看到什么」类问题拼一段可注入 LLM 的全局记忆文本。"""
        lines: List[str] = []
        lines.append("### 物体表（objects）")
        try:
            lines.append(self.memory.get_summary())
        except Exception as e:
            lines.append(f"（读取失败：{e}）")

        lines.append("\n### 近期观测（observations，按实例去重，新到旧）")
        try:
            rows = self.memory.get_recent_observations(limit=max(8, int(obs_limit)))
        except Exception:
            rows = []
        seen: set[str] = set()
        obs_lines: List[str] = []
        for row in rows:
            oid = str(row.get("object_id", "") or "").strip()
            name = str(row.get("canonical_name", "") or row.get("object_name", "") or "").strip()
            if not name and not oid:
                continue
            key = oid or name.lower()
            if key in seen:
                continue
            seen.add(key)
            sector = str(row.get("scene_sector", "") or "").strip()
            sem = row.get("semantic_attrs")
            if isinstance(sem, str):
                try:
                    sem = json.loads(sem) if sem.strip() else {}
                except Exception:
                    sem = {}
            if not isinstance(sem, dict):
                sem = {}
            rel = str(sem.get("relative_hint", "") or "").strip()
            ts = str(row.get("timestamp", "") or "").strip()[:19]
            vp = str(row.get("viewpoint_id", "") or "").strip()
            obs_lines.append(f"- {name or oid}：扇区 {sector or '未知'}，相对 {rel or '—'}，视点 {vp or '—'}，{ts}")
        lines.append("\n".join(obs_lines) if obs_lines else "（暂无观测记录）")

        lines.append("\n### 近期事件（含场景摘要）")
        try:
            ev_text = event_engine.build_recent_events_summary(object_name=None, limit=max(4, int(events_limit)))
        except Exception:
            ev_text = "（事件摘要不可用）"
        lines.append(ev_text)
        return "\n".join(lines)

    def query_object_location(
        self,
        object_name: str,
        *,
        preferred_instance_id: Optional[str] = None,
        recent_limit: int = 10,
        recent_round_limit: int = 2,
        stale_after_sec: float = 300.0,
        min_confidence: float = 0.45,
    ) -> Dict[str, Any]:
        """
        查询某个物体最近在哪里被看到，并给出可直接回答的结果。
        """
        raw_query = str(object_name or "").strip()
        query = _normalize_memory_object_name(raw_query) or raw_query
        if not query:
            return {
                "success": False,
                "found": False,
                "answer": "您还没有告诉我要找什么物体。",
                "needs_confirmation": False,
            }

        lookup_candidates = _expand_object_lookup_names(query, raw_query)

        fetch_limit = max(int(recent_limit or 10) * max(int(recent_round_limit or 2), 2), 20)
        observations: List[Dict[str, Any]] = []
        best_obs: Optional[Dict[str, Any]] = None
        object_row: Optional[Dict[str, Any]] = None
        matched_query = query
        matched_instances: List[Dict[str, Any]] = []
        preferred_id = str(preferred_instance_id or "").strip()
        if preferred_id:
            preferred_object = self.memory.get_object_by_id(preferred_id)
            if preferred_object is not None:
                object_row = preferred_object
                matched_query = str(preferred_object.get("canonical_name", "") or preferred_object.get("name", "") or query).strip() or query
                observations = self.memory.get_recent_observations(
                    limit=fetch_limit,
                    object_id=preferred_id,
                )
                observations = self._limit_observations_to_same_day(observations)
                best_obs = self._pick_best_observation(matched_query, observations)
        for candidate in lookup_candidates:
            if best_obs is not None or object_row is not None:
                break
            instance_candidates = self.memory.get_candidate_instances(candidate, limit=max(4, recent_limit))
            instance_candidates = self._filter_instance_candidates_to_same_day(
                instance_candidates,
                fetch_limit=fetch_limit,
            )
            instance_candidates = self._prefer_latest_instance_candidates(instance_candidates)
            unique_instance_candidates = []
            seen_instance_ids = set()
            for item in instance_candidates:
                iid = str(item.get("id", "") or "")
                if iid and iid not in seen_instance_ids:
                    seen_instance_ids.add(iid)
                    unique_instance_candidates.append(item)
            if len(unique_instance_candidates) > 1:
                matched_query = candidate
                matched_instances = unique_instance_candidates
                break
            if len(unique_instance_candidates) == 1:
                object_row = unique_instance_candidates[0]
                observations = self.memory.get_recent_observations(
                    limit=fetch_limit,
                    object_id=str(object_row.get("id", "") or ""),
                )
                observations = self._limit_observations_to_same_day(observations)
                best_obs = self._pick_best_observation(candidate, observations)
                matched_query = candidate
                matched_instances = unique_instance_candidates
                break
            observations = self.memory.get_recent_observations(limit=fetch_limit, object_name=candidate)
            observations = self._limit_observations_to_same_day(observations)
            best_obs = self._pick_best_observation(candidate, observations)
            object_row = self.memory.get_object(candidate)
            if object_row is not None and not self._is_same_day_timestamp(str(object_row.get("last_seen", "") or "")):
                object_row = None
            if best_obs is not None or object_row is not None:
                matched_query = candidate
                break

        if len(matched_instances) > 1:
            return {
                "success": True,
                "found": True,
                "object_name": matched_query,
                "instance_candidates": matched_instances,
                "ambiguous_instances": True,
                "needs_confirmation": True,
                "should_revisit": False,
                "confirmation_policy": "clarify_instance",
                "answer": self._build_ambiguous_candidate_answer(matched_query, matched_instances),
            }

        if best_obs is None and object_row is None:
            return {
                "success": True,
                "found": False,
                "object_name": query,
                "answer": f"我暂时没有关于{query}的记忆记录。",
                "needs_confirmation": False,
            }

        matched_name = str(
            (best_obs or {}).get("object_name")
            or (object_row or {}).get("name")
            or matched_query
            or query
        ).strip() or query

        result: Dict[str, Any] = {
            "success": True,
            "found": True,
            "object_name": matched_name,
            "needs_confirmation": False,
            "should_revisit": False,
            "confirmation_policy": "none",
            "freshness_level": "unknown",
            "confidence": None,
            "scene_sector": None,
            "scene_label": None,
            "viewpoint_id": None,
            "scan_round_id": None,
            "session_id": None,
            "task_session_id": None,
            "timestamp": None,
            "age_sec": None,
            "source": None,
            "spatial_scope": "unknown",
            "object_kind": "general_object",
            "direct_answer_policy": "conditional_reply",
            "answer": "",
            "reasons": [],
            "memory_joint_pose": None,
            "instance_id": None,
            "instance_label": None,
            "instance_candidates": [],
            "ambiguous_instances": False,
            "preferred_instance_id": preferred_id,
        }

        if best_obs is not None:
            ts = str(best_obs.get("timestamp", ""))
            conf = float(best_obs.get("confidence", 0.0) or 0.0)
            scene_sector = str(best_obs.get("scene_sector", "") or "")
            viewpoint_id = str(best_obs.get("viewpoint_id", "") or "")
            scan_round_id = str(best_obs.get("scan_round_id", "") or "")
            session_id = str(best_obs.get("session_id", "") or "")
            task_session_id = str(best_obs.get("task_session_id", "") or "")
            age_sec = self._get_age_seconds(ts)
            confirmation_meta = self._evaluate_observation_confirmation(
                age_sec=age_sec,
                confidence=conf,
                stale_after_sec=stale_after_sec,
                min_confidence=min_confidence,
            )
            profile_meta = self._classify_query_profile(
                object_name=matched_name,
                scene_label=object_row.get("scene_label") if object_row else None,
                scene_sector=scene_sector,
                viewpoint_id=viewpoint_id,
                source="observation",
            )
            confirmation_meta = self._apply_profile_confirmation_bias(
                confirmation_meta,
                profile_meta=profile_meta,
                source="observation",
            )

            mjp = _robot_joint_state_to_pose_list(best_obs.get("robot_joint_state"))
            sem_obs = best_obs.get("semantic_attrs") or {}
            if not isinstance(sem_obs, dict):
                sem_obs = {}
            rel_from_obs = str(sem_obs.get("relative_hint") or "").strip()
            result.update(
                {
                    "confidence": conf,
                    "scene_sector": scene_sector,
                    "scene_label": object_row.get("scene_label") if object_row else None,
                    "viewpoint_id": viewpoint_id,
                    "scan_round_id": scan_round_id,
                    "session_id": session_id,
                    "task_session_id": task_session_id,
                    "timestamp": ts,
                    "age_sec": age_sec,
                    "source": "observation",
                    "spatial_scope": str(profile_meta.get("spatial_scope", "unknown") or "unknown"),
                    "object_kind": str(profile_meta.get("object_kind", "general_object") or "general_object"),
                    "direct_answer_policy": str(profile_meta.get("direct_answer_policy", "conditional_reply") or "conditional_reply"),
                    "needs_confirmation": bool(confirmation_meta.get("needs_confirmation", False)),
                    "should_revisit": bool(confirmation_meta.get("should_revisit", False)),
                    "confirmation_policy": str(confirmation_meta.get("confirmation_policy", "none") or "none"),
                    "freshness_level": str(confirmation_meta.get("freshness_level", "unknown") or "unknown"),
                    "reasons": list(confirmation_meta.get("reasons", []) or []),
                    "memory_joint_pose": mjp,
                    "instance_id": str(best_obs.get("instance_id", "") or best_obs.get("object_id", "") or ""),
                    "instance_label": str(best_obs.get("instance_label", "") or matched_name),
                    "landmark_hint": str(best_obs.get("landmark_hint") or "").strip(),
                    "support_surface": str(best_obs.get("support_surface") or "").strip(),
                    "relative_hint": rel_from_obs,
                }
            )
            result["answer"] = self._build_answer_from_observation(matched_name, result)
            return result

        # fallback 到 objects 当前状态
        scene_label = str(object_row.get("scene_label", "") or "未知")
        ts = str(object_row.get("last_seen", "") or "")
        age_sec = self._get_age_seconds(ts)
        confirmation_meta = self._evaluate_object_state_confirmation(
            age_sec=age_sec,
            stale_after_sec=stale_after_sec,
        )
        profile_meta = self._classify_query_profile(
            object_name=matched_name,
            scene_label=scene_label,
            scene_sector=None,
            viewpoint_id="",
            source="object_state",
        )
        confirmation_meta = self._apply_profile_confirmation_bias(
            confirmation_meta,
            profile_meta=profile_meta,
            source="object_state",
        )

        result.update(
            {
                "confidence": None,
                "scene_sector": None,
                "scene_label": scene_label,
                "viewpoint_id": None,
                "scan_round_id": None,
                "session_id": None,
                "task_session_id": None,
                "timestamp": ts,
                "age_sec": age_sec,
                "source": "object_state",
                "spatial_scope": str(profile_meta.get("spatial_scope", "unknown") or "unknown"),
                "object_kind": str(profile_meta.get("object_kind", "general_object") or "general_object"),
                "direct_answer_policy": str(profile_meta.get("direct_answer_policy", "conditional_reply") or "conditional_reply"),
                "needs_confirmation": bool(confirmation_meta.get("needs_confirmation", False)),
                "should_revisit": bool(confirmation_meta.get("should_revisit", False)),
                "confirmation_policy": str(confirmation_meta.get("confirmation_policy", "none") or "none"),
                "freshness_level": str(confirmation_meta.get("freshness_level", "unknown") or "unknown"),
                "reasons": list(confirmation_meta.get("reasons", []) or []),
                "instance_id": str((object_row or {}).get("id", "") or ""),
                "instance_label": str((object_row or {}).get("instance_label", "") or matched_name),
            }
        )
        aux_obs = self._pick_best_observation(
            matched_name,
            self._limit_observations_to_same_day(
                self.memory.get_recent_observations(limit=max(fetch_limit, 12), object_name=matched_name),
            ),
        )
        image_note = ""
        if aux_obs is not None:
            mjp_a = _robot_joint_state_to_pose_list(aux_obs.get("robot_joint_state"))
            if mjp_a:
                result["memory_joint_pose"] = mjp_a
            ss = str(aux_obs.get("scene_sector", "") or "").strip()
            if ss:
                result["scene_sector"] = ss
            vid = str(aux_obs.get("viewpoint_id", "") or "").strip()
            if vid:
                result["viewpoint_id"] = vid
            ic = aux_obs.get("image_center")
            if isinstance(ic, (list, tuple)) and len(ic) >= 2:
                try:
                    ux, uy = float(ic[0]), float(ic[1])
                    image_note = f" 上次画面像素中心约 ({ux:.0f},{uy:.0f})（随分辨率变化，仅供参考）。"
                except (TypeError, ValueError):
                    image_note = ""
        result["answer"] = self._build_answer_from_object_row(matched_name, result) + image_note
        return result

    @staticmethod
    def _extract_recent_round_ids(observations: List[Dict[str, Any]], *, max_rounds: int = 2) -> List[str]:
        rounds: List[str] = []
        seen = set()
        for item in observations:
            round_id = str((item or {}).get("scan_round_id", "") or "").strip()
            if not round_id or round_id in seen:
                continue
            seen.add(round_id)
            rounds.append(round_id)
            if len(rounds) >= max(1, int(max_rounds or 1)):
                break
        return rounds

    def _limit_observations_to_recent_rounds(
        self,
        observations: List[Dict[str, Any]],
        *,
        max_rounds: int = 2,
    ) -> List[Dict[str, Any]]:
        rows = list(observations or [])
        if not rows:
            return []
        round_ids = self._extract_recent_round_ids(rows, max_rounds=max_rounds)
        if not round_ids:
            return rows
        keep = set(round_ids)
        return [item for item in rows if str((item or {}).get("scan_round_id", "") or "").strip() in keep]

    @staticmethod
    def _today_prefix() -> str:
        return datetime.now().strftime("%Y-%m-%d")

    def _limit_observations_to_same_day(
        self,
        observations: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        rows = list(observations or [])
        if not rows:
            return []
        today_prefix = self._today_prefix()
        same_day = [
            item for item in rows
            if str((item or {}).get("timestamp", "") or "").strip().startswith(today_prefix)
        ]
        if same_day:
            return same_day
        # 本地日历当日无命中时勿清空：跨午夜、时区或 timestamp 格式差异会导致误杀，仍用已拉取的近期行做匹配
        return rows

    def _is_same_day_timestamp(self, timestamp: str) -> bool:
        ts = str(timestamp or "").strip()
        if not ts:
            return False
        return ts.startswith(self._today_prefix())

    def _prefer_latest_instance_candidates(
        self,
        candidates: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        rows = list(candidates or [])
        if len(rows) <= 1:
            return rows

        latest_round = ""
        for item in rows:
            round_id = str((item or {}).get("scan_round_id", "") or "").strip()
            timestamp = str((item or {}).get("timestamp", "") or "").strip()
            if not round_id or not timestamp:
                continue
            if not latest_round:
                latest_round = round_id
                continue
            if round_id != latest_round:
                latest_rows = [
                    row for row in rows
                    if str((row or {}).get("scan_round_id", "") or "").strip() == latest_round
                ]
                same_round = [
                    row for row in rows
                    if str((row or {}).get("scan_round_id", "") or "").strip() == round_id
                ]
                if same_round and latest_rows:
                    latest_ts = max(str((row or {}).get("timestamp", "") or "").strip() for row in latest_rows)
                    current_ts = max(str((row or {}).get("timestamp", "") or "").strip() for row in same_round)
                    if current_ts > latest_ts:
                        latest_round = round_id
        if latest_round:
            latest_round_rows = [
                row for row in rows
                if str((row or {}).get("scan_round_id", "") or "").strip() == latest_round
            ]
            if latest_round_rows:
                return latest_round_rows

        latest_ts = max(str((item or {}).get("timestamp", "") or "").strip() for item in rows)
        if not latest_ts:
            return rows
        latest_cluster = []
        latest_prefix = latest_ts[:19]
        for item in rows:
            ts = str((item or {}).get("timestamp", "") or "").strip()
            if ts == latest_ts or (latest_prefix and ts.startswith(latest_prefix)):
                latest_cluster.append(item)
        return latest_cluster or [item for item in rows if str((item or {}).get("timestamp", "") or "").strip() == latest_ts] or rows

    def _prefer_newest_round_observations(self, observations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = list(observations or [])
        if not rows:
            return []
        newest_round_ids = self._extract_recent_round_ids(rows, max_rounds=1)
        if not newest_round_ids:
            return rows
        newest_round_id = str(newest_round_ids[0] or "").strip()
        if not newest_round_id:
            return rows
        newest_rows = [
            item for item in rows
            if str((item or {}).get("scan_round_id", "") or "").strip() == newest_round_id
        ]
        return newest_rows or rows

    def _filter_instance_candidates_to_recent_rounds(
        self,
        candidates: List[Dict[str, Any]],
        *,
        max_rounds: int = 2,
        fetch_limit: int = 20,
    ) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        for item in list(candidates or []):
            instance_id = str((item or {}).get("id", "") or "").strip()
            if not instance_id:
                continue
            observations = self.memory.get_recent_observations(limit=fetch_limit, object_id=instance_id)
            observations = self._limit_observations_to_recent_rounds(observations, max_rounds=max_rounds)
            if observations:
                cloned = dict(item)
                cloned["_latest_round_id"] = str(
                    (self._extract_recent_round_ids(observations, max_rounds=1) or [""])[0] or ""
                ).strip()
                filtered.append(cloned)
        if filtered:
            newest_round_id = str(filtered[0].get("_latest_round_id", "") or "").strip()
            newest_only = [
                item for item in filtered
                if str(item.get("_latest_round_id", "") or "").strip() == newest_round_id
            ]
            if newest_round_id and newest_only:
                filtered = newest_only
        for item in filtered:
            item.pop("_latest_round_id", None)
        return filtered

    def _filter_instance_candidates_to_same_day(
        self,
        candidates: List[Dict[str, Any]],
        *,
        fetch_limit: int = 20,
    ) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        for item in list(candidates or []):
            instance_id = str((item or {}).get("id", "") or "").strip()
            if not instance_id:
                continue
            observations = self.memory.get_recent_observations(limit=fetch_limit, object_id=instance_id)
            observations = self._limit_observations_to_same_day(observations)
            if observations:
                filtered.append(dict(item))
        return filtered

    def _evaluate_observation_confirmation(
        self,
        *,
        age_sec: Optional[float],
        confidence: float,
        stale_after_sec: float,
        min_confidence: float,
    ) -> Dict[str, Any]:
        reasons: List[str] = []
        if age_sec is None:
            reasons.append("timestamp_missing")
            return {
                "needs_confirmation": True,
                "should_revisit": True,
                "confirmation_policy": "required",
                "freshness_level": "unknown",
                "reasons": reasons,
            }

        stale_limit = float(stale_after_sec)
        aging_limit = max(30.0, stale_limit * 0.4)
        medium_confidence = max(float(min_confidence) + 0.15, 0.6)

        freshness_level = "fresh"
        confirmation_policy = "none"
        should_revisit = False

        if age_sec > stale_limit:
            freshness_level = "stale"
            confirmation_policy = "required"
            should_revisit = True
            reasons.append("memory_stale")
        elif age_sec > aging_limit:
            freshness_level = "aging"
            confirmation_policy = "recommended"
            should_revisit = True
            reasons.append("memory_aging")

        if float(confidence) < float(min_confidence):
            confirmation_policy = "required"
            should_revisit = True
            reasons.append("low_confidence")
            if freshness_level == "fresh":
                freshness_level = "uncertain"
        elif float(confidence) < medium_confidence and confirmation_policy == "none":
            confirmation_policy = "recommended"
            should_revisit = True
            reasons.append("medium_confidence")
            if freshness_level == "fresh":
                freshness_level = "stable_but_soft"

        return {
            "needs_confirmation": confirmation_policy in {"recommended", "required"},
            "should_revisit": should_revisit,
            "confirmation_policy": confirmation_policy,
            "freshness_level": freshness_level,
            "reasons": reasons,
        }

    def _classify_query_profile(
        self,
        *,
        object_name: str,
        scene_label: Any,
        scene_sector: Any,
        viewpoint_id: Any,
        source: str,
    ) -> Dict[str, Any]:
        query = str(object_name or "").strip().lower()
        label = str(scene_label or "").strip().lower()
        sector = str(scene_sector or "").strip().lower()
        viewpoint = str(viewpoint_id or "").strip().lower()

        static_landmark_keywords = (
            "桌", "桌子", "桌面", "柜", "柜子", "抽屉", "架子", "货架",
            "椅子", "沙发", "盆栽", "摆件", "装饰", "显示器", "电脑", "机柜",
        )
        workspace_scene_tokens = {
            "desk", "front_left", "front_center", "front_right", "left", "center", "right",
        }

        reasons: List[str] = []
        is_static_landmark = any(token in query for token in static_landmark_keywords)
        near_workspace = (
            label in workspace_scene_tokens
            or sector in workspace_scene_tokens
            or any(token in viewpoint for token in ("grasp", "current", "desk", "front"))
        )

        spatial_scope = "unknown"
        object_kind = "general_object"
        direct_answer_policy = "conditional_reply"

        if is_static_landmark:
            object_kind = "landmark_static"
            spatial_scope = "far_field_landmark" if not near_workspace else "workspace_landmark"
            direct_answer_policy = "direct_memory_reply"
            reasons.append("static_landmark_like_object")
            if near_workspace:
                reasons.append("workspace_landmark")
        elif near_workspace:
            object_kind = "movable_workspace"
            spatial_scope = "workspace_near_field"
            direct_answer_policy = "confirm_then_reply"
            reasons.append("workspace_near_field_object")
        elif str(source or "") == "object_state":
            spatial_scope = "memory_only_unknown_field"
            direct_answer_policy = "confirm_then_reply"
            reasons.append("object_state_without_recent_observation")

        return {
            "spatial_scope": spatial_scope,
            "object_kind": object_kind,
            "direct_answer_policy": direct_answer_policy,
            "reasons": reasons,
        }

    def _apply_profile_confirmation_bias(
        self,
        confirmation_meta: Dict[str, Any],
        *,
        profile_meta: Dict[str, Any],
        source: str,
    ) -> Dict[str, Any]:
        merged = dict(confirmation_meta or {})
        reasons = list(merged.get("reasons", []) or [])
        profile_reasons = [str(item or "").strip() for item in list(profile_meta.get("reasons", []) or []) if str(item or "").strip()]
        for reason in profile_reasons:
            if reason not in reasons:
                reasons.append(reason)

        direct_answer_policy = str(profile_meta.get("direct_answer_policy", "conditional_reply") or "conditional_reply")
        freshness_level = str(merged.get("freshness_level", "unknown") or "unknown")
        confirmation_policy = str(merged.get("confirmation_policy", "none") or "none")

        if direct_answer_policy == "confirm_then_reply":
            merged["needs_confirmation"] = True
            merged["should_revisit"] = True
            if confirmation_policy == "none":
                merged["confirmation_policy"] = "required" if str(source or "") == "object_state" else "recommended"
            if freshness_level in {"fresh", "stable_but_soft"}:
                merged["freshness_level"] = "fresh_but_confirm_needed"
            if "confirmation_preferred_by_object_scope" not in reasons:
                reasons.append("confirmation_preferred_by_object_scope")

        merged["reasons"] = reasons
        return merged

    def _evaluate_object_state_confirmation(
        self,
        *,
        age_sec: Optional[float],
        stale_after_sec: float,
    ) -> Dict[str, Any]:
        reasons: List[str] = ["object_state_only"]
        if age_sec is None:
            reasons.append("timestamp_missing")
            return {
                "needs_confirmation": True,
                "should_revisit": True,
                "confirmation_policy": "required",
                "freshness_level": "unknown",
                "reasons": reasons,
            }

        stale_limit = float(stale_after_sec)
        aging_limit = max(30.0, stale_limit * 0.4)

        if age_sec > stale_limit:
            reasons.append("memory_stale")
            return {
                "needs_confirmation": True,
                "should_revisit": True,
                "confirmation_policy": "required",
                "freshness_level": "stale",
                "reasons": reasons,
            }
        if age_sec > aging_limit:
            reasons.append("memory_aging")
            return {
                "needs_confirmation": True,
                "should_revisit": True,
                "confirmation_policy": "recommended",
                "freshness_level": "aging",
                "reasons": reasons,
            }
        return {
            "needs_confirmation": False,
            "should_revisit": False,
            "confirmation_policy": "none",
            "freshness_level": "stable_but_soft",
            "reasons": reasons,
        }

    def _pick_best_observation(self, query: str, observations: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not observations:
            return None
        q = query.lower()

        def _score(obs: Dict[str, Any]):
            name = str(obs.get("object_name", "") or "").lower()
            canonical = str(obs.get("canonical_name", "") or "").lower()
            mm_payload = dict(obs.get("multimodal_payload", {}) or {})
            sem = dict(obs.get("semantic_attrs", {}) or {})
            alias_pool = [str(x).strip().lower() for x in (mm_payload.get("aliases") or []) if str(x).strip()]
            alias_pool.extend([str(x).strip().lower() for x in (sem.get("auxiliary_names") or []) if str(x).strip()])
            alias_pool.extend([str(x).strip().lower() for x in (sem.get("auxiliary_names_en") or []) if str(x).strip()])
            exact = 0
            for candidate in [name, canonical] + alias_pool:
                if not candidate:
                    continue
                if candidate == q:
                    exact = max(exact, 3)
                elif q in candidate or candidate in q:
                    exact = max(exact, 2)
            conf = float(obs.get("confidence", 0.0) or 0.0)
            ts = str(obs.get("timestamp", "") or "")
            return (exact, conf, ts)

        return max(observations, key=_score)

    def _build_ambiguous_candidate_answer(self, object_name: str, candidates: List[Dict[str, Any]]) -> str:
        top = list(candidates[:3])
        if not top:
            return f"我记得不止一个{object_name}，你再补充一下参照物、桌面位置，或者外形特征。"
        parts = [self._format_instance_brief(item) for item in top]
        joined = "；".join(parts)
        options = self._build_candidate_clarification_options(top)
        if options:
            option_text = "、".join(options)
            return f"我记得不止一个{object_name}，分别是：{joined}。你告诉我是{option_text}那个就行。"
        return f"我记得不止一个{object_name}，分别是：{joined}。你再补充一下更具体的位置或特征。"

    def _build_candidate_clarification_options(self, candidates: List[Dict[str, Any]]) -> List[str]:
        options: List[str] = []
        attrs_list = [dict(item.get("semantic_attrs", {}) or {}) for item in candidates if isinstance(item, dict)]
        support_surfaces = {str(attrs.get("support_surface", "") or "").strip().lower() for attrs in attrs_list if str(attrs.get("support_surface", "") or "").strip()}
        lengths = {str(attrs.get("length", "") or "").strip().lower() for attrs in attrs_list if str(attrs.get("length", "") or "").strip()}
        sizes = {str(attrs.get("size", "") or "").strip().lower() for attrs in attrs_list if str(attrs.get("size", "") or "").strip()}
        shapes = {str(attrs.get("shape", "") or "").strip().lower() for attrs in attrs_list if str(attrs.get("shape", "") or "").strip()}
        relative_hints = [str(attrs.get("relative_hint", "") or "").strip() for attrs in attrs_list if str(attrs.get("relative_hint", "") or "").strip()]
        landmark_hints = [str(item.get("landmark_hint", "") or "").strip() for item in candidates if str(item.get("landmark_hint", "") or "").strip()]

        if "table" in support_surfaces:
            options.append("桌面上的")
        if "ground" in support_surfaces:
            options.append("地上的")
        if "long" in lengths:
            options.append("长的")
        if "short" in lengths:
            options.append("短的")
        if "large" in sizes:
            options.append("大的")
        if "small" in sizes:
            options.append("小的")
        if "cuboid" in shapes:
            options.append("长方体的")
        if "cube" in shapes:
            options.append("立方体的")
        for hint in landmark_hints[:4]:
            if hint and hint not in options:
                options.append(hint)
        for hint in relative_hints[:4]:
            if hint and hint not in options:
                options.append(hint)

        seen = set()
        deduped: List[str] = []
        for item in options:
            if item and item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped

    def _format_instance_brief(self, item: Dict[str, Any]) -> str:
        label = str(item.get("instance_label", "") or item.get("name", "") or item.get("canonical_name", "") or "该物体")
        attrs = dict(item.get("semantic_attrs", {}) or {})
        hints: List[str] = []
        location_text = self._build_reference_location_text(
            relative_hint=str(attrs.get("relative_hint", "") or "").strip(),
            landmark_hint=str(item.get("landmark_hint", "") or "").strip(),
            support_surface=str(attrs.get("support_surface", "") or "").strip(),
            scene_sector=item.get("scene_sector"),
            scene_label=item.get("scene_label"),
        )
        if location_text:
            hints.append(location_text)
        length = str(attrs.get("length", "") or "").strip()
        if length == "long":
            hints.append("长条形")
        elif length == "short":
            hints.append("偏短")
        shape = str(attrs.get("shape", "") or "").strip()
        if shape == "cuboid":
            hints.append("长方体")
        elif shape == "cube":
            hints.append("立方体")
        try:
            depth_mm = float(item.get("depth_mm", 0.0) or 0.0)
            if depth_mm > 0.0:
                hints.append(f"深度约{depth_mm:.0f}毫米")
        except Exception:
            pass
        if hints:
            return f"{label}（{'，'.join(hints)}）"
        return label

    def _build_answer_from_observation(self, object_name: str, result: Dict[str, Any]) -> str:
        location_text = self._build_reference_location_text(
            relative_hint=result.get("relative_hint"),
            landmark_hint=result.get("landmark_hint"),
            support_surface=result.get("support_surface"),
            scene_sector=result.get("scene_sector"),
            scene_label=result.get("scene_label"),
        )
        location_text = location_text or "之前记忆的位置"
        label = str(result.get("instance_label", "") or object_name)
        if str(result.get("confirmation_policy", "") or "") == "required":
            return f"我记得{label}在{location_text}。要我现在转过去确认的话，你直接说可以。"
        if result.get("needs_confirmation"):
            return f"我记得{label}在{location_text}。如果要我现在转过去确认，你直接说可以。"
        return f"我记得{label}在{location_text}。"

    def _build_answer_from_object_row(self, object_name: str, result: Dict[str, Any]) -> str:
        location_text = self._build_reference_location_text(
            relative_hint=result.get("relative_hint"),
            landmark_hint=result.get("landmark_hint"),
            support_surface=result.get("support_surface"),
            scene_sector=result.get("scene_sector"),
            scene_label=result.get("scene_label"),
        )
        location_text = location_text or "之前记忆的位置"
        label = str(result.get("instance_label", "") or object_name)
        if str(result.get("confirmation_policy", "") or "") == "required":
            return f"我记得{label}在{location_text}。要我现在转过去确认的话，你直接说可以。"
        if result.get("needs_confirmation"):
            return f"我记得{label}在{location_text}。如果要我现在转过去确认，你直接说可以。"
        return f"我记得{label}在{location_text}。"

    def _build_reference_location_text(
        self,
        *,
        relative_hint: Any,
        landmark_hint: Any,
        support_surface: Any,
        scene_sector: Any,
        scene_label: Any,
    ) -> str:
        landmark = str(landmark_hint or "").strip()
        relative = str(relative_hint or "").strip()
        surface = str(support_surface or "").strip().lower()
        surface_text = self._support_surface_to_text(surface)
        if surface_text and landmark.startswith(surface_text):
            surface_text = ""
        if surface_text and relative.startswith(surface_text):
            relative = relative[len(surface_text):].strip()
        if landmark and relative:
            return f"{landmark}{relative}"
        if landmark:
            return landmark
        if relative and surface_text:
            return f"{surface_text}{relative}位置"
        if relative:
            return f"{relative}位置"
        sector_text = self._sector_to_text(scene_sector) if str(scene_sector or "").strip() else ""
        if sector_text and surface_text:
            return f"{surface_text}{sector_text}"
        if sector_text:
            return sector_text
        scene_text = self._scene_label_to_text(scene_label)
        if surface_text and scene_text and scene_text != "未知位置":
            return f"{surface_text}{scene_text}"
        if surface_text:
            return f"{surface_text}附近"
        return scene_text or "前方区域"

    @staticmethod
    def _support_surface_to_text(surface: str) -> str:
        if surface == "table":
            return "桌面"
        if surface == "ground":
            return "地面"
        if surface == "shelf":
            return "架子"
        if surface == "box":
            return "盒子"
        return ""

    def _sector_to_text(self, sector: Any) -> str:
        mapping = {
            "front_left": "左前区域",
            "front_center": "中前区域",
            "front_right": "右前区域",
            "left": "左侧区域",
            "center": "中间区域",
            "right": "右侧区域",
        }
        s = str(sector or "").strip().lower()
        return mapping.get(s, "前方某个区域")

    def _scene_label_to_text(self, scene_label: Any) -> str:
        mapping = {
            "left": "左侧区域",
            "center": "中间区域",
            "right": "右侧区域",
            "desk": "桌面区域",
            "front_left": "左前区域",
            "front_center": "中前区域",
            "front_right": "右前区域",
        }
        s = str(scene_label or "").strip().lower()
        return mapping.get(s, str(scene_label or "未知位置"))

    def _timestamp_to_text(self, timestamp: Any) -> str:
        text = str(timestamp or "").strip()
        if not text:
            return "未知时间"
        try:
            dt = datetime.fromisoformat(text)
            return dt.strftime("%m月%d日 %H:%M:%S")
        except Exception:
            return text[:19]

    def _get_age_seconds(self, timestamp: Any) -> Optional[float]:
        text = str(timestamp or "").strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text)
            return max(0.0, (datetime.now() - dt).total_seconds())
        except Exception:
            return None
