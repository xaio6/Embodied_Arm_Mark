# -*- coding: utf-8 -*-
"""
Multimodal Perception Engine - 多模态感知引擎

目标：
- 使用多模态模型代替传统检测器作为小世界主感知器
- 输出结构化场景摘要 + 物体列表
- 兼容现有 ScanScheduler 的 detect_objects_with_stable_ids 接口

说明：
- `perception_profile="active_perception"`：**仅主动感知扫景写库**用重型 prompt（尽量全、细）。
- `perception_profile="light_structured"`（默认）：**其余**凡需 JSON 物体列表的定位链（如 v_r_o 补搜、记忆确认等），
  用精简 prompt：字段结构不变，但禁止长篇 scene_summary / 分项描写；口语播报请仍走 EmbodiedSDK 纯文本多模态。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from typing import Any, Dict, List, Optional
import os
from pathlib import Path

from ... import gateway as horizon_gateway
from ...AI_SDK.vision_coordinates import (
    CoordinateFormatError,
    normalize_bbox as normalize_vlm_bbox,
    normalize_point as normalize_vlm_point,
    resolve_coordinate_space,
)


class MultimodalPerceptionEngine:
    """基于多模态模型的场景解析引擎。"""

    PROFILE_ACTIVE_PERCEPTION = "active_perception"
    PROFILE_LIGHT_STRUCTURED = "light_structured"

    def __init__(
        self,
        *,
        provider: str = "",
        config_path: Optional[str] = None,
        max_objects: int = 18,
        model: str = "",
        debug_log_path: Optional[str] = None,
        source_tag: str = "",
        perception_profile: str = PROFILE_LIGHT_STRUCTURED,
    ) -> None:
        self.provider = str(provider or "").strip()
        self.config_path = config_path
        self.max_objects = max(1, int(max_objects))
        self.model = str(model or "").strip()
        self.debug_log_path = str(debug_log_path or "").strip()
        self.source_tag = str(source_tag or "").strip()
        _prof = str(perception_profile or "").strip().lower().replace("-", "_")
        if _prof in ("ap", "active", "world_model_scan"):
            _prof = self.PROFILE_ACTIVE_PERCEPTION
        self.perception_profile = (
            self.PROFILE_ACTIVE_PERCEPTION
            if _prof == self.PROFILE_ACTIVE_PERCEPTION
            else self.PROFILE_LIGHT_STRUCTURED
        )
        self._sdk = None
        self._sdk_revision = None

    def _get_sdk(self):
        if self.config_path:
            path = Path(self.config_path)
        else:
            config_dir = Path(os.environ.get("HORIZONARM_CONFIG_DIR") or Path.cwd() / "config")
            path = config_dir / "aisdk_config.yaml"
        try:
            stat = path.stat()
            revision = (int(stat.st_mtime_ns), int(stat.st_size))
        except OSError:
            revision = (0, 0)
        if self._sdk is None or self._sdk_revision != revision:
            self._sdk = horizon_gateway.create_aisdk(config_path=self.config_path)
            self._sdk_revision = revision
        return self._sdk

    def _pick_provider(self) -> str:
        if self.provider:
            return self.provider
        sdk = self._get_sdk()
        config = getattr(sdk, "config", {}) or {}
        providers = config.get("providers", {}) if isinstance(config, dict) else {}
        for name in ("alibaba", "deepseek"):
            info = providers.get(name, {})
            if isinstance(info, dict) and info.get("enabled", True) and info.get("api_key"):
                return name
        raise RuntimeError("未找到可用的多模态 provider，请检查 AISDK 配置")

    def _build_prompt(self) -> str:
        if self.perception_profile == self.PROFILE_ACTIVE_PERCEPTION:
            return self._build_prompt_active_perception()
        return self._build_prompt_light_structured()

    def _build_prompt_active_perception(self) -> str:
        """主动感知专用：尽量覆盖全、描述充分，供写世界模型。"""
        return f"""
你现在是机械臂的小世界模型感知模块。请分析当前单张图像，只返回 JSON，不要返回额外解释，不要使用 markdown 代码块。

要求：
1. 做**桌面/工作区全局扫描**：在不超过条数上限的前提下，尽量列出画面中**所有可区分的实体**（含工具、小零件、打火机、螺丝刀、笔、盒子、胶带、杯子、手机、线缆、支架等），不要只概括成“方块/立方体”除非画面上确实只有几何体
2. 允许开放词汇命名，不要局限于固定类别；看不清的物体可降低 confidence，但不要省略明显可见项去凑“最重要”
3. 如果无法确认某个物体，不要编造类别名称，可写“未识别小物件”并附简短视觉描述
4. `objects` 最多返回 {self.max_objects} 条；按**可见性与可操作性**排序，但仍要覆盖多种不同物体，不要合并成一条
5. `scene_summary` 用 **2～3 句中文**，交代整体布局、桌面材质/范围、主要区域与潜在障碍，不要只写一句话敷衍
6. 如果图中有线缆、容器、遮挡、杂乱区域，请写入 `attention_notes`
7. 如果能估计图中位置，请尽量给出 `relative_position`
8. 如果能给出图像坐标，请提供 `bbox` 或 `target_point`

JSON 格式必须严格如下：
{{
  "coordinate_space": "pixel",
  "scene_summary": "一句中文总结，说明当前视点最重要的环境信息",
  "objects": [
    {{
      "name": "物体名称",
      "aliases": ["别名1", "别名2"],
      "description": "简短描述",
      "relative_position": "如 左前方/桌面中央/靠近盒子/右侧边缘",
      "bbox": [x1, y1, x2, y2],
      "target_point": [u, v],
      "confidence": 0.0,
      "importance": 0.0,
      "graspable": false,
      "risk_notes": "遮挡/线缆/反光等风险"
    }}
  ],
  "attention_notes": ["重点注意事项1", "重点注意事项2"],
  "scene_change_hint": "若能看出明显变化则填写，否则空字符串"
}}
"""

    def _build_prompt_light_structured(self) -> str:
        """非主动感知：同 schema，但强制简短，避免模型输出报告体长文。"""
        return f"""
你是机械臂视觉辅助模块（非主动感知扫景模式）。请只返回 JSON，不要 markdown 代码块，不要任何 JSON 外文字。

原则：**简洁但要够用**——便于程序做目标匹配与定位，不要写给人读的冗长报告。

1. `scene_summary`：**恰好一句**中文，不超过 40 字，概括桌面/工作区与是否便于操作即可。
2. `objects`：最多 {self.max_objects} 条。每条：
   - `name`：简短物体名（如「绿色打火机」「红色苹果模型」），不要加「一个」「位于…的长段」。
   - `description`：**不超过 15 字**，可空字符串；禁止括号内长描写。
   - `relative_position`：**不超过 12 字**（如「左上」「中央」「右侧」）。
   - 尽量给出 `bbox` 或 `target_point`，并在顶层明确 `coordinate_space`。
   - `aliases` 可有可无，每项也保持简短。
3. `attention_notes`：**仅**在明显安全/识别风险（严重反光、强遮挡致无法抓取）时写 **1 条**，每条不超过 20 字；否则必须为空数组 `[]`。
4. `scene_change_hint`：有把握则一句（≤20字），否则 `""`。
5. 禁止输出「分项可见物体」、禁止逐条长篇解释、禁止把多个物体合并成一条敷衍。

JSON 格式必须严格如下（与主动感知模式字段一致；数值按图像实际填写）：
{{
  "coordinate_space": "pixel",
  "scene_summary": "一句话概括",
  "objects": [
    {{
      "name": "物体名称",
      "aliases": [],
      "description": "≤15字或空",
      "relative_position": "≤12字",
      "bbox": [x1, y1, x2, y2],
      "target_point": [u, v],
      "confidence": 0.0,
      "importance": 0.0,
      "graspable": false,
      "risk_notes": ""
    }}
  ],
  "attention_notes": [],
  "scene_change_hint": ""
}}
"""

    def _write_debug_log(
        self,
        *,
        status: str,
        provider: str,
        raw_content: str,
        payload: Optional[Dict[str, Any]],
        error: str = "",
    ) -> None:
        path = str(self.debug_log_path or "").strip()
        if not path:
            return
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            entry = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "status": str(status or "").strip() or "unknown",
                "source_tag": str(self.source_tag or "").strip(),
                "provider": str(provider or "").strip(),
                "thread": threading.current_thread().name,
                "raw_content": str(raw_content or ""),
                "parsed_payload": dict(payload or {}),
                "error": str(error or "").strip(),
            }
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _extract_content(self, result: Any) -> str:
        try:
            content = result["response"]["choices"][0]["message"]["content"]
            if content is not None:
                return str(content).strip()
        except Exception:
            pass
        return str(result or "").strip()

    def _extract_json_text(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            raise RuntimeError("多模态返回为空")
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.S)
        if fenced:
            return fenced.group(1).strip()
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            return raw[start:end + 1].strip()
        raise RuntimeError(f"多模态返回中未找到 JSON: {raw[:200]}")

    def _safe_float(self, value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except Exception:
            return float(default)

    def _safe_point(self, value: Any) -> List[float]:
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            return []
        try:
            return [float(value[0]), float(value[1])]
        except Exception:
            return []

    def _safe_bbox(self, value: Any, width: int, height: int) -> List[float]:
        if not isinstance(value, (list, tuple)) or len(value) < 4:
            return []
        try:
            x1, y1, x2, y2 = [float(v) for v in value[:4]]
        except Exception:
            return []
        x1 = max(0.0, min(x1, width - 1))
        y1 = max(0.0, min(y1, height - 1))
        x2 = max(0.0, min(x2, width - 1))
        y2 = max(0.0, min(y2, height - 1))
        if x2 <= x1 or y2 <= y1:
            return []
        return [x1, y1, x2, y2]

    def _cleanup_name(self, text: str) -> str:
        candidate = str(text or "").strip()
        if not candidate:
            return ""
        candidate = candidate.replace("一个", "").replace("一条", "").replace("一段", "").replace("一只", "")
        candidate = candidate.replace("部分可见", "").replace("边缘", "").replace("物体", "")
        candidate = candidate.strip(" ，。,.")
        return candidate

    def _extract_color_tag(self, candidates: List[str]) -> str:
        text = " ".join([self._cleanup_name(x) for x in candidates if self._cleanup_name(x)]).lower()
        color_rules = (
            ("黑色", ("黑色", "黑", "深黑")),
            ("白色", ("白色", "白", "乳白")),
            ("红色", ("红色", "红", "鲜红", "深红")),
            ("蓝色", ("蓝色", "蓝", "深蓝", "浅蓝")),
            ("绿色", ("绿色", "绿", "深绿", "浅绿")),
            ("黄色", ("黄色", "黄", "浅黄")),
            ("灰色", ("灰色", "灰")),
            ("棕色", ("棕色", "棕", "褐色", "褐")),
            ("银色", ("银色", "银")),
            ("透明", ("透明",)),
        )
        for canonical, tokens in color_rules:
            if any(token in text for token in tokens):
                return canonical
        return ""

    def _extract_base_name(self, joined: str, fallback_name: str) -> str:
        # 仅做「跨表述归一」：把同一类几何/载体说法合并，避免记忆库里同名碎片过多。
        # 具体物体类别以 VLM 输出为准，不在这里罗列场景物体（避免换环境就要改代码）。
        semantic_rules = (
            ("线缆", ("线缆", "数据线", "电线", "线材")),
            ("纸盒", ("纸盒", "纸箱", "纸壳箱")),
            ("方块", ("方块", "立方体", "正方体")),
        )
        for canonical, tokens in semantic_rules:
            if any(token in joined for token in tokens):
                return canonical

        normalized = self._cleanup_name(fallback_name)
        normalized = re.sub(r"^(红色|黑色|白色|蓝色|绿色|黄色|灰色|棕色|银色|透明)", "", normalized)
        normalized = re.sub(r"^(小型|小|大|一个|一条|一段)", "", normalized)
        normalized = normalized.strip()
        return normalized or self._cleanup_name(fallback_name) or "未知物体"

    def _canonicalize_name(self, name: str, aliases: List[str], description: str) -> str:
        candidates = [self._cleanup_name(name)] + [self._cleanup_name(x) for x in aliases]
        if description:
            candidates.append(self._cleanup_name(description))
        joined = " ".join([x for x in candidates if x]).lower()
        color = self._extract_color_tag(candidates)
        base = self._extract_base_name(joined, name)
        if color and not base.startswith(color):
            return f"{color}{base}"
        return base

    def _bbox_from_point(self, point: List[float], width: int, height: int) -> List[float]:
        if len(point) < 2:
            return []
        u = max(0.0, min(float(point[0]), width - 1))
        v = max(0.0, min(float(point[1]), height - 1))
        half = max(18.0, min(width, height) * 0.04)
        return [
            max(0.0, u - half),
            max(0.0, v - half),
            min(width - 1.0, u + half),
            min(height - 1.0, v + half),
        ]

    def _make_stable_id(self, item: Dict[str, Any], prev_detections: Optional[List[Dict[str, Any]]]) -> str:
        name = str(item.get("canonical_name", "") or item.get("name", "") or "unknown").strip().lower()
        rel = str(item.get("relative_position", "") or "").strip().lower()
        bbox = item.get("bbox", []) or []
        if prev_detections:
            best_prev = None
            best_score = -1.0
            for prev in prev_detections:
                score = 0.0
                prev_name = str(prev.get("canonical_name", "") or prev.get("name", "") or "").strip().lower()
                if prev_name != name:
                    prev_aliases = [str(x).strip().lower() for x in (prev.get("aliases") or []) if str(x).strip()]
                    curr_aliases = [str(x).strip().lower() for x in (item.get("aliases") or []) if str(x).strip()]
                    overlap = set(prev_aliases) & set(curr_aliases)
                    if not overlap:
                        continue
                    score += 1.5
                else:
                    score += 2.5
                if rel and rel == str(prev.get("relative_position", "")).strip().lower():
                    score += 2.0
                prev_bbox = prev.get("bbox", []) or []
                if len(bbox) >= 4 and len(prev_bbox) >= 4:
                    pcx = (float(prev_bbox[0]) + float(prev_bbox[2])) * 0.5
                    pcy = (float(prev_bbox[1]) + float(prev_bbox[3])) * 0.5
                    ccx = (float(bbox[0]) + float(bbox[2])) * 0.5
                    ccy = (float(bbox[1]) + float(bbox[3])) * 0.5
                    dist = abs(ccx - pcx) + abs(ccy - pcy)
                    score += max(0.0, 1.5 - dist / 240.0)
                if score > best_score and prev.get("id"):
                    best_score = score
                    best_prev = str(prev["id"])
            if best_prev and best_score > 0.25:
                return best_prev
        tail = uuid.uuid4().hex[:8]
        if rel:
            rel = re.sub(r"[^a-z0-9_]+", "_", rel)[:24]
            return f"vlm_{name}_{rel}_{tail}"
        return f"vlm_{name}_{tail}"

    def _normalize_objects(
        self,
        *,
        objects: Any,
        width: int,
        height: int,
        coordinate_space: str,
        prev_detections: Optional[List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        if not isinstance(objects, list):
            return []
        normalized: List[Dict[str, Any]] = []
        for raw in objects[: self.max_objects]:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name", "") or "").strip()
            if not name:
                continue
            point: List[float] = []
            bbox: List[float] = []
            try:
                raw_point = raw.get("target_point")
                raw_bbox = raw.get("bbox")
                if isinstance(raw_point, (list, tuple)) and len(raw_point) >= 2:
                    point = [
                        float(value)
                        for value in normalize_vlm_point(
                            raw_point,
                            width=width,
                            height=height,
                            coordinate_space=coordinate_space,
                        )
                    ]
                if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
                    bbox = [
                        float(value)
                        for value in normalize_vlm_bbox(
                            raw_bbox,
                            width=width,
                            height=height,
                            coordinate_space=coordinate_space,
                        )
                    ]
            except CoordinateFormatError:
                point = []
                bbox = []
            if not bbox and point:
                bbox = self._bbox_from_point(point, width, height)
            if bbox:
                center = [(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5]
            elif point:
                center = list(point)
            else:
                # Missing or invalid model geometry is unknown geometry.  Never
                # fabricate a center-frame box: it pollutes visual memory and can
                # later be mistaken for a real grasp coordinate.
                center = []
                bbox = []
            aliases = [str(x).strip() for x in (raw.get("aliases") or []) if str(x).strip()]
            description = str(raw.get("description", "") or "").strip()
            canonical_name = self._canonicalize_name(name, aliases, description)
            item = {
                "name": canonical_name,
                "raw_name": name,
                "canonical_name": canonical_name,
                "aliases": [canonical_name] + [x for x in aliases if x and x != canonical_name],
                "description": description,
                "relative_position": str(raw.get("relative_position", "") or "").strip(),
                "bbox": bbox,
                "center": center,
                "score": max(0.0, min(1.0, self._safe_float(raw.get("confidence"), 0.65))),
                "importance": max(0.0, min(1.0, self._safe_float(raw.get("importance"), 0.5))),
                "graspable": bool(raw.get("graspable", False)),
                "risk_notes": str(raw.get("risk_notes", "") or "").strip(),
            }
            item["id"] = self._make_stable_id(item, prev_detections)
            item["cls"] = -1
            normalized.append(item)
        return normalized

    def analyze_scene_with_stable_ids(
        self,
        frame: Any,
        prev_detections: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        if frame is None:
            raise RuntimeError("frame 为空，无法进行多模态分析")
        try:
            height, width = frame.shape[:2]
        except Exception as e:
            raise RuntimeError(f"frame 格式错误: {e}") from e

        embodied_internal = horizon_gateway.get_embodied_internal_module()
        temp_image_path = embodied_internal._save_frame_to_temp_file(frame)
        if not temp_image_path:
            raise RuntimeError("无法保存临时图像文件")

        try:
            sdk = self._get_sdk()
            target = sdk.resolve_multimodal_target(
                provider=self.provider or None,
                model=self.model or None,
            )
            provider = str(target["provider"])
            kwargs: Dict[str, Any] = {"model": str(target["model"])}
            result = sdk.multimodal(
                provider=provider,
                mode="image",
                prompt=self._build_prompt(),
                image_path=temp_image_path,
                **kwargs,
            )
            if isinstance(result, dict) and result.get("success") is False:
                err = str(result.get("error") or result.get("message") or "multimodal_failed").strip()
                raw_err = json.dumps(result, ensure_ascii=False)
                self._write_debug_log(
                    status="error",
                    provider=provider,
                    raw_content=raw_err,
                    payload={},
                    error=err or "multimodal_failed",
                )
                raise RuntimeError(err or "多模态调用失败")
            raw_content = self._extract_content(result)
            payload = json.loads(self._extract_json_text(raw_content))
            coordinate_space = resolve_coordinate_space(
                declared=payload.get("coordinate_space"),
                configured=target.get("coordinate_space"),
            )
            objects = self._normalize_objects(
                objects=payload.get("objects", []),
                width=width,
                height=height,
                coordinate_space=coordinate_space,
                prev_detections=prev_detections,
            )
            normalized = {
                "scene_summary": str(payload.get("scene_summary", "") or "").strip(),
                "objects": objects,
                "attention_notes": [str(x).strip() for x in (payload.get("attention_notes") or []) if str(x).strip()],
                "scene_change_hint": str(payload.get("scene_change_hint", "") or "").strip(),
                "coordinate_space": "pixel",
                "source_coordinate_space": coordinate_space,
                "provider": provider,
                "raw_content": raw_content,
            }
            self._write_debug_log(
                status="ok",
                provider=provider,
                raw_content=raw_content,
                payload={
                    "scene_summary": normalized.get("scene_summary", ""),
                    "objects": payload.get("objects", []),
                    "normalized_objects": objects,
                    "attention_notes": normalized.get("attention_notes", []),
                    "scene_change_hint": normalized.get("scene_change_hint", ""),
                },
            )
            return normalized
        except Exception as e:
            self._write_debug_log(
                status="error",
                provider=str(locals().get("provider", "") or ""),
                raw_content=str(locals().get("raw_content", "") or ""),
                payload=dict(locals().get("payload", {}) or {}),
                error=str(e),
            )
            raise
        finally:
            try:
                if temp_image_path and os.path.exists(temp_image_path):
                    os.unlink(temp_image_path)
            except Exception:
                pass

    def detect_objects_with_stable_ids(
        self,
        frame: Any,
        prev_detections: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """兼容旧接口：只返回结构化物体列表。"""
        scene = self.analyze_scene_with_stable_ids(frame, prev_detections=prev_detections)
        return list(scene.get("objects", []) or [])
