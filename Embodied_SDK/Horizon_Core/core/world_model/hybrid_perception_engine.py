from __future__ import annotations

from typing import Any, Dict, List, Optional

from .multimodal_perception_engine import MultimodalPerceptionEngine
from .perception_engine import PerceptionEngine


def _bbox_iou(box_a: Any, box_b: Any) -> float:
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in list(box_a or [])[:4]]
        bx1, by1, bx2, by2 = [float(v) for v in list(box_b or [])[:4]]
    except Exception:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = max(1e-6, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return float(inter / union)


class HybridPerceptionEngine:
    """多模态主识别，YOLO 作为辅助标签与框信息。"""

    def __init__(
        self,
        *,
        multimodal_engine: Optional[MultimodalPerceptionEngine] = None,
        yolo_engine: Optional[PerceptionEngine] = None,
    ) -> None:
        self.multimodal_engine = multimodal_engine or MultimodalPerceptionEngine()
        self.yolo_engine = yolo_engine or PerceptionEngine()

    def analyze_scene_with_stable_ids(
        self,
        frame: Any,
        prev_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        scene_result = self.multimodal_engine.analyze_scene_with_stable_ids(frame, prev_detections=prev_detections)
        primary_objects = list(scene_result.get("objects", []) or [])
        yolo_objects = self.yolo_engine.detect_objects_with_stable_ids(frame, prev_detections)

        enriched: List[Dict[str, Any]] = []
        for item in primary_objects:
            obj = dict(item or {})
            bbox = obj.get("bbox", []) or []
            support: List[Dict[str, Any]] = []
            aliases = [str(x).strip() for x in (obj.get("aliases") or []) if str(x).strip()]
            for yolo in yolo_objects:
                iou = _bbox_iou(bbox, yolo.get("bbox", []))
                if iou < 0.18:
                    continue
                support.append(
                    {
                        "name": str(yolo.get("name", "") or ""),
                        "name_en": str(yolo.get("name_en", "") or ""),
                        "score": float(yolo.get("score", 0.0) or 0.0),
                        "bbox": list(yolo.get("bbox", []) or []),
                        "iou": iou,
                    }
                )
                aux_name = str(yolo.get("name", "") or "").strip()
                if aux_name and aux_name not in aliases:
                    aliases.append(aux_name)
                aux_name_en = str(yolo.get("name_en", "") or "").strip()
                if aux_name_en and aux_name_en not in aliases:
                    aliases.append(aux_name_en)
            obj["aliases"] = aliases
            obj["auxiliary_yolo"] = support
            enriched.append(obj)

        scene_result["objects"] = enriched
        scene_result["auxiliary_detections"] = list(yolo_objects or [])
        scene_result["perception_mode"] = "multimodal_primary_yolo_aux"
        return scene_result

    def detect_objects_with_stable_ids(
        self,
        frame: Any,
        prev_detections: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        scene = self.analyze_scene_with_stable_ids(frame, prev_detections=prev_detections)
        return list(scene.get("objects", []) or [])
