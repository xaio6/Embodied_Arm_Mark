# -*- coding: utf-8 -*-
"""
Perception Engine - 感知引擎

复用 YOLOOnnxDetector 进行物体检测，输出统一格式供 Object Memory 和 Event Engine 使用。
单目阶段：center 为像素坐标 (cx, cy)；双目阶段可扩展为 (cx, cy, depth)。
"""

from __future__ import annotations

import os
import uuid
from typing import Any, Dict, List, Optional

import numpy as np

# COCO 80 类别（YOLOv8 标准）
COCO_CLASS_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

# 与 COCO_CLASS_NAMES 一一对应的中文名称，用于世界模型写库和中文问答。
COCO_CLASS_NAMES_ZH = (
    "人", "自行车", "汽车", "摩托车", "飞机", "公交车", "火车", "卡车",
    "船", "红绿灯", "消防栓", "停止标志", "停车计时器", "长椅",
    "鸟", "猫", "狗", "马", "羊", "牛", "大象", "熊", "斑马",
    "长颈鹿", "背包", "雨伞", "手提包", "领带", "行李箱", "飞盘",
    "滑雪板", "单板滑雪板", "球", "风筝", "棒球棒", "棒球手套",
    "滑板", "冲浪板", "网球拍", "瓶子", "酒杯", "杯子",
    "叉子", "刀", "勺子", "碗", "香蕉", "苹果", "三明治", "橙子",
    "西兰花", "胡萝卜", "热狗", "披萨", "甜甜圈", "蛋糕", "椅子", "沙发",
    "盆栽", "床", "餐桌", "马桶", "电视", "笔记本电脑", "鼠标",
    "遥控器", "键盘", "手机", "微波炉", "烤箱", "烤面包机", "水槽",
    "冰箱", "书", "时钟", "花瓶", "剪刀", "玩具熊", "吹风机",
    "牙刷",
)


def _find_yolo_model() -> str:
    """查找 YOLO ONNX 模型路径。"""
    cfg_dir = os.environ.get("HORIZONARM_CONFIG_DIR", "").strip()
    if cfg_dir:
        p = os.path.join(cfg_dir, "yolov8n.onnx")
        if os.path.exists(p):
            return p
    data_root = os.environ.get("HORIZON_DATA_DIR", "").strip()
    if data_root:
        p = os.path.join(data_root, "config", "yolov8n.onnx")
        if os.path.exists(p):
            return p
    return os.path.join("config", "yolov8n.onnx")


class PerceptionEngine:
    """
    感知引擎 - 基于 YOLO 的物体检测。

    输出格式统一为：
    [
        {
            "id": str,           # 跟踪用 ID，单次检测可临时生成
            "name": str,         # 类别名（中文）
            "bbox": [x1,y1,x2,y2],
            "center": (cx, cy),  # 单目：像素坐标
            "score": float,
            "cls": int,          # COCO 类别 ID
        },
        ...
    ]
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ):
        """
        Args:
            model_path: YOLO ONNX 模型路径，None 则自动查找
            conf_thres: 置信度阈值
            iou_thres: NMS IoU 阈值
        """
        self.model_path = model_path or _find_yolo_model()
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self._detector: Any = None

    def _get_detector(self):
        """懒加载 YOLO 检测器。"""
        if self._detector is None:
            try:
                from Embodied_SDK.Horizon_Core.core.arm_core.yolo_onnx_detector import YOLOOnnxDetector
                self._detector = YOLOOnnxDetector(self.model_path)
            except Exception as e:
                raise RuntimeError(f"加载 YOLO 模型失败: {e}") from e
        return self._detector

    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        检测画面中的物体。

        Args:
            frame: BGR 图像 (H, W, 3)

        Returns:
            [
                {"id": "...", "name": "杯子", "bbox": [x1,y1,x2,y2], "center": (cx, cy), "score": 0.9, "cls": 41},
                ...
            ]
        """
        detector = self._get_detector()
        raw = detector.infer(frame, self.conf_thres, self.iou_thres)

        results = []
        for det in raw:
            cls_id = int(det["cls"])
            name_en = COCO_CLASS_NAMES[cls_id] if 0 <= cls_id < len(COCO_CLASS_NAMES) else f"class_{cls_id}"
            name = COCO_CLASS_NAMES_ZH[cls_id] if 0 <= cls_id < len(COCO_CLASS_NAMES_ZH) else name_en
            bbox = det["bbox_xyxy"]
            center = det["center"]
            # 单次检测无跟踪，用 name_score_uuid 作为临时 id，便于后续与 memory 关联
            obj_id = f"{name}_{det['score']:.2f}_{uuid.uuid4().hex[:8]}"
            results.append({
                "id": obj_id,
                "name": name,
                "name_en": name_en,
                "bbox": list(bbox),
                "center": center,
                "score": float(det["score"]),
                "cls": cls_id,
            })
        return results

    def detect_objects_with_stable_ids(
        self,
        frame: np.ndarray,
        prev_detections: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        检测物体并尝试保持 ID 稳定（简单 IoU 关联）。

        若 prev_detections 非空，则对新检测结果与上一帧做 IoU 匹配，匹配成功则沿用原 id。
        用于 Event Engine 判断同一物体的位置变化。

        Args:
            frame: BGR 图像
            prev_detections: 上一帧的检测结果（含 id）

        Returns:
            与 detect_objects 相同格式，但 id 在可能的情况下保持稳定
        """
        new_dets = self.detect_objects(frame)
        if not prev_detections:
            return new_dets

        # 简单 IoU 匹配：对每个新检测，找重叠最大的上一帧检测，若 IoU > 0.3 则沿用 id
        used_prev = set()
        for nd in new_dets:
            best_iou = 0.0
            best_prev = None
            nx1, ny1, nx2, ny2 = nd["bbox"]
            nw = max(0.001, nx2 - nx1)
            nh = max(0.001, ny2 - ny1)
            for i, pd in enumerate(prev_detections):
                if i in used_prev:
                    continue
                if pd.get("name") != nd["name"]:
                    continue
                px1, py1, px2, py2 = pd["bbox"]
                ix1 = max(nx1, px1)
                iy1 = max(ny1, py1)
                ix2 = min(nx2, px2)
                iy2 = min(ny2, py2)
                if ix1 >= ix2 or iy1 >= iy2:
                    continue
                inter = (ix2 - ix1) * (iy2 - iy1)
                pw = max(0.001, px2 - px1)
                ph = max(0.001, py2 - py1)
                union = nw * nh + pw * ph - inter
                iou = inter / union if union > 0 else 0
                if iou > best_iou and iou > 0.3:
                    best_iou = iou
                    best_prev = i
            if best_prev is not None:
                nd["id"] = prev_detections[best_prev]["id"]
                used_prev.add(best_prev)

        return new_dets
