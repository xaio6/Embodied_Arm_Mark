# -*- coding: utf-8 -*-
"""
YOLO ONNX 推理封装（GPU优先，支持隔离进程与明确的CPU回退状态）

提供:
- YOLOOnnxDetector: 加载 ONNX、预处理、前向、NMS 后处理

输出格式:
[
    { 'cls': int, 'score': float, 'bbox_xyxy': (x1,y1,x2,y2), 'center': (cx,cy) }
]
"""
from typing import List, Tuple, Dict, Any, Optional
import os
import ast
import json
import cv2
import numpy as np

from .yolo_onnx_runtime import import_onnxruntime, create_yolo_session


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> List[int]:
    if boxes.size == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


class YOLOOnnxDetector:
    def __init__(
        self,
        onnx_path: str,
        providers: Optional[Tuple[str, ...]] = None,
    ):
        ort, ort_import_error = import_onnxruntime()
        if ort is None:
            detail = repr(ort_import_error) if ort_import_error else "unknown import error"
            raise RuntimeError(
                "onnxruntime 未安装或原生库加载失败，请在 requirements 中启用 onnxruntime。"
                f" 详情: {detail}"
            )
        
        if not os.path.isabs(onnx_path):
            # 相对路径转换为绝对路径（兼容处理）
            root = os.environ.get('HORIZON_DATA_DIR') or os.getcwd()
            onnx_path = os.path.join(root, onnx_path)
        
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")

        def probe(session):
            info = session.get_inputs()[0]
            defaults = (1, 3, 640, 640)
            shape = [value if isinstance(value, int) and value > 0 else defaults[index]
                     for index, value in enumerate(info.shape)]
            dtypes = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                      "tensor(uint8)": np.uint8, "tensor(int8)": np.int8}
            if info.type not in dtypes:
                raise ValueError(f"不支持的模型输入类型: {info.type}")
            session.run(None, {info.name: np.zeros(shape, dtype=dtypes[info.type])})

        requested = os.environ.get("HORIZON_ORT_PROVIDER", "").strip()
        if not requested:
            requested = providers[0] if providers else "auto"
        self.session, self.runtime_info = create_yolo_session(ort, onnx_path, requested, probe)

        self.input_name = self.session.get_inputs()[0].name
        self.input_info = self.session.get_inputs()[0]
        in_shape = self.input_info.shape
        # (N, 3, H, W)
        self.in_h = int(in_shape[2]) if isinstance(in_shape[2], int) else 640
        self.in_w = int(in_shape[3]) if isinstance(in_shape[3], int) else 640

        metadata = self.session.get_modelmeta().custom_metadata_map or {}
        self.task = str(metadata.get("task") or "detect").strip().lower()
        self.class_names = self._parse_names(metadata.get("names"))
        self.num_classes = len(self.class_names) or None
        self.output_adapter = self._identify_output_adapter()
        if self.task and self.task not in {"detect", "detection"}:
            raise ValueError(f"模型任务为 {self.task}，不适用于中心点跟随")

    @staticmethod
    def _parse_names(raw):
        if raw is None:
            return []
        value = raw
        if isinstance(raw, str):
            for parser in (json.loads, ast.literal_eval):
                try:
                    value = parser(raw)
                    break
                except Exception:
                    continue
        if isinstance(value, dict):
            pairs = []
            for key, label in value.items():
                try:
                    pairs.append((int(key), str(label)))
                except (TypeError, ValueError):
                    continue
            return [label for _, label in sorted(pairs)]
        if isinstance(value, (list, tuple)):
            return [str(label) for label in value]
        return []

    def _identify_output_adapter(self):
        outputs = self.session.get_outputs()
        if not outputs:
            raise ValueError("模型没有输出")
        shape = list(outputs[0].shape or [])
        dimensions = [value for value in shape if isinstance(value, int) and value > 0]
        if 6 in dimensions and dimensions[-1:] == [6]:
            return "end_to_end_xyxy"
        features = None
        if len(shape) >= 2:
            candidates = [value for value in shape[-2:] if isinstance(value, int)]
            features = min(candidates) if candidates else None
        if self.num_classes:
            if features == self.num_classes + 5:
                return "raw_objectness"
            if features == self.num_classes + 4:
                return "raw_class_scores"
        if features == 6:
            return "end_to_end_xyxy"
        if features and features >= 6:
            return "raw_dynamic"
        return "runtime_shape"

    def describe(self):
        return {
            "task": self.task or "detect",
            "class_names": list(self.class_names),
            "class_count": len(self.class_names),
            "input_name": self.input_name,
            "input_shape": list(self.input_info.shape),
            "input_type": str(self.input_info.type),
            "output_shapes": [list(output.shape) for output in self.session.get_outputs()],
            "output_adapter": self.output_adapter,
            "providers": list(self.session.get_providers()),
            **self.runtime_info,
        }

    def _preprocess(self, bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
        h0, w0 = bgr.shape[:2]
        r = min(self.in_w / w0, self.in_h / h0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        pad_w, pad_h = self.in_w - nw, self.in_h - nh
        top, bottom = pad_h // 2, pad_h - pad_h // 2
        left, right = pad_w // 2, pad_w - pad_w // 2
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
        input_type = str(self.input_info.type)
        if "float16" in input_type:
            img = img.astype(np.float16) / np.float16(255.0)
        elif "float" in input_type:
            img = img.astype(np.float32) / 255.0
        elif "uint8" in input_type:
            img = img.astype(np.uint8)
        elif "int8" in input_type:
            img = (img.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)
        else:
            raise ValueError(f"不支持的模型输入类型: {input_type}")
        img = np.expand_dims(img, 0)
        return img, (r, left, top, w0, h0)

    def _postprocess(self, outputs: List[np.ndarray], meta: Tuple[float, float, float, float], conf_thres: float, iou_thres: float) -> List[Dict[str, Any]]:
        # 兼容常见导出格式: (1, N, 85) 或 (1, 84, N) 等
        out = outputs[0]
        if out.ndim == 3:
            out = out[0]
        class_count = int(self.num_classes or 0)
        feature_sizes = {6, 84, 85}
        if class_count:
            feature_sizes.update({class_count + 4, class_count + 5})
        rows_are_features = out.shape[0] in feature_sizes and out.shape[1] not in feature_sizes
        columns_are_features = out.shape[1] in feature_sizes
        if rows_are_features or (
            not columns_are_features and out.shape[0] < out.shape[1] and out.shape[0] <= 512
        ):
            out = out.T
        
        feature_count = int(out.shape[1])
        if feature_count == 6 or self.output_adapter == "end_to_end_xyxy":
            xywh = None
            xyxy = out[:, :4]
            scores = out[:, 4]
            cls_ids = out[:, 5].astype(int)
        elif class_count and feature_count == class_count + 5:
            cls_scores = out[:, 5:5 + class_count]
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores.max(axis=1) * out[:, 4]
            xywh = out[:, :4]
        elif class_count and feature_count == class_count + 4:
            cls_scores = out[:, 4:4 + class_count]
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores.max(axis=1)
            xywh = out[:, :4]
        elif out.shape[1] == 85:
            # 标准格式: (N, 85) => x,y,w,h,conf,cls0,cls1,...,cls79
            cls_scores = out[:, 5:]
            cls_ids = cls_scores.argmax(axis=1)
            cls_conf = cls_scores.max(axis=1)
            obj_conf = out[:, 4]
            scores = cls_conf * obj_conf
            xywh = out[:, :4]
        elif out.shape[1] == 84:
            # YOLOv8格式: (N, 84) => x,y,w,h,cls0,cls1,...,cls79 (没有单独的置信度)
            cls_scores = out[:, 4:]  # 从第4列开始是80个类别分数
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores.max(axis=1)  # 直接使用最高类别分数作为置信度
            xywh = out[:, :4]
        else:
            # 未提供标签时按动态类别原始检测头处理，不再假定固定 COCO80。
            cls_scores = out[:, 4:]
            if cls_scores.shape[1] < 1:
                raise ValueError(f"不支持的检测输出形状: {tuple(out.shape)}")
            cls_ids = cls_scores.argmax(axis=1)
            scores = cls_scores.max(axis=1)
            xywh = out[:, :4]

        keep_mask = scores >= conf_thres
        if keep_mask.sum() == 0:
            return []
        scores = scores[keep_mask]
        if xywh is not None:
            xywh = xywh[keep_mask]
            # xywh -> xyxy (in letterbox space)
            x, y, w, h = xywh[:, 0], xywh[:, 1], xywh[:, 2], xywh[:, 3]
            x1 = x - w / 2
            y1 = y - h / 2
            x2 = x + w / 2
            y2 = y + h / 2
            xyxy = np.stack([x1, y1, x2, y2], axis=1)
        else:
            xyxy = xyxy[keep_mask]
        cls_ids = cls_ids[keep_mask]

        # NMS
        keep = _nms(xyxy, scores, iou_thres)
        if not keep:
            return []
        xyxy = xyxy[keep]
        scores = scores[keep]
        cls_ids = cls_ids[keep]

        # 去 letterbox 映射回原图
        r, left, top, w0, h0 = meta
        results: List[Dict[str, Any]] = []
        for (x1, y1, x2, y2), sc, cid in zip(xyxy, scores, cls_ids):
            x1 = max(0.0, min(float((x1 - left) / r), w0 - 1))
            y1 = max(0.0, min(float((y1 - top) / r), h0 - 1))
            x2 = max(0.0, min(float((x2 - left) / r), w0 - 1))
            y2 = max(0.0, min(float((y2 - top) / r), h0 - 1))
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            results.append({
                'cls': int(cid),
                'score': float(sc),
                'bbox_xyxy': (float(x1), float(y1), float(x2), float(y2)),
                'center': (float(cx), float(cy)),
            })
        return results

    def infer(self, bgr: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.45) -> List[Dict[str, Any]]:
        img, meta = self._preprocess(bgr)
        outs = self.session.run(None, {self.input_name: img})
        return self._postprocess(outs, meta, conf_thres, iou_thres)


