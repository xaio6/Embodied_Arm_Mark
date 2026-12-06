 # -*- coding: utf-8 -*-
"""
基于检测+跟踪的单目标视觉跟随器：
- 初始/重置：使用检测器选择得分最高的目标
- 跟踪：使用 OpenCV CSRT 跟踪器在相机帧间更新目标框
- 丢失外推：按最近速度外推有限帧（如 10 帧）

接口：
    follower = SingleObjectFollower(detector)
    ok, center = follower.update(frame)  # 返回是否可靠与像素中心
"""
from typing import Optional, Tuple
import cv2
import numpy as np


class SingleObjectFollower:
    def __init__(
        self,
        detector,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        target_class: str = None,
        allowed_class_ids=None,
    ):
        self.detector = detector
        self.tracker = None  # type: ignore
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.target_class = target_class  # 目标类别名称，如 "bottle(瓶子)"
        self.target_class_id = self._get_class_id(target_class)  # 对应的类别ID
        self.allowed_class_ids = {
            int(value) for value in (allowed_class_ids or [])
        }
        self.lost_frames = 0
        self.max_lost = 20  # 增加最大丢失帧数以提高稳定性
        self.prev_center: Optional[Tuple[float, float]] = None
        self.velocity: Tuple[float, float] = (0.0, 0.0)
        self.last_bbox_xyxy: Optional[Tuple[float, float, float, float]] = None
        self.is_predicting: bool = False
        self.template = None  # 模板匹配用的模板图像
        self.last_detections = []  # 保存最后一次的所有检测结果
        self.detection_summary = ""  # 检测结果摘要
        self.current_target_bbox = None  # 当前目标的边界框
        
        # 预测性跟踪参数 - 简化版本
        self.position_history = []  # 位置历史，用于速度计算和预测
        self.max_history_length = 3  # 减少到3个位置，降低计算量
        self.prediction_enabled = False  # 暂时禁用预测，避免性能问题
        self.smoothing_factor = 0.5  # 减少平滑系数，提高响应性
        
        # 性能监控
        self.update_count = 0
        self.last_performance_log = 0
        
    def _get_class_id(self, class_name: str) -> Optional[int]:
        """根据类别名称获取类别ID"""
        if not class_name:
            return None
        detector_labels = [
            str(label) for label in getattr(self.detector, "class_names", []) or []
        ]
        normalized = str(class_name).strip()
        for index, label in enumerate(detector_labels):
            if normalized.casefold() == label.casefold():
                return index
        if normalized.isdigit() and 0 <= int(normalized) < len(detector_labels):
            return int(normalized)
        
        return None
    
    def update_detection_summary(self, frame):
        """更新检测摘要（不影响跟踪，仅用于显示）"""
        try:
            detections = self.detector.infer(frame, self.conf_thres, self.iou_thres)
            if self.allowed_class_ids:
                detections = [
                    det for det in detections
                    if int(det.get("cls", -1)) in self.allowed_class_ids
                ]
            self.last_detections = detections
            
            if not detections:
                self.detection_summary = "未检测到任何物体"
                return
            
            class_names = {
                index: str(label)
                for index, label in enumerate(
                    getattr(self.detector, "class_names", []) or []
                )
            }
            
            # 统计各类别数量
            class_counts = {}
            for det in detections:
                cls_name = class_names.get(det['cls'], f"class_{det['cls']}")
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
            
            # 生成检测摘要
            summary_parts = []
            for cls_name, count in class_counts.items():
                summary_parts.append(f"{cls_name}×{count}")
            self.detection_summary = " | ".join(summary_parts)
            
        except Exception as e:
            self.detection_summary = f"检测失败: {e}"

    def _init_tracker(self, frame, bbox_xyxy):
        x1, y1, x2, y2 = bbox_xyxy
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)
        
        try:
            # 🔥 优先使用CSRT跟踪器
            self.tracker = cv2.TrackerCSRT_create()
            # 🔥 确保bbox参数为整数
            bbox_tuple = (int(x1), int(y1), int(w), int(h))
            self.tracker.init(frame, bbox_tuple)
        except Exception as e:
            # 🔥 CSRT失败时使用模板匹配作为后备
            self.tracker = "template_matching"
            
            # 🔥 安全的模板提取
            try:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                frame_h, frame_w = frame.shape[:2]
                
                # 确保坐标在有效范围内
                x1 = max(0, min(x1, frame_w - 10))
                y1 = max(0, min(y1, frame_h - 10))
                x2 = max(x1 + 10, min(x2, frame_w))
                y2 = max(y1 + 10, min(y2, frame_h))
                
                self.template = frame[y1:y2, x1:x2].copy()
                
                if self.template.size == 0 or self.template.shape[0] < 5 or self.template.shape[1] < 5:
                    # 使用默认模板区域
                    center_x, center_y = frame_w // 2, frame_h // 2
                    self.template = frame[center_y-25:center_y+25, center_x-25:center_x+25].copy()
                
            except Exception as template_e:
                raise template_e
        
        self.last_bbox_xyxy = (float(x1), float(y1), float(x2), float(y2))
        self.is_predicting = False

    def _detect_and_init(self, frame) -> Optional[Tuple[float, float]]:
        detections = self.detector.infer(frame, self.conf_thres, self.iou_thres)
        if self.allowed_class_ids:
            detections = [
                det for det in detections
                if int(det.get("cls", -1)) in self.allowed_class_ids
            ]
        
        # 保存所有检测结果
        self.last_detections = detections
        
        if not detections:
            self.detection_summary = "未检测到任何物体"
            return None
            
        class_names = {
            index: str(label)
            for index, label in enumerate(
                getattr(self.detector, "class_names", []) or []
            )
        }
        
        # 统计各类别数量
        class_counts = {}
        for det in detections:
            cls_name = class_names.get(det['cls'], f"class_{det['cls']}")
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        
        # 生成检测摘要
        summary_parts = []
        for cls_name, count in class_counts.items():
            summary_parts.append(f"{cls_name}×{count}")
        self.detection_summary = " | ".join(summary_parts)
        
        # 过滤目标类别
        if self.target_class_id is not None:
            target_detections = [det for det in detections if det['cls'] == self.target_class_id]
            
            if not target_detections:
                return None
            detections = target_detections
        
        # 选择得分最高目标
        det = max(detections, key=lambda d: d['score'])
        
        # 保存当前目标的边界框
        self.current_target_bbox = det['bbox_xyxy']
        
        self._init_tracker(frame, det['bbox_xyxy'])
        cx, cy = det['center']
        self.prev_center = (cx, cy)
        self.lost_frames = 0
        self.velocity = (0.0, 0.0)
        self.is_predicting = False
        return self.prev_center

    def update(self, frame) -> Tuple[bool, Tuple[float, float]]:
        # 性能监控
        import time
        start_time = time.time()
        self.update_count += 1
        
        if self.tracker is None:
            c = self._detect_and_init(frame)
            result = (c is not None, c or (0.0, 0.0))
        else:
            result = self._update_tracking(frame)
        
        # 每100次更新打印一次性能统计
        if self.update_count % 100 == 0:
            current_time = time.time()
            if self.last_performance_log > 0:
                fps = 100 / (current_time - self.last_performance_log)
                print(f"🔍 跟踪器性能: {fps:.1f} FPS")
            self.last_performance_log = current_time
        
        return result
    
    def _update_tracking(self, frame) -> Tuple[bool, Tuple[float, float]]:

        # 如果是模板匹配跟踪器
        if self.tracker == "template_matching":
            return self._template_matching_update(frame)
        
        # 标准OpenCV跟踪器
        ok, box = self.tracker.update(frame)
        if ok:
            x, y, w, h = box
            cx = x + w * 0.5
            cy = y + h * 0.5
            
            # 位置平滑处理
            if self.prev_center is not None and self.prediction_enabled:
                # 应用平滑滤波
                smooth_cx = self.prev_center[0] * (1 - self.smoothing_factor) + cx * self.smoothing_factor
                smooth_cy = self.prev_center[1] * (1 - self.smoothing_factor) + cy * self.smoothing_factor
                cx, cy = smooth_cx, smooth_cy
            
            # 更新位置历史
            self._update_position_history((cx, cy))
            
            # 计算速度
            if self.prev_center is not None:
                vx = cx - self.prev_center[0]
                vy = cy - self.prev_center[1]
                self.velocity = (vx, vy)
            
            self.prev_center = (cx, cy)
            self.lost_frames = 0
            self.last_bbox_xyxy = (x, y, x + w, y + h)
            self.current_target_bbox = (x, y, x + w, y + h)  # 更新当前目标边界框
            self.is_predicting = False
            return True, (cx, cy)

        # 跟踪失败：智能外推预测
        self.lost_frames += 1
        if self.prev_center is not None and self.lost_frames <= self.max_lost:
            # 使用改进的预测算法
            predicted_pos = self._predict_next_position()
            if predicted_pos:
                cx, cy = predicted_pos
                self.prev_center = (cx, cy)
                self.is_predicting = True
                return False, (cx, cy)
            else:
                # 回退到简单的线性外推
                cx = self.prev_center[0] + self.velocity[0]
                cy = self.prev_center[1] + self.velocity[1]
                self.prev_center = (cx, cy)
                self.is_predicting = True
                return False, (cx, cy)

        # 外推也到期，尝试重新检测并复位
        self.tracker = None
        c = self._detect_and_init(frame)
        self.is_predicting = False if c is not None else True
        return (c is not None, c or (0.0, 0.0))
    
    def _template_matching_update(self, frame) -> Tuple[bool, Tuple[float, float]]:
        """使用模板匹配进行跟踪"""
        try:
            if not hasattr(self, 'template') or self.template is None:
                return False, (0.0, 0.0)
            
            # 模板匹配
            result = cv2.matchTemplate(frame, self.template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            
            # 如果匹配度足够高
            if max_val > 0.6:
                x, y = max_loc
                h, w = self.template.shape[:2]
                cx = x + w * 0.5
                cy = y + h * 0.5
                
                # 更新状态
                if self.prev_center is not None:
                    vx = cx - self.prev_center[0]
                    vy = cy - self.prev_center[1]
                    self.velocity = (vx, vy)
                self.prev_center = (cx, cy)
                self.lost_frames = 0
                self.last_bbox_xyxy = (x, y, x + w, y + h)
                self.is_predicting = False
                return True, (cx, cy)
            else:
                # 匹配度不够，增加丢失帧数
                self.lost_frames += 1
                if self.lost_frames < self.max_lost and self.prev_center is not None:
                    # 使用速度外推
                    vx, vy = self.velocity
                    pred_x = self.prev_center[0] + vx
                    pred_y = self.prev_center[1] + vy
                    self.is_predicting = True
                    return True, (pred_x, pred_y)
                
                return False, (0.0, 0.0)
                
        except Exception as e:
            return False, (0.0, 0.0)
    
    def _update_position_history(self, position: Tuple[float, float]):
        """更新位置历史"""
        import time
        timestamp = time.time()
        self.position_history.append((position[0], position[1], timestamp))
        
        # 保持历史长度限制
        if len(self.position_history) > self.max_history_length:
            self.position_history.pop(0)
    
    def _predict_next_position(self) -> Optional[Tuple[float, float]]:
        """基于位置历史预测下一个位置 - 简化版本"""
        if len(self.position_history) < 2:
            return None
        
        try:
            # 简单的两点预测，避免复杂计算
            pos1 = self.position_history[-2]
            pos2 = self.position_history[-1]
            dt = pos2[2] - pos1[2]
            
            if dt > 0 and dt < 1.0:  # 确保时间差合理
                vx = (pos2[0] - pos1[0]) / dt
                vy = (pos2[1] - pos1[1]) / dt
                
                # 限制预测速度，避免异常值
                max_velocity = 500  # 像素/秒
                vx = max(-max_velocity, min(max_velocity, vx))
                vy = max(-max_velocity, min(max_velocity, vy))
                
                # 预测下一个位置（假设下一帧间隔约33ms）
                pred_x = pos2[0] + vx * 0.033
                pred_y = pos2[1] + vy * 0.033
                
                return (pred_x, pred_y)
                
        except Exception as e:
            pass
        
        return None


