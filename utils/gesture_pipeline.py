"""
==================================================
手势识别流水线 (ONNX)
==================================================
使用 ONNX 手部检测模型输出 21 个 2D 手部关键点，
经 MLP 分类器识别手势（0-9 + 功能手势）。

架构：
    摄像头画面
      → 手部检测器 (ONNX) 检测手部 + 提取 21 个 2D 关键点
      → 归一化 42 维特征向量
      → MLP 分类器 (ONNX) → 手势类别
"""
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import *


# ── 数据结构 ──────────────────────────────────────────────────────

class PipelineResult:
    """一帧处理结果的数据类"""

    def __init__(self):
        # 检测
        self.detected = False
        self.bbox = None            # [x1, y1, x2, y2]
        self.keypoints_2d = None    # (21, 2) 关键点像素坐标
        self.is_right = None        # 是否右手

        # 关键点分类结果
        self.kp_digit = -1
        self.kp_conf = 0.0
        self.kp_digit_only = -1     # 答题专用：屏蔽功能手势，只在 0-9 中取最优
        self.kp_conf_digit_only = 0.0
        self.kp_probs_digit = None  # np.ndarray (10,) — 0-9 各类 softmax 概率

        # 最终结果
        self.final_digit = -1
        self.final_conf = 0.0

    def compute_final(self, mode=None):
        """计算最终结果"""
        self.final_digit = self.kp_digit
        self.final_conf = self.kp_conf


# ── 2D 关键点归一化 ──────────────────────────────────────────────

def normalize_keypoints_2d(keypoints_2d: np.ndarray) -> np.ndarray:
    """手腕原点 + 手腕→中指MCP 距离归一 → 42 维"""
    kps = keypoints_2d.copy().astype(np.float32)
    wrist = kps[0].copy()
    kps = kps - wrist
    scale = np.linalg.norm(kps[9])
    if scale < 1e-6:
        scale = 1.0
    kps = kps / scale
    return kps.flatten()  # (42,)


# ── 流水线 ────────────────────────────────────────────────────────

class GesturePipeline:
    """手势识别流水线

    ONNX 检测手部 + 21 关键点 → MLP (42 维) 分类手势

    用法：
        pipeline = GesturePipeline()
        result = pipeline.process_frame(frame)
        print(result.final_digit, result.final_conf)
    """

    def __init__(self, device=None, **kwargs):
        if device is None:
            device = get_device()
        self.device = device

        print(f"[流水线] 设备={device}, 推理后端=ONNX")

        # ---- 手部检测模型（检测 + 关键点）----
        _onnx_det_path = os.path.join(WEIGHTS_DIR, "detector.onnx")
        try:
            from utils.onnx_hand_detector import ONNXHandDetector as _ONNXDet
        except ImportError:
            _ONNXDet = None

        if _ONNXDet is not None and os.path.exists(_onnx_det_path):
            self._onnx_det = _ONNXDet(model_path=_onnx_det_path, confidence=DETECTION_CONFIDENCE)
            print(f"[流水线] 手部检测器 ✓ ONNX 已加载")
        else:
            raise FileNotFoundError(
                f"ONNX 检测模型不存在: {_onnx_det_path}\n"
                f"  请将 detector.onnx 放入 {WEIGHTS_DIR}/ 目录"
            )

        # ---- MLP 分类器 ----
        self.kp_classifier = None
        mlp_onnx = os.path.join(WEIGHTS_DIR, "gesture_mlp.onnx")

        try:
            from utils.onnx_classifier import ONNXMLPClassifier as _ONNXClf
        except ImportError:
            _ONNXClf = None

        if _ONNXClf is not None and os.path.exists(mlp_onnx):
            self.kp_classifier = _ONNXClf(mlp_onnx)
            print(f"[流水线] 分类器 ✓ ONNX (42维)")
        else:
            print(f"[流水线] 分类器 ✗ 未找到模型")
            print(f"  请先运行: python generate_keypoints.py && python train_model.py")

        print(f"[流水线] 初始化完成！")

    def process_frame(self, frame):
        """处理一帧画面，返回 PipelineResult"""
        result = PipelineResult()

        kp_data = self._onnx_det.detect_with_keypoints(frame)
        if kp_data is None:
            return result

        result.detected = True
        result.bbox = kp_data['bbox']
        result.keypoints_2d = kp_data['keypoints_2d']
        result.is_right = kp_data.get('is_right', True)

        # 关键点分类
        if self.kp_classifier is not None:
            norm_kps = normalize_keypoints_2d(kp_data['keypoints_2d'])

            pred = self.kp_classifier.predict(norm_kps)
            result.kp_digit = pred[0]
            result.kp_conf = pred[1]

            if hasattr(self.kp_classifier, 'predict_digit_only'):
                pred_d = self.kp_classifier.predict_digit_only(norm_kps)
                result.kp_digit_only = pred_d[0]
                result.kp_conf_digit_only = pred_d[1]
            else:
                if 0 <= result.kp_digit <= 9:
                    result.kp_digit_only = result.kp_digit
                    result.kp_conf_digit_only = result.kp_conf
                else:
                    result.kp_digit_only = -1
                    result.kp_conf_digit_only = 0.0

            if hasattr(self.kp_classifier, 'predict_digit_probs'):
                result.kp_probs_digit = self.kp_classifier.predict_digit_probs(norm_kps)

        result.compute_final()
        return result

    def draw_result(self, frame, result, show_keypoints=True):
        """在画面上绘制骨架和检测框"""
        if not result.detected:
            return frame

        if show_keypoints and result.keypoints_2d is not None:
            self._draw_skeleton(frame, result.keypoints_2d)

        if result.bbox is not None:
            hand_label = "Right" if result.is_right else "Left"
            self._draw_bbox(frame, result.bbox, label=hand_label)

        return frame

    # ---- 检测框绘制（内联） ----
    @staticmethod
    def _draw_bbox(frame, bbox, label="", color=(0, 255, 0)):
        """在画面上画出检测框"""
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        conf = float(bbox[4]) if len(bbox) > 4 else 0.0
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if label:
            text = f"{label} {conf:.0%}" if conf > 0 else label
        else:
            text = f"Hand {conf:.0%}" if conf > 0 else "Hand"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    # ---- 骨架绘制 ----
    CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
    ]

    FINGER_COLORS = [
        (0, 200, 220),  # 拇指
        (0, 200, 0),    # 食指
        (200, 200, 0),  # 中指
        (220, 0, 220),  # 无名
        (0, 140, 255),  # 小指
    ]

    _TIP_COLORS = {4: (0,200,220), 8: (0,200,0), 12: (200,200,0),
                   16: (220,0,220), 20: (0,140,255)}

    @classmethod
    def _draw_skeleton(cls, frame, keypoints_2d):
        kps = keypoints_2d.astype(int)
        h, w = frame.shape[:2]

        finger_map = {
            **{k: 0 for k in [1, 2, 3, 4]},
            **{k: 1 for k in [5, 6, 7, 8]},
            **{k: 2 for k in [9, 10, 11, 12]},
            **{k: 3 for k in [13, 14, 15, 16]},
            **{k: 4 for k in [17, 18, 19, 20]},
        }
        palm_conn = {(5,9), (9,13), (13,17)}

        for (a, b) in cls.CONNECTIONS:
            pt1 = tuple(kps[a])
            pt2 = tuple(kps[b])
            if (0 <= pt1[0] < w and 0 <= pt1[1] < h and
                    0 <= pt2[0] < w and 0 <= pt2[1] < h):
                if (a, b) in palm_conn or (b, a) in palm_conn:
                    color = (160, 160, 160)
                else:
                    fi = finger_map.get(b, finger_map.get(a, -1))
                    color = cls.FINGER_COLORS[fi] if fi >= 0 else (200, 200, 200)
                cv2.line(frame, pt1, pt2, color, 2, cv2.LINE_AA)

        for idx, (x, y) in enumerate(kps):
            if not (0 <= x < w and 0 <= y < h):
                continue
            if idx in cls._TIP_COLORS:
                cv2.circle(frame, (x, y), 5, cls._TIP_COLORS[idx], -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)
            elif idx == 0:
                cv2.circle(frame, (x, y), 5, (255, 60, 60), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (x, y), 3, (220, 220, 220), -1, cv2.LINE_AA)
                cv2.circle(frame, (x, y), 3, (80, 80, 80), 1, cv2.LINE_AA)

    def set_mode(self, new_mode):
        """兼容接口"""
        pass
