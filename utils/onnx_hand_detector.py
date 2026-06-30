"""
ONNXHandDetector — 与 HandDetector.detect() 接口完全兼容的 ONNX 版本

优势：
- 只依赖 onnxruntime + opencv，无需 ultralytics / PyTorch
- 速度：CPU 上约 60-80 ms/帧（640×640），比 PyTorch 快 ~30%
- 打包体积：省去 ultralytics (~40 MB) 和相关依赖

ONNX 文件生成方式：
    python -c "from ultralytics import YOLO; YOLO('weights/detector.pt').export(format='onnx', imgsz=640, opset=17)"

模型输出格式 [1, 69, 8400]：
    [:, 0:4,  :] — bbox (cx, cy, w, h)，归一化到 [0,1]（相对 640×640 输入）
    [:, 4:6,  :] — 类别置信度 [left_hand, right_hand]
    [:, 6:69, :] — 21 个关键点 × 3 (x, y, visibility)，此处不使用
"""

import cv2
import numpy as np


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def _letterbox(img, target=640):
    """等比例缩放 + 灰边填充至 target×target，返回 (padded, scale, (dw, dh))"""
    h, w = img.shape[:2]
    scale = min(target / h, target / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)

    padded = np.full((target, target, 3), 114, dtype=np.uint8)
    dw = (target - nw) // 2
    dh = (target - nh) // 2
    padded[dh:dh + nh, dw:dw + nw] = resized
    return padded, scale, (dw, dh)


def _preprocess(frame, target=640):
    """BGR frame → (1, 3, 640, 640) float32 [0,1]，返回 (tensor, scale, pad)"""
    padded, scale, pad = _letterbox(frame, target)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = tensor.transpose(2, 0, 1)[np.newaxis, :]  # (1,3,H,W)
    return tensor, scale, pad


def _nms_numpy(boxes_xyxy, scores, iou_thresh):
    """纯 numpy NMS，返回保留的索引列表"""
    if len(boxes_xyxy) == 0:
        return []
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        inter_x1 = np.maximum(x1[i], x1[order[1:]])
        inter_y1 = np.maximum(y1[i], y1[order[1:]])
        inter_x2 = np.minimum(x2[i], x2[order[1:]])
        inter_y2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def _postprocess(raw, orig_shape, scale, pad, conf_thresh=0.5, iou_thresh=0.45,
                 return_keypoints=False):
    """
    解码 YOLO ONNX 输出 → [(x1,y1,x2,y2,conf,is_right), ...]（图像坐标）

    raw:        ndarray (1, 69, 8400)
    orig_shape: (h, w) 原始帧尺寸
    return_keypoints: 若 True，每项额外包含 keypoints_2d(21,2) 和 keypoints_conf(21,)
    """
    preds = raw[0].T                  # (8400, 69)
    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    cls_scores = preds[:, 4:6]        # (8400, 2)  left / right
    conf = cls_scores.max(axis=1)
    is_right = (cls_scores.argmax(axis=1) == 1).astype(np.float32)

    # 关键点原始数据：21 × (x, y, visibility)
    kpt_raw = preds[:, 6:69].reshape(-1, 21, 3) if return_keypoints else None

    mask = conf > conf_thresh
    if not mask.any():
        return []

    cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
    conf, is_right = conf[mask], is_right[mask]
    if kpt_raw is not None:
        kpt_raw = kpt_raw[mask]

    # cxcywh → xyxy（640 坐标系）
    x1 = cx - bw / 2
    y1 = cy - bh / 2
    x2 = cx + bw / 2
    y2 = cy + bh / 2
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    keep = _nms_numpy(boxes, conf, iou_thresh)
    orig_h, orig_w = orig_shape

    results = []
    for i in keep:
        # 还原到原始图像坐标
        rx1 = int((boxes[i, 0] - pad[0]) / scale)
        ry1 = int((boxes[i, 1] - pad[1]) / scale)
        rx2 = int((boxes[i, 2] - pad[0]) / scale)
        ry2 = int((boxes[i, 3] - pad[1]) / scale)
        rx1 = max(0, min(rx1, orig_w - 1))
        ry1 = max(0, min(ry1, orig_h - 1))
        rx2 = max(0, min(rx2, orig_w - 1))
        ry2 = max(0, min(ry2, orig_h - 1))

        item = (rx1, ry1, rx2, ry2, float(conf[i]), float(is_right[i]))

        if return_keypoints and kpt_raw is not None:
            kp = kpt_raw[i]  # (21, 3) — x, y, visibility（640 坐标系）
            kp_xy = np.zeros((21, 2), dtype=np.float32)
            kp_xy[:, 0] = (kp[:, 0] - pad[0]) / scale
            kp_xy[:, 1] = (kp[:, 1] - pad[1]) / scale
            kp_xy[:, 0] = np.clip(kp_xy[:, 0], 0, orig_w - 1)
            kp_xy[:, 1] = np.clip(kp_xy[:, 1], 0, orig_h - 1)
            kp_conf = kp[:, 2].astype(np.float32)
            item = (*item, kp_xy, kp_conf)

        results.append(item)

    return results


# ──────────────────────────────────────────────
# 主类
# ──────────────────────────────────────────────

def _get_best_providers():
    """自动选择最优 ONNX Runtime 执行提供者（跨平台）。"""
    try:
        from config import get_onnx_providers
        return get_onnx_providers()
    except ImportError:
        # 独立使用时 fallback
        import onnxruntime as ort
        return ort.get_available_providers()


class ONNXHandDetector:
    """基于 ONNX Runtime 的手部检测器，接口与 HandDetector 兼容。

    新增：
        detect_all(frame)  → 返回所有框，每项 (x1,y1,x2,y2,conf,is_right)
        detect(frame)      → 返回置信度最高的单框 (x1,y1,x2,y2,conf)，与原接口兼容
    """

    def __init__(self, model_path: str, confidence: float = 0.5, padding: int = 20):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("onnxruntime 未安装，请运行: pip install onnxruntime")

        import os
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX 检测模型不存在: {model_path}")

        providers = _get_best_providers()
        # EP 初始化失败时自动回退到 CPU
        try:
            self._sess = ort.InferenceSession(model_path, providers=providers)
        except Exception as e:
            print(f"[ONNX检测器] EP {providers} 初始化失败: {e}")
            print(f"[ONNX检测器] 回退到 CPU")
            self._sess = ort.InferenceSession(
                model_path, providers=['CPUExecutionProvider']
            )

        # Warmup：用随机数据跑一次推理，验证当前 EP 能否正常工作
        import time as _time
        active_ep = self._sess.get_providers()[0]
        if active_ep != 'CPUExecutionProvider':
            import numpy as _np
            _dummy = _np.random.randn(1, 3, 640, 640).astype(_np.float32)
            try:
                _t0 = _time.time()
                self._sess.run(None, {self._sess.get_inputs()[0].name: _dummy})
                _warmup_ms = (_time.time() - _t0) * 1000
                print(f"[ONNX检测器] {active_ep} warmup 成功 ({_warmup_ms:.0f}ms)")
            except Exception as e:
                print(f"[ONNX检测器] {active_ep} warmup 推理失败: {e}")
                print(f"[ONNX检测器] 回退到 CPU")
                self._sess = ort.InferenceSession(
                    model_path, providers=['CPUExecutionProvider']
                )
                active_ep = 'CPUExecutionProvider'

        self._input_name = self._sess.get_inputs()[0].name
        self.confidence = confidence
        self.padding = padding
        self._input_size = 640
        print(f"[ONNX检测器] 模型加载成功: {model_path}  EP={active_ep}")

    @property
    def has_model(self):
        return True

    def detect_all(self, frame):
        """检测所有手，返回 [(x1,y1,x2,y2,conf,is_right), ...]"""
        tensor, scale, pad = _preprocess(frame, self._input_size)
        raw = self._sess.run(None, {self._input_name: tensor})[0]
        return _postprocess(raw, frame.shape[:2], scale, pad,
                            conf_thresh=self.confidence)

    def detect(self, frame):
        """返回置信度最高的手框 (x1,y1,x2,y2,conf)，未检测到返回 None。

        与原 HandDetector.detect() 接口完全兼容。
        """
        results = self.detect_all(frame)
        if not results:
            return None
        # 取置信度最高的
        best = max(results, key=lambda r: r[4])
        return best[:5]   # (x1, y1, x2, y2, conf)

    def detect_with_keypoints(self, frame):
        """返回置信度最高的手的 bbox + 21 关键点，未检测到返回 None。

        返回 dict:
            keypoints_2d:  (21, 2) float32，原始图像坐标
            keypoints_conf: (21,) float32，每个关键点的可见性/置信度
            bbox:          (4,) float32 [x1, y1, x2, y2]
            is_right:      bool
            detection_conf: float
        """
        tensor, scale, pad = _preprocess(frame, self._input_size)
        raw = self._sess.run(None, {self._input_name: tensor})[0]
        results = _postprocess(raw, frame.shape[:2], scale, pad,
                               conf_thresh=self.confidence,
                               return_keypoints=True)
        if not results:
            return None
        best = max(results, key=lambda r: r[4])
        # best = (x1, y1, x2, y2, conf, is_right, kp_xy, kp_conf)
        return {
            'keypoints_2d':   best[6],
            'keypoints_conf': best[7],
            'bbox':           np.array([best[0], best[1], best[2], best[3]], dtype=np.float32),
            'is_right':       bool(best[5] > 0.5),
            'detection_conf': float(best[4]),
        }

    def crop_hand(self, frame, bbox, padding=None):
        """与 HandDetector.crop_hand() 兼容"""
        if bbox is None:
            return None
        if padding is None:
            padding = self.padding
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        crop = frame[y1:y2, x1:x2]
        return crop.copy() if crop.size > 0 else None

    def draw_detection(self, frame, bbox, label="", color=(0, 255, 0)):
        """与 HandDetector.draw_detection() 兼容"""
        if bbox is None:
            return frame
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        conf = float(bbox[4]) if len(bbox) > 4 else 0.0
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = (f"{label} {conf:.0%}" if label else f"Hand {conf:.0%}") if conf > 0 else (label or "Hand")
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        return frame
