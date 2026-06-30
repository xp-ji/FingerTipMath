"""
ONNXMLPClassifier — 与 MLPClassifier 接口完全兼容的 ONNX 版本

优势：
- 只依赖 onnxruntime（纯 C++，~15 MB pip 包，无需 PyTorch）
- 推理速度相当甚至更快
- 打包体积大幅减小

用法（直接替换 MLPClassifier）：
    from utils.onnx_classifier import ONNXMLPClassifier
    clf = ONNXMLPClassifier("weights/gesture_mlp.onnx")
    digit, conf = clf.predict(keypoints)

生成 ONNX 文件：
    运行 train_model.py 训练后，再单独运行导出脚本即可。
"""

import os
import numpy as np


class ONNXMLPClassifier:
    """基于 ONNX Runtime 的手势分类器，接口与 MLPClassifier 完全兼容。"""

    def __init__(self, model_path: str):
        """
        参数：
            model_path: gesture_mlp.onnx 的路径
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime 未安装，请运行: pip install onnxruntime"
            )

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ONNX 模型文件不存在: {model_path}")

        # 自动选择最优执行提供者（跨平台：CoreML / CUDA / DirectML / CPU）
        try:
            from config import get_onnx_providers
            providers = get_onnx_providers()
        except ImportError:
            providers = ort.get_available_providers()

        # EP 初始化失败时自动回退到 CPU
        try:
            self._sess = ort.InferenceSession(
                model_path, providers=providers,
            )
        except Exception as e:
            print(f"[ONNX分类器] EP {providers} 初始化失败: {e}")
            print(f"[ONNX分类器] 回退到 CPU")
            self._sess = ort.InferenceSession(
                model_path, providers=['CPUExecutionProvider'],
            )

        # Warmup：用随机数据跑一次推理，验证当前 EP 能否正常工作
        import time as _time
        active_ep = self._sess.get_providers()[0]
        if active_ep != 'CPUExecutionProvider':
            _inp = self._sess.get_inputs()[0]
            _shape = [d if isinstance(d, int) else 1 for d in _inp.shape]
            _dummy = np.random.randn(*_shape).astype(np.float32)
            try:
                _t0 = _time.time()
                self._sess.run(None, {_inp.name: _dummy})
                _warmup_ms = (_time.time() - _t0) * 1000
                print(f"[ONNX分类器] {active_ep} warmup 成功 ({_warmup_ms:.0f}ms)")
            except Exception as e:
                print(f"[ONNX分类器] {active_ep} warmup 推理失败: {e}")
                print(f"[ONNX分类器] 回退到 CPU")
                self._sess = ort.InferenceSession(
                    model_path, providers=['CPUExecutionProvider'],
                )
                active_ep = 'CPUExecutionProvider'

        self._input_name  = self._sess.get_inputs()[0].name
        self._output_name = self._sess.get_outputs()[0].name
        self._input_dim   = self._sess.get_inputs()[0].shape[1]  # 63
        print(f"[ONNX分类器] 模型加载成功: {model_path}  "
              f"(input_dim={self._input_dim}, EP={active_ep})")

    # ── 内部推理 ──────────────────────────────────────────────────────
    def _run(self, keypoints_normalized) -> np.ndarray:
        """返回原始 logits，shape=(13,)"""
        if keypoints_normalized is None:
            return None
        kps = (keypoints_normalized.flatten()
               if keypoints_normalized.ndim == 2
               else keypoints_normalized)
        x = kps.astype(np.float32)[np.newaxis, :]   # (1, 63)
        logits = self._sess.run(
            [self._output_name], {self._input_name: x}
        )[0][0]                                      # (13,)
        return logits

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        e = np.exp(x - x.max())
        return e / e.sum()

    # ── 公开接口（与 MLPClassifier 完全相同）─────────────────────────
    def predict(self, keypoints_normalized):
        """返回 (数字 0-12, 置信度)，全类别预测。"""
        try:
            logits = self._run(keypoints_normalized)
            if logits is None:
                return -1, 0.0
            probs      = self._softmax(logits)
            predicted  = int(np.argmax(probs))
            confidence = float(probs[predicted])
            return predicted, confidence
        except Exception as e:
            print(f"[ONNX分类器] predict 出错: {e}")
            return -1, 0.0

    def predict_digit_only(self, keypoints_normalized):
        """0-9 数字预测，fist/ok/ready 返回 -1。

        逻辑与 MLPClassifier 完全相同：
            1. 全局 argmax ≥ 10 → 功能手势，返回 -1
            2. 否则在 0-9 上重新 softmax
        """
        try:
            logits = self._run(keypoints_normalized)
            if logits is None:
                return -1, 0.0
            global_cls = int(np.argmax(logits))
            if global_cls >= 10:
                return -1, 0.0
            probs      = self._softmax(logits[:10])
            predicted  = int(np.argmax(probs))
            confidence = float(probs[predicted])
            return predicted, confidence
        except Exception as e:
            print(f"[ONNX分类器] predict_digit_only 出错: {e}")
            return -1, 0.0

    def predict_digit_probs(self, keypoints_normalized):
        """返回 0-9 各类 softmax 概率，shape=(10,) float32。
        功能手势时返回全零。
        """
        try:
            logits = self._run(keypoints_normalized)
            if logits is None:
                return np.zeros(10, dtype=np.float32)
            global_cls = int(np.argmax(logits))
            if global_cls >= 10:
                return np.zeros(10, dtype=np.float32)
            return self._softmax(logits[:10]).astype(np.float32)
        except Exception as e:
            print(f"[ONNX分类器] predict_digit_probs 出错: {e}")
            return np.zeros(10, dtype=np.float32)

    def predict_top3(self, keypoints_normalized):
        """返回全类别 top-3 结果列表 [(idx, conf), ...]。"""
        try:
            logits = self._run(keypoints_normalized)
            if logits is None:
                return []
            probs   = self._softmax(logits)
            top3    = np.argsort(probs)[::-1][:3]
            return [(int(i), float(probs[i])) for i in top3]
        except Exception as e:
            print(f"[ONNX分类器] predict_top3 出错: {e}")
            return []
