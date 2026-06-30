# 配置文件——所有可调参数集中在这里
import os
import sys

# ============ 路径配置 ============
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---- 数据集目录 ----
DATASET_DIR       = os.path.join(PROJECT_DIR, "dataset")
CAPTURE_DATA_DIR  = os.path.join(DATASET_DIR, "captures")        # 原始采集图片
KEYPOINT_DATA_DIR = os.path.join(DATASET_DIR, "FingerTipMath") # FingerTip Math 数据集
WEIGHTS_DIR = os.path.join(PROJECT_DIR, "weights")


# ============ 数据采集配置 ============
IMG_SIZE = 256          # 裁剪图保存尺寸
CROP_RESCALE = 2.0      # bbox 扩充倍数
SAMPLES_PER_CLASS = 200 # 每个手势建议采集的样本数
NUM_DIGIT_CLASSES = 10  # 数字手势类别数（0-9，用于答题）
GESTURE_READY = 10      # 功能手势：准备就绪（白大拇指）
GESTURE_OK    = 11      # 功能手势：确认/OK（拇食指捏圈）
GESTURE_FIST  = 12      # 功能手势：开始/确认（紧握拳头）
NUM_CLASSES   = 13      # 全部：数字 0-9 + ready(10) + ok(11) + fist(12)
# 手势显示标签（用于 UI 显示）
GESTURE_NAMES = {
    **{i: str(i) for i in range(10)},
    10: '准备',    # GESTURE_READY
    11: 'OK',      # GESTURE_OK
    12: '握拳',    # GESTURE_FIST
}

# ============ MLP训练配置 ============
MLP_INPUT_DIM = 42      # 21个关键点×2坐标 = 42维（2D 关键点）
MLP_BATCH_SIZE = 64
MLP_LEARNING_RATE = 0.001
MLP_NUM_EPOCHS = 80
TRAIN_SPLIT = 0.8       # 80%训练，20%验证

# 设备配置: "auto" 自动检测 / "cuda" / "mps" / "cpu"
DEVICE = "auto"

# ============ 摄像头配置 ============
CAMERA_ID = 0            # 摄像头编号（0=默认摄像头）
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# ============ 游戏界面配置 ============
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

# ============ 时序滤波配置 ============
# 原理：最近若干帧进行"投票"，得票最多的数字才是答案
FILTER_WINDOW_SIZE = 15     # 滑动窗口大小（看最近多少帧）
STABILITY_THRESHOLD = 10    # 稳定阈值（至少多少帧一致才算稳定）
CONFIRM_DURATION = 2.0      # 确认时间（秒）- 手势保持稳定多久后提交答案
MIN_CONFIDENCE = 0.5        # 最低置信度阈值

# ============ 游戏参数 ============
TOTAL_QUESTIONS = 10        # 每局总共几道题
MAX_ANSWER = 9              # 答案最大值（单手0-9）
RESULT_DISPLAY_TIME = 2.0   # 答题结果显示时间（秒）

# ============ 手部检测配置 ============
DETECTION_CONFIDENCE = 0.3       # 手部检测置信度阈值
HAND_CROP_PADDING = 20      # 手部裁剪时的边缘扩展像素

# ============ 检测帧率限制 ============
DETECT_FPS = 10   # 检测频率上限（Hz），推荐 5~10

# ============ 字体配置 ============
FONT_PATHS = [
    "/System/Library/Fonts/PingFang.ttc",           # macOS
    "/System/Library/Fonts/STHeiti Light.ttc",       # macOS
    "/System/Library/Fonts/Hiragino Sans GB.ttc",    # macOS
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", # Linux
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",  # Linux
    "C:/Windows/Fonts/msyh.ttc",                     # Windows
    "C:/Windows/Fonts/simhei.ttf",                   # Windows
]


def get_device():
    """自动选择计算设备"""
    if DEVICE != "auto":
        return DEVICE
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def get_onnx_providers():
    """自动选择 ONNX Runtime 最优 Execution Provider（跨平台）。

    优先级：
      macOS  → CoreMLExecutionProvider（ANE 神经引擎加速）
      Windows/Linux CUDA → CUDAExecutionProvider
      Windows DirectML   → DmlExecutionProvider（AMD/Intel/Nvidia 通用 GPU）
      通用 fallback      → CPUExecutionProvider

    所有可用加速 EP 都会被列入，实际是否可用由调用方 warmup 验证。
    """
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    providers = []

    # macOS CoreML（利用 ANE 神经引擎）
    if 'CoreMLExecutionProvider' in available:
        providers.append('CoreMLExecutionProvider')

    # CUDA（Windows / Linux + Nvidia GPU）
    if 'CUDAExecutionProvider' in available:
        providers.append('CUDAExecutionProvider')

    # DirectML（Windows，AMD / Intel / Nvidia 通用）
    if 'DmlExecutionProvider' in available:
        providers.append('DmlExecutionProvider')

    # 总是兜底 CPU
    providers.append('CPUExecutionProvider')

    return providers
