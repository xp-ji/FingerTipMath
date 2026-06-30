# 指尖数学 FingerTipMath

**基于 AI 手势识别的智能口算体感游戏**

> 用手指代替笔，让数学口算练习变成一场体感游戏。  
> 这是一个小学生和爸爸共同完成的人工智能作品。

---

## 作品简介

屏幕上出现一道加法或减法题（答案 0–9），小朋友对着摄像头比出答案对应的手势，AI 实时识别手势并自动判分。全程无需键盘鼠标，纯手势交互。

### 核心亮点

- **端到端体感交互**：摄像头画面 → AI 手势识别 → 自动判题，毫秒级感知
- **YOLO Pose 关键点检测**：YOLO Pose 模型实时提取 21 个手部 2D 关键点，速度快、精度高
- **ONNX 加速推理**：YOLO 检测 + MLP 分类均已转为 ONNX，支持 CoreML / CUDA / DirectML 加速，无需 GPU 亦可流畅运行
- **跨平台支持**：macOS (Apple Silicon / Intel) 和 Windows 均可打包运行

## 项目结构

```
FingerTipMath/
│
├── math_game_pygame.py      # ★ 游戏主程序（Pygame UI）
├── config.py                # 所有参数集中配置
├── game_logic.py            # 出题、判分、鼓励语逻辑
│
├── models/
│   └── mlp.py               # MLP 模型结构定义
│
├── weights/                 # 权重文件（需手动放入，见下文）
│   ├── detector.onnx         # YOLO 手部检测 ONNX 模型
│   └── gesture_mlp.onnx       # MLP 手势分类 ONNX 模型
│
├── utils/
│   ├── gesture_pipeline.py   # 推理流水线总调度
│   ├── onnx_hand_detector.py # ONNX YOLO 封装
│   ├── onnx_classifier.py    # ONNX MLP 封装
│   └── ui_helper.py          # 界面绘制（支持中文）
│
└── assets/                  # 音效、图标、背景图

```

---

## 数据集（FingerTipMath）

自建数据集，面向中国儿童数字手势习惯，存放于 `dataset/` 目录。

| 项目 | 数值 |
|---|---|
| 样本总数 | 2874 条 |
| 类别数 | 13 类 |
| 采集者 | 3 人（s01: 1180 条 / s02: 909 条 / s03: 785 条）|
| 数据格式 | `.npy`（21×2 关键点）+ `.jpg`（叠加关键点）|
| 数据集大小 | ~92 MB（关键点）+ 原始图片 |

---
## 快速开始

### 方式一：使用预编译程序（推荐）

打开对应平台的打包程序，解压后双击运行即可。

### 方式二：从源码运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 放入权重文件

# 3. 运行游戏
python math_game_pygame.py
```

### 权重文件下载

将以下文件放入 `weights/` 目录：

| 文件 | 大小 | 说明 |
|---|---|---|
| `detector.onnx` | 102 MB | YOLO 手部检测模型 |
| `gesture_mlp.onnx` | 0.2 MB | MLP 手势分类模型 |

---
## 关键技术说明

### YOLO Pose 手部关键点检测

使用 YOLO Pose 模型同时完成手部检测和 21 个 2D 关键点提取，单模型端到端输出，速度快、部署简单。

### MLP 分类器

- **输入**：21 关键点 × 2 坐标 = 42 维向量（以手腕为原点、掌长归一化）
- **结构**：42 → 256 → 128 → 64 → 13，约 5 万参数
- **训练**：80 epoch，Adam，cross-entropy，8:2 划分，左右手翻转增强
- **推理**：ONNX 格式，CPU 下 < 1 ms/帧

### ONNX 推理加速

| 模块 | 格式 | 大小 | CPU 推理耗时 |
|---|---|---|---|
| YOLO 手部检测 | `detector.onnx` | 102 MB | ~15 ms (CoreML) / ~60 ms (CPU) |
| MLP 手势分类 | `gesture_mlp.onnx` | 0.2 MB | < 1 ms |

支持的加速后端：
- **macOS**：CoreML（利用 ANE 神经引擎）
- **Windows/Linux (Nvidia GPU)**：CUDA
- **Windows (其他 GPU)**：DirectML
- **通用**：CPU

### 时序滤波

滑动窗口 15 帧投票，稳定阈值 10 帧，有效过滤单帧误识别。答题阶段设置 5 秒投票窗口，防止手势过渡时误触发。

---

## 环境要求

- Python 3.10+
- macOS / Windows / Linux
- 普通摄像头（内置或 USB）
- 内存 ≥ 4 GB

```bash
pip install -r requirements.txt
```

主要依赖：`onnxruntime` · `opencv-python` · `pygame` · `numpy`

---

## 分工说明

### 姐姐负责 🧒

- 游戏出题、判题、得分、鼓励语逻辑（`game_logic.py`）
- 游戏规则设计（题目难度、分数规则、鼓励语）
- MLP 手势分类模型训练（在家长指导下完成）
- 手势数据采集

### 弟弟负责 👦

- 手势数据采集
- 作品展示图制作（PPT 图表版式设计）
- 用户体验测试与反馈

### 爸爸负责 👨

- YOLO Pose 手部感知接入（检测 + 2D 关键点提取）
- 完整数据管道（采集 → 关键点生成 → 训练）
- ONNX 模型导出与推理加速
- 游戏引擎（Pygame 状态机、UI 绘制、音效）
- 时序滤波算法

---

## 创作过程中的发现

1. **握拳不能当 0**：手自然放松也是握拳，会持续误报。改成"拇食指捏圆"表示 0，握拳作为空闲态，问题消失
2. **多人采集更好**：小朋友、爸爸各采集一批，模型泛化能力显著增强
3. **投票比单帧稳定**：15 帧投票后，误触发率几乎为零

---

## 开源协议

本项目代码遵循 **MIT License**。

