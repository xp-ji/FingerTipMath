#!/usr/bin/env python3
"""
==================================================
手势分类 MLP 训练
==================================================
训练 MLP 模型：42维输入（21关键点 × 2D坐标）

输出：
  weights/gesture_mlp.pth              模型权重
  weights/gesture_mlp.onnx             ONNX 推理文件
  weights/mlp_training_history.png     训练曲线
  weights/mlp_confusion_matrix.png     混淆矩阵

用法：
    python train_model.py
"""
import os
import sys
import re
import time
import copy

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from sklearn.metrics import confusion_matrix, classification_report

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
from models.mlp import GestureMLP

# 训练/绘图用英文标签（避免 matplotlib 中文字体问题）
_PLOT_NAMES = {**{i: str(i) for i in range(10)}, 10: 'Ready', 11: 'OK', 12: 'Fist'}


# ============================================================
# 数据集
# ============================================================
class KeypointDataset(Dataset):
    """从 dataset/FingerTipMath/ 加载 2D 关键点数据。"""

    def __init__(self, data_dir, augment=False, noise_std=0.02):
        self.samples = []
        self.class_counts = {}
        self.augment = augment
        self.noise_std = noise_std

        skipped = 0
        for fname in sorted(os.listdir(data_dir)):
            if not fname.endswith('.npy'):
                continue
            m = re.match(r'^a(\d+)_s\d+_t\d+', fname)
            if not m:
                continue
            label = int(m.group(1))
            if label < 0 or label >= NUM_CLASSES:
                continue

            fpath = os.path.join(data_dir, fname)
            try:
                raw = np.load(fpath, allow_pickle=True)
                data = raw.item()
            except Exception:
                skipped += 1
                continue

            kp2d = data.get('keypoints_2d')
            if kp2d is None or kp2d.shape != (21, 2):
                skipped += 1
                continue

            features = self.normalize_keypoints_2d(kp2d)
            self.samples.append((features, label))
            self.class_counts[label] = self.class_counts.get(label, 0) + 1

        print(f"[数据集] 共 {len(self.samples)} 条，跳过 {skipped} 条")
        for label, count in sorted(self.class_counts.items()):
            name = GESTURE_NAMES.get(label, str(label))
            print(f"  [{label:2d}] {name:6s}: {count}条")

    @staticmethod
    def normalize_keypoints_2d(keypoints_2d):
        """2D关键点归一化 → 42维

        以手腕为原点，手腕→中指MCP 距离归一化。
        """
        kps = keypoints_2d.copy().astype(np.float32)
        wrist = kps[0].copy()
        kps = kps - wrist
        scale = np.linalg.norm(kps[9])
        if scale < 1e-6:
            scale = 1.0
        kps = kps / scale
        return kps.flatten()  # (42,)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        features, label = self.samples[idx]
        features = features.copy()
        if self.augment:
            # 随机水平翻转（右手 ↔ 左手），翻转归一化后的 x 坐标
            if np.random.rand() < 0.5:
                features = features.reshape(21, 2)
                features[:, 0] = -features[:, 0]
                features = features.flatten()
            # 高斯噪声
            if self.noise_std > 0:
                features = features + np.random.randn(*features.shape).astype(np.float32) * self.noise_std
        return torch.from_numpy(features), label


# ============================================================
# 训练 & 验证
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for features, labels in loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(features)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * features.size(0)
        _, pred = torch.max(out, 1)
        total += labels.size(0)
        correct += (pred == labels).sum().item()
    return total_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for features, labels in loader:
            features, labels = features.to(device), labels.to(device)
            out = model(features)
            loss = criterion(out, labels)
            total_loss += loss.item() * features.size(0)
            _, pred = torch.max(out, 1)
            total += labels.size(0)
            correct += (pred == labels).sum().item()
            all_preds.extend(pred.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, all_preds, all_labels


def train_model(model, train_loader, val_loader, device,
                num_epochs=MLP_NUM_EPOCHS, lr=MLP_LEARNING_RATE):
    """训练模型，返回历史记录和最佳验证准确率"""
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_wts = None
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    t0 = time.time()
    for epoch in range(1, num_epochs + 1):
        tl, ta = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl, va, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(tl)
        history['val_loss'].append(vl)
        history['train_acc'].append(ta)
        history['val_acc'].append(va)

        lr_now = optimizer.param_groups[0]['lr']
        marker = ""
        if va > best_val_acc:
            best_val_acc = va
            best_wts = copy.deepcopy(model.state_dict())
            marker = " ★"

        if epoch % 10 == 0 or epoch == num_epochs or marker:
            print(f"  {epoch:2d}/{num_epochs} | "
                  f"train={ta:.1%} val={va:.1%} | lr={lr_now:.6f}{marker}")

    elapsed = time.time() - t0
    print(f"  完成 {elapsed:.0f}s, 最佳验证准确率: {best_val_acc:.1%}")

    if best_wts:
        model.load_state_dict(best_wts)

    return history, best_val_acc


# ============================================================
# 可视化
# ============================================================
def plot_history(train_losses, val_losses, train_accs, val_accs, title, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, 'b-', label='Train')
    ax1.plot(epochs, val_losses, 'r-', label='Val')
    ax1.set_title(f'{title} - Loss')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, train_accs, 'b-', label='Train')
    ax2.plot(epochs, val_accs, 'r-', label='Val')
    ax2.set_title(f'{title} - Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_cm(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(NUM_CLASSES))
    row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
    cm_pct = cm.astype(float) / row_sum * 100.0

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_pct, cmap=plt.cm.Blues, vmin=0, vmax=100)
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.set_label('Recall %', rotation=270, labelpad=15)

    classes = [_PLOT_NAMES.get(i, str(i)) for i in range(NUM_CLASSES)]
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=classes, yticklabels=classes,
           title=title, ylabel='True', xlabel='Predicted')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm_pct[i, j]
            cnt = cm[i, j]
            txt = f"{pct:.1f}%\n({cnt})"
            ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                    color='white' if pct > 50 else 'black')
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# ============================================================
# 主流程
# ============================================================
def main():
    print("=" * 60)
    print("  手势分类 MLP 训练")
    print("=" * 60)

    device_name = get_device()
    device = torch.device(device_name)
    print(f"[设备] {device}")

    # ---- 加载数据集 ----
    data_dir = KEYPOINT_DATA_DIR
    if not os.path.exists(data_dir):
        print(f"[错误] 数据目录不存在: {data_dir}")
        print("请先运行: python generate_keypoints.py")
        return

    print("\n--- 加载数据集 ---")
    dataset = KeypointDataset(data_dir, augment=False)

    if len(dataset) == 0:
        print("[错误] 数据集为空")
        return

    # ---- 划分训练/验证 ----
    total = len(dataset)
    train_size = int(total * TRAIN_SPLIT)
    val_size = total - train_size
    print(f"\n[划分] 训练: {train_size}, 验证: {val_size}")

    torch.manual_seed(42)
    np.random.seed(42)
    indices = list(range(total))
    np.random.shuffle(indices)
    train_idx, val_idx = indices[:train_size], indices[train_size:]

    ds_train = Subset(KeypointDataset(data_dir, augment=True), train_idx)
    ds_val = Subset(KeypointDataset(data_dir, augment=False), val_idx)

    loader_train = DataLoader(ds_train, batch_size=MLP_BATCH_SIZE, shuffle=True, num_workers=0)
    loader_val = DataLoader(ds_val, batch_size=MLP_BATCH_SIZE, shuffle=False, num_workers=0)

    # ---- 创建模型 ----
    input_dim = MLP_INPUT_DIM  # 42 = 21 × 2
    model = GestureMLP(input_dim=input_dim, num_classes=NUM_CLASSES).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"\n[模型] 输入={input_dim}维, 参数量={params:,}")

    os.makedirs(WEIGHTS_DIR, exist_ok=True)

    # ---- 训练 ----
    print(f"\n{'='*50}")
    print("  开始训练")
    print(f"{'='*50}")
    history, best_acc = train_model(model, loader_train, loader_val, device,
                                    num_epochs=MLP_NUM_EPOCHS)

    # ---- 保存模型 ----
    model_path = os.path.join(WEIGHTS_DIR, "gesture_mlp.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'val_acc': best_acc,
        'input_dim': input_dim,
        'num_classes': NUM_CLASSES,
    }, model_path)
    print(f"\n[保存] 模型: {model_path}")

    # ---- 导出 ONNX ----
    onnx_path = model_path.replace('.pth', '.onnx')
    model.eval()
    dummy = torch.randn(1, input_dim, device=device)
    torch.onnx.export(
        model, dummy, onnx_path,
        input_names=['keypoints'], output_names=['logits'],
        dynamic_axes={'keypoints': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=17,
    )
    print(f"[ONNX] 已导出: {onnx_path}")

    # ---- 最终评估 ----
    criterion = nn.CrossEntropyLoss()
    _, _, preds, labels = validate(model, loader_val, criterion, device)

    # ---- 分类报告 ----
    print(f"\n--- 分类报告 ---")
    labels_present = sorted(set(labels))
    names = [_PLOT_NAMES.get(i, str(i)) for i in labels_present]
    print(classification_report(labels, preds, labels=labels_present, target_names=names))

    # ---- 可视化 ----
    plot_history(history['train_loss'], history['val_loss'],
                 history['train_acc'], history['val_acc'],
                 'MLP Training', os.path.join(WEIGHTS_DIR, "mlp_training_history.png"))
    plot_cm(labels, preds, 'MLP Confusion Matrix',
            os.path.join(WEIGHTS_DIR, "mlp_confusion_matrix.png"))

    print(f"\n训练完成！最佳验证准确率: {best_acc:.1%}")


if __name__ == "__main__":
    main()
