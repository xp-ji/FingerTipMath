"""
==================================================
手势分类MLP模型（多层感知机）
==================================================

输入：42维向量（21个关键点 × 2D坐标 xy）
输出：0-12共13个手势的预测概率
"""
import torch
import torch.nn as nn


class GestureMLP(nn.Module):
    """手势分类多层感知机（42维2D关键点输入）

    结构：
    ┌───────────┬──────────────┬──────────────┐
    │   层名称   │     操作      │  输出维度     │
    ├───────────┼──────────────┼──────────────┤
    │   输入     │     -        │  42          │
    │   隐藏层1  │ FC+BN+ReLU   │  256         │
    │   Dropout │ p=0.4        │  256         │
    │   隐藏层2  │ FC+BN+ReLU   │  128         │
    │   Dropout │ p=0.3        │  128         │
    │   隐藏层3  │ FC+BN+ReLU   │  64          │
    │   输出层   │ FC           │  13          │
    └───────────┴──────────────┴──────────────┘

    参数量约 5万
    """

    def __init__(self, input_dim=42, num_classes=13, hidden_dims=None):
        super(GestureMLP, self).__init__()

        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        dropout_rates = [0.4, 0.3, 0.0]   # 每层后的 dropout

        layers = []
        prev_dim = input_dim

        for i, dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, dim))
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
            dr = dropout_rates[i] if i < len(dropout_rates) else 0.0
            if dr > 0:
                layers.append(nn.Dropout(dr))
            prev_dim = dim

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = GestureMLP(input_dim=42, num_classes=13)
    print("MLP模型结构：")
    print(model)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n参数量: {param_count:,}")

    dummy = torch.randn(1, 42)
    out = model(dummy)
    print(f"输入: {dummy.shape} → 输出: {out.shape}")
    print(f"预测概率: {torch.softmax(out, dim=1)}")
