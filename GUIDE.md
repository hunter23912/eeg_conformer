# EEG-Conformer 脑电信号情绪识别模型复现指南

## 📋 项目概述

EEG-Conformer 是一个基于卷积变换器的脑电信号分类模型，专门用于 **脑电情绪识别**。核心架构将局部特征提取与全局相关性学习相结合：

- **空间-时间卷积模块**：通过 CNN 提取局部特征
- **多头自注意力模块**：捕捉全局依赖关系  
- **分类头模块**：预测情绪类别（通常为 3 类或 4 类）

论文发表于 IEEE Transactions on Neural Systems and Rehabilitation Engineering。

---

## 🚀 快速开始

### 1. 环境配置

#### 1.1 创建虚拟环境
```bash
# Windows 系统
python -m venv eeg_env
eeg_env\Scripts\activate

# 或使用 conda
conda create -n eeg_conformer python=3.10
conda activate eeg_conformer
```

#### 1.2 安装依赖
```bash
pip install -r requirements.txt
```

**核心依赖版本**：
- PyTorch 1.12+ (需要 GPU 支持推荐)
- Python 3.10
- scipy, numpy, matplotlib
- einops (矩阵运算优化)
- mne (脑电信号处理)
- scikit-learn

#### 1.3 GPU 配置（Windows）
```bash
# 检查 CUDA 可用性
python -c "import torch; print(torch.cuda.is_available())"

# 在代码中设置可见 GPU
import os
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # 使用第一个 GPU
```

---

## 📊 数据准备

### 2.1 支持的数据集

| 数据集 | 通道数 | 采样点 | 情绪类别 | 被试数 | 验证方式 |
|-------|--------|-------|---------|--------|---------|
| **SEED** | 62 | 1000 | 3 (正/中/负) | 15 | 5-fold 交叉验证 |
| BCIIV2a | 22 | 1000 | 4 | 9 | 被试留出 |
| BCIIV2b | 3 | 600 | 2 | 12 | 被试留出 |

**推荐复现**：从 **SEED 数据集** 开始（情绪识别，最高精度 95.30%）

### 2.2 SEED 数据集获取与预处理

#### Step 1: 下载原始数据
访问 [SEED 官方网站](https://bcmi.sjtu.edu.cn/home/seed/seed.html) 下载原始数据文件。

数据结构：
```
Data/
├── raw_eeg/
│   ├── Emotion_1/      # 被试 1
│   │   ├── 1_20130521.eeg
│   │   ├── 2_20130522.eeg
│   │   └── 3_20130527.eeg
│   ├── Emotion_2/      # 被试 2
│   └── ...
└── emotion_labels.txt  # 标签文件 (15 被试 × 3 session × 15 trials = 675 trials)
```

#### Step 2: 运行 MATLAB 预处理脚本
```matlab
% 在 MATLAB 中运行
cd('preprocessing')
seed  % 将原始 .eeg 转换为 .mat 格式
```

预处理后数据目录：
```
Data/
├── Emotion_1.mat  # shape: (45, 62, 1000) 即 45 trials × 62 channels × 1000 time points
├── Emotion_2.mat
└── ...
```

#### Step 3: Python 数据切割（可选但推荐）
对于 1000ms 长的完整 trial，可以切割成多个 1 秒窗口以增加训练样本量：

```bash
# 创建 5-fold 交叉验证数据
python preprocessing/seed_process_slice_cv.py
```

输出：
```
Data/slice_cv/
├── fold_0/
│   ├── train.mat
│   ├── val.mat
│   └── test.mat
├── fold_1/
└── ...
```

---

## 🔧 模型训练

### 3.1 基础训练流程

#### 3.1.1 SEED 数据集训练

```python
# filepath: train_seed.py
import torch
import random
import numpy as np
from models.conformer_seed_1s_5fold import Conformer
from exp.ExP_seed import ExP

# 固定随机种子（保证可复现性）
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

# 创建实验对象（已包含数据加载、训练、验证、测试全流程）
exp = ExP(
    subject_id=1,        # 被试 ID (1-15)
    fold_id=0,           # fold ID (0-4) 用于 5-fold CV
    model=Conformer,
    batch_size=32,
    learning_rate=0.001,
    num_epochs=200,
    device='cuda:0'
)

# 执行训练
best_accuracy, average_accuracy, y_true, y_pred = exp.train()

print(f"最佳精度: {best_accuracy:.2%}")
print(f"平均精度: {average_accuracy:.2%}")
```

#### 3.1.2 批量训练所有被试（5-fold）

```python
# filepath: train_all_subjects.py
import torch
from models.conformer_seed_1s_5fold import Conformer
from exp.ExP_seed import ExP

results = {}

for subject_id in range(1, 16):  # 被试 1-15
    fold_results = []
    
    for fold_id in range(5):  # 5 fold
        exp = ExP(subject_id=subject_id, fold_id=fold_id)
        best_acc, avg_acc, _, _ = exp.train()
        fold_results.append(avg_acc)
    
    results[f'Subject_{subject_id}'] = {
        'folds': fold_results,
        'mean': np.mean(fold_results),
        'std': np.std(fold_results)
    }

# 输出结果汇总
print("\n=== SEED 数据集 5-fold 结果 ===")
for subject, metrics in results.items():
    print(f"{subject}: {metrics['mean']:.2%} ± {metrics['std']:.2%}")
```

### 3.2 训练关键细节

#### 3.2.1 数据增强：分割&重构 (S&R Augmentation)

```python
# 在 ExP 类中实现的增强策略
def segment_and_reconstruct_augmentation(data, augmentation_ratio=0.5):
    """
    随机混合不同 trial 中的脑电信号段
    
    Args:
        data: shape (trials, channels, time_samples)
        augmentation_ratio: 增强比例 (0.5 = 50% 增强数据)
    
    Returns:
        增强后的数据和对应标签
    """
    num_trials = data.shape[0]
    num_augmented = int(num_trials * augmentation_ratio)
    augmented_data = []
    
    for _ in range(num_augmented):
        # 随机选择两个 trial
        idx1, idx2 = np.random.choice(num_trials, 2, replace=False)
        # 随机选择分割点
        split_point = np.random.randint(0, data.shape[2])
        # 交叉拼接
        aug_trial = np.concatenate([
            data[idx1, :, :split_point],
            data[idx2, :, split_point:]
        ], axis=1)
        augmented_data.append(aug_trial)
    
    return np.vstack([data, np.array(augmented_data)])
```

#### 3.2.2 数据标准化（关键！）

```python
# 必须使用训练集统计量标准化所有数据
def standardize_data(X_train, X_val, X_test):
    """
    Args:
        X_train, X_val, X_test: shape (samples, channels, time_samples)
    
    Returns:
        标准化后的数据
    """
    # 计算训练集均值和标准差
    mean = X_train.mean(axis=(0, 2), keepdims=True)  # 沿 trial 和 time 轴
    std = X_train.std(axis=(0, 2), keepdims=True)
    
    # 使用训练集统计量标准化所有集合
    X_train_norm = (X_train - mean) / (std + 1e-8)
    X_val_norm = (X_val - mean) / (std + 1e-8)
    X_test_norm = (X_test - mean) / (std + 1e-8)
    
    return X_train_norm, X_val_norm, X_test_norm
```

#### 3.2.3 标签处理

```python
# IMPORTANT: 原始标签为 1-indexed，需转换为 0-indexed
def process_labels(raw_labels):
    """
    Args:
        raw_labels: 1, 2, 3 (对应 正/中/负 情绪)
    
    Returns:
        0, 1, 2 (PyTorch 标准格式)
    """
    return raw_labels - 1
```

---

## 🎯 模型结构理解

### 4.1 EEG Conformer 三层架构

```
输入: (batch, 1, channels, time_samples)
    ↓
[阶段 1] PatchEmbedding (CNN)
    ├─ 时间卷积: Conv(1×25) → 提取时间模式
    ├─ 空间卷积: Conv(62×1) → 提取空间模式
    └─ 输出: (batch, embedding_dim, num_patches)
    ↓
[阶段 2] TransformerEncoder (Self-Attention)
    ├─ 位置编码
    ├─ 多头注意力 (num_heads=8)
    ├─ 前馈网络 (MLP)
    ├─ 残差连接 + LayerNorm
    └─ × N 个 encoder block (堆叠)
    ↓
[阶段 3] ClassificationHead
    ├─ 全局平均池化
    ├─ 全连接层 → 情绪类别 (3 or 4)
    └─ 输出: (batch, num_classes)
```

### 4.2 数据集特定的 PatchEmbedding 配置

```python
# SEED 数据集配置 (conformer_seed_1s_5fold.py)
class Conformer(nn.Sequential):
    def __init__(self, num_channels=62):
        super().__init__(
            # ===== 阶段 1: PatchEmbedding =====
            PatchEmbedding(
                in_channels=1,
                out_channels=40,
                patch_size=(1, 25),      # 时间卷积核
                spatial_size=(62, 1),     # 空间卷积核
                stride=(1, 12)            # 时间步长（决定补丁数量）
            ),
            
            # ===== 阶段 2: TransformerEncoder =====
            TransformerEncoder(
                d_model=40,
                num_layers=12,            # 堆叠 12 个 attention block
                num_heads=8,
                dim_feedforward=160,      # 4× 扩展
                dropout=0.15
            ),
            
            # ===== 阶段 3: 分类头 =====
            ClassificationHead(
                in_features=40,
                num_classes=3,            # 3 种情绪
                dropout=0.5
            )
        )
```

### 4.3 关键运算细节

#### 4.3.1 Multi-Head Attention 的 einsum 运算

```python
# 高效的批量矩阵乘法
def scaled_dot_product_attention(Q, K, V):
    """
    Q, K, V shape: (batch, num_heads, seq_len, d_k)
    """
    # 计算注意力权重: (batch, num_heads, seq_len, seq_len)
    scores = torch.einsum('bhqd,bhkd->bhqk', Q, K) / math.sqrt(d_k)
    
    # 应用 softmax 和 dropout
    attn = torch.softmax(scores, dim=-1)
    attn = self.dropout(attn)
    
    # 应用到 V: (batch, num_heads, seq_len, d_v)
    output = torch.einsum('bhqk,bhkd->bhqd', attn, V)
    
    return output
```

#### 4.3.2 einops 用于维度重组

```python
from einops import rearrange, reduce

# 避免 clone 的高效维度重组
def reshape_for_attention(x):
    # x: (batch, d_model, seq_len)
    # 转换为: (batch, num_heads, seq_len, d_k)
    x = rearrange(x, 'b (h d) s -> b h s d', h=num_heads)
    return x
```

---

## 📈 结果评估

### 5.1 运行完整实验

```python
# filepath: evaluate_model.py
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

# 假设已有 y_true 和 y_pred
def evaluate_performance(y_true, y_pred):
    """
    计算多种评估指标
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"准确率 (Accuracy): {acc:.4f}")
    print(f"精确率 (Precision): {prec:.4f}")
    print(f"召回率 (Recall): {rec:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    print("\n混淆矩阵:")
    print(cm)
    
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}
```

### 5.2 预期结果

根据论文报告的 SEED 数据集结果：

| 验证方式 | 平均精度 | 范围 |
|---------|---------|------|
| 5-fold CV | **95.30%** | 93.2% - 97.1% |
| 单被试 | 变化大 | 80% - 99% |

---

## 🔍 模型可视化

### 6.1 脑地形图可视化 (Topography)

```python
from visualization.topography import plot_topography

# 绘制第一层卷积的通道权重分布
plot_topography(
    data=channel_weights,      # shape: (62,) 对应 62 个通道
    channel_names='SEED',       # 使用 SEED 通道标准
    cmap='RdBu_r',
    title='第一层空间卷积权重分布'
)
```

### 6.2 t-SNE 特征可视化

```python
from visualization.tSNE import plot_tsne

# 提取倒数第二层的特征
features = model[:-1](X_test)  # 去掉分类头

plot_tsne(
    features=features,
    labels=y_test,
    title='模型学到的特征空间',
    save_path='results/tsne.png'
)
```

### 6.3 类激活映射 (CAM)

```python
from visualization.CAT import compute_class_activation_map

# 计算 CAM 并投影到脑地形图
cam = compute_class_activation_map(
    model=model,
    input_data=X_test[0],      # 单个样本
    target_class=0             # 正情绪
)

plot_topography(cam, title='类激活映射 - 正情绪')
```

---

## ⚙️ 常见问题排查

### 问题 1: "FileNotFoundError: Data/Emotion_1.mat not found"
**原因**: 数据文件路径错误或未运行预处理脚本
**解决**:
```bash
# 确认数据目录结构
dir Data\  # Windows
ls Data/   # Linux/Mac

# 重新运行 MATLAB 预处理
```

### 问题 2: "CUDA out of memory"
**解决**:
```python
# 减小 batch size
batch_size = 16  # 从 32 改为 16

# 或清理 GPU 缓存
torch.cuda.empty_cache()
```

### 问题 3: 精度无法收敛到 90%+
**可能原因和检查点**:
- ❌ 数据标准化使用了全局统计量（应使用训练集）
- ❌ 标签未转换为 0-indexed（检查 `label - 1`）
- ❌ 没有固定随机种子
- ✅ 尝试调整学习率（从 0.001 到 0.0005）
- ✅ 增加训练 epoch（200+ 才能收敛）

### 问题 4: "RuntimeError: einsum subscripts must be a string"
**原因**: einops 或 torch 版本不兼容
**解决**:
```bash
pip install --upgrade torch einops
```

---

## 📚 进阶：自定义扩展

### 7.1 新增数据集支持

```python
# filepath: models/conformer_custom.py
class ConformerCustom(nn.Sequential):
    def __init__(self, num_channels, num_timepoints, num_classes=3):
        """
        Args:
            num_channels: 通道数 (例如: 32)
            num_timepoints: 时间采样点数 (例如: 500)
            num_classes: 分类类别数
        """
        super().__init__(
            # 根据数据特性调整卷积核大小
            PatchEmbedding(
                in_channels=1,
                out_channels=40,
                patch_size=(1, 25),          # 调整时间核
                spatial_size=(num_channels, 1),  # 适配通道数
                stride=(1, 12)
            ),
            TransformerEncoder(d_model=40, num_layers=12, num_heads=8),
            ClassificationHead(in_features=40, num_classes=num_classes)
        )
```

### 7.2 模型微调 (Fine-tuning)

```python
# 从预训练模型加载权重并微调
model = ConformerCustom(num_channels=32, num_classes=4)

# 加载 SEED 预训练权重
pretrained_state = torch.load('checkpoints/seed_best.pth')
model.load_state_dict(pretrained_state, strict=False)

# 冻结前面层，只训练分类头
for param in model[:-1].parameters():
    param.requires_grad = False

# 用新数据训练
optimizer = torch.optim.Adam(model[-1].parameters(), lr=0.001)
```

---

## 📖 参考资源

- **论文**: [IEEE TNSRE 论文](https://ieeexplore.ieee.org/document/9991178)
- **开源实现**: [Braindecode 集成版本](https://braindecode.org/stable/generated/braindecode.models.EEGConformer.html)
- **SEED 数据集**: [官方网站](https://bcmi.sjtu.edu.cn/home/seed/seed.html)
- **Transformer 原理**: [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

---

## 🎓 复现检查清单

- [ ] 环境配置完成（Python 3.10, PyTorch 1.12+）
- [ ] 数据集下载并预处理完成
- [ ] 能运行单被试单 fold 的训练
- [ ] 最佳精度达到 90%+
- [ ] 生成混淆矩阵和可视化结果
- [ ] 完成 5-fold 全量实验
- [ ] 精度指标与论文对齐（95.3% ± X%）

---

祝你复现成功！如有问题，欢迎反馈。😊