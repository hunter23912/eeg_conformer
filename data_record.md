### 1. 数据准备阶段 (ExGAN)

- **预处理后形状**：
  - 在 `get_source_data` 中，数据经过 `np.expand_dims(..., axis=1)` 增加了一个维度，模拟“单通道图片”。
  - 输入到 DataLoader 的 Tensor 形状：**(Batch_Size, 1, 62, 200)**。
  - 具体数值：**(200, 1, 62, 200)**。

---

### 2. 模型输入阶段

当执行 `tok, outputs = self.model(img)` 时，数据 `img` 正式进入模型。

- **输入 Tensor**: `x`
- **Shape**: `(200, 1, 62, 200)`
  - `200`: Batch Size
  - `1`: Channel (输入通道)
  - `62`: Height (电极/空间维度)
  - `200`: Width (时间维度)

---

### 3. 第一阶段：PatchEmbedding (特征提取与切片)

这个模块的作用是将 EEG 信号通过卷积神经网络（ShallowNet）转换为 Transformer 可以处理的序列（Patches）。

**代码逻辑：**

```python
self.shallownet = nn.Sequential(
    nn.Conv2d(1, 40, (1, 25), (1, 1)),      # 时间卷积
    nn.Conv2d(40, 40, (62, 1), (1, 1)),     # 空间卷积
    nn.BatchNorm2d(40),
    nn.ELU(),
    nn.AvgPool2d((1, 75), (1, 15)),         # 池化
    nn.Dropout(0.5),
)
```

**形状变化推演：**

1.  **时间卷积 (`Conv2d`)**:

    - 输入: `(200, 1, 62, 200)`
    - Height: 62 (不变)
    - Width: $200 - 25 + 1 = 176$
    - **Shape**: `(200, 40, 62, 176)`

2.  **空间卷积 (`Conv2d`)**:

    - 输入: `(200, 40, 62, 176)`
    - Height: $62 - 62 + 1 = 1$ (空间维度被压缩为 1)
    - Width: 176 (不变)
    - **Shape**: `(200, 40, 1, 176)`

3.  **平均池化 (`AvgPool2d`)**:

    - 输入: `(200, 40, 1, 176)`
    - Kernel: `(1, 75)`, Stride: `(1, 15)`
    - Height: 1 (不变)
    - Width: $(176 - 75) / 15 + 1 = 7$
    - **Shape**: `(200, 40, 1, 7)`

4.  **投影与重排 (`Projection` & `Rearrange`)**:
    - `Conv2d(40, 40, (1, 1))`：维度不变，用于特征映射。
    - `Rearrange('b e (h) (w) -> b (h w) e')`：将空间(h)和时间(w)展平。
    - **最终输出 Shape**: **(200, 7, 40)**
      - `200`: Batch
      - `7`: Patch 数 (序列长度)
      - `40`: Embedding Size (特征维度)

---

### 4. 第二阶段：TransformerEncoder (全局特征融合)

数据进入 Transformer 编码器，进行自注意力机制计算。

- **输入**: `(200, 7, 40)`重点处理 7 个时间点之间的相互关系。
- **配置**: `depth=6` (6 层堆叠), `num_heads=5`。

**TransformerEncoderBlock**:

1.  **MultiHeadAttention**:
    - 输入 `(200, 7, 40)` 分裂为 5 个头，每个头维度 8。
    - 计算 $7 \times 7$ 的注意力矩阵。
    - 与`PatchEmbedding`的输出残差连接得到 y `(200, 7, 40)`。
2.  **FeedForwardBlock**:
    - 线性层将 40 维扩展到 160 维，再压缩回 40 维。
    - 与上一步的输出 y 残差连接，输出 `(200, 7, 40)`。

**最终输出 Shape**: **(200, 7, 40)**

- 形状未发生改变，但特征经过了全局上下文的交互。

---

### 5. 第三阶段：ClassificationHead (分类头)

最后一步，将序列特征映射为情绪类别。

**代码逻辑：**

```python
# 实际在 forward 中使用的是 self.fc
self.fc = nn.Sequential(
    nn.Linear(280, 32),
    nn.ELU(),
    nn.Dropout(0.3),
    nn.Linear(32, 3)
)

def forward(self, x):
    # x.size(0) = 200
    x = x.contiguous().view(x.size(0), -1) # 展平
    out = self.fc(x)
    return x, out
```

**形状变化推演：**

1.  **展平 (`view`)**:

    - 输入: `(200, 7, 40)`
    - 操作: 将第 1 维(Patch 数)和第 2 维(Emb_size)合并。
    - **Shape**: `(200, 280)`

2.  **全连接层 1 (`Linear`)**:

    - 输入: 280
    - 输出: 32
    - **Shape**: `(200, 32)`

3.  **全连接层 2 (`Linear`)**:
    - 输入: 32
    - 输出: 3 (对应 SEED 数据集的 3 种情绪：消极、中性、积极)
    - **Shape**: `(200, 3)`

---

### 图解

| 阶段  | 模块                    | 输入形状          | 输出形状              | 关键操作                                            |
| :---- | :---------------------- | :---------------- | :-------------------- | :-------------------------------------------------- |
| **0** | **DataLoader**          | N/A               | **(200, 1, 62, 200)** | 加载 Batch 数据                                     |
| **1** | **PatchEmbedding**      | (200, 1, 62, 200) | **(200, 7, 40)**      | 1x25 时间卷积 -> 62x1 空间卷积 -> 1x75 池化 -> 重排 |
| **2** | **Transformer**         | (200, 7, 40)      | **(200, 7, 40)**      | 6 层自注意力机制，形状保持不变                      |
| **3** | **ClassHead (Flatten)** | (200, 7, 40)      | **(200, 280)**        | 将 7 个 Patch 的 40 维特征展平                      |
| **4** | **ClassHead (FC)**      | (200, 280)        | **(200, 3)**          | 280->32->3，输出分类 Logits                         |
