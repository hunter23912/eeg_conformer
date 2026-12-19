# EEG Conformer 在 SEED 上的复现

这个仓库记录我如何把一段 62 通道的脑电信号切成 1 秒片段，用卷积和自注意力预测积极、中性或消极情绪。主要入口是 [conformer_seed_1s_5fold.py](conformer_seed_1s_5fold.py)。

[原论文](https://ieeexplore.ieee.org/document/9991178) · [复现笔记](GUIDE.md) · [张量形状推导](data_record.md) · [模型解读](explain.md)

![EEG Conformer 原论文网络结构](visualization/Fig1.png)

## 先看划分，再看准确率

脚本对 15 名被试分别训练，只读取第一个 session。在每个 trial 内，按时间顺序把片段划成五份，舍弃不足以均分的尾部片段。每轮取各 trial 中相同编号的一份作为测试集，合并剩余四份用于训练。

因此训练集和测试集包含同一个人的同一 trial 中的不同片段。这个设置衡量被试内分类能力。跨被试实验见[我的 SEED 毕设](https://github.com/hunter23912/graduation_project)。

原论文在 SEED 五折实验中报告的 95.30% 是参考值。仓库中的[日志](results/5-fold/)仅覆盖部分训练过程，不能据此推算 15 人的完整复现成绩。

## 准备并运行

原项目使用 Python 3.10 和 PyTorch 1.12。先安装与 CUDA 环境匹配的 PyTorch 和 torchvision，再从仓库根目录安装其余依赖。

```bash
python -m pip install numpy scipy torchsummary scikit-learn matplotlib pillow einops
```

1. 从 [SEED 官网](https://bcmi.sjtu.edu.cn/home/seed/seed.html)申请数据。将 45 个预处理 session 的 MAT 文件和 `label.mat` 放在 `SEED/` 下。文件名按被试编号和日期排序，缺文件会影响编号映射。
2. 第一次跑完整数据时，清空 [preprocess.py](preprocessing/seed_file/preprocess.py) 中的 `finished_names`。当前值会跳过编号 10–13。提前建好 `SEED/split_trials/S1` 至 `S15` 各子目录。
3. 将 [切片脚本](preprocessing/seed_process_slice_cv.py) 的被试循环从 `range(1,15)` 改为 `range(15)`，否则会漏掉 S1。两个预处理脚本都有按回车继续的提示。
4. 核对训练脚本顶部的 `gpus = [0]`。训练代码直接调用 CUDA，运行时会重写同名日志。

```bash
python -c "from pathlib import Path; [Path(f'SEED/split_trials/S{i}').mkdir(parents=True, exist_ok=True) for i in range(1, 16)]"
python preprocessing/seed_file/preprocess.py
python preprocessing/seed_process_slice_cv.py
python conformer_seed_1s_5fold.py
```

如果已有切片，可以跳过前面三条命令。以第一名被试为例，训练入口读取 `SEED/data_cv5fold/S1/S1_session1.npy` 和 `S1_session1_label.npy`。每个 trial 的形状为 `(片段数, 62, 200)`，标签用 −1、0、1 表示，脚本会加 1。每折日志写到 `results/5-fold/real/`，汇总写到 `results/5-fold/sub_result.txt`。

## 论文与致谢

网络结构和论文引用来自 Song 等人的 EEG Conformer。感谢 [Bru](https://github.com/bruAristimunha) 及合作者对 [Braindecode 实现](https://braindecode.org/stable/generated/braindecode.models.EEGConformer.html)的贡献。

```
@article{song2023eeg,
  title = {{{EEG Conformer}}: {{Convolutional Transformer}} for {{EEG Decoding}} and {{Visualization}}},
  shorttitle = {{{EEG Conformer}}},
  author = {Song, Yonghao and Zheng, Qingqing and Liu, Bingchuan and Gao, Xiaorong},
  year = {2023},
  journal = {IEEE Transactions on Neural Systems and Rehabilitation Engineering},
  volume = {31},
  pages = {710--719},
  issn = {1558-0210},
  doi = {10.1109/TNSRE.2022.3230250}
}
```
