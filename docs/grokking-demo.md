# Grokking Demo (Decoder-only Transformer)

用本仓库自研的 C++ `MiniTransformerLM`（Decoder-only）复现 OpenAI (Power et al., 2022) 与 Neel Nanda (2023) 的模加法**顿悟现象（Grokking）**，以及 DeepMind (Varma et al., 2023) 的**反顿悟（Ungrokking）**，并实时计算词嵌入矩阵的离散傅里叶频谱（DFT）。

## 实验设定

- **任务**：`(a + b) mod P`，按 Nanda (2023) 的 3-token 序列 `[a, b, =] -> c` 喂给 Decoder-only Transformer；利用 `MiniTransformerLM` 的 `ignore_prefix = 2` 只在 `=` 位置计算交叉熵与梯度。
- **默认教学尺寸**（Release 模式 + 多线程约 1 分钟跑完）：
  - `P = 31`（共 961 题，60% 训练 577 题 / 40% 未见测试 384 题）
  - 1 层 Decoder Block，`model_dim = 24`，`head_num = 4`，`feed_forward_dim = 128`，`use_layer_norm = false`
  - 全量 batch AdamW（`lr = 0.004`，解耦 `weight_decay = 2.5`，`beta2 = 0.98`），700 epochs

## 编译与运行

在 `src/` 目录下构建（强烈建议 Release 模式）：

```bash
cd src
./build.sh false Release
./bin/grokking
```

### 复现反顿悟（Ungrokking）

先跑完顿悟，再把训练集砍到 40 题续训 600 步：

```bash
./bin/grokking --epochs 1500 --ungrok-epochs 600 --ungrok-samples 40 --log-every 150
```

### 实测记录（Release，16 线程）

| 阶段 | Epoch | 训练准确率 | 测试准确率 | 权重 L2 | 前 5 傅里叶能量占比 | 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| 初始化 | 0 | 3.5% | 3.6% | 15.25 | 41.9% | 0.4s |
| 背题爬坡 | 300 | 100.0% | 68.8% | 16.73 (见顶) | 79.5% | 26.3s |
| **顿悟跃升** | **450** | **100.0%** | **98.2%** | **14.75 (回落)** | **92.3%** | **39.2s** |
| **稳定泛化** | **600** | **100.0%** | **99.2%** | **13.61** | **95.3%** | **52.1s** |
| 砍题续训（反顿悟） | 1650 | 100.0% | 12.9% | 12.47 | 80.4% | +3.0s |
| 反顿悟退化完成 | 2100 | 100.0% | 6.2% | 12.41 | 67.6% | +12.0s |

顿悟完成后，嵌入矩阵仅靠 `k=12` (42.2%) 与 `k=9` (39.6%) 两个频率就占据了超过 81% 的非直流能量；砍小训练集后，优化器为了省权重代价主动拆掉傅里叶电路，权重 L2 进一步跌至 12.41，测试准确率从 98.7% 跌回 6.2%。

### 论文原版满配参数（耗时较长）

如需按 OpenAI (2022) / Nanda (2023) 原论文尺寸在纯 CPU 上后台复现，可直接传参：

```bash
./bin/grokking --prime 97 --train-ratio 0.5 --model-dim 128 --head-num 4 \
  --feed-forward-dim 512 --block-num 2 --epochs 15000 --learning-rate 0.001 \
  --weight-decay 1.0 --log-csv grokking_p97.csv
```
