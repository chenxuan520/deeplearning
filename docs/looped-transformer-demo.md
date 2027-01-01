# Looped Transformer Demo (`looped_transformer` & `mini_lm --loop-num`)

本仓库在 `TransformerDecoder` 与 `MiniTransformerLM` 中原生实现了 **Looped Transformer（循环深度 Transformer）**：

- **共享权重循环前向**：`TransformerDecoder::ForwardLooped`（`src/deeplearning/transformer/transformer_decoder.cpp`），支持每圈注入原始输入（`h^(k+1) = Blocks(h^(k) + x_embed)`）或不注入（`h^(k+1) = Blocks(h^(k))`），并记录每圈隐状态与 `delta_h = RMS(h^(k) - h^(k-1))`。
- **精确 BPTT + 激活重计算**：`TransformerDecoder::BackwardAccumulate` 沿循环步展开反向传播，对早期循环按需重算激活并把每一圈的梯度累加到同一套共享权重上；支持截断反传（`truncated_bptt_steps_`）与随机圈数训练（`min_train_loops_`）。已通过双精度数值梯度检验（输入与共享权重相对误差 `< 1e-8`，见 `src/test/transformer/gradient_check_test.h`）。
- **Logit Lens 与收敛早停**：`MiniTransformerLM::ForwardWithLoopTrace` 逐圈投影每步隐状态到词表概率，支持按 `delta_h < threshold` 早停。
- **模型持久化兼容**：`MiniTransformerLMLoader` 以可选尾部扩展块 `MTLMLP1` 保存循环配置，不影响旧 `.param` 文件兼容性。

## 1. 指针追踪对比实验 (`./bin/looped_transformer`)

在 `src/` 目录下构建并运行：

```bash
./build.sh false Release
./bin/looped_transformer
```

常用参数：

- `--nodes <int>` / `--hops <int>`：图节点数与指针跳数（默认 6 节点 3 跳，按置换图严格划分训练/测试集）
- `--loops <int>`：循环圈数 `K`（默认 4）
- `--inject-input <0|1>`：是否每圈注入 `x_embed`（默认 1）
- `--min-train-loops <int>`：随机采样循环圈数下界（`0` 表示固定 `K`）
- `--truncated-bptt <int>`：截断反传步数 `m`（`0` 表示全圈反传）
- `--trace-loops <int>` / `--early-stop-delta <double>`：Logit Lens 展示圈数与收敛早停阈值

## 2. 在《三国演义》语料上用 `mini_lm` 评测

`mini_lm` 的 `init` 支持 `--loop-num`、`--loop-inject-input`、`--truncated-bptt`、`--min-train-loops`，同时新增 `eval` 子命令计算未见验证集 Loss 与 Perplexity：

```bash
./bin/mini_lm init --model sanguo_loop.param --corpus-file train.txt \
  --tokenizer utf8-char --backbone decoder \
  --model-dim 32 --head-num 2 --feed-forward-dim 128 \
  --block-num 1 --loop-num 3 --context-size 16 --rand-seed 42

./bin/mini_lm train --model sanguo_loop.param --corpus-file train.txt \
  --epochs 10 --batch-size 32 --thread-num 8 --sample-stride 16 \
  --learning-rate 0.005 --no-checkpoint --skip-final-eval

./bin/mini_lm eval --model sanguo_loop.param --corpus-file val.txt --sample-stride 16
```

### 本机实测对照（《三国演义》语料，同配置 `d=32, h=2, ffn=128, ctx=16, seed=42`，`eval` 统一 16 字窗口）

**① 小语料（2.4 万字训练 / 5,802 字未见验证，vocab=1,890，10 epochs，过拟合区）：**

| 配置 | 权重文件 | 耗时 | 训练集 PPL | 未见验证集 PPL |
|---|---:|---:|---:|---:|
| Standard 1L (`B=1, K=1`) | 1.1 MB | 40 s | 22.8 | 521.6 |
| Looped 1L × 2 (`B=1, K=2`) | 1.1 MB | 39 s | 28.1 | **492.8** |
| Looped 1L × 3 (`B=1, K=3`) | 1.1 MB | 35 s | 31.7 | **494.0** |
| Standard 3L (`B=3, K=1`) | 1.3 MB | 37 s | 199.2 | 451.3（Post-LN 3 层未收敛） |

**② 较大语料（12 万字训练 / 9,934 字未见验证，vocab=2,935，5 epochs，非过拟合区）：**

| 配置 | 耗时 | 训练集 PPL | 未见验证集 PPL |
|---|---:|---:|---:|
| Standard 1L (`B=1, K=1`) | 44 s | **64.3** | **213.2** |
| Looped 1L × 2 (`B=1, K=2`) | 42 s | 75.8 | 221.0 |
| Looped 1L × 3 (`B=1, K=3`) | 41 s | 82.7 | 215.9 |
| Standard 3L (`B=3, K=1`) | 40 s | 317.3 | 358.1（Post-LN 3 层收敛慢） |

**实测结论：**
- 在**纯文言续写（知识/搭配记忆型任务）**上，大样本非过拟合区里 Looped 并不会超过同参数 Standard 1L（`215.9` vs `213.2`）——这直接印证了“循环增加组合深度、不增加半字节知识容量”的权衡；
- 但在**小样本过拟合区**，共享权重带来了温和的正则化效应（验证 PPL 降约 5.5%）；
- 相比本仓库的 **3 层 Post-LN** 堆叠，同有效深度的 `Looped 1L × 3` 借助每圈 `x_embed` 注入更快收敛，且省去 2/3 Block 参数。
