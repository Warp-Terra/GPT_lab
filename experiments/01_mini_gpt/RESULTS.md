# Phase 1 实验记录

本文件记录实际运行结果。配置、loss、样例、耗时和显存都应与对应 checkpoint 和日志一致。

## M1：数据与 Tokenizer

| 项目 | 结果 |
|---|---|
| 数据集 | Tiny Shakespeare |
| 总字符数 | 1,115,394 |
| train 字符数 | 1,003,854 |
| val 字符数 | 111,540 |
| 词表大小 | 65 |
| SHA256 | `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` |
| 测试 | 22 passed |

## M2：Bigram 基线

**状态：代码与单元测试完成；正式训练尚未运行，等待用户确认。**

### 计划配置

| 参数 | 值 |
|---|---|
| 模型 | Bigram（`nn.Embedding(65, 65)`） |
| 参数量 | 4,225 |
| batch_size | 64 |
| block_size | 128 |
| max_steps | 2000 |
| eval_interval | 200 |
| eval_iters | 100 |
| learning_rate | 1e-3 |
| weight_decay | 0.01 |
| grad_clip | 1.0 |
| seed | 1337 |

### 实际结果（训练后填写）

| 指标 | 值 |
|---|---|
| 初始 train loss | 待运行 |
| 初始 val loss | 待运行 |
| 最终 train loss | 待运行 |
| 最终 val loss | 待运行 |
| 训练耗时 | 待运行 |
| GPU 显存峰值 | 待运行 |
| checkpoint | `checkpoints/mini_gpt/bigram.pt` |

### 生成样例（训练后填写）

```text
待运行
```
