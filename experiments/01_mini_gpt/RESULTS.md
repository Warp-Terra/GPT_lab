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

**状态：正式训练已完成（2000 步）；checkpoint 可独立加载并生成。**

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

### 实际结果

| 指标 | 值 |
|---|---|
| 初始 train loss（step 0） | 4.7271 |
| 初始 val loss（step 0） | 4.7236 |
| 最终 train loss（step 2000） | 2.9147 |
| 最终 val loss（step 2000） | 2.9263 |
| 训练耗时 | 26.72 秒 |
| GPU 显存峰值 | 未单独记录（模型仅 4,225 参数，占用很小） |
| checkpoint | `checkpoints/mini_gpt/bigram.pt` |
| 日志 | `logs/01_mini_gpt/bigram_log.csv` |
| loss 曲线 | `logs/01_mini_gpt/bigram_loss.png` |

备注：

- 初始 loss 是 4.727，而不是理论上的 `ln(65) ≈ 4.174`。原因是 `nn.Embedding` 默认随机初始化，初始 logits 不是接近 0；如果零初始化，初始 loss 才会接近均匀分布。
- 最终 val loss 2.926 明显低于初始值，但高于预期的 2.4～2.6，可能还没有完全收敛。当前学习重点是 Transformer 架构，训练调参暂不展开。
- checkpoint 已独立加载验证：用保存的 `vocab_chars` 重建 tokenizer 后，可以正常生成。

### 生成样例

```text
ROMEO:Cllg?ORkRO:
wcowf,ST;OLOL, btKEba!POFobobeAUGe.aSGJO-3 my:C?YIUauss:LVXEthaiNusqhath$.tSacedXENDoates w3crd RWk,f'sta--mzotom:
Yow&$FMOUf isth bHED!$WhKI!
WARCeg ireeYERINmin lxtiHetidrov Es, atenWk p.
Gor.
Swabo!
elIlind meal.
-huD3SPSchiry:CUEORMaisspllw y. w'sBoUSIknBoTotYelgCIEJMk:CIll,SPliltSPk
```

这是字符级 bigram 的典型输出：字符、空格、标点都合法，但没有连贯语义。
