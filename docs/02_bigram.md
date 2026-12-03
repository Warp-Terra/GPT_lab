# M2：Bigram 基线

M2 的目标不是做出一个好模型，而是**用最简单的语言模型跑通完整训练闭环，建立 loss 基线**。

## 1. Bigram 是什么

Bigram 只根据当前字符预测下一个字符：

```text
当前字符 "h" → 下一个字符的 65 维 logits
```

实现上就是一张 `[vocab_size, vocab_size]` 的 embedding 表：

```text
行：当前 token（65 个）
列：下一个 token 的 logits（65 个）
```

例如：

- 第 `'q'` 行：`'u'` 的 logit 会比较高；
- 第 `' '` 行：常见字母的 logit 比较高。

它没有：

- 隐藏层；
- attention；
- 位置编码；
- Transformer block；
- 上下文（只能看当前一个字符）。

参数只有：

```text
65 × 65 = 4,225
```

## 2. 为什么先做 Bigram

1. **控制变量**：如果 bigram 都不收敛，问题在数据或训练循环，不在 attention。
2. **建立基线**：均匀分布时交叉熵是 `ln(65) ≈ 4.174`；bigram 预计降到 2.4～2.6；后面 GPT 的 loss 要和它比。
3. **验证训练基础设施**：`get_batch → forward → cross_entropy → backward → AdamW → eval → generate → checkpoint`。
4. **让上下文的价值可量化**：M3 加上 causal self-attention 后，loss 应该低于 bigram。

## 3. 模型结构

```python
self.token_embedding = nn.Embedding(vocab_size, vocab_size)
logits = self.token_embedding(idx)  # [B, T, V]
```

注意：这里的 embedding 不是 GPT 的 token embedding。

| | Bigram | GPT |
|---|---|---|
| Embedding 形状 | `[V, V]` | `[V, n_embd]` |
| 输出 | 直接是下一个 token 的 logits | 隐藏向量 `[B,T,n_embd]` |
| 后续 | 没有 | attention + FFN + LM Head |
| 上下文 | 1 个字符 | `T` 个字符 |

`B`、`T`、`V`、`C` 的统一定义见 [`docs/glossary.md`](glossary.md)。

### 3.1 网络结构图

```text
idx: [B, T]  (int64 token id)
        │
        ▼
nn.Embedding(V, V)          # 可学习矩阵 W，形状 [V, V]
        │                    # 第 i 行 W[i, :] = 当前 token 是 i 时，下一个 token 的 logits
        ▼
logits: [B, T, V]
        │
        ├─ 训练：F.cross_entropy(logits.view(-1, V), y.view(-1))
        └─ 生成：取最后一个位置 logits[:, -1, :] → softmax / temperature → 采样
```

### 3.2 等价于一个单层线性层

从数学上看，它等价于：

```text
one_hot(idx) [B, T, V]  @  W [V, V]  →  logits [B, T, V]
```

- `nn.Embedding` 实际做的是查表，不是真的做矩阵乘法；
- 但它和“one-hot 输入 + 无 bias 的线性层”是等价的；
- 没有激活函数，没有 LayerNorm，没有 dropout，没有残差。

所以它是最简单的神经语言模型：**输入一个 token，查表得到下一个 token 的分数**。

### 3.3 参数矩阵的行和列

设 `W` 是 `[V, V]` 的矩阵：

- `W[i, j]`：当前 token 是 `i` 时，下一个 token 是 `j` 的 logit；
- 第 `i` 行：给定当前 token `i`，下一个 token 的完整分布（未归一化）；
- 第 `j` 列：token `j` 作为“下一个 token”的受欢迎程度。

这个矩阵**不是对称的**：

```text
W['q', 'u'] 很高   # q 后面经常是 u
W['u', 'q'] 不一定高
```

训练时，只有当前 token 对应的行会被更新。因此：

- 高频字符的行会被充分训练；
- 罕见字符的行更新次数少，学得差。

### 3.4 block_size 在 Bigram 里做什么

Bigram 不使用上下文，所以 `block_size` 不参与计算。

它只在 `generate` 里用于裁剪输入长度，保持和后面 GPT 的接口一致。真正的上下文建模要等到 M3 的 causal self-attention。

### 3.5 这张表是概率吗？代表“亲密度”吗？

表里存的**不是直接的概率，而是 logits（分数）**。对每一行做 softmax 后才得到概率：

```text
P(next = j | current = i) = softmax(W[i, :])[j]
```

所以：

- `W[i, j]`：当前 token 是 `i` 时，下一个 token 是 `j` 的分数；
- 每一行 softmax 后，概率和为 1；
- 表是**有方向的**：`W['q', 'u']` 高，不代表 `W['u', 'q']` 也高；
- 它描述的是“相邻一步的转移倾向”，可以类比成“当前字符后面更可能接哪个字符”；
- 它不是通用的语义相似度，也不是 GPT 的 token embedding。

一个重要的局限：

```text
它学不到 "th" -> "e"
```

因为当前 token 只有 `'h'`，它不知道前一个字符是 `'t'`。它只能学：

```text
"h" -> "e" / " " / "a" ...
```

也就是说，Bigram 是一个**一阶马尔可夫模型**：只依赖当前一个 token，不依赖更长的上下文。

## 4. Loss

训练目标仍然是 next-token prediction：

```text
x:  h  e  l  l
y:  e  l  l  o
```

模型输出 `logits: [B, T, V]`，展平成 `[B*T, V]`，和 `targets: [B*T]` 做交叉熵：

```python
loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
```

初始时 embedding 接近随机，模型对 65 个字符近似均匀，所以 loss 接近：

```text
ln(65) ≈ 4.174
```

## 5. 训练循环

```python
for step in range(max_steps):
    if step % eval_interval == 0:
        train_loss = estimate_loss(model, dataset, config, "train")
        val_loss = estimate_loss(model, dataset, config, "val")

    x, y = dataset.get_batch("train", batch_size, block_size, device)
    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
```

默认配置：

| 参数 | 值 |
|---|---|
| batch_size | 64 |
| block_size | 128 |
| max_steps | 2000 |
| eval_interval | 200 |
| eval_iters | 100 |
| learning_rate | 1e-3 |
| weight_decay | 0.01 |
| grad_clip | 1.0 |
| seed | 1337 |

## 6. 生成

```python
idx = tokenizer.encode("ROMEO:")
out = model.generate(idx, max_new_tokens=300, temperature=1.0)
text = tokenizer.decode(out[0].tolist())
```

- `temperature=0`：每次取 argmax，确定性输出；
- `temperature=1`：按概率采样，更多样但更乱；
- bigram 只能看当前字符，所以生成的是字符级“乱码”，但字符、空格、标点都应合法。

## 7. Checkpoint

保存内容：

```python
{
    "model_state_dict": model.state_dict(),
    "metadata": {
        "model": "bigram",
        "vocab_chars": [...],
        "train_config": {...},
    },
}
```

`vocab_chars` 必须和 checkpoint 一起保存，否则加载后无法保证 id 映射一致。

## 8. 局限

- 没有上下文，只能学单个字符的转移频率；
- 学不到 `"th"`、`"the"` 这种多字符组合；
- 生成不连贯，只适合作为 baseline；
- 不能替代 M3-M5 的 attention / Transformer。

## 9. 阅读顺序

1. `gpt_lab/models/bigram.py`：模型结构、forward、generate。
2. `gpt_lab/training/trainer.py`：评估、训练循环、checkpoint。
3. `gpt_lab/inference/generate.py`：prompt → token → 生成 → 解码。
4. `train_bigram.py`：把数据、模型、训练、生成串起来。
5. `tests/test_bigram.py`、`tests/test_trainer.py`、`tests/test_generate.py`。
6. `experiments/01_mini_gpt/RESULTS.md`：实际训练结果（待运行）。

## 10. 学习检查点

- Bigram 的 `[65, 65]` 表每一行代表什么？
- 为什么初始 loss 接近 `ln(65)`？
- 为什么 bigram 也算语言模型？
- 为什么 bigram 不需要 causal mask？
- 这个 baseline 对后面的 GPT 有什么用？
- Bigram 的根本局限是什么？
- 为什么 checkpoint 里要保存 `vocab_chars`？

## 11. 当前状态

代码与单元测试已完成；**正式训练尚未运行**，等待用户确认后执行 `train_bigram.py`，再把实际 loss、样例、耗时和显存写入 `experiments/01_mini_gpt/RESULTS.md`。
