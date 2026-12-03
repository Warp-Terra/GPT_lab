# M3：单头因果自注意力

M3 只做一件事：**让每个位置根据前面的 token 决定该关注谁**。这是 GPT 最核心的组件。

## 1. 为什么需要 attention

Bigram 只能看当前一个字符：

```text
当前 token 'h' → 预测下一个 token
```

它不知道前面的 `'t'`，所以学不到 `"th" → "e"`。

Attention 让每个位置可以聚合前面的信息：

```text
当前位置 i 可以看 0..i 的所有位置，
然后决定把哪些位置的信息加权汇总到自己身上。
```

## 2. Q / K / V 的直觉

输入 `x: [B, T, C]`，用三个不同的线性变换得到：

```text
Q = x @ Wq   # Query：我在找什么
K = x @ Wk   # Key：我有什么
V = x @ Wv   # Value：我能提供什么信息
```

| 名称 | 类比 | 作用 |
|---|---|---|
| Query | 你在搜索框里输入的关键词 | 当前 token 想找什么 |
| Key | 每篇文章的标题/标签 | 每个 token 能提供什么 |
| Value | 文章正文 | 真正被聚合的信息 |

为什么需要三个不同的变换？因为“我想找什么”“我能提供什么”“我实际提供什么”是三种不同的角色。如果共用同一个矩阵，表达能力会受限。

## 3. 公式和张量形状

```text
Q, K, V: [B, T, H]

scores = Q @ K^T / sqrt(H)          # [B, T, T]
scores = scores + causal_mask       # 未来位置 = -inf
weights = softmax(scores, dim=-1)   # [B, T, T]
out = weights @ V                   # [B, T, H]
```

完整公式：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(H) + mask) V
```

形状流：

```text
x:      [B, T, C]
Q/K/V:  [B, T, H]
scores: [B, T, T]
weights:[B, T, T]
out:    [B, T, H]
```

- `B`：batch size；
- `T`：序列长度；
- `C`：输入维度 `n_embd`；
- `H`：单头 `head_size`。

## 4. 为什么除以 sqrt(H)

点积 `q · k` 是 H 个数相乘再相加。H 越大，点积的方差越大，logits 的绝对值越大。

如果不缩放：

- softmax 会变得非常尖锐；
- 最大项接近 1，其余接近 0；
- 梯度会变得很小，训练不稳定。

除以 `sqrt(H)` 可以把方差拉回大约 1，让 softmax 处于比较平滑的范围。

## 5. Causal mask

GPT 是 decoder-only，位置 i 只能看 `0..i`，不能看未来。

构造下三角矩阵：

```text
tril = [[1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1]]
```

`scores.masked_fill(tril == 0, -inf)`：

```text
位置 0 只能看 0
位置 1 能看 0, 1
位置 2 能看 0, 1, 2
...
```

为什么用 `-inf` 而不是 0？

- softmax 的输入是 `-inf` 时，`exp(-inf) = 0`，未来位置概率正好为 0；
- 如果在 softmax **之后**再把上三角设为 0，每行概率和就不再是 1，需要重新归一化；
- 所以 mask 必须在 softmax **之前**。

## 6. softmax 和 dropout

```python
weights = F.softmax(scores, dim=-1)
weights = self.dropout(weights)
out = weights @ v
```

- 每一行 weights 的和为 1；
- dropout 只在训练时生效，评估时 `model.eval()` 关闭；
- 因此测试“行和为 1”时要用 `.eval()`。

## 7. 单头 vs 多头

M3 只实现单头：

```text
一个 Q/K/V 投影，一个 head_size
```

M4 会扩展成多头：

```text
n_head 个独立的单头 attention
→ 每个输出 [B, T, head_size]
→ concat 成 [B, T, n_embd]
→ 再过输出投影
```

多头让模型可以同时关注不同类型的关系（例如语法、位置、指代等）。

## 8. 实际玩具输出

`attention_sandbox.py` 用 8 个 token、`n_embd=16`、`head_size=16` 运行，得到：

```text
x shape      : (1, 8, 16)
out shape    : (1, 8, 16)
weights shape: (1, 8, 8)

row sums: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
upper triangle max: 0.0
```

矩阵示例（每一行是一个 query）：

```text
           T      h      e             c      a      t      !
   T   1.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000
   h   0.541  0.459  0.000  0.000  0.000  0.000  0.000  0.000
   e   0.514  0.260  0.225  0.000  0.000  0.000  0.000  0.000
       0.313  0.218  0.205  0.265  0.000  0.000  0.000  0.000
   c   0.142  0.131  0.219  0.290  0.219  0.000  0.000  0.000
   a   0.289  0.180  0.124  0.097  0.103  0.207  0.000  0.000
   t   0.075  0.175  0.248  0.073  0.227  0.069  0.132  0.000
   !   0.157  0.164  0.095  0.094  0.122  0.091  0.198  0.078
```

观察：

- 第 0 行只有第 0 列有值；
- 第 1 行只有第 0、1 列有值；
- 上三角全为 0；
- 每行和为 1。

热图保存在：

```text
logs/01_mini_gpt/attention.png
```

## 9. 常见错误

| 错误 | 后果 | 正确做法 |
|---|---|---|
| mask 在 softmax 之后 | 行和不再为 1 | mask 在 softmax 之前 |
| mask 用 0 而不是 `-inf` | 未来位置仍有概率 | 用 `-inf` |
| `K` 忘记转置 | 形状不对 | `k.transpose(-2, -1)` |
| 忘记除以 `sqrt(H)` | softmax 过尖、梯度小 | 缩放 |
| 忘记 `model.eval()` | dropout 影响权重和 | 评估/可视化时 eval |
| `T > block_size` | mask 越界 | 明确报错 |

## 10. 阅读顺序

1. `gpt_lab/models/attention.py`：Q/K/V、缩放、mask、softmax。
2. `tests/test_attention.py`：形状、行和、上三角、因果性。
3. `attention_sandbox.py`：玩具矩阵和热图。
4. `docs/glossary.md`：B/T/V/C 定义。

## 11. 学习检查点

- Q、K、V 分别可以类比成什么？为什么需要三个不同的线性变换？
- 为什么除以 `sqrt(H)`？不除会怎样？
- 为什么 mask 用 `-inf` 而不是 0？
- 为什么 mask 必须在 softmax 之前？
- 为什么注意力矩阵的每一行和为 1？
- 输出形状是什么？和输入相比少了什么维度？
- 为什么单头 attention 还不够，需要多头？

## 12. 当前状态

- 单头 attention 已实现；
- 6 个单元测试通过；
- 玩具注意力矩阵和热图已生成；
- 尚未进入多头、FFN、Transformer Block（M4）。
