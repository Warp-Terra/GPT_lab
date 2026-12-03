# 张量形状与缩写表

这份表解释代码里最常见的维度缩写。看到 `[B, T, V]`、`[B, T, C]` 时，先回来查一下。

## 1. B / T / V / C

| 符号 | 名称 | 含义 | 本项目的值 |
|---|---|---|---|
| **B** | batch size | 一次并行处理多少条独立序列 | `inspect_data.py` 用 4；训练默认 64 |
| **T** | time / sequence length / block_size | 每条序列有多少个 token（上下文长度） | 数据检查用 32；训练默认 128 |
| **V** | vocabulary size | 词表大小，也就是每个位置有多少个候选 token | 65（字符级 Tiny Shakespeare） |
| **C** | hidden size / n_embd | 每个 token 被表示成多长的向量 | M2 Bigram 没有 C；M5 Mini-GPT 约 192 |

一句话：

```text
B = 几行
T = 每行多长
V = 每个位置有几个候选 token
C = 每个 token 用多长的向量表示
```

### 1.1 初始化参数 vs 运行时维度

| 名称 | 在哪里出现 | 含义 | 本项目的值 |
|---|---|---|---|
| `vocab_size` | 模型 `__init__` | **V**，词表大小，由 tokenizer 决定 | 65 |
| `block_size` | 模型 `__init__` | **最大 T**，允许的上下文长度 | 128 |
| `batch_size` | `TrainConfig` / `get_batch` | **B**，运行时一次取几条序列 | 64 |
| `T` | `get_batch` / `forward` | 实际序列长度，必须 ≤ `block_size` | 训练时等于 `block_size` |

例子：

```python
model = BigramLanguageModel(vocab_size=65, block_size=128)
model.token_embedding.weight.shape  # [65, 65]
```

- `vocab_size=65` 决定表的形状和输出 logits 的最后一维；
- `block_size=128` 在 Bigram 里不改变表的大小，只用于 `generate` 裁剪输入；
- 在 GPT 里，`block_size` 会决定 positional embedding 表的形状 `[block_size, n_embd]`，也会限制 attention 的最大长度。

## 2. 常见形状

| 形状 | 含义 | 出现在哪里 |
|---|---|---|
| `[B, T]` | 一个 batch 的 token id | `x`、`y`、模型输入 |
| `[B, T, V]` | 每个位置对 V 个 token 的 logits | Bigram/GPT 输出 |
| `[B, T, C]` | 每个位置一个 C 维隐藏向量 | GPT 的 Transformer block |
| `[B, T, T]` | 每个位置对 T 个位置的注意力分数 | self-attention |
| `[V, V]` | Bigram 的“当前 token → 下一个 token logits”表 | `BigramLanguageModel` |
| `[V, C]` | GPT 的 token embedding 表 | M5 |
| `[C, V]` | GPT 的 LM Head 权重 | M5，常与 token embedding 绑定 |

## 3. 一个具体例子

`inspect_data.py` 打印过：

```text
x shape: (4, 32) torch.int64
y shape: (4, 32) torch.int64
```

含义：

- `B = 4`：一次取 4 条序列；
- `T = 32`：每条序列 32 个字符；
- 所以 `x` 是 4 行、每行 32 个 token id。

送进 Bigram 后：

```text
x: [4, 32]
  → embedding: [4, 32, 65]
  → logits:    [4, 32, 65]
```

含义：

- 对 4 条序列、每条 32 个位置，每个位置都输出 65 个分数；
- 每个位置的 65 个分数对应“下一个字符是词表中哪个字符”。

再把 `logits` 和 `y` 做交叉熵：

```text
logits: [4, 32, 65] → view(-1, 65) → [128, 65]
y:      [4, 32]     → view(-1)     → [128]
```

`B × T = 4 × 32 = 128`，所以这个 batch 一次产生 **128 个 next-token 预测任务**。

## 4. 一个类比

把训练想成做题：

- `B`：一次发几道题（几行）；
- `T`：每道题有几个空；
- `V`：每个空有几个选项；
- `[B, T, V]`：每道题、每个空、每个选项的得分。

模型要做的，就是在每个空上把正确选项的分数抬高。

## 5. 不要把 V 和 C 搞混

- `V` 是**词表大小**，是分类的类别数；
- `C` 是**隐藏向量维度**，是模型内部表示的长度。

```text
[B, T, V]  # logits：每个位置对 65 个 token 的分数
[B, T, C]  # hidden：每个位置一个 192 维向量
```

Bigram 没有 `C`，因为它直接从 `[B, T]` 查表得到 `[B, T, V]`；GPT 会先把 token 变成 `[B, T, C]`，经过多层 Transformer，再用 LM Head 变成 `[B, T, V]`。
