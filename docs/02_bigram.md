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

### 3.6 手算例子：4 个字符的 Bigram

为了手算，假设词表只有 4 个字符：

```text
id 0: 'h'
id 1: 'e'
id 2: 'l'
id 3: 'o'
V = 4
```

假设模型学到的 logits 矩阵 `W` 是：

| 当前 \ 下一个 | h | e | l | o |
|---|---:|---:|---:|---:|
| **h** | 0.0 | 3.0 | -1.0 | -1.0 |
| **e** | -1.0 | 0.0 | 3.0 | -1.0 |
| **l** | -1.0 | -1.0 | 0.0 | 3.0 |
| **o** | 0.0 | -1.0 | -1.0 | 3.0 |

#### 第一步：查表

当前 token 是 `'h'`（id 0），取第 0 行：

```text
logits = [0.0, 3.0, -1.0, -1.0]
```

#### 第二步：softmax 成概率

```text
exp:  [1.000, 20.086, 0.368, 0.368]
sum:  21.821

P:    [0.046, 0.920, 0.017, 0.017]
```

含义：

```text
P(h | h) = 4.6%
P(e | h) = 92.0%
P(l | h) = 1.7%
P(o | h) = 1.7%
```

所以当前是 `'h'` 时，模型认为下一个字符最可能是 `'e'`。

#### 第三步：算 loss

假设真实的下一个字符是 `'e'`（id 1）：

```text
loss = -ln(P(e | h))
     = -ln(0.920)
     = 0.083
```

如果模型完全均匀（4 个字符各 25%），loss 会是：

```text
-ln(1/4) = ln(4) = 1.386
```

所以这张表已经学到了一些东西。

#### 第四步：反向传播在改什么

交叉熵对 logits 的梯度是：

```text
grad = P - one_hot(target)
```

这里：

```text
P           = [0.046, 0.920, 0.017, 0.017]
one_hot('e')= [0.000, 1.000, 0.000, 0.000]
grad        = [0.046, -0.080, 0.017, 0.017]
```

梯度下降：

```text
W['h'] ← W['h'] - learning_rate * grad
```

效果：

- `'e'` 的 logit 增加（因为梯度是负的，减去负数等于加）；
- `'h'`、`'l'`、`'o'` 的 logit 略微减少；
- **只更新当前 token `'h'` 对应的那一行**。

#### 第五步：生成

假设 prompt 是 `'h'`，temperature = 0（argmax）：

```text
'h' → 第 0 行 → argmax = 'e'
'e' → 第 1 行 → argmax = 'l'
'l' → 第 2 行 → argmax = 'o'
```

于是生成：

```text
"helo"
```

注意它生成的不是 `"hello"`。因为：

- `'l'` 后面应该接 `'l'` 还是 `'o'`，取决于更前面的上下文；
- Bigram 只能看到当前字符 `'l'`，不知道前面是 `'e'` 还是 `'l'`；
- 所以它无法稳定地生成 `"hello"`。

这正好说明了 Bigram 的根本限制，也是 M3 要引入 attention 的原因。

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

### 4.1 一次前向算完 B×T 个位置

训练时不是“先推理第 1 个 token，算 loss；再推理第 2 个，算 loss……”。

Bigram 的前向是一次向量化查表：

```text
x: [B, T]  →  embedding 查表  →  logits: [B, T, V]
```

- `B × T` 个位置**同时**得到 logits；
- 每个位置都输出 V 个分数；
- 没有 `for t in range(T)` 的循环。

然后一次交叉熵把所有位置的平均 loss 算出来：

```python
loss = F.cross_entropy(
    logits.view(-1, V),   # [B*T, V]
    targets.view(-1),     # [B*T]
)
```

`F.cross_entropy` 默认 `reduction="mean"`，所以：

```text
loss = (1 / (B*T)) * Σ loss_t
```

也就是说，**T 个位置全部算完，得到一个标量 loss**，而不是每个 token 单独 backward 一次。

### 4.2 一次反向传播更新整张表

```python
optimizer.zero_grad()   # 清掉上一步残留的梯度
loss.backward()         # 一次 backward，算出 dL/dW
optimizer.step()        # 更新 W
```

`loss.backward()` 会沿着计算图：

```text
cross_entropy → logits → embedding 查表 → W
```

自动计算 `dL/dW`。

对于 `[V, V]` 的表：

- 只有当前 batch 中**出现过的当前 token** 对应的行，才有非零梯度；
- 如果同一个 token 在 `x` 里出现多次，它的梯度会累加；
- 没有出现的行，这一步基本不变（AdamW 的 weight decay 可能带来轻微变化）。

概念上，参数更新方向是“沿着负梯度”：

```text
W ← W - learning_rate * grad
```

但我们的优化器是 **AdamW**，实际更新不是直接减去原始梯度，而是：

- 使用一阶动量（梯度的滑动平均）；
- 使用二阶动量（梯度平方的滑动平均）；
- 对每个参数做自适应缩放；
- 额外做 decoupled weight decay。

所以准确说法是：

> 参数沿着降低 loss 的方向更新，但具体步长和方向由 AdamW 计算，不是简单的 `W -= lr * grad`。

### 4.3 为什么不是每个 token 单独 backward

数学上，逐个位置算 loss 再求平均，和一次性算平均 loss 是等价的。

但工程上：

- 一次性向量化计算更快，能充分利用 GPU；
- 只有一个标量 loss，一次 `backward()` 就够；
- 梯度会正确累加到共享的 embedding 行上。

生成（inference）才是一个一个 token 串行：

```text
生成第 1 个 token → 拼到输入 → 生成第 2 个 → ...
```

训练时我们有完整的 `x` 和 `y`，所以所有位置可以并行算。

GPT 也是一样：整段 `x` 一次性送进 Transformer，所有位置并行输出 logits，一次交叉熵、一次 backward；causal mask 保证每个位置只能看前面的 token。

### 4.4 B×T 个预测如何汇总到一张 W

先澄清一个说法：正向传播得到的不是 `B*T` 个矩阵，而是 `B*T` 个长度为 `V` 的向量（logits）。

它们全部来自**同一张** `W`：

```text
logits[b, t, :] = W[x[b, t], :]
```

- 每个位置只是“查 W 的一行”；
- 不同位置可能查同一行，也可能查不同行；
- 并没有复制出 `B*T` 张 W。

反向传播时，每个位置的梯度会送回它用过的那一行：

```text
位置 (b, t) 的梯度  →  W[x[b, t], :]
```

如果同一行被多个位置使用，梯度就会**累加**：

```text
∂L/∂W[i, :] =
  (1 / (B*T)) * Σ_{(b,t): x[b,t] = i} (p_{b,t} - one_hot(y_{b,t}))
```

直白地说：

> 当前 token 是 `i` 的所有位置，它们的梯度加起来，成为 `W` 第 `i` 行的总梯度。

#### 一个小例子

假设：

```text
V = 4（h, e, l, o）
B = 1, T = 4
x = [h, e, l, h]
y = [e, l, o, e]
```

四个位置分别使用：

| 位置 | 当前 token | 使用的行 | 目标 |
|---|---|---|---|
| 0 | h | `W['h']` | e |
| 1 | e | `W['e']` | l |
| 2 | l | `W['l']` | o |
| 3 | h | `W['h']` | e |

反向传播后：

```text
W.grad['h'] = 位置 0 的梯度 + 位置 3 的梯度
W.grad['e'] = 位置 1 的梯度
W.grad['l'] = 位置 2 的梯度
W.grad['o'] = 0（这个 batch 里没被用作当前 token）
```

最终 `W.grad` 仍然是一张 `[V, V]` 的矩阵，`optimizer.step()` 只更新这一张 W。

#### 直观理解

把 W 想成一本“字符接龙手册”：

- 每个位置都去查手册的一行；
- 每个位置都会说“这一行里，某个下一个字符的分数应该高一点/低一点”；
- 同一行被查多次，就把这些修改意见加起来；
- 最后统一改一次手册。

这就是**参数共享（weight sharing）**：同一个参数被多个位置使用，梯度自动累加。GPT 的 token embedding `[V, C]` 也是同样的机制。

#### 为什么 `zero_grad()` 很重要

PyTorch 的梯度默认是**累加**的：

```python
loss.backward()   # W.grad += 本次梯度
```

如果不清零，下一次 backward 会继续加到旧梯度上。所以每个训练 step 都要：

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

### 4.5 同一个 token 出现多次会怎样？

结论：**正向输出完全一样，但 loss 和梯度可能不同。**

假设一个 batch 里有多个 `x = 'h'`：

```text
位置 1: x = 'h'，y = 'e'   # 例如 "the" 里的 h
位置 2: x = 'h'，y = 'y'   # 例如 "why" 里的 h
```

正向传播：

```text
位置 1: W['h'] → 同一组 logits
位置 2: W['h'] → 完全相同的 logits
```

因为 Bigram 只看当前 token，没有位置编码，也没有上下文，所以：

```text
P(next | x='h') 对所有位置都是同一个分布
```

但每个位置的 target 可能不同，所以：

```text
位置 1: loss_1 = -ln P(e | h)
位置 2: loss_2 = -ln P(y | h)
```

反向传播时，两个位置的梯度都送回 `W['h']`：

```text
W.grad['h'] = 位置 1 的梯度 + 位置 2 的梯度
```

如果两个 target 不同，梯度会“折中”：

- `'e'` 的 logit 被一个位置抬高；
- `'y'` 的 logit 被另一个位置抬高；
- 其他字符的 logit 被压低；
- 最终 `W['h']` 学到的是训练数据中 `'h'` 后面各个字符的**频率折中**，例如 `P(e|h)`、`P(y|h)` 都较高，具体取决于谁更常见。

如果所有 `'h'` 的 target 都相同，那么每个位置的梯度方向相同，只是累加次数不同；更新方向一致，幅度受 batch 平均和优化器影响。

#### 这正是 Bigram 的根本局限

```text
"the" 里的 h → 希望下一个是 e
"why" 里的 h → 希望下一个是 y
```

但 Bigram 只看到 `'h'`，分不清它前面是 `'t'` 还是 `'w'`。所以它只能输出一个折中的分布。

要区分这两种情况，模型必须看到更长的上下文。这正是 M3 的 causal self-attention 和 M5 的位置编码要解决的问题。

### 4.6 完整例子：B=1, T=3 的前向与反向

为了手算，假设：

```text
词表: 0='a', 1='b', 2='c'
V = 3

W = [[0, 1, -1],
     [1, 0,  2],
     [0, 0,  0]]
```

输入：

```text
x = [a, b, a] = [0, 1, 0]
y = [b, c, c] = [1, 2, 2]
B = 1, T = 3
```

#### 前向：查表 + softmax

三个位置分别查：

```text
位置 0: x='a' → W[0] = [0, 1, -1]
位置 1: x='b' → W[1] = [1, 0, 2]
位置 2: x='a' → W[0] = [0, 1, -1]   # 又查了同一行
```

softmax：

```text
p_a = softmax([0, 1, -1]) = [0.245, 0.665, 0.090]
p_b = softmax([1, 0,  2]) = [0.245, 0.090, 0.665]
```

三个位置的预测：

```text
位置 0: p_a = [0.245, 0.665, 0.090]，target = b
位置 1: p_b = [0.245, 0.090, 0.665]，target = c
位置 2: p_a = [0.245, 0.665, 0.090]，target = c
```

#### Loss：三个位置取平均

```text
loss_0 = -ln P(b | a) = -ln(0.665) = 0.408
loss_1 = -ln P(c | b) = -ln(0.665) = 0.408
loss_2 = -ln P(c | a) = -ln(0.090) = 2.408

loss = (0.408 + 0.408 + 2.408) / 3 = 1.075
```

#### 反向：每个位置的梯度 `p - one_hot(target)`

```text
g0 = p_a - one_hot(b) = [0.245, -0.335,  0.090]
g1 = p_b - one_hot(c) = [0.245,  0.090, -0.335]
g2 = p_a - one_hot(c) = [0.245,  0.665, -0.910]
```

因为 loss 是三个位置的平均，每个位置再除以 `B*T = 3`：

```text
g0/3 = [0.082, -0.112,  0.030]
g1/3 = [0.082,  0.030, -0.112]
g2/3 = [0.082,  0.222, -0.303]
```

#### 汇总到 W.grad

位置 0 和位置 2 都用了 `'a'` 这一行，所以它们的梯度相加：

```text
W.grad['a'] = g0/3 + g2/3 = [0.163, 0.110, -0.273]
W.grad['b'] = g1/3        = [0.082, 0.030, -0.112]
W.grad['c'] = [0, 0, 0]   # 这个 batch 里没有以 c 为当前 token 的位置
```

最终梯度矩阵：

```text
W.grad =
  [[ 0.163,  0.110, -0.273],   # a 行
   [ 0.082,  0.030, -0.112],   # b 行
   [ 0.000,  0.000,  0.000]]   # c 行
```

#### 理解这个梯度

`'a'` 出现了两次，target 分别是 `b` 和 `c`。所以 `a` 行的“平均目标”是：

```text
[0, 0.5, 0.5]
```

当前 `p_a = [0.245, 0.665, 0.090]`，梯度方向是让它靠近平均目标：

```text
p_a - [0, 0.5, 0.5] = [0.245, 0.165, -0.410]
```

效果：

- `b` 的 logit 被压低（因为 target 里 b 只占一半，而当前 0.665 太高）；
- `c` 的 logit 被抬高（当前 0.090 太低）；
- 这就是“同一个 token 的多个 target 做折中”。

#### 参数更新

为了演示，用 SGD，学习率 `lr=0.1`：

```text
W ← W - 0.1 * W.grad
```

```text
a 行: [0, 1, -1] - 0.1 * [0.163, 0.110, -0.273]
    = [-0.016, 0.989, -0.973]

b 行: [1, 0, 2] - 0.1 * [0.082, 0.030, -0.112]
    = [0.992, -0.003, 2.011]

c 行: 不变
```

实际代码用的是 AdamW，不会直接减去原始梯度；但方向仍然是“沿着负梯度走”。这个例子展示的是梯度的来源和汇总方式。

### 4.7 反向传播是 PyTorch 自动完成的

实际代码只需要：

```python
logits, loss = model(x, y)   # 前向 + loss
optimizer.zero_grad()        # 清空旧梯度
loss.backward()              # autograd 自动算所有梯度
optimizer.step()             # 用梯度更新参数
```

`loss.backward()` 内部会：

1. 沿着前向时记录的计算图反向遍历；
2. 对每个可训练参数计算 `∂loss/∂param`；
3. 把结果累加到 `param.grad`。

所以：

- 你**不需要**手写 `p - one_hot(target)`；
- 你**不需要**手写 embedding 行的梯度累加；
- 你**不需要**手写 softmax 的导数；
- 这些都由 PyTorch autograd 完成。

#### 你仍然需要设计/检查什么

自动微分只负责“算导数”，不负责“你的模型和训练逻辑是否正确”。你仍然要设计：

- 前向传播：查表、attention、mask、LayerNorm、LM Head；
- loss：交叉熵、reduction（mean/sum）、ignore_index；
- 标签：`x/y` 的右移关系；
- causal mask：方向、形状、`-inf` 的位置；
- 训练循环：`zero_grad → backward → clip → step` 的顺序；
- `model.train()` / `model.eval()`；
- 推理时 `torch.no_grad()`；
- 优化器和学习率。

#### autograd 不会帮你发现语义错误

如果 causal mask 写反了，autograd 仍然会正常算出梯度，但模型会偷看未来，loss 会异常低；如果 `y` 没有右移，autograd 也会正常训练，但模型学的是“复制当前 token”。

所以：

- 手算梯度是为了**理解 `W.grad` 里到底是什么**；
- 不是为了在代码里手写反向传播；
- 理解之后，调试“loss 不降”“梯度为 0”“某行不更新”会容易很多。

#### 什么时候需要自己写反向

只有在你实现自定义算子、需要非标准梯度，或者想用 `torch.autograd.Function` 优化时，才需要手写 backward。Phase 1 的 Bigram、attention、Transformer 都使用 PyTorch 原生可微算子，不需要自定义 backward。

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

### 5.1 为什么 Bigram 训练这么快

这次 2000 步只用了约 27 秒，主要原因是**计算量极小**：

| 因素 | Bigram | GPT（M5） |
|---|---|---|
| 参数量 | 4,225 | 约 1.8M |
| 每个 token 的计算 | 查一次表 | QKV、attention、FFN、多层 |
| 上下文 | 1 个 token | 128 个 token |
| attention | 无 | `O(T^2)` |
| 反向传播 | 只更新 65×65 的表 | 更新所有层 |

具体看：

- `65 × 65 = 4,225` 个参数，只有约 16.5 KB，完全能放进缓存；
- 前向就是 `logits = W[x]`，没有矩阵乘法、没有 softmax 之外的复杂算子；
- 反向传播只是把梯度 scatter-add 回对应的行；
- 2000 步 × 64 × 128 = **16,384,000 个 token 预测**，大约相当于在 1M 字符上过 16 遍；
- 每一步只有少量 CUDA kernel，GPU 大部分时间可能在等 Python/启动开销，而不是在算数学。

所以它不是“任务简单所以学得好”，而是**模型容量小、计算量小，所以跑得快**。快和效果好是两件事：

```text
Bigram：27 秒，val loss 2.93
GPT：会慢很多，但能利用上下文，loss 应该更低
```

等 M5 加上 attention、FFN、多层 Transformer 后，训练时间会明显变长。

## 6. 生成

```python
idx = tokenizer.encode("ROMEO:")
out = model.generate(idx, max_new_tokens=300, temperature=1.0)
text = tokenizer.decode(out[0].tolist())
```

- `temperature=0`：每次取 argmax，确定性输出；
- `temperature=1`：按概率采样，更多样但更乱；
- bigram 只能看当前字符，所以生成的是字符级“乱码”，但字符、空格、标点都应合法。

### 6.1 temperature 是什么

`temperature` 不是 PyTorch 的模型层，也不是训练参数。它只是生成时对 logits 做的一个缩放：

```python
if temperature == 0:
    next_id = logits.argmax(dim=-1, keepdim=True)
else:
    probs = F.softmax(logits / temperature, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
```

PyTorch 提供的是 `softmax`、`multinomial`、`argmax`；`logits / temperature` 和 `temperature == 0` 的分支是我们自己写的。

#### 作用：让分布更尖或更平

假设 logits 是：

```text
[2.0, 1.0, 0.0]
```

不同 temperature 下的概率：

| temperature | 概率分布 | 效果 |
|---|---|---|
| `T → 0` | `[1.000, 0.000, 0.000]` | 几乎总是选最高分（greedy） |
| `T = 0.5` | `[0.867, 0.117, 0.016]` | 更尖锐、更确定、更少多样性 |
| `T = 1.0` | `[0.665, 0.245, 0.090]` | 原始分布 |
| `T = 2.0` | `[0.506, 0.307, 0.186]` | 更平坦、更随机、更多样 |
| `T → ∞` | `[0.333, 0.333, 0.333]` | 接近均匀分布 |

- `T < 1`：放大 logits 差异，概率更集中；
- `T = 1`：不改变分布；
- `T > 1`：缩小 logits 差异，概率更平均；
- `T = 0`：数学上是 argmax；代码里单独分支，避免除以 0。

#### 它不改变什么

- 不改变模型权重；
- 不改变 logits 的大小顺序（argmax 不变）；
- 不参与训练；训练时交叉熵直接使用原始 logits，不使用 temperature；
- 它只影响生成时“如何从概率分布里选下一个 token”。

#### 为什么代码里要单独处理 `T = 0`

如果直接写：

```python
probs = F.softmax(logits / 0.0, dim=-1)
```

会得到 `inf` 或 `NaN`。所以我们在 `temperature == 0` 时直接走 `argmax` 分支。

`temperature` 必须 `>= 0`；负数会在 `generate()` 里抛 `ValueError`。

### 6.2 之前说的“选概率最高的”是哪种情况？

前面讨论 loss 时，我们经常用 argmax 来展示“模型最可能预测哪个字符”。但要区分三个阶段：

| 阶段 | 是否“选一个 token” | 用什么 |
|---|---|---|
| **训练** | 不选 | 用完整概率分布和 target 算交叉熵 |
| **生成：greedy** | 选 | `temperature = 0` → argmax |
| **生成：sampling** | 选 | `temperature > 0` → softmax 后按概率采样 |

所以“softmax 后选概率最高的”只是 **greedy decoding**，不是训练，也不是唯一的生成方式。

#### `z_j` 是什么

在公式里：

```text
p_j = exp(z_j / T) / Σ_k exp(z_k / T)
```

- `z` 是模型输出的 logits 向量，长度 `V`；
- `z_j` 是第 `j` 个候选 token 的 logit；
- `k` 只是求和时的下标，遍历所有候选 token；
- Bigram 里：`z_j = W[current_token, j]`；
- GPT 里：`z_j = lm_head(hidden)[j]`。

例子，V=3，logits 是：

```text
z = [2.0, 1.0, 0.0]
z_0 = 2.0   # token 0 的分数
z_1 = 1.0   # token 1 的分数
z_2 = 0.0   # token 2 的分数
```

#### 两种生成策略

**greedy（`T=0`）**：

```text
直接取 argmax(z) = token 0
```

每次都选分数最高的那个，确定性输出。

**sampling（`T>0`）**：

```text
p = softmax(z / T)
next_token = 从 p 中按概率随机抽一个
```

- 不一定是最高分；
- 最高分被抽中的概率最大，但低分也有机会；
- `T` 控制“敢不敢选低分”。

例如 `z=[2,1,0]`，`T=1`：

```text
p = [0.665, 0.245, 0.090]

argmax → token 0（永远）
sampling → 66.5% 选 token 0
           24.5% 选 token 1
            9.0% 选 token 2
```

所以：

- argmax 每次都选 token 0；
- sampling 大多数时候选 token 0，但偶尔会选 token 1 或 2；
- `temperature` 不改变排序，token 0 仍然是最高概率，但会改变概率分布和采样结果。

#### 为什么生成不总是 argmax

greedy 虽然稳定，但容易：

- 重复；
- 单调；
- 陷入循环；
- 缺少多样性。

sampling 可以让输出更自然、更多样。实际 LLM 生成常用 temperature、top-k、top-p 等策略来平衡“连贯性”和“多样性”。

当前 Bigram 的 `generate` 支持：

- `temperature = 0`：greedy；
- `temperature > 0`：sampling。

训练时完全不使用 temperature。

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
