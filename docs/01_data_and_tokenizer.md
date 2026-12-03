# M1：数据、Character-level Tokenizer 与 Batching

本模块把原始文本变成 GPT 能吃的训练样本：

```text
原始文本
  → 连续 90/10 切分 train/val
  → 用 train 文本构建字符表
  → encode 成整数 id
  → get_batch 采样 [B, T] 的 x/y
```

## 1. 数据集

| 项目 | 值 |
|---|---|
| 数据集 | Tiny Shakespeare |
| 来源 | `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` |
| 总字符数 | 1,115,394 |
| train 字符数 | 1,003,854 |
| val 字符数 | 111,540 |
| 词表大小 | 65 |
| 词表内容 | `"\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"` |
| SHA256 | `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` |

原始文件和词表文件不提交到 git：

- `data/raw/tinyshakespeare.txt`
- `data/processed/vocab.json`

提交的是数据说明 `data/datasets.md`。

## 2. 为什么用字符级 Tokenizer

Phase 1 的目标是理解 GPT 的数据流和模型结构，不是研究分词算法。

字符级的优点：

- 词表只有 65 个 token，每个 id 都能肉眼对应到一个字符；
- 不需要处理 BPE 的合并规则、字节编码、特殊 token；
- 编码/解码可以严格往返验证；
- 数据问题（未知字符、切分错误）容易暴露。

代价是序列更长、词表更小；这正好适合小模型学习。BPE 留到 Phase 2。

## 3. CharTokenizer 的设计

核心映射：

```python
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
```

关键决策：

1. **词表按字符排序**：`from_text` 用 `sorted(set(text))`。
   排序不是为了模型效果，而是为了可复现：同一份文本每次构建的 id 映射一致。
2. **未知字符直接抛错**：`encode` 遇到训练词表没有的字符时抛出 `ValueError`，并带上字符和位置。
   如果静默映射成 `<unk>`，数据问题会被藏起来，模型学到的是错误 token。
3. **decode 校验 id 范围**：非法 id 直接报错，避免悄悄生成错误文本。
4. **词表保存为 JSON**：`{"version": 1, "chars": [...]}`，UTF-8，`ensure_ascii=False`。
   推理时加载词表即可还原字符。

### 3.1 encode/decode 不是 Transformer 的 Encoder/Decoder

名字虽然一样，但完全是两套东西：

| 名称 | 是什么 | 做什么 |
|---|---|---|
| `CharTokenizer.encode` | 普通 Python 方法 + 字典查表 | 文本 → token id |
| `CharTokenizer.decode` | 普通 Python 方法 + 字典查表 | token id → 文本 |
| Transformer Encoder | 神经网络模块 | 多层 self-attention + FFN，输出表示 |
| Transformer Decoder | 神经网络模块 | masked self-attention + FFN，自回归生成 |

`CharTokenizer` 没有参数、没有 attention、没有训练过程。Phase 1 的 Mini-GPT 是 **decoder-only**，没有单独的 encoder。

### 3.2 词表文件里到底存了什么

`CharTokenizer.from_text(train_text)` 会扫描整个 train 文本，用 `set()` 收集所有出现过的字符（包括标点、空格、换行），排序后给每个字符分配一个 id。

但注意区分两件事：

1. **词表**：只保存“唯一字符集合 + id 映射”。Tiny Shakespeare 只有 65 个唯一字符，所以 `vocab.json` 里只有 65 个字符，不是 111 万个字符。
2. **编码后的语料**：`CharDataset.from_texts` 调用 `tokenizer.encode(train_text)`，把整段 train 文本变成 `[N]` 的 `torch.long` 张量。这个张量目前在内存中，不写入 `vocab.json`。

数据流是：

```text
train_text
  → CharTokenizer.from_text(train_text)   # 扫描全文，收集唯一字符，建立映射
  → tokenizer
       ├─ save() → data/processed/vocab.json   # 只保存 65 个字符
       └─ encode(train_text) → [N] token ids   # 编码整段语料，保存在内存
```

`vocab.json` 是 `inspect_data.py` 运行后保存的产物，不是源头。删除它，下一次运行仍可以从 train 文本重新构建。训练时从 train 文本重建词表可以避免使用过期文件；推理时则应该加载训练时保存的词表，保证 id 映射一致。

## 4. 为什么连续切分、只用 train 建词表

按连续位置切分：

```text
前 90%：train
后 10%：val
```

不随机打乱字符，因为语言模型的样本是连续上下文。随机打乱会让相邻上下文同时出现在 train 和 val，造成数据泄漏。

词表只从 train 文本构建：

- 验证集不参与任何训练相关的统计；
- 如果 val 出现 train 未见的字符，`CharDataset.from_texts` 会抛错；
- Tiny Shakespeare 的 val 没有未知字符，所以可以正常编码。

### 4.1 train / val / test 的区别

当前代码只有两个 split：

```text
train（90%）：用于更新模型参数
val  （10%）：不参与训练，用于估算验证 loss、观察是否过拟合
```

**val 不等于 test。** 严格的 test set 应该只在整个项目最后评估一次，不参与任何调参决策。当前 Phase 1 先用 train/val 足够；如果以后需要更严格的最终评估，可以改成 80/10/10，或者从 val 中再固定一部分作为 test。

`split_text` 目前只接受 `train_ratio`，所以返回的是 `(train_text, val_text)`，没有第三个 test split。

## 5. x / y 的右移关系

以 `"First Citizen"` 为例：

```text
x: F i r s t   C i t i z e
y: i r s t   C i t i z e n
```

- `x` 是当前字符序列；
- `y` 是 `x` 右移一位；
- 每个位置的 `x` 预测它右边一个字符。

`get_batch` 的采样逻辑：

```python
max_start = len(data) - block_size
starts = torch.randint(0, max_start, (batch_size,))
x = data[i : i + block_size]
y = data[i + 1 : i + block_size + 1]
```

`max_start` 是 `randint` 的上界（不包含），所以最大起点是 `len - block_size - 1`，保证 `y` 的最后一个 token 不越界。

张量形状：

| 名称 | 形状 | dtype | 含义 |
|---|---|---|---|
| `data` | `[N]` | `torch.long` | 整个 split 的 token id |
| `x` | `[B, T]` | `torch.long` | 当前字符 |
| `y` | `[B, T]` | `torch.long` | 下一个字符 |

其中 `B = batch_size`，`T = block_size`，`N` 是该 split 的字符数。`B/T/V/C` 的统一定义见 [`docs/glossary.md`](glossary.md)。

### 5.1 CharDataset 不是 PyTorch 的 Dataset 类

这里没有继承 `torch.utils.data.Dataset`，也没有使用 `DataLoader`。

`CharDataset` 只是一个小容器：

- 持有整个 split 的编码张量 `train_data` / `val_data`；
- 持有 tokenizer，方便解码检查；
- 提供 `get_batch()`，每次随机选若干起点，切出 `[B, T]` 的连续窗口。

语言模型的训练样本不是预先切好的固定列表，而是“任意一段连续文本”。所以不需要 `__len__` / `__getitem__`，也不需要 DataLoader；`get_batch` 直接完成随机采样即可。数据量变大以后，再考虑 DataLoader、memmap 或流式加载。

### 5.2 自监督 next-token prediction：和普通监督学习的区别

普通图像分类通常是：

```text
一张图片 → 一个人工标注的类别标签
```

GPT 的训练不需要人工标注，标签直接从文本里“错一位”得到：

```text
x:  h  e  l  l
y:  e  l  l  o
    ↑  ↑  ↑  ↑
   4 个预测任务，每个位置一个标签
```

几个关键点：

1. **`y` 不是 token id 加 1**，而是“下一个位置的 token”。  
   如果 `x = "hell"`，`y = "ello"`；这是位置右移，不是数值加一。
2. **一条序列有 T 个标签**，不是一个序列一个标签。  
   模型输出 `[B, T, V]`，每个位置都有一个 V 类分类问题；loss 是 B×T 个位置的平均交叉熵。
3. **标签来自数据本身**，所以叫 self-supervised（自监督）。  
   但损失函数仍然是普通的交叉熵，优化方式仍然是反向传播，不是另一种训练范式。
4. **causal mask 防止作弊**。  
   第 t 个位置只能看到 `x[0..t]`，不能看到 `x[t+1]`；否则模型直接抄答案，loss 会降得很快但学不到东西。
5. **训练和生成不同**。  
   训练时整段 `x` 一次性喂入，所有位置并行预测；生成时没有 `y`，只能把模型自己刚生成的 token 追加到输入，一个一个往后猜。

所以整体是：

```text
文本 → x/y（右移一位）→ 模型 → logits → 和 y 做交叉熵 → 反向传播
```

这就是 GPT 的预训练目标：**给定前面的 token，预测下一个 token**。

### 5.3 T 是固定长度还是最大长度？词被截断怎么办？

先说结论：

- **`block_size` 是最大容量**（本项目 128）；
- **训练时每个 batch 的 `T` 固定等于 `block_size`**；
- 生成时序列会变长，但每次只把最近 `block_size` 个 token 喂给模型，所以 `T ≤ block_size`。

```text
block_size = 128       # 模型最多能看多长
训练: x: [B, 128]      # T 固定为 128
生成: 序列 310 token   # 只取最后 128 个，T = 128
```

#### 词被截断是正常的

我们的 tokenizer 是**字符级**的，没有“单词”这个单位。`get_batch` 从长文本里随机切一段，完全可能从单词中间开始或结束：

```text
原文:  hello world
block_size = 5

起点 i=2:
x = "llo w"
y = "lo wo"
```

这仍然是一个合法的训练样本：每个位置的 x 预测下一个字符。模型不需要知道“单词边界”。

#### 最后一个位置的 y 在哪里

```text
原文:  hello world
起点 i=0, block_size=5

x = "hello"
y = "ello "
```

- `x` 的最后一个字符是 `'o'`；
- 它对应的 `y` 是 `' '`（hello 后面的空格）；
- 这个空格不在 `x` 里，但在原文里，所以 `y` 能取到。

这就是为什么 `y` 的切片要比 `x` 多取一个字符：

```python
x = data[i : i + block_size]
y = data[i + 1 : i + block_size + 1]
```

#### 如果以后用 BPE / 词级 tokenizer

- 先把文本 tokenize 成 token id；
- 再按 token 数量切窗口；
- 窗口边界可能落在两个 token 之间，但不会破坏 token 本身；
- 如果要做“完整句子”的 batch，就需要 padding + attention mask 来处理变长序列；当前阶段刻意不做，保持简单。

标准 GPT 预训练通常也是用**固定长度的 token 窗口**，而不是按句子边界切。字符在单词中间被截断并不会造成错误，反而让模型见到更多样的上下文。

## 6. 实际运行结果

运行：

```powershell
.\.venv\Scripts\python.exe inspect_data.py
```

观察到：

```text
total chars: 1115394
train chars: 1003854
val chars  : 111540
vocab size : 65
x shape/dtype/device: (4, 32) torch.int64 cuda:0
y shape/dtype/device: (4, 32) torch.int64 cuda:0
x sample: "to corrupt a man's wife is\nwhen "
y sample: "o corrupt a man's wife is\nwhen s"
```

可以看到 `y` 正好是 `x` 右移一位。

## 7. 常见错误

| 错误 | 后果 | 正确做法 |
|---|---|---|
| 用全量文本建词表 | 验证集信息泄漏 | 只用 train 文本建词表 |
| 随机打乱字符再切分 | 相邻上下文泄漏 | 按连续位置切分 |
| `y` 忘记右移 | 模型学习复制当前字符 | `y = data[i+1 : i+T+1]` |
| `torch.randint` 上界写成 `len(data)` | 采样越界 | 上界用 `len(data) - block_size` |
| 未知字符静默映射 `<unk>` | 数据问题被隐藏 | 直接抛 `ValueError` |
| 忘记把 batch 放到 device | 后续训练 device 不一致 | `get_batch` 返回前 `.to(device)` |

## 8. 阅读顺序

1. `gpt_lab/data/char_tokenizer.py`：字符 ↔ id 映射、保存/加载。
2. `gpt_lab/data/dataset.py`：连续切分、`CharDataset`、`get_batch`。
3. `gpt_lab/data/download.py`：下载、SHA256 校验、临时文件处理。
4. `inspect_data.py`：把上面几步串起来并打印结果。
5. `tests/test_tokenizer.py`、`tests/test_dataset.py`、`tests/test_download.py`：固定关键不变量。

## 9. 学习检查点

- 为什么 Phase 1 用字符级而不是 BPE？
- 为什么词表只用 train split 构建？
- `x` 和 `y` 的形状分别是什么？`y` 为什么右移一位？
- 如果 `block_size=8`，`get_batch` 的随机起点最大是多少？为什么？
- 为什么验证集不能随机打乱字符？
- 如果 val 出现 train 没有的字符，当前实现会怎样？这是否合理？
