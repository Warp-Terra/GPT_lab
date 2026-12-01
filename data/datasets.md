# 数据集记录

本文件记录 GPT_lab 使用过的数据集来源、许可、校验值和预处理方式。所有数据集在使用前都应确认来源与授权。

## Tiny Shakespeare

| 项目 | 内容 |
|---|---|
| 用途 | Phase 1：Character-level Mini-GPT 入门 |
| 来源 | `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt` |
| 本地路径 | `data/raw/tinyshakespeare.txt` |
| 字节数 | 1,115,394 |
| 字符数 | 1,115,394（UTF-8 单字节字符） |
| SHA256 | `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed` |
| 许可 | 莎士比亚作品本身属于公有领域；该整理版本来自 Andrej Karpathy 的 char-rnn 教学仓库 |
| 划分 | 连续 90% train / 10% val，不随机打乱 |
| train 字符数 | 1,003,854 |
| val 字符数 | 111,540 |
| 词表大小 | 65 |
| 词表内容 | `"\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"` |
| val 未知字符 | 无 |
| 下载脚本 | `gpt_lab/data/download.py` |
| 校验日期 | 2026-12-01（SHA256 校验通过） |

### 预处理

1. 读取原始文本，显式使用 UTF-8。
2. 按字符位置连续切分：前 90% 为 train，后 10% 为 val。
3. **只用 train 文本**构建字符表，避免验证集信息泄漏。
4. 分别把 train/val 编码为 `torch.long` 张量。
5. 训练时用随机起点采样 `block_size` 长度的片段；`x` 为当前字符，`y` 为右移一位的下一个字符。

### 为什么不用随机打乱

语言模型的训练样本是连续上下文。如果随机打乱字符，相邻上下文可能同时出现在 train 和 val，造成数据泄漏。这里按连续文本切分，保证验证集是训练集之后的一段独立文本。

### 备注

- 下载脚本会校验 SHA256；如果文件已存在但校验失败，脚本会报错而不是静默覆盖。
- 原始数据和词表文件不提交到 git，只提交本记录文件。
