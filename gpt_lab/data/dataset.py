"""文本切分与语言模型 batching。

语言模型的训练样本是连续文本中的一段：

    x: F i r s t   C i t i z e n
    y: i r s t   C i t i z e n :

每个位置的 `x` 预测它右边一个字符。`y` 就是 `x` 右移一位。

这里按连续文本切分 train/val，不随机打乱字符：
如果随机打乱，相邻上下文可能同时出现在 train 和 val，造成数据泄漏。

注意：
- 当前只有 train/val，没有独立的 test split；val 用于训练中监控，不参与参数更新。
- `CharDataset` 不是 `torch.utils.data.Dataset`，也不使用 DataLoader；
  它只是持有完整编码张量的轻量容器，`get_batch` 每次随机切连续窗口。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from .char_tokenizer import CharTokenizer


def split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]:
    """按连续位置把文本切成 train/val。

    Args:
        text: 原始文本。
        train_ratio: train 占比，必须在 (0, 1) 之间。

    Returns:
        `(train_text, val_text)`，两者拼接后等于原文。
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    split_at = int(len(text) * train_ratio)
    if split_at <= 0 or split_at >= len(text):
        raise ValueError(
            f"text is too short for train_ratio={train_ratio}: len={len(text)}"
        )

    return text[:split_at], text[split_at:]


@dataclass
class CharDataset:
    """已经编码成 token id 的 train/val 数据。"""

    train_data: torch.Tensor
    val_data: torch.Tensor
    tokenizer: CharTokenizer

    @classmethod
    def from_texts(
        cls,
        train_text: str,
        val_text: str,
        tokenizer: CharTokenizer,
    ) -> "CharDataset":
        """把 train/val 文本编码成 `torch.long` 张量。

        重要：调用方必须先用 **train 文本** 构建 tokenizer。
        如果验证集出现训练词表没有的字符，`tokenizer.encode` 会抛错，
        而不是把未知字符静默映射成某个 id。
        """
        if not train_text:
            raise ValueError("train_text must not be empty")
        if not val_text:
            raise ValueError("val_text must not be empty")

        train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
        val_data = torch.tensor(tokenizer.encode(val_text), dtype=torch.long)
        return cls(train_data=train_data, val_data=val_data, tokenizer=tokenizer)

    def get_batch(
        self,
        split: Literal["train", "val"],
        batch_size: int,
        block_size: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """随机采样一个 batch。

        Returns:
            `x`: `[batch_size, block_size]`，当前字符；
            `y`: `[batch_size, block_size]`，右移一位的下一个字符。
        """
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        data = self.train_data if split == "train" else self.val_data
        if data.numel() <= block_size:
            raise ValueError(
                f"{split} data length ({data.numel()}) must be > block_size ({block_size})"
            )

        # 起点 i 的最大值是 len - block_size - 1：
        #   x = data[i : i + block_size]
        #   y = data[i + 1 : i + block_size + 1]
        # 这样 y 的最后一个 token 正好是 data[len - 1]，不会越界。
        max_start = data.numel() - block_size
        starts = torch.randint(0, max_start, (batch_size,), generator=generator)

        x = torch.stack([data[i : i + block_size] for i in starts])
        # 注意：y 不是“token id 加 1”，而是“下一个位置的 token”。
        # 例如 x = "hell"，y = "ello"；id 本身并没有做算术加法。
        y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])

        return x.to(device), y.to(device)
