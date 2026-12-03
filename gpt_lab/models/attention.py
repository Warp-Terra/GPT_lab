"""单头因果自注意力（single-head causal self-attention）。

这是 GPT 最核心的组件。它让每个位置根据“前面的 token”决定该关注谁：

    x: [B, T, C]
      → Q, K, V: [B, T, H]
      → scores = Q @ K^T / sqrt(H): [B, T, T]
      → causal mask + softmax: [B, T, T]
      → out = weights @ V: [B, T, H]

其中：
- B = batch size
- T = 序列长度
- C = 输入维度 n_embd
- H = 单头 head_size

M3 只做单头；M4 再扩展到多头。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadAttention(nn.Module):
    def __init__(
        self,
        n_embd: int,
        head_size: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {n_embd}")
        if head_size <= 0:
            raise ValueError(f"head_size must be positive, got {head_size}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")

        self.n_embd = n_embd
        self.head_size = head_size
        self.block_size = block_size

        # Q/K/V 是三个不同的线性变换：
        # - Query：当前 token 想找什么；
        # - Key：每个 token 能提供什么；
        # - Value：真正被聚合的信息。
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.dropout = nn.Dropout(dropout)

        # 下三角矩阵，注册为 buffer：
        # - 会跟着 model.to(device) 自动搬到 GPU；
        # - 不是可训练参数。
        # tril[i, j] = 1 表示位置 i 可以看位置 j（j <= i）。
        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size)),
        )

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """前向传播。

        Args:
            x: `[B, T, C]` 的输入。
            return_weights: 为 True 时额外返回 `[B, T, T]` 的注意力权重。

        Returns:
            out: `[B, T, head_size]`；
            weights: 可选，`[B, T, T]`。
        """
        if x.ndim != 3:
            raise ValueError(f"x must be [B, T, C], got shape {tuple(x.shape)}")

        B, T, _ = x.shape
        if T > self.block_size:
            raise ValueError(
                f"sequence length T={T} exceeds block_size={self.block_size}"
            )

        q = self.query(x)  # [B, T, H]
        k = self.key(x)    # [B, T, H]
        v = self.value(x)  # [B, T, H]

        # Q @ K^T：每个 query 和每个 key 的相似度。
        # 除以 sqrt(H) 是为了控制点积的方差：H 越大，点积越大，
        # 不缩放的话 softmax 会变得非常尖锐，梯度容易消失。
        scores = q @ k.transpose(-2, -1) * self.head_size ** -0.5  # [B, T, T]

        # causal mask：只保留 j <= i 的位置，未来位置设为 -inf。
        # 必须在 softmax 之前 mask：
        # - softmax 之前设为 -inf，exp(-inf)=0，未来位置概率正好为 0；
        # - 如果在 softmax 之后设为 0，每行概率和就不再是 1，需要重新归一化。
        scores = scores.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf"),
        )

        weights = F.softmax(scores, dim=-1)  # [B, T, T]，每行和为 1
        weights = self.dropout(weights)

        out = weights @ v  # [B, T, H]

        if return_weights:
            return out, weights
        return out
