"""Bigram 语言模型：M2 的最小基线。

Bigram 只根据“当前字符”预测下一个字符：

    当前字符 "h" -> 下一个字符的 logits（65 维）

实现上就是一张 `[vocab_size, vocab_size]` 的 embedding 表：

- 第 i 行：当前 token 是 i 时，下一个 token 的 logits；
- 没有隐藏层、没有 attention、没有上下文；
- 参数只有 65 x 65 = 4,225 个。

它不是最终模型，而是用来验证数据管道、loss、优化器、评估、生成和
checkpoint 的最小基准。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, block_size: int) -> None:
        super().__init__()
        # vocab_size 就是 V：词表大小，等于输入类别数、输出类别数、表的行/列数。
        # block_size 是允许的最大序列长度 T_max；Bigram 不使用上下文，
        # 这里保留它只是为了让接口和后面的 GPT 保持一致。
        self.vocab_size = vocab_size
        self.block_size = block_size

        # 这一层没有隐藏维度：直接把“当前 token”映射成“下一个 token 的 logits”。
        # 对比 GPT：GPT 的 token embedding 输出 [B, T, n_embd]，
        # 还要经过 attention / FFN / LM Head 才得到 [B, T, vocab_size]。
        self.token_embedding = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """前向传播。

        Args:
            idx: `[B, T]` 的 token id。
            targets: `[B, T]` 的下一个 token，训练时提供。

        Returns:
            logits: `[B, T, vocab_size]`；
            loss: 标量交叉熵；没有 targets 时为 None。
        """
        logits = self.token_embedding(idx)  # [B, T, V]

        loss = None
        if targets is not None:
            # cross_entropy 需要 [N, V] 的 logits 和 [N] 的标签，
            # 所以把 batch 和时间维展平。
            loss = F.cross_entropy(
                logits.view(-1, self.vocab_size),
                targets.view(-1),
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """自回归生成。

        Args:
            idx: `[B, T]` 的起始 token（prompt）。
            max_new_tokens: 追加生成多少个 token。
            temperature: 0 表示 argmax；越大越随机。

        Returns:
            `[B, T + max_new_tokens]` 的 token id。
        """
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")

        for _ in range(max_new_tokens):
            # Bigram 本身不需要上下文，但保留 crop 逻辑，
            # 这样它和后面 GPT 的 generate 接口一致。
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # 只取最后一个位置的 [B, V]

            if temperature == 0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)

        return idx
