"""通用文本生成辅助。

模型只要实现 `generate(idx, max_new_tokens, temperature)`，就可以复用这个
函数。Bigram 和后面的 Mini-GPT 都使用同一个接口。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from gpt_lab.data import CharTokenizer


@torch.no_grad()
def generate_text(
    model: nn.Module,
    tokenizer: CharTokenizer,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 1.0,
    device: str | torch.device = "cpu",
) -> str:
    """把 prompt 编码成 token，生成后解码回字符串。

    Args:
        model: 带 `generate()` 方法的语言模型。
        tokenizer: 与模型训练时一致的字符级 tokenizer。
        prompt: 起始文本；所有字符必须在词表中。
        max_new_tokens: 追加生成的 token 数。
        temperature: 0 表示 argmax；越大越随机。
        device: 模型和数据所在设备。

    Returns:
        包含 prompt 和生成内容的字符串。
    """
    if not prompt:
        raise ValueError("prompt must not be empty")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")

    device = torch.device(device)
    model.to(device)
    model.eval()

    idx = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device,
    )
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    return tokenizer.decode(out[0].tolist())
