"""字符级 Tokenizer。

Phase 1 使用字符级 tokenizer，而不是 BPE：

- 词表只有几十个字符，每个 token 都能肉眼对应到一个字符；
- 先把模型原理（embedding、attention、loss）学清楚；
- BPE 的合并规则会引入额外一层复杂度，留到 Phase 2。

核心映射：

    "hello"  ->  [7, 4, 11, 11, 14]  ->  "hello"

注意：这里的 `encode` / `decode` 是 tokenizer 的“文本 ↔ id”映射，
不是 Transformer 的 Encoder/Decoder 网络模块。后者是带 attention 和
FFN 的神经网络层；这里只是字典查表，没有任何参数，也不参与训练。

词表按字符排序，保证同一份训练文本每次构建出的 id 映射完全一致。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence


class CharTokenizer:
    """字符 <-> 整数 id 的双向映射。"""

    def __init__(self, chars: Sequence[str]) -> None:
        chars = tuple(chars)
        if not chars:
            raise ValueError("chars must not be empty")
        if len(set(chars)) != len(chars):
            raise ValueError("chars must be unique")
        if chars != tuple(sorted(chars)):
            # 排序不是模型的要求，而是可复现性的要求：
            # 同一份文本无论在哪台机器上建词表，id 映射都应该一样。
            raise ValueError("chars must be sorted")

        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """从文本构建词表。

        它会扫描整个 text，收集所有出现过的字符（包括标点、空格、换行），
        排序后建立字符表。注意：这里保存的是“唯一字符集合 + id 映射”，
        不是把整段文本的每个字符都写进词表；真正的文本 → id 编码由
        `encode()` 完成。

        用 `sorted(set(text))` 而不是 `dict.fromkeys(text)`：
        前者对字符集合排序，后者依赖字符首次出现的顺序。
        排序后的词表在保存/加载和不同运行之间更稳定。
        """
        if not text:
            raise ValueError("text must not be empty")
        # set(text) 扫描整个 text，得到所有出现过的唯一字符（含标点/空格/换行）。
        # sorted 保证映射顺序稳定；这里只保存字符集合，不保存整段编码结果。
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> list[int]:
        """把字符串编码成 id 列表。

        遇到训练词表里没有的字符时直接抛错，而不是静默映射成 <unk>。
        静默处理会把数据问题藏起来：模型会学到错误的 token，而你很难发现。
        """
        ids: list[int] = []
        for position, ch in enumerate(text):
            token_id = self.stoi.get(ch)
            if token_id is None:
                raise ValueError(
                    f"unknown character {ch!r} at position {position}; "
                    "the character is not in the training vocabulary"
                )
            ids.append(token_id)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """把 id 列表解码回字符串。"""
        chars: list[str] = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id not in self.itos:
                raise ValueError(
                    f"token id {token_id} out of range [0, {self.vocab_size})"
                )
            chars.append(self.itos[token_id])
        return "".join(chars)

    def save(self, path: Path) -> None:
        """把词表保存为 JSON（UTF-8）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "chars": list(self.chars)}
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        """从 JSON 加载词表。"""
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != 1:
            raise ValueError(f"unsupported tokenizer version: {payload.get('version')}")
        return cls(payload["chars"])
