r"""M1 数据检查：下载 Tiny Shakespeare，构建 Tokenizer，采样一个 batch。

运行（在仓库根目录）：
    .\.venv\Scripts\python.exe inspect_data.py

这个脚本会：
1. 下载并校验数据（已存在且 hash 正确则跳过）；
2. 按连续 90/10 切分 train/val；
3. 用 train 文本构建字符级词表；
4. 打印编码/解码示例；
5. 采样一个 batch，并把 x/y 解码出来，肉眼确认右移关系。
"""

from pathlib import Path

import torch

from gpt_lab.data import (
    CharDataset,
    CharTokenizer,
    download_tiny_shakespeare,
    split_text,
)
from gpt_lab.utils.device import get_device

DATA_PATH = Path("data/raw/tinyshakespeare.txt")
VOCAB_PATH = Path("data/processed/vocab.json")


def main() -> None:
    print("=" * 72)
    print("M1 数据检查")
    print("=" * 72)

    path = download_tiny_shakespeare(DATA_PATH)
    text = path.read_text(encoding="utf-8")

    train_text, val_text = split_text(text, 0.9)
    # 只用 train 文本建词表，避免验证集信息泄漏。
    tokenizer = CharTokenizer.from_text(train_text)
    dataset = CharDataset.from_texts(train_text, val_text, tokenizer)
    tokenizer.save(VOCAB_PATH)

    print(f"data file  : {path}")
    print(f"total chars: {len(text)}")
    print(f"train chars: {len(train_text)}")
    print(f"val chars  : {len(val_text)}")
    print(f"vocab size : {tokenizer.vocab_size}")
    print(f"vocab      : {tokenizer.chars!r}")
    print(f"vocab file : {VOCAB_PATH}")

    sample = text[:80]
    ids = tokenizer.encode(sample)
    print()
    print("sample text:", repr(sample))
    print("sample ids :", ids)
    print("decode     :", repr(tokenizer.decode(ids)))
    assert tokenizer.decode(ids) == sample

    device = get_device(verbose=False)
    generator = torch.Generator().manual_seed(1337)
    x, y = dataset.get_batch(
        "train",
        batch_size=4,
        block_size=32,
        device=device,
        generator=generator,
    )

    print()
    print(f"x shape/dtype/device: {tuple(x.shape)} {x.dtype} {x.device}")
    print(f"y shape/dtype/device: {tuple(y.shape)} {y.dtype} {y.device}")
    print("x sample:", repr(tokenizer.decode(x[0].tolist())))
    print("y sample:", repr(tokenizer.decode(y[0].tolist())))

    assert x.shape == y.shape == (4, 32)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert len(text) == 1_115_394
    assert tokenizer.vocab_size == 65
    assert len(train_text) == 1_003_854
    assert len(val_text) == 111_540

    print()
    print("OK: M1 数据管道验证通过。")


if __name__ == "__main__":
    main()
