import pytest
import torch

from gpt_lab.data.char_tokenizer import CharTokenizer
from gpt_lab.data.dataset import CharDataset, split_text


def test_split_is_contiguous_and_complete():
    text = "0123456789" * 10
    train, val = split_text(text, 0.9)
    assert train + val == text
    assert len(train) == 90
    assert len(val) == 10


def test_split_rejects_invalid_ratio():
    with pytest.raises(ValueError, match="train_ratio"):
        split_text("abcdef", 1.0)
    with pytest.raises(ValueError, match="train_ratio"):
        split_text("abcdef", 0.0)


def test_batch_shift_is_one_token():
    text = "abcdefghij" * 100
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)

    x, y = ds.get_batch(
        "train", batch_size=4, block_size=8, device=torch.device("cpu")
    )

    assert x.shape == y.shape == (4, 8)
    assert x.dtype == y.dtype == torch.long
    # 每个位置的 y 都是 x 的下一个字符：
    #   x: a b c d e f g h
    #   y: b c d e f g h i
    assert torch.equal(y[:, :-1], x[:, 1:])


def test_batch_respects_device():
    text = "abcdefghij" * 100
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = ds.get_batch("train", batch_size=2, block_size=4, device=device)

    assert x.device.type == device.type
    assert y.device.type == device.type


def test_short_data_raises():
    text = "abc" * 10
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)

    with pytest.raises(ValueError, match="block_size"):
        ds.get_batch(
            "train",
            batch_size=1,
            block_size=len(train),
            device=torch.device("cpu"),
        )
    with pytest.raises(ValueError, match="block_size"):
        ds.get_batch(
            "val",
            batch_size=1,
            block_size=len(val),
            device=torch.device("cpu"),
        )


def test_dataset_uses_train_vocab_and_rejects_unknown_val_char():
    train = "abc" * 100
    val = "d" * 10
    tok = CharTokenizer.from_text(train)

    with pytest.raises(ValueError, match="unknown character"):
        CharDataset.from_texts(train, val, tok)


def test_get_batch_is_reproducible_with_generator():
    text = "abcdefghij" * 100
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    x1, y1 = ds.get_batch("train", 4, 8, torch.device("cpu"), generator=g1)
    x2, y2 = ds.get_batch("train", 4, 8, torch.device("cpu"), generator=g2)

    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_invalid_split_name_raises():
    text = "abcdefghij" * 100
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)

    with pytest.raises(ValueError, match="split"):
        ds.get_batch("test", 1, 8, torch.device("cpu"))
