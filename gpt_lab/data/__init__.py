"""数据处理：下载、Tokenizer、数据集与 batching。"""

from .char_tokenizer import CharTokenizer
from .dataset import CharDataset, split_text
from .download import (
    TINY_SHAKESPEARE_BYTES,
    TINY_SHAKESPEARE_SHA256,
    TINY_SHAKESPEARE_URL,
    download_tiny_shakespeare,
    sha256_file,
)

__all__ = [
    "CharTokenizer",
    "CharDataset",
    "split_text",
    "TINY_SHAKESPEARE_URL",
    "TINY_SHAKESPEARE_SHA256",
    "TINY_SHAKESPEARE_BYTES",
    "download_tiny_shakespeare",
    "sha256_file",
]
