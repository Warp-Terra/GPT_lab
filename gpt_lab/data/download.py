"""Tiny Shakespeare 下载与校验。

数据下载是一个显式动作，不放进 pytest。下载后必须校验 SHA256：
如果数据在传输中损坏、或者源文件被替换，训练结果就不可复现。
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/"
    "tinyshakespeare/input.txt"
)
TINY_SHAKESPEARE_SHA256 = (
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
)
TINY_SHAKESPEARE_BYTES = 1_115_394


def sha256_file(path: Path) -> str:
    """计算文件的 SHA256，返回十六进制字符串。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        # 分块读取，避免把整个文件一次性读进内存。
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_tiny_shakespeare(dest: Path, force: bool = False) -> Path:
    """下载 Tiny Shakespeare 到 `dest`，并校验 SHA256。

    行为：
    - 文件已存在且 hash 正确：直接返回，不重复下载；
    - 文件已存在但 hash 错误：抛错，避免静默使用坏数据；
    - `force=True`：忽略已有文件，重新下载；
    - 下载先写 `.tmp`，校验通过后才替换正式文件。

    Args:
        dest: 目标路径，例如 `data/raw/tinyshakespeare.txt`。
        force: 是否强制重新下载。

    Returns:
        最终文件路径。
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        actual = sha256_file(dest)
        if actual == TINY_SHAKESPEARE_SHA256:
            return dest
        raise ValueError(
            f"existing file SHA256 mismatch: {dest}\n"
            f"expected {TINY_SHAKESPEARE_SHA256}\n"
            f"actual   {actual}\n"
            "Use force=True to re-download."
        )

    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with urllib.request.urlopen(TINY_SHAKESPEARE_URL, timeout=60) as response:
            with tmp.open("wb") as f:
                shutil.copyfileobj(response, f)

        actual = sha256_file(tmp)
        if actual != TINY_SHAKESPEARE_SHA256:
            raise ValueError(
                f"downloaded file SHA256 mismatch: {tmp}\n"
                f"expected {TINY_SHAKESPEARE_SHA256}\n"
                f"actual   {actual}"
            )

        tmp.replace(dest)
    finally:
        # 无论成功失败，都不要留下半个 .tmp 文件。
        if tmp.exists():
            tmp.unlink()

    return dest
