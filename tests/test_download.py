import hashlib

import pytest

from gpt_lab.data import download as download_module


def test_sha256_file(tmp_path):
    path = tmp_path / "x.txt"
    path.write_bytes(b"abc")
    assert download_module.sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_download_verifies_and_writes(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_bytes(b"hello\n")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()

    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_URL", source.as_uri())
    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_SHA256", digest)

    dest = tmp_path / "raw" / "data.txt"
    result = download_module.download_tiny_shakespeare(dest)

    assert result == dest
    assert dest.read_bytes() == b"hello\n"


def test_download_rejects_bad_hash_and_cleans_tmp(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    source.write_bytes(b"hello\n")

    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_URL", source.as_uri())
    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_SHA256", "0" * 64)

    dest = tmp_path / "raw" / "data.txt"
    with pytest.raises(ValueError, match="SHA256"):
        download_module.download_tiny_shakespeare(dest)

    assert not dest.exists()


def test_existing_correct_file_is_not_redownloaded(tmp_path, monkeypatch):
    dest = tmp_path / "data.txt"
    dest.write_bytes(b"hello\n")
    digest = hashlib.sha256(b"hello\n").hexdigest()

    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_SHA256", digest)
    # 如果函数尝试重新下载，这个 URL 会失败；能返回说明它提前复用了已有文件。
    monkeypatch.setattr(download_module, "TINY_SHAKESPEARE_URL", "file:///does-not-exist")

    result = download_module.download_tiny_shakespeare(dest)

    assert result == dest
