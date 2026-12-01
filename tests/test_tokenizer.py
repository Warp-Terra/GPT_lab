import pytest

from gpt_lab.data.char_tokenizer import CharTokenizer


def test_roundtrip():
    text = "hello\nworld"
    tok = CharTokenizer.from_text(text)
    assert tok.decode(tok.encode(text)) == text


def test_vocab_is_sorted_and_unique():
    tok = CharTokenizer.from_text("cabba")
    assert tok.chars == ("a", "b", "c")
    assert tok.vocab_size == 3


def test_unknown_char_raises_with_position():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match=r"unknown character 'd' at position 3"):
        tok.encode("abcd")


def test_decode_rejects_out_of_range_id():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="out of range"):
        tok.decode([0, 3])


def test_save_load_roundtrip(tmp_path):
    tok = CharTokenizer.from_text("abc\n")
    path = tmp_path / "vocab.json"
    tok.save(path)

    loaded = CharTokenizer.load(path)
    assert loaded.chars == tok.chars
    assert loaded.encode("abc\n") == tok.encode("abc\n")


def test_from_empty_text_raises():
    with pytest.raises(ValueError, match="empty"):
        CharTokenizer.from_text("")
