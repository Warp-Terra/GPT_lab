import pytest

from gpt_lab.data import CharTokenizer
from gpt_lab.inference.generate import generate_text
from gpt_lab.models.bigram import BigramLanguageModel


def test_generate_text_returns_prompt_plus_new_tokens():
    tokenizer = CharTokenizer.from_text("abc\n")
    model = BigramLanguageModel(tokenizer.vocab_size, block_size=8)

    text = generate_text(
        model,
        tokenizer,
        prompt="a",
        max_new_tokens=5,
        temperature=0.0,
        device="cpu",
    )

    assert isinstance(text, str)
    assert text.startswith("a")
    assert len(text) == 6
    assert all(ch in tokenizer.stoi for ch in text)


def test_generate_text_rejects_unknown_prompt_character():
    tokenizer = CharTokenizer.from_text("abc\n")
    model = BigramLanguageModel(tokenizer.vocab_size, block_size=8)

    with pytest.raises(ValueError, match="unknown character"):
        generate_text(
            model,
            tokenizer,
            prompt="z",
            max_new_tokens=1,
            temperature=0.0,
            device="cpu",
        )
