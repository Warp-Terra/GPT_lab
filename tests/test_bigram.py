import pytest
import torch
import torch.nn.functional as F

from gpt_lab.models.bigram import BigramLanguageModel


def test_embedding_table_shape():
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    # 每一行是“当前 token -> 下一个 token 的 logits”
    assert model.token_embedding.weight.shape == (11, 11)


def test_forward_returns_logits_and_scalar_loss():
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    x = torch.randint(0, 11, (2, 8))
    y = torch.randint(0, 11, (2, 8))

    logits, loss = model(x, y)

    assert logits.shape == (2, 8, 11)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_forward_without_targets_returns_none_loss():
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    x = torch.randint(0, 11, (2, 8))

    logits, loss = model(x)

    assert logits.shape == (2, 8, 11)
    assert loss is None


def test_loss_matches_manual_cross_entropy():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    x = torch.randint(0, 11, (2, 8))
    y = torch.randint(0, 11, (2, 8))

    logits, loss = model(x, y)
    expected = F.cross_entropy(logits.view(-1, 11), y.view(-1))

    assert torch.allclose(loss, expected)


def test_generate_shape_and_preserves_prompt():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    prompt = torch.randint(0, 11, (2, 3))

    out = model.generate(prompt, max_new_tokens=5, temperature=1.0)

    assert out.shape == (2, 8)
    assert torch.equal(out[:, :3], prompt)
    assert out.dtype == torch.long
    assert torch.all(out >= 0)
    assert torch.all(out < 11)


def test_generate_temperature_zero_is_argmax():
    model = BigramLanguageModel(vocab_size=5, block_size=4)
    with torch.no_grad():
        model.token_embedding.weight.zero_()

    prompt = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=3, temperature=0.0)

    # logits 全为 0 时 argmax 返回 0，所以生成结果应全是 0。
    assert torch.equal(out, torch.zeros((1, 4), dtype=torch.long))


def test_generate_rejects_negative_temperature():
    model = BigramLanguageModel(vocab_size=5, block_size=4)
    prompt = torch.zeros((1, 1), dtype=torch.long)

    with pytest.raises(ValueError, match="temperature"):
        model.generate(prompt, max_new_tokens=1, temperature=-0.1)
