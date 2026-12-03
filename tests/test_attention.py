import pytest
import torch

from gpt_lab.models.attention import SingleHeadAttention


def test_output_and_weight_shapes():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8)
    x = torch.randn(2, 8, 16)

    out, weights = attn(x, return_weights=True)

    assert out.shape == (2, 8, 16)
    assert weights.shape == (2, 8, 8)


def test_output_uses_head_size():
    attn = SingleHeadAttention(n_embd=16, head_size=8, block_size=8)
    x = torch.randn(2, 8, 16)

    out = attn(x)

    assert out.shape == (2, 8, 8)


def test_return_weights_false_returns_tensor():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8)
    x = torch.randn(2, 8, 16)

    out = attn(x, return_weights=False)

    assert isinstance(out, torch.Tensor)


def test_attention_rows_sum_to_one_and_future_is_masked():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8).eval()
    x = torch.randn(2, 8, 16)

    _, weights = attn(x, return_weights=True)

    # 每个 query 对所有 key 的注意力权重和为 1。
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 8), atol=1e-5)
    # 上三角（未来位置）必须为 0。
    assert torch.allclose(
        torch.triu(weights, diagonal=1),
        torch.zeros(2, 8, 8),
        atol=1e-6,
    )


def test_future_tokens_do_not_change_past():
    torch.manual_seed(0)
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8).eval()
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, 5:] += 10.0

    y1 = attn(x)
    y2 = attn(x2)

    # 位置 0..4 只能看到 0..4，未来位置 5..7 变化不应影响它们。
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)


def test_sequence_longer_than_block_size_raises():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=4)

    with pytest.raises(ValueError, match="block_size"):
        attn(torch.randn(1, 5, 16))
