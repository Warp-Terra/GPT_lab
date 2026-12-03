r"""M3 注意力可视化：用玩具张量观察 causal mask。

运行（在仓库根目录）：
    .\.venv\Scripts\python.exe attention_sandbox.py

输出：
- 打印 8x8 的注意力矩阵；
- 保存热图到 logs/01_mini_gpt/attention.png。

每一行是一个 query（当前位置），每一列是一个 key（被关注的位置）。
由于 causal mask，位置 i 只能看到 j <= i，所以上三角为 0。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from gpt_lab.models.attention import SingleHeadAttention

LOG_DIR = Path("logs/01_mini_gpt")
TOKENS = ["T", "h", "e", " ", "c", "a", "t", "!"]


def main() -> None:
    torch.manual_seed(0)

    block_size = len(TOKENS)
    n_embd = 16
    head_size = 16

    attn = SingleHeadAttention(
        n_embd=n_embd,
        head_size=head_size,
        block_size=block_size,
    ).eval()

    # 玩具输入：[1, 8, 16]
    x = torch.randn(1, block_size, n_embd)
    out, weights = attn(x, return_weights=True)

    print("x shape      :", tuple(x.shape))
    print("out shape    :", tuple(out.shape))
    print("weights shape:", tuple(weights.shape))
    print()

    matrix = weights[0].detach().cpu()
    print("attention weights (rows=query, cols=key):")
    print("      " + " ".join(f"{t:>6}" for t in TOKENS))
    for i, token in enumerate(TOKENS):
        row = " ".join(f"{v:6.3f}" for v in matrix[i].tolist())
        print(f"{token:>4}  {row}")

    row_sums = matrix.sum(dim=-1)
    upper = torch.triu(matrix, diagonal=1)
    print()
    print("row sums:", [round(v, 4) for v in row_sums.tolist()])
    print("upper triangle max:", upper.max().item())

    assert torch.allclose(row_sums, torch.ones(block_size), atol=1e-5)
    assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-6)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix.numpy(), cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(block_size), TOKENS)
    ax.set_yticks(range(block_size), TOKENS)
    ax.set_xlabel("key (attended to)")
    ax.set_ylabel("query (current position)")
    ax.set_title("Causal self-attention weights")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path = LOG_DIR / "attention.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print()
    print(f"saved: {path}")
    print("OK: causal mask verified.")


if __name__ == "__main__":
    main()
