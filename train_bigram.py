r"""M2：训练 Bigram 基线。

运行（在仓库根目录，需用户确认后再执行）：
    .\.venv\Scripts\python.exe train_bigram.py

产物：
- checkpoints/mini_gpt/bigram.pt
- logs/01_mini_gpt/bigram_log.csv
- logs/01_mini_gpt/bigram_loss.png
- logs/01_mini_gpt/bigram_sample.txt
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无 GUI 后端，避免训练时弹窗

import matplotlib.pyplot as plt

from gpt_lab.data import (
    CharDataset,
    CharTokenizer,
    download_tiny_shakespeare,
    split_text,
)
from gpt_lab.inference import generate_text
from gpt_lab.models import BigramLanguageModel
from gpt_lab.training import TrainConfig, save_checkpoint, train
from gpt_lab.utils.device import get_device
from gpt_lab.utils.seed import set_seed

DATA_PATH = Path("data/raw/tinyshakespeare.txt")
CHECKPOINT_PATH = Path("checkpoints/mini_gpt/bigram.pt")
LOG_DIR = Path("logs/01_mini_gpt")


def plot_loss(history: list[dict], path: Path) -> None:
    steps = [row["step"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    plt.figure(figsize=(7, 4))
    plt.plot(steps, train_losses, label="train")
    plt.plot(steps, val_losses, label="val")
    plt.xlabel("step")
    plt.ylabel("cross-entropy loss")
    plt.title("Bigram baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main() -> None:
    config = TrainConfig(
        batch_size=64,
        block_size=128,
        max_steps=2000,
        eval_interval=200,
        eval_iters=100,
        learning_rate=1e-3,
        weight_decay=0.01,
        grad_clip=1.0,
        seed=1337,
        device="auto",
    )

    # 先固定 seed，再创建模型，保证初始化和后续采样可复现。
    set_seed(config.seed)
    device = get_device()
    print(f"device: {device}")

    path = download_tiny_shakespeare(DATA_PATH)
    text = path.read_text(encoding="utf-8")
    train_text, val_text = split_text(text, 0.9)
    tokenizer = CharTokenizer.from_text(train_text)
    dataset = CharDataset.from_texts(train_text, val_text, tokenizer)

    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"train tokens: {dataset.train_data.numel()}")
    print(f"val tokens  : {dataset.val_data.numel()}")

    model = BigramLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=config.block_size,
    )
    results = train(model, dataset, config)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "bigram_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(results["history"])

    plot_loss(results["history"], LOG_DIR / "bigram_loss.png")

    metadata = {
        "model": "bigram",
        "vocab_chars": list(tokenizer.chars),
        "train_config": asdict(config),
    }
    save_checkpoint(CHECKPOINT_PATH, model, metadata)

    sample = generate_text(
        model,
        tokenizer,
        prompt="ROMEO:",
        max_new_tokens=300,
        temperature=1.0,
        device=device,
    )
    sample_path = LOG_DIR / "bigram_sample.txt"
    sample_path.write_text(sample, encoding="utf-8")

    summary = {
        "train_loss": results["train_loss"],
        "val_loss": results["val_loss"],
        "steps": results["steps"],
        "checkpoint": str(CHECKPOINT_PATH),
        "sample_path": str(sample_path),
    }
    (LOG_DIR / "bigram_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print()
    print(f"final train loss: {results['train_loss']:.4f}")
    print(f"final val loss  : {results['val_loss']:.4f}")
    print()
    print("sample:")
    print(sample[:500])
    print()
    print(f"checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
