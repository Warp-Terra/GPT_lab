"""训练循环、评估与 checkpoint。

这一套训练代码是模型无关的：

    logits, loss = model(x, y)
    loss.backward()
    optimizer.step()

Bigram、单头 attention、完整 Mini-GPT 都复用同一套循环。M2 先用最简单的
Bigram 验证这套基础设施，后面换模型时不需要重写训练逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.optim import AdamW

from gpt_lab.data import CharDataset
from gpt_lab.utils.device import get_device
from gpt_lab.utils.seed import set_seed


@dataclass
class TrainConfig:
    """训练超参数。

    默认值是给 M2 Bigram 用的；M5 Mini-GPT 会使用另一组配置。
    """

    batch_size: int = 64
    block_size: int = 128
    max_steps: int = 2000
    eval_interval: int = 200
    eval_iters: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 1337
    device: str = "auto"


def resolve_device(device: str | torch.device) -> torch.device:
    """把 "auto" / "cpu" / "cuda" 解析成 torch.device。"""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        return get_device(verbose=False)
    return torch.device(device)


def estimate_loss(
    model: nn.Module,
    dataset: CharDataset,
    config: TrainConfig,
    split: Literal["train", "val"],
) -> float:
    """在指定 split 上估算平均 loss。

    评估时：
    - `model.eval()`：关闭 dropout（当前 Bigram 没有 dropout，但后面 GPT 会有）；
    - `torch.no_grad()`：不构建计算图，省显存和时间；
    - 评估结束后恢复 `model.train()`。
    """
    if config.eval_iters <= 0:
        raise ValueError(f"eval_iters must be positive, got {config.eval_iters}")

    model.eval()
    device = next(model.parameters()).device
    losses = torch.zeros(config.eval_iters, dtype=torch.float32)

    with torch.no_grad():
        for i in range(config.eval_iters):
            x, y = dataset.get_batch(
                split,
                batch_size=config.batch_size,
                block_size=config.block_size,
                device=device,
            )
            _, loss = model(x, y)
            losses[i] = loss.item()

    model.train()
    return losses.mean().item()


def train(
    model: nn.Module,
    dataset: CharDataset,
    config: TrainConfig,
) -> dict[str, Any]:
    """执行训练循环，返回最终 loss 和评估历史。

    每个 `eval_interval` 步评估一次 train/val loss；训练结束后再评估一次。
    """
    if config.max_steps <= 0:
        raise ValueError(f"max_steps must be positive, got {config.max_steps}")
    if config.eval_interval <= 0:
        raise ValueError(f"eval_interval must be positive, got {config.eval_interval}")

    set_seed(config.seed)
    device = resolve_device(config.device)
    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict[str, float | int]] = []
    model.train()

    for step in range(config.max_steps):
        if step % config.eval_interval == 0:
            train_loss = estimate_loss(model, dataset, config, "train")
            val_loss = estimate_loss(model, dataset, config, "val")
            history.append(
                {"step": step, "train_loss": train_loss, "val_loss": val_loss}
            )
            print(f"step {step:5d} | train {train_loss:.4f} | val {val_loss:.4f}")

        x, y = dataset.get_batch(
            "train",
            batch_size=config.batch_size,
            block_size=config.block_size,
            device=device,
        )
        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if config.grad_clip > 0:
            # 防止偶发的梯度爆炸；对 Bigram 影响不大，但 GPT 训练很常用。
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        optimizer.step()

    final_train = estimate_loss(model, dataset, config, "train")
    final_val = estimate_loss(model, dataset, config, "val")
    history.append(
        {
            "step": config.max_steps,
            "train_loss": final_train,
            "val_loss": final_val,
        }
    )
    print(f"final     | train {final_train:.4f} | val {final_val:.4f}")

    return {
        "train_loss": final_train,
        "val_loss": final_val,
        "history": history,
        "steps": config.max_steps,
    }


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    """保存模型权重和元数据。

    metadata 里建议放：
    - 词表字符列表；
    - TrainConfig；
    - git commit 等复现信息。

    这样 checkpoint 不依赖外部文件也能恢复 tokenizer 映射。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)


def load_checkpoint(path: Path, model: nn.Module) -> dict[str, Any]:
    """加载 checkpoint 到给定模型，返回 metadata。

    注意：这里加载的是本项目自己生成的 checkpoint，属于可信文件。
    如果以后要加载外部来源的 checkpoint，需要更严格的校验。
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    return payload["metadata"]
