import math

import torch

from gpt_lab.data import CharDataset, CharTokenizer, split_text
from gpt_lab.models.bigram import BigramLanguageModel
from gpt_lab.training.trainer import (
    TrainConfig,
    estimate_loss,
    load_checkpoint,
    save_checkpoint,
    train,
)


def make_dataset(text: str = "abcdefghij" * 100) -> CharDataset:
    train_text, val_text = split_text(text, 0.9)
    tokenizer = CharTokenizer.from_text(train_text)
    return CharDataset.from_texts(train_text, val_text, tokenizer)


def test_one_step_reduces_loss_on_fixed_batch():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, 11, (4, 8))
    y = torch.randint(0, 11, (4, 8))

    _, before_loss = model(x, y)
    _, loss = model(x, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    _, after_loss = model(x, y)

    assert after_loss.item() < before_loss.item()


def test_estimate_loss_returns_finite_and_restores_train_mode():
    ds = make_dataset()
    model = BigramLanguageModel(ds.tokenizer.vocab_size, block_size=8)
    config = TrainConfig(batch_size=2, block_size=8, eval_iters=2, device="cpu")

    model.eval()
    loss = estimate_loss(model, ds, config, "train")

    assert math.isfinite(loss)
    assert loss > 0
    # estimate_loss 内部会切到 eval；结束后应恢复 train 模式。
    assert model.training is True


def test_checkpoint_roundtrip(tmp_path):
    ds = make_dataset()
    model = BigramLanguageModel(ds.tokenizer.vocab_size, block_size=8)
    metadata = {
        "vocab_chars": list(ds.tokenizer.chars),
        "train_config": {"learning_rate": 1e-3},
    }
    path = tmp_path / "bigram.pt"

    save_checkpoint(path, model, metadata)

    new_model = BigramLanguageModel(ds.tokenizer.vocab_size, block_size=8)
    loaded = load_checkpoint(path, new_model)

    assert loaded == metadata
    for key, value in model.state_dict().items():
        assert torch.equal(value, new_model.state_dict()[key])

    prompt = torch.zeros((1, 1), dtype=torch.long)
    torch.manual_seed(123)
    first = model.generate(prompt, max_new_tokens=5)
    torch.manual_seed(123)
    second = new_model.generate(prompt, max_new_tokens=5)
    assert torch.equal(first, second)


def test_train_smoke_returns_finite_losses():
    ds = make_dataset()
    model = BigramLanguageModel(ds.tokenizer.vocab_size, block_size=8)
    config = TrainConfig(
        batch_size=2,
        block_size=8,
        max_steps=5,
        eval_interval=5,
        eval_iters=1,
        learning_rate=1e-2,
        device="cpu",
        seed=0,
    )

    results = train(model, ds, config)

    assert math.isfinite(results["train_loss"])
    assert math.isfinite(results["val_loss"])
    assert len(results["history"]) >= 1
    assert results["history"][0]["step"] == 0
