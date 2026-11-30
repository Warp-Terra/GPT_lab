# M0：环境与项目骨架

本文件记录 GPT_lab Phase 1 的开发环境、安装步骤和常见问题。目标是让训练在 **原生 Windows + RTX 3060** 上可复现。

## 1. 版本表

| 组件 | 目标版本 | 说明 |
|---|---|---|
| 操作系统 | Windows 11 原生 | 不使用 WSL |
| Python | 3.12.x | 不使用 miniconda base 的 3.14.6 |
| uv | 0.13.x | 创建虚拟环境和安装依赖 |
| PyTorch | 2.15.0 + CUDA 13.2 | 从 PyTorch 专用 index 安装 |
| GPU | NVIDIA RTX 3060 12GB | 驱动 617.42 |
| pytest | 8.x | 单元测试 |

实际安装结果以 `uv run python experiments/01_mini_gpt/00_env_check.py` 的输出为准。

## 2. 安装步骤

在项目根目录 `D:\xuanyi\work\develop\GPT_lab` 执行：

```powershell
uv venv --python 3.12
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install -e ".[dev]"
```

验证：

```powershell
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

预期输出类似：

```text
2.15.0+cu132 13.2 True
```

然后运行完整的环境检查：

```powershell
uv run python experiments/01_mini_gpt/00_env_check.py
```

预期看到 `CUDA available: True`、GPU 名称、loss 和梯度范数，最后打印 `OK: CUDA matmul + autograd 验证通过。`

## 3. 为什么 torch 单独安装

`pyproject.toml` 里没有把 `torch` 写进默认依赖，因为 PyPI 上的 Windows wheel 可能是 CPU 版本。如果直接执行 `uv pip install -e .`，可能把已经装好的 CUDA wheel 覆盖成 CPU wheel。

因此安装顺序固定为：

1. 先从 PyTorch 专用 index 安装 CUDA 版 torch；
2. 再安装项目本身和开发依赖。

如果误装了 CPU 版，用下面的命令强制重装：

```powershell
uv pip install --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

## 4. 激活虚拟环境

推荐直接使用 `uv run`，它会自动使用项目下的 `.venv`，不需要手动激活。

如果要在 PowerShell 里手动激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

如果遇到执行策略限制：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 5. `torch.cuda.is_available()` 为 False 的排查顺序

按这个顺序检查，不要一上来就重装驱动：

1. **确认 Python 版本**：`uv run python --version` 应为 3.12.x。
2. **确认 torch 版本**：`uv run python -c "import torch; print(torch.__version__, torch.version.cuda)"`。如果显示 `+cpu` 或 `CUDA None`，说明装的是 CPU wheel。
3. **确认虚拟环境**：`uv run python -c "import sys; print(sys.executable)"` 应指向项目下的 `.venv`。
4. **确认驱动**：`nvidia-smi` 能看到 RTX 3060 和驱动版本。
5. **重装 CUDA wheel**：使用上面的 `--force-reinstall` 命令。
6. **最后才考虑更新驱动**：CUDA wheel 自带运行时，通常只需要驱动足够新。

## 6. CPU 回退

所有代码都保留 CPU 路径：

- `get_device()` 在没有 CUDA 时返回 `cpu`；
- 测试默认可以在 CPU 上跑；
- Mini-GPT 的默认配置很小，CPU 也能完成单 batch 过拟合验证，只是正式训练会慢很多。

CPU 模式下建议降低 `batch_size`、`block_size`、`n_layer` 和 `n_embd`，先验证逻辑正确性。

## 7. 目录约定

- `.venv/`：虚拟环境，不提交。
- `data/raw/`：原始数据，不提交。
- `data/processed/`：词表等中间产物，不提交。
- `checkpoints/`：模型权重，不提交。
- `logs/`：训练日志和图表，不提交。
- `docs/`：原理文档和开发计划，提交。
- `src/gpt_lab/`：可复用代码，提交。
- `tests/`：测试，提交。
- `experiments/01_mini_gpt/`：实验入口，提交。

## 8. Windows 控制台中文输出

Windows 默认控制台代码页可能是 936（GBK）。如果脚本里的中文输出出现乱码，在运行前设置 UTF-8 模式：

```powershell
$env:PYTHONUTF8 = "1"
```

或者临时切换代码页：

```powershell
chcp 65001
```

这只影响当前 PowerShell 会话，不会修改项目文件。

## 9. 快速命令

```powershell
# 运行全部测试
uv run pytest -q

# 环境检查
uv run python experiments/01_mini_gpt/00_env_check.py

# 查看当前 git 状态
git status
```
