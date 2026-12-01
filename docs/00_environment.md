# M0：环境与项目骨架

本文件记录 GPT_lab Phase 1 的开发环境、安装步骤和常见问题。目标是让训练在 **原生 Windows + RTX 3060** 上可复现。

## 1. 版本表

| 组件 | 目标版本 | 说明 |
|---|---|---|
| 操作系统 | Windows 11 原生 | 不使用 WSL |
| Python | 3.12.x | 不使用 miniconda base 的 3.14.6 |
| uv | 0.13.x | 创建虚拟环境和安装第三方依赖；角色等价于 conda |
| PyTorch | 2.15.0 + CUDA 13.2 | 从 PyTorch 专用 index 安装 |
| GPU | NVIDIA RTX 3060 12GB | 驱动 617.42 |
| pytest | 9.x | 单元测试 |

实际安装结果以 `env_check.py` 的输出为准。

## 2. 安装步骤

在项目根目录 `D:\xuanyi\work\develop\GPT_lab` 执行：

```powershell
uv venv --python 3.12
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install "numpy>=1.26" "matplotlib>=3.8" "pytest>=8.0" "tqdm>=4.66"
```

注意：**不执行 `uv pip install -e .`**。本项目不把 `gpt-lab` 安装进 `.venv`，而是把 `gpt_lab/` 直接放在仓库根目录。入口脚本也在根目录，运行时 Python 会自动把脚本所在目录（仓库根）加入 `sys.path`，所以 `import gpt_lab` 直接可用。

验证：

```powershell
.\.venv\Scripts\python.exe env_check.py
```

预期看到 `CUDA available: True`、GPU 名称、loss 和梯度范数，最后打印 `OK: CUDA matmul + autograd 验证通过。`

## 3. 运行方式

推荐直接调用项目自己的 `.venv` Python：

```powershell
# 环境检查
.\.venv\Scripts\python.exe env_check.py

# 运行全部测试
.\.venv\Scripts\python.exe -m pytest -q

# 运行一行 Python
.\.venv\Scripts\python.exe -c "import gpt_lab; print(gpt_lab.__file__)"
```

也可以先激活环境，再使用 `python`：

```powershell
.\.venv\Scripts\Activate.ps1
python env_check.py
python -m pytest -q
```

如果遇到执行策略限制：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 为什么不需要 PYTHONPATH 或本地安装

当前目录结构是：

```text
GPT_lab/
├── gpt_lab/          # 模块包，位于仓库根目录
├── env_check.py      # 入口脚本，位于仓库根目录
└── tests/
```

运行 `python env_check.py` 时，Python 会把脚本所在目录（仓库根）放在 `sys.path[0]`，因此能直接 `import gpt_lab`。

pytest 通过 `pyproject.toml` 里的配置找到包：

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
```

这比 `src/` 布局 + editable install / `PYTHONPATH` 更简单，也更接近“PyTorch + 一个环境”的旧习惯。

## 4. 为什么 torch 单独安装

PyPI 上的 Windows torch wheel 可能是 CPU 版本。如果直接 `uv pip install torch`，可能装到 CPU wheel，导致 `torch.cuda.is_available()` 为 False。

因此 torch 固定从 PyTorch 专用 index 安装：

```powershell
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

如果误装了 CPU 版，用下面的命令强制重装：

```powershell
uv pip install --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
```

## 5. `torch.cuda.is_available()` 为 False 的排查顺序

按这个顺序检查，不要一上来就重装驱动：

1. **确认 Python 版本**：`.\.venv\Scripts\python.exe --version` 应为 3.12.x。
2. **确认 torch 版本**：`.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda)"`。如果显示 `+cpu` 或 `CUDA None`，说明装的是 CPU wheel。
3. **确认虚拟环境**：`.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"` 应指向项目下的 `.venv`。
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
- `gpt_lab/`：可复用模块，提交。
- `env_check.py`：M0 环境检查入口，提交。
- `data/raw/`：原始数据，不提交。
- `data/processed/`：词表等中间产物，不提交。
- `checkpoints/`：模型权重，不提交。
- `logs/`：训练日志和图表，不提交。
- `experiments/`：实验配置、结果记录和探索脚本的归档；可提交。
- `tests/`：测试，提交。
- `docs/`：原理文档和开发计划，提交。

后续模块的入口脚本（如 `inspect_data.py`、`train_bigram.py`、`train_mini_gpt.py`）也放在仓库根目录，直接运行。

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
# 环境检查
.\.venv\Scripts\python.exe env_check.py

# 运行全部测试
.\.venv\Scripts\python.exe -m pytest -q

# 查看当前 git 状态
git status
```
