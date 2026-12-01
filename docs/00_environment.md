# M0：环境与项目骨架

本文件记录 GPT_lab Phase 1 的开发环境、安装步骤和常见问题。目标是让训练在 **原生 Windows + RTX 3060** 上可复现。

## 1. 版本表

| 组件 | 目标版本 | 说明 |
|---|---|---|
| 操作系统 | Windows 11 原生 | 不使用 WSL |
| Python | 3.12.x | 不使用 miniconda base 的 3.14.6 |
| uv | 0.13.x | 创建虚拟环境和安装第三方依赖 |
| PyTorch | 2.15.0 + CUDA 13.2 | 从 PyTorch 专用 index 安装 |
| GPU | NVIDIA RTX 3060 12GB | 驱动 617.42 |
| pytest | 9.x | 单元测试 |

实际安装结果以 `.\run.ps1 experiments\01_mini_gpt\00_env_check.py` 的输出为准。

## 2. 安装步骤

在项目根目录 `D:\xuanyi\work\develop\GPT_lab` 执行：

```powershell
uv venv --python 3.12
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install "numpy>=1.26" "matplotlib>=3.8" "pytest>=8.0" "tqdm>=4.66"
```

注意：**不执行 `uv pip install -e .`**。本项目不把 `gpt-lab` 安装进 `.venv`，而是通过 `PYTHONPATH=src` 让 Python 找到源码。详见第 3 节。

验证：

```powershell
.\run.ps1 -c "import gpt_lab; print(gpt_lab.__file__)"
```

预期输出指向：

```text
D:\xuanyi\work\develop\GPT_lab\src\gpt_lab\__init__.py
```

然后运行完整的环境检查：

```powershell
.\run.ps1 experiments\01_mini_gpt\00_env_check.py
```

预期看到 `CUDA available: True`、GPU 名称、loss 和梯度范数，最后打印 `OK: CUDA matmul + autograd 验证通过。`

## 3. 为什么不安装本地项目

Python 默认只会在 `sys.path` 中查找模块。我们的源码在 `src/gpt_lab/`，而脚本在 `experiments/01_mini_gpt/`，所以直接运行脚本时，Python 不会自动找到 `gpt_lab`。

有几种解决方案：

| 方案 | 做法 | 评价 |
|---|---|---|
| editable install | `uv pip install -e .` | 标准做法，但会在 `.venv` 里注册本地包；本项目不采用 |
| PYTHONPATH | 运行时把 `src` 加入 `PYTHONPATH` | 本项目采用；不安装本地包 |
| 修改每个脚本的 `sys.path` | 每个脚本开头 `sys.path.insert(...)` | 重复、容易忘，不采用 |

本项目采用 **PYTHONPATH**：

- `run.ps1` 只给当前 Python 进程设置 `PYTHONPATH=src`；
- pytest 通过 `pyproject.toml` 里的 `pythonpath = ["src"]` 找到包；
- `.venv` 里只有第三方依赖，没有 `gpt-lab` 本地包。

如果之前误装过，可以卸载：

```powershell
uv pip uninstall gpt-lab
```

仓库里的 `uv.lock` 只是依赖解析记录。本项目不使用 `uv sync`，也不使用 `uv run`（它会尝试同步项目并可能重新安装本地包）；统一用 `run.ps1` 或直接调用 `.venv\Scripts\python.exe`。

### 运行方式

推荐统一用 `run.ps1`：

```powershell
# 运行脚本
.\run.ps1 experiments\01_mini_gpt\00_env_check.py

# 运行 pytest
.\run.ps1 -m pytest -q

# 运行一行 Python
.\run.ps1 -c "import gpt_lab; print(gpt_lab.__file__)"
```

`run.ps1` 使用项目自己的 `.venv\Scripts\python.exe`，不会触发 `uv run` 的项目同步/安装。

### 手动激活虚拟环境

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python experiments\01_mini_gpt\00_env_check.py
```

如果遇到执行策略限制：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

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

1. **确认 Python 版本**：`.\run.ps1 --version` 应为 3.12.x。
2. **确认 torch 版本**：`.\run.ps1 -c "import torch; print(torch.__version__, torch.version.cuda)"`。如果显示 `+cpu` 或 `CUDA None`，说明装的是 CPU wheel。
3. **确认虚拟环境**：`.\run.ps1 -c "import sys; print(sys.executable)"` 应指向项目下的 `.venv`。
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
- `run.ps1`：设置 `PYTHONPATH=src` 并运行 `.venv` Python，提交。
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

`run.ps1` 内部使用英文注释，是因为 Windows PowerShell 5.1 在读取无 BOM 的 UTF-8 脚本时，中文注释可能被错误解析。代码文件本身仍然是 UTF-8，Python 读取中文没有问题。

## 9. 快速命令

```powershell
# 运行全部测试
.\run.ps1 -m pytest -q

# 环境检查
.\run.ps1 experiments\01_mini_gpt\00_env_check.py

# 查看当前 git 状态
git status
```
