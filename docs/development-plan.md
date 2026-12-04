# GPT_lab Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零实现一个可训练、可生成、可解释的 Character-level Mini-GPT，并在 Tiny Shakespeare 上完成首次训练与文本生成。

**Architecture:** 采用“最小闭环、纵向推进”的方式：先打通数据 → Tokenizer → Bigram 基线 → 训练/生成闭环，再依次替换为单头因果自注意力、多头注意力、Transformer Block，最后组装成 Mini-GPT。每个模块都有独立测试、可运行脚本和中文原理文档。

**Tech Stack:** Python 3.12、PyTorch 2.15.0（CUDA 13.2）、uv、pytest、matplotlib、PyYAML；原生 Windows 11 + RTX 3060 12GB。

**Spec:** `README.md`（项目目标与技术路线）+ 本文件 §2“设计基线”（2026-11-30 经用户确认）。

---

## 0. 文档定位与维护规则

### 0.1 这份文档是什么

这是 GPT_lab **Phase 1（Mini-GPT）的唯一开发计划**，同时承担 Phase 1 的设计基线。它回答四个问题：

1. 先做什么、后做什么；
2. 每个模块的文件、接口和测试是什么；
3. 怎样才算完成；
4. 开发过程中如何更新计划和相关文档。

### 0.2 文档放在哪里

- **正式版本（唯一以它为准）：`docs/development-plan.md`**，已于 2026-11-30 创建到仓库。
- OpenCode 初始存档：
  `C:\Users\xuany\.opencode\plan\2026-11-30-gpt-lab-phase1-development-plan.md`
- 后续所有更新都直接修改仓库内的 `docs/development-plan.md`；OpenCode 副本仅作初始存档，不再同步。

### 0.3 更新规则（每个模块完成后必须做）

1. 更新本文档 §9“进度跟踪”：状态、开始/完成日期、提交号、关键结果。
2. 更新 `README.md` 的“当前项目状态”表。
3. 更新对应模块文档中的“实际观察 / 踩坑记录”。
4. 把实验配置、loss、生成样例、耗时、显存写入
   `experiments/01_mini_gpt/RESULTS.md`。
5. 如果范围或设计发生变化，在 §11“变更记录”写清楚：日期、原因、影响。
6. 每次提交使用约定式提交信息，例如：
   - `chore: bootstrap project and verify CUDA`
   - `feat(data): add char tokenizer and batching`
   - `feat(model): add bigram baseline`
   - `test(model): pin causal attention behavior`
   - `docs: record phase 1 results`

### 0.4 状态图例

| 状态 | 含义 |
|---|---|
| 未开始 | 还没有写代码 |
| 进行中 | 已开始，测试或文档未完成 |
| 待验证 | 代码完成，等待用户阅读/验收 |
| 已完成 | 测试、脚本、文档、提交全部完成 |
| 阻塞 | 有明确问题，需要用户决策或外部条件 |

---

## 1. 背景与目标

### 1.1 项目目标

GPT_lab 是一个以 PyTorch 为核心的个人 AI 学习与工程实验项目。Phase 1 的目标不是训练“商业级大模型”，而是通过可控规模实验，建立从数据输入到推理输出的完整工程认知。

### 1.2 Phase 1 成功标准

- 能独立解释并实现 Character-level Tokenizer、Embedding、Self-Attention、Causal Mask、Multi-Head Attention、FFN、Residual、LayerNorm、Transformer Block、LM Head、Cross Entropy Loss。
- 能在 Tiny Shakespeare 上完成训练，保存/加载权重，并自回归生成文本。
- 能追踪一条数据从原始字符到 logits/loss 的完整张量形状变化。
- 能通过测试验证关键不变量，而不是只凭“程序没报错”。
- 实验可复现：固定 seed、保存配置、记录 loss 和生成样例。

### 1.3 学习验收（非代码验收）

每个模块结束后，用户应能回答该模块的“学习检查点”（见各任务末尾）。代码跑通不等于模块完成。

### 1.4 学习范围调整（2026-12-03）

用户当前的重点是 **Transformer 架构和细节**，不是训练理论。

- **当前重点**：Embedding、位置编码、Self-Attention、Q/K/V、scaled dot-product、causal mask、Multi-Head、FFN、残差、LayerNorm、Pre-LN、LM Head、权重绑定、张量形状、参数量。
- **训练只作为工具**：保留 `get_batch → forward → loss.backward → optimizer.step` 的最小闭环；只检查 loss 是否下降、能否生成、checkpoint 能否加载。
- **暂不深入**：AdamW 内部数学、学习率调度、weight decay、梯度裁剪理论、初始化理论、反向传播推导、混合精度、分布式、超参数搜索、正则化调参。
- 后续可以单独开一个 “training track” 补这些主题。

详见 `docs/learning-path.md`。

---

## 2. 设计基线（已确认）

### 2.1 环境

| 项目 | 决定 |
|---|---|
| 操作系统 | 原生 Windows 11，PowerShell |
| Python | 3.12.x，独立 `.venv`；不使用 miniconda base 的 3.14.6 |
| 包管理 | uv 0.13.x |
| PyTorch | 2.15.0，CUDA 13.2 wheel |
| GPU | RTX 3060 12GB，驱动 617.42 |
| 测试 | pytest |
| 绘图 | matplotlib（M2 起） |
| 配置 | M5 起使用 PyYAML |

安装命令（M0 执行）：

```powershell
git init
uv venv --python 3.12
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install "numpy>=1.26" "matplotlib>=3.8" "pytest>=8.0" "tqdm>=4.66"
```

说明：本项目**不把 `gpt-lab` 安装进 `.venv`**。`gpt_lab/` 和入口脚本都在仓库根目录，运行 `python env_check.py` 时脚本目录（仓库根）自动进入 `sys.path`，因此可以直接 `import gpt_lab`；pytest 通过 `pyproject.toml` 的 `pythonpath = ["."]` 找到包。torch 单独从 CUDA index 安装，避免 PyPI 的 CPU wheel 覆盖 CUDA wheel。详细原因写入 `docs/00_environment.md`。

### 2.2 推进策略：最小闭环、纵向推进

```text
M0 环境与骨架
  → M1 数据 + CharTokenizer + batch
  → M2 Bigram 基线（训练/评估/生成/checkpoint 闭环）
  → M3 单头因果自注意力
  → M4 多头注意力 + FFN + Transformer Block
  → M5 组装 Mini-GPT + 正式训练
  → M6 评估、对比、复盘
```

为什么不是先写 Transformer：

- 模型 loss 不降时，问题经常在数据切分、`x/y` 错位、device、shape，而不是模型。
- 先建立端到端闭环，后面每加一个模块只改变一个变量，错误可定位。
- Bigram 是最小语言模型，能直观看到交叉熵从 `ln(65) ≈ 4.174` 开始下降。

### 2.3 关键设计决策

| 决策 | 选择 | 原因 |
|---|---|---|
| Tokenizer | Character-level | 词表小（65）、每个 token 可解释，先学模型原理；BPE 放到 Phase 2 |
| 词表来源 | 只用 train split | 避免验证集信息泄漏 |
| 数据切分 | 连续 90/10，不随机打乱 | 防止相邻上下文同时出现在 train/val |
| 未知字符 | 直接抛 `ValueError` | 静默 `<unk>` 会掩盖数据问题 |
| 位置编码 | Learned Positional Embedding | 实现简单，与 GPT-2 一致；Phase 2 再对比正弦编码 |
| 归一化 | Pre-LN | 训练更稳定，现代 GPT 常用；Phase 2 再讨论 Post-LN |
| 权重绑定 | Token Embedding 与 LM Head 共享 | 减少参数，GPT-2 的做法；M5 加测试 |
| 训练精度 | FP32 | 先保证数值和逻辑正确；AMP 留到 Phase 6 |
| 配置方式 | M0-M4 用 dataclass，M5 起加 YAML | 避免过早引入配置系统 |
| 数据加载 | 自定义 `get_batch`，不用 DataLoader | 数据仅约 1MB，逻辑透明，便于理解 |

### 2.4 Phase 1 模块地图

| 模块 | 内容 | 主要产出 | 验收标准 |
|---|---|---|---|
| **M0** | 环境与骨架 | git、`.gitignore`、`pyproject.toml`、`.venv`、根目录 CUDA 检查脚本 | GPU 上 matmul + backward 成功 |
| **M1** | 数据与 Tokenizer | Tiny Shakespeare、CharTokenizer、split、`get_batch`、测试、数据报告 | 往返正确；`x/y` 形状和右移关系正确 |
| **M2** | Bigram 基线 | Embedding-only LM、训练循环、评估、生成、checkpoint | val loss 低于 4.174；保存/加载可复现 |
| **M3** | 单头因果自注意力 | Q/K/V、scaled dot-product、causal mask、dropout | 形状正确；未来 token 不影响过去输出 |
| **M4** | Transformer Block | 多头 attention、FFN、残差、Pre-LN | 形状正确；因果性保持；参数量公式对得上 |
| **M5** | Mini-GPT 组装与训练 | 完整模型、YAML 配置、训练/生成脚本、实验记录 | 约 1.8M 参数；loss 下降；可生成可读片段 |
| **M6** | 评估与复盘 | perplexity、bigram vs GPT 对比、Phase 1 复盘 | 能解释每个指标并复现实验 |

### 2.5 Phase 2-6 路线（概览，不在本计划详细展开）

| 阶段 | 内容 | 前置条件 |
|---|---|---|
| Phase 2 | GPT-2 架构、Byte-level BPE、124M 配置分析 | Phase 1 完成，能解释 Mini-GPT 每个模块 |
| Phase 3 | Hugging Face SFT、Full Fine-tuning、LoRA/QLoRA | Phase 2 完成，理解预训练与微调区别 |
| Phase 4 | CNN、ViT、CLIP、图文对比学习 | Phase 1-3 完成 |
| Phase 5 | 简化 VLM：CLIP ViT + GPT-2 + Projector | Phase 4 完成 |
| Phase 6 | 量化、ONNX、TensorRT、边缘部署 | 有可用的训练后模型 |

---

## 3. 全局约束

以下约束适用于所有任务，不再在每个任务中重复：

- **Python 版本**：3.12.x。默认 `python` 是 miniconda base 的 3.14.6 且没有 torch；所有命令必须使用 `.venv\Scripts\python.exe` 或先激活 `.venv`（不安装本地项目）。
- **平台**：原生 Windows 11，PowerShell。路径统一用 `pathlib.Path`；文本读写显式 `encoding="utf-8"`。
- **PyTorch**：2.15.0 + CUDA 13.2。必须验证 `torch.cuda.is_available() == True`；CPU 回退路径也要能跑小配置。
- **Phase 1 范围**：只做 Character-level；不引入 BPE、Hugging Face、AMP、TensorBoard/W&B。
- **测试不联网**：pytest 不允许下载数据；数据下载只在显式脚本/实验步骤中发生。
- **注释语言**：代码注释和文档用中文；变量、函数、类名用英文。
- **注释重点**：解释“为什么这样算”、张量形状、容易写错的地方；不逐行翻译代码。
- **每个模块的完成定义（DoD）**：代码 + 测试 + 可运行脚本 + 中文文档 + git 提交 + 用户能回答学习检查点。
- **不提交大文件**：`.venv/`、`data/raw/*`、`data/processed/*`、`checkpoints/*`、`logs/*` 全部 gitignore。
- **可复现**：固定 seed（默认 1337）；保存配置、loss、生成样例、git commit hash。
- **默认模型配置**：`vocab_size=65, block_size=128, n_layer=4, n_head=6, n_embd=192, dropout=0.0`，约 1.81M 参数（M5 实测并记录）。
- **默认训练配置**：AdamW，`lr=3e-4`，`weight_decay=0.1`，`grad_clip=1.0`，`batch_size=64`，`max_steps=5000`；以实际日志为准调整。
- **损失基线**：65 类均匀分布时交叉熵为 `ln(65) ≈ 4.174`；任何模型的第一版 loss 都应接近这个值。
- **数据事实**：Tiny Shakespeare 共 1,115,394 字符；90% train = 1,003,854，10% val = 111,540；词表 65；val 无未知字符。

---

## 4. Review Focus（最容易被忽略的 5 类错误）

这些是“代码能跑但结果错”的高风险点。每一条都必须在对应任务中有测试固定住。

| # | 风险 | 用户合理预期 | 固定它的测试 |
|---|---|---|---|
| 1 | **数据泄漏**：随机切分，或用全量文本建词表 | 验证集不参与训练，词表只来自训练集 | Task 1：`test_split_is_contiguous_and_complete`、`test_vocab_from_train_only` |
| 2 | **标签错位**：`y` 没有右移，或 block 边界 off-by-one | 每个位置的 `x` 预测右邻字符 | Task 1：`test_batch_shift_is_one_token` |
| 3 | **设备不一致**：数据在 CPU、模型在 GPU | batch 直接位于目标 device，训练不因 device 报错 | Task 1：`test_batch_respects_device`；Task 2：训练 smoke test |
| 4 | **因果掩码错误**：mask 未加、方向反了、softmax 维度错 | 未来 token 不能影响过去位置的输出 | Task 3：`test_future_tokens_do_not_change_past`；Task 4：block 级同测试 |
| 5 | **Loss/形状错误**：logits 展平错、loss 不是标量、忽略时间维 | `logits=[B,T,V]`，loss 为标量且等于手动交叉熵 | Task 2：`test_bigram_loss_matches_cross_entropy`；Task 5：GPT 同测试 |

补充：Tokenizer 的未知字符、Windows UTF-8、checkpoint 复现也分别在 Task 1/2/5 中有测试。

---

## 5. 目标文件结构

Phase 1 完成后的仓库结构（`README.md` 是项目总览 + 当前状态表）：

```text
GPT_lab/
├── README.md                          # 项目总览 + 当前状态表
├── pyproject.toml                  # 项目元数据、依赖说明、pytest 配置
├── .python-version                 # 3.12
├── .gitignore
├── configs/
│   └── mini_gpt.yaml               # M5 加入
├── data/
│   ├── raw/
│   │   ├── .gitkeep
│   │   └── tinyshakespeare.txt     # 下载，gitignored
│   ├── processed/
│   │   ├── .gitkeep
│   │   └── vocab.json              # 生成，gitignored
│   └── datasets.md                 # 来源、许可、SHA256、统计
├── gpt_lab/
│   ├── __init__.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── device.py               # get_device()
│   │   ├── seed.py                 # set_seed()
│   │   └── config.py               # M5：YAML -> dataclass
│   ├── data/
│   │   ├── __init__.py
│   │   ├── download.py             # 下载 + SHA256 校验
│   │   ├── char_tokenizer.py       # CharTokenizer
│   │   └── dataset.py              # split_text / CharDataset / get_batch
│   ├── models/
│   │   ├── __init__.py
│   │   ├── bigram.py               # M2
│   │   ├── attention.py            # M3/M4
│   │   ├── transformer.py          # M4
│   │   └── gpt.py                  # M5
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py              # 训练、评估、checkpoint
│   └── inference/
│       ├── __init__.py
│       └── generate.py             # 通用生成辅助
├── env_check.py                    # M0 环境检查（根目录入口）
├── inspect_data.py                 # M1 数据检查
├── attention_sandbox.py            # M3 注意力实验
├── train_bigram.py                 # M2 Bigram 训练
├── overfit_one_batch.py            # M5 单 batch 过拟合
├── train_mini_gpt.py               # M5 Mini-GPT 训练
├── generate.py                     # M5 生成
├── evaluate.py                     # M6 评估
├── experiments/01_mini_gpt/
│   └── RESULTS.md                  # 实验记录（提交）
├── tests/
│   ├── test_tokenizer.py
│   ├── test_dataset.py
│   ├── test_bigram.py
│   ├── test_trainer.py
│   ├── test_attention.py
│   ├── test_transformer.py
│   ├── test_gpt.py
│   └── test_config.py
├── checkpoints/                    # gitignored
├── logs/                           # gitignored
└── docs/
    ├── development-plan.md         # 本计划（正式版本）
    ├── 00_environment.md
    ├── 01_data_and_tokenizer.md
    ├── 02_bigram.md
    ├── 03_attention.md
    ├── 04_transformer.md
    ├── 05_training_and_eval.md
    ├── 06_experiment_report.md
    └── 07_phase1_review.md
```

文件职责原则：一个文件只承担一个清晰职责；模型、数据、训练、推理分开；测试文件按模块拆分；文档按学习顺序编号。

---

## 6. Phase 1 实施任务

> 执行方式：建议按 Task 0 → Task 6 顺序执行。每个 Task 结束都提交一次，并更新 §9 进度表。
>
> 每个 Task 的 Step 都是可勾选动作。实现代码时不要求照抄本计划中的片段；片段只用于锁定接口、断言和关键数值。

### Task 0：M0 环境、骨架与 CUDA 验证

**Files:**
- Create: `.gitignore`, `pyproject.toml`, `.python-version`
- Create: `gpt_lab/__init__.py`, `gpt_lab/utils/__init__.py`, `gpt_lab/utils/device.py`, `gpt_lab/utils/seed.py`
- Create: `tests/test_utils.py`
- Create: `env_check.py`
- Create: `data/raw/.gitkeep`, `data/processed/.gitkeep`, `checkpoints/.gitkeep`, `logs/.gitkeep`
- Create: `data/datasets.md`（先写来源和计划，M1 补统计）
- Create: `docs/00_environment.md`
- Existing: `docs/development-plan.md`（已在计划阶段创建；Task 0 只需确认并提交）
- Modify: 无（`README.md` 在 2026-12-04 仅重命名为 `.md` 扩展名，内容保留）

**Interfaces:**
- Consumes: 无
- Produces:
  - `get_device(verbose: bool = True) -> torch.device`
  - `set_seed(seed: int) -> None`
  - 可用的 `gpt_lab` 导入（根目录包 + 根目录入口脚本）与 `.venv`

- [ ] **Step 1：初始化 git 与忽略规则**

创建 `.gitignore`，至少包含：

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.idea/
.vscode/
data/raw/*
!data/raw/.gitkeep
data/processed/*
!data/processed/.gitkeep
checkpoints/*
!checkpoints/.gitkeep
logs/*
!logs/.gitkeep
*.pt
*.pth
```

执行 `git init`，然后 `git status` 确认只有预期文件。

- [ ] **Step 2：创建 `pyproject.toml`**

关键内容：

```toml
# 本项目不安装为本地 Python 包。
# 依赖用 uv pip install 装进 .venv；gpt_lab/ 和入口脚本都在仓库根目录。

[project]
name = "gpt-lab"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["numpy>=1.26", "matplotlib>=3.8"]

[project.optional-dependencies]
dev = ["pytest>=8.0", "tqdm>=4.66"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["."]
addopts = "-q"
```

同时创建 `.python-version`，内容为 `3.12`。

- [ ] **Step 3：创建虚拟环境并安装依赖**

```powershell
uv venv --python 3.12
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install "numpy>=1.26" "matplotlib>=3.8" "pytest>=8.0" "tqdm>=4.66"
```

**不执行 `uv pip install -e .`**。本项目不把 `gpt-lab` 安装进 `.venv`；`gpt_lab/` 和入口脚本在仓库根目录，直接运行脚本时 Python 会自动把仓库根加入 `sys.path`；pytest 通过 `pyproject.toml` 的 `pythonpath = ["."]` 找到包。

验证：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

Expected: `2.15.0+cu132 ... True`。

- [ ] **Step 4：先写失败测试，再实现 `device.py` 与 `seed.py`**

先写 `tests/test_utils.py`，覆盖：

- `get_device(verbose=False)` 返回 `torch.device`，有 CUDA 时为 `cuda`，否则为 `cpu`；
- `set_seed` 对 `torch`、Python `random`、NumPy 的随机序列都可复现。

运行：

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_utils.py -v
```

Expected: FAIL，`gpt_lab.utils.device` 不存在。

然后实现：

- `get_device`：优先 `cuda`，否则 `cpu`；`verbose=True` 时打印设备名和显存。
- `set_seed`：设置 `random`、`numpy.random`、`torch.manual_seed`、`torch.cuda.manual_seed_all`。

注释必须说明：为什么 CPU 回退路径要保留；为什么 seed 不能保证所有 CUDA 算子完全确定性。

再次运行测试，Expected: PASS。

- [ ] **Step 5：实现 `env_check.py` 并运行**

脚本必须：

1. 打印 Python、平台、torch、CUDA、cuDNN、GPU 名称、总显存；
2. 在目标 device 上创建 `a`、`b`（`1024×1024`，`requires_grad=True`）；
3. 计算 `loss = (a @ b).mean()`，执行 `loss.backward()`；
4. 打印 `loss.item()`、`a.grad.norm().item()`、`torch.cuda.memory_allocated()`；
5. 对 `torch.cuda.is_available()` 做断言，失败时给出明确安装提示。

Run:

```powershell
.\.venv\Scripts\python.exe env_check.py
```

Expected: 退出码 0；打印 `cuda_available=True`；loss 和 grad norm 都是有限值。

- [ ] **Step 6：写 `docs/00_environment.md`**

至少包含：版本表、安装命令、为什么 torch 单独安装、为什么不在 `.venv` 安装本地项目、根目录包和入口脚本的导入原理、如何激活 `.venv`、`torch.cuda.is_available()` 为 False 时的排查顺序、CPU 回退说明、Windows 中文输出编码。

- [ ] **Step 7：确认计划文件并提交**

确认 `docs/development-plan.md` 已存在（计划阶段已创建），然后：

```powershell
git add .
git commit -m "chore: bootstrap project and verify CUDA"
```

**学习检查点：**
- `loss.backward()` 具体计算了什么？为什么 `a.grad` 有值而 `b.grad` 也有值？
- 为什么打印显存/计时前常要 `torch.cuda.synchronize()`？
- `torch.device("cuda")` 和 `.to(device)` 分别在做什么？
- 如果 `torch.cuda.is_available()` 为 False，你会按什么顺序排查？

**DoD：** 环境检查脚本成功；`docs/00_environment.md` 完成；git 提交存在；用户能回答上述问题。

---

### Task 1：M1 数据下载、CharTokenizer 与 Batching

**Files:**
- Create: `gpt_lab/data/__init__.py`, `gpt_lab/data/download.py`, `gpt_lab/data/char_tokenizer.py`, `gpt_lab/data/dataset.py`
- Create: `tests/test_tokenizer.py`, `tests/test_dataset.py`
- Create: `inspect_data.py`
- Create: `docs/01_data_and_tokenizer.md`
- Modify: `data/datasets.md`（补来源、许可、SHA256、统计）

**Interfaces:**
- Consumes: `get_device`
- Produces:
  - `TINY_SHAKESPEARE_URL: str`
  - `TINY_SHAKESPEARE_SHA256: str`
  - `download_tiny_shakespeare(dest: Path, force: bool = False) -> Path`
  - `CharTokenizer.from_text(text: str) -> CharTokenizer`
  - `CharTokenizer.encode(text: str) -> list[int]`
  - `CharTokenizer.decode(ids: Sequence[int]) -> str`
  - `CharTokenizer.save(path: Path) -> None`
  - `CharTokenizer.load(path: Path) -> CharTokenizer`
  - `CharTokenizer.vocab_size: int`
  - `split_text(text: str, train_ratio: float = 0.9) -> tuple[str, str]`
  - `CharDataset.from_texts(train_text: str, val_text: str, tokenizer: CharTokenizer) -> CharDataset`
  - `CharDataset.get_batch(split: Literal["train", "val"], batch_size: int, block_size: int, device: torch.device, generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]`

**数据事实（写入文档与测试）：**
- URL: `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`
- SHA256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`
- 字节数: `1,115,394`
- 字符数: `1,115,394`（UTF-8 单字节字符）
- 词表: `65`，内容为 `"\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"`
- train: `1,003,854`；val: `111,540`
- val 未知字符: 无

- [ ] **Step 1：写 Tokenizer 的失败测试**

`tests/test_tokenizer.py` 至少包含：

```python
def test_roundtrip():
    tok = CharTokenizer.from_text("hello\nworld")
    assert tok.decode(tok.encode("hello\nworld")) == "hello\nworld"

def test_vocab_is_sorted_and_unique():
    tok = CharTokenizer.from_text("cabba")
    assert tok.chars == ("a", "b", "c")

def test_unknown_char_raises():
    tok = CharTokenizer.from_text("abc")
    with pytest.raises(ValueError, match="unknown character"):
        tok.encode("abcd")

def test_save_load_roundtrip(tmp_path):
    tok = CharTokenizer.from_text("abc\n")
    path = tmp_path / "vocab.json"
    tok.save(path)
    loaded = CharTokenizer.load(path)
    assert loaded.chars == tok.chars
```

再补一个测试：用 train split 建词表，验证 val 中所有字符都能编码。

- [ ] **Step 2：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_tokenizer.py -v
```

Expected: FAIL，`CharTokenizer` 未定义。

- [ ] **Step 3：实现 `CharTokenizer`**

要求：

- `from_text` 用 `sorted(set(text))`，保证确定性；
- `encode` 遇到未知字符时抛出 `ValueError`，错误信息包含字符和位置；
- `decode` 校验 id 范围；
- `save/load` 使用 JSON，`ensure_ascii=False`，文件编码 UTF-8；
- 注释解释“为什么排序”“为什么未知字符不静默处理”。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_tokenizer.py -v
```

Expected: PASS。

- [ ] **Step 4：写 Dataset 的失败测试**

`tests/test_dataset.py` 至少包含：

```python
def test_split_is_contiguous_and_complete():
    text = "0123456789" * 10
    train, val = split_text(text, 0.9)
    assert train + val == text
    assert len(train) == 90

def test_batch_shift_is_one_token():
    text = "abcdefghij" * 100
    train, val = split_text(text, 0.9)
    tok = CharTokenizer.from_text(train)
    ds = CharDataset.from_texts(train, val, tok)
    x, y = ds.get_batch(
        "train", batch_size=4, block_size=8, device=torch.device("cpu")
    )
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(y[:, :-1], x[:, 1:])

def test_batch_respects_device():
    # 有 CUDA 时用 cuda，否则 cpu；断言返回张量 device 与请求一致
    ...

def test_short_data_raises():
    # 数据长度 <= block_size 时，get_batch 抛 ValueError
    ...

def test_dataset_uses_train_vocab_and_rejects_unknown_val_char():
    train = "abc" * 100
    val = "d" * 10
    tok = CharTokenizer.from_text(train)
    with pytest.raises(ValueError, match="unknown character"):
        CharDataset.from_texts(train, val, tok)
```

- [ ] **Step 5：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v
```

Expected: FAIL。

- [ ] **Step 6：实现下载与 Dataset**

要求：

- 下载先写 `.tmp`，校验 SHA256 后再重命名为最终文件；已存在且 hash 正确则跳过；
- 所有路径用 `Path`；所有文本 I/O 显式 UTF-8；
- `CharDataset.from_texts` 接收已经切分好的 train/val 文本；调用方必须用 **train 文本** 建 tokenizer，再分别 encode；
- `get_batch` 用 `torch.randint(0, len(data) - block_size, ...)`，确保 `y` 的最后一个 token 不越界；
- 返回 `x.to(device)`、`y.to(device)`；
- 注释画出 `x/y` 的右移关系。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dataset.py -v
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: 全部 PASS。

- [ ] **Step 7：实现并运行 `inspect_data.py`**

脚本顺序必须是：读取原文 → `split_text` → 用 train 文本建 `CharTokenizer` → `CharDataset.from_texts`。

脚本输出：

1. 语料总字符数、train/val 字符数；
2. 词表大小、前 20 个字符的 `repr`；
3. 一段原文 → token ids → decode 回原文；
4. 一个 batch 的 `x.shape / y.shape / dtype / device`；
5. 把 `x` 和 `y` 解码成两行并排展示，肉眼确认右移；
6. 保存 `data/processed/vocab.json`。

Run:

```powershell
.\.venv\Scripts\python.exe inspect_data.py
```

Expected: 打印 `vocab_size=65`、`train=1003854`、`val=111540`，且 `x/y` 解码后错位一位。

- [ ] **Step 8：写文档并提交**

写 `docs/01_data_and_tokenizer.md`：字符级原理、词表、切分、`get_batch` 数据流、张量形状、常见错误。更新 `data/datasets.md`。

```powershell
git add .
git commit -m "feat(data): add tiny shakespeare loader and char tokenizer"
```

**学习检查点：**
- 为什么 Phase 1 用字符级而不是 BPE？
- 为什么词表只用 train split 构建？
- `x` 和 `y` 的形状分别是什么？`y` 为什么右移一位？
- 如果 `block_size=8`，`get_batch` 的随机起点最大是多少？为什么？
- 为什么验证集不能随机打乱字符？

**DoD：** 测试全绿；数据检查脚本输出符合预期；文档完成；提交存在；用户能回答上述问题。

---

### Task 2：M2 Bigram 基线、训练循环与生成

**Files:**
- Create: `gpt_lab/models/__init__.py`, `gpt_lab/models/bigram.py`
- Create: `gpt_lab/training/__init__.py`, `gpt_lab/training/trainer.py`
- Create: `gpt_lab/inference/__init__.py`, `gpt_lab/inference/generate.py`
- Create: `train_bigram.py`
- Create: `tests/test_bigram.py`, `tests/test_trainer.py`, `tests/test_generate.py`
- Create: `docs/02_bigram.md`
- Create: `experiments/01_mini_gpt/RESULTS.md`

**Interfaces:**
- Consumes: `CharTokenizer`, `CharDataset`, `get_device`, `set_seed`
- Produces:
  - `BigramLanguageModel(vocab_size: int, block_size: int)`
  - `BigramLanguageModel.forward(idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]`
  - `BigramLanguageModel.generate(idx: Tensor, max_new_tokens: int, temperature: float = 1.0) -> Tensor`
  - `TrainConfig` dataclass：`batch_size`, `block_size`, `max_steps`, `eval_interval`, `eval_iters`, `learning_rate`, `weight_decay`, `grad_clip`, `seed`, `device`
  - `estimate_loss(model, dataset, config, split: Literal["train", "val"]) -> float`
  - `train(model, dataset, config) -> dict[str, Any]`，包含 `train_loss`、`val_loss`、`history`、`steps`
  - `save_checkpoint(path: Path, model: nn.Module, metadata: dict) -> None`
  - `load_checkpoint(path: Path, model: nn.Module) -> dict`

  `metadata` 由调用方组装：Bigram 存 `tokenizer.chars` 和 `TrainConfig`；Mini-GPT 额外存 `GPTConfig` 和 `git_commit`。这样 checkpoint 接口不随模型类型变化。

- [ ] **Step 1：写 Bigram 的失败测试**

`tests/test_bigram.py` 至少包含：

```python
def test_logits_shape_and_scalar_loss():
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    x = torch.randint(0, 11, (2, 8))
    y = torch.randint(0, 11, (2, 8))
    logits, loss = model(x, y)
    assert logits.shape == (2, 8, 11)
    assert loss.ndim == 0

def test_loss_matches_cross_entropy():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    x = torch.randint(0, 11, (2, 8))
    y = torch.randint(0, 11, (2, 8))
    logits, loss = model(x, y)
    expected = F.cross_entropy(logits.view(-1, 11), y.view(-1))
    assert torch.allclose(loss, expected)

def test_generate_shape():
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    idx = torch.zeros((2, 3), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=5)
    assert out.shape == (2, 8)
```

- [ ] **Step 2：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_bigram.py -v
```

Expected: FAIL。

- [ ] **Step 3：实现 Bigram 模型**

`forward`：`logits = self.token_embedding(idx)`，形状 `[B,T,V]`；有 targets 时用 `F.cross_entropy(logits.view(-1, V), targets.view(-1))`。
`generate`：循环 `max_new_tokens`，取最后一步 logits，除以 temperature，softmax，`torch.multinomial`，拼接；`temperature == 0` 时用 argmax。
注释解释：这个模型没有上下文，等价于“给定当前字符，预测下一个字符”的查表模型。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_bigram.py -v
```

Expected: PASS。

- [ ] **Step 4：写 Trainer 的失败测试**

`tests/test_trainer.py` 至少包含：

```python
def test_one_step_reduces_loss_on_fixed_batch():
    torch.manual_seed(0)
    model = BigramLanguageModel(vocab_size=11, block_size=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randint(0, 11, (4, 8))
    y = torch.randint(0, 11, (4, 8))
    before, _ = model(x, y)
    loss, _ = model(x, y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    after, _ = model(x, y)
    assert after.item() < before.item()

def test_checkpoint_roundtrip(tmp_path):
    # 保存 -> 新模型加载 -> 固定 seed 生成 -> 两次结果相同
    ...
```

- [ ] **Step 5：运行测试确认失败，然后实现 Trainer**

实现 `TrainConfig`、`estimate_loss`、`train`、checkpoint 保存/加载。

训练循环要求：

- 每个 `eval_interval` 在 train/val 上评估；
- `train()` 返回 `history`（`step, train_loss, val_loss`），保持 trainer 与文件路径解耦；
- 由 `train_bigram.py` 负责写 CSV、保存 loss 曲线和 checkpoint；
- 注释解释 `model.train()` / `model.eval()`、`torch.no_grad()`、梯度清零的顺序。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_trainer.py -v
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: PASS。

- [ ] **Step 6：实现 `train_bigram.py`（正式训练等待用户确认后运行）**

流程：下载/加载数据 → 建 tokenizer 和 dataset → 建 bigram → 训练 → 评估 → 生成样例 → 保存 checkpoint/CSV/曲线。

> 用户要求先只做代码测试，不运行正式训练。因此本步骤先完成脚本和单元测试；`train_bigram.py` 的实际运行、loss 记录和样例生成等用户确认后再做。

Run（用户确认后）：

```powershell
.\.venv\Scripts\python.exe train_bigram.py
```

Expected:
- 初始 val loss 接近 `ln(65) ≈ 4.174`；
- 最终 val loss 明显低于 4.174（通常在 2.4-2.6，实际以日志为准）；
- 生成的是字符级“乱码”，但所有字符都在词表内；
- checkpoint 可加载并复现生成结果。

- [ ] **Step 7：写文档、提交代码；训练后补结果**

写 `docs/02_bigram.md`：Embedding-only LM、交叉熵、为什么它是基线、初始 loss 为什么是 `ln(V)`。
代码和单元测试完成后先提交；正式训练完成后再把实际 loss、样例、耗时写入 `experiments/01_mini_gpt/RESULTS.md` 并追加文档提交。

```powershell
git add .
git commit -m "feat(model): add bigram baseline and training loop"
```

**学习检查点：**
- Bigram 的 embedding 表每一行代表什么？
- 为什么初始 loss 约为 `ln(65)`？
- 为什么 bigram 没有“上下文”仍然是一个语言模型？
- `model.train()` 和 `model.eval()` 在这个模型里有什么影响？在后面的 dropout 模型里呢？
- checkpoint 里应该保存哪些东西，才能独立复现生成？

**DoD：** 测试全绿；代码提交；正式训练完成并记录 loss 曲线/样例（待用户确认后）；文档完成。

---

### Task 3：M3 单头因果自注意力

**Files:**
- Create: `gpt_lab/models/attention.py`
- Create: `tests/test_attention.py`
- Create: `attention_sandbox.py`
- Create: `docs/03_attention.md`
- Modify: `gpt_lab/models/__init__.py`

**Interfaces:**
- Consumes: 无（只依赖 PyTorch）
- Produces:
  - `SingleHeadAttention(n_embd: int, head_size: int, block_size: int, dropout: float = 0.0)`
  - `SingleHeadAttention.forward(x: Tensor, return_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]`
  - 输入 `x: [B,T,C]`；输出 `[B,T,head_size]`；`return_weights=True` 时额外返回 `[B,T,T]` 注意力权重

- [ ] **Step 1：写失败测试**

`tests/test_attention.py` 至少包含：

```python
def test_output_and_weight_shapes():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8)
    x = torch.randn(2, 8, 16)
    out, weights = attn(x, return_weights=True)
    assert out.shape == (2, 8, 16)
    assert weights.shape == (2, 8, 8)

def test_attention_rows_sum_to_one_and_future_is_masked():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8).eval()
    x = torch.randn(2, 8, 16)
    _, weights = attn(x, return_weights=True)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 8), atol=1e-5)
    assert torch.allclose(
        torch.triu(weights, diagonal=1), torch.zeros(2, 8, 8), atol=1e-6
    )

def test_future_tokens_do_not_change_past():
    torch.manual_seed(0)
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=8).eval()
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, 5:] += 10.0
    y1 = attn(x)
    y2 = attn(x2)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)

def test_sequence_longer_than_block_size_raises():
    attn = SingleHeadAttention(n_embd=16, head_size=16, block_size=4)
    with pytest.raises(ValueError, match="block_size"):
        attn(torch.randn(1, 5, 16))
```

- [ ] **Step 2：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_attention.py -v
```

Expected: FAIL。

- [ ] **Step 3：实现单头因果注意力**

要求：

- `key/query/value = nn.Linear(n_embd, head_size, bias=False)`；
- `att = q @ k.transpose(-2, -1) * head_size ** -0.5`；
- 在 `__init__` 注册 `tril` buffer：`torch.tril(torch.ones(block_size, block_size))`；
- `att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))`；
- `att = F.softmax(att, dim=-1)`；再 dropout；`out = att @ v`；
- 注释解释：为什么除以 `sqrt(head_size)`、为什么 mask 用 `-inf`、为什么 mask 必须在 softmax 之前。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_attention.py -v
```

Expected: PASS。

- [ ] **Step 4：实现并运行 `attention_sandbox.py`**

用一个小序列（例如 8 个 token）打印注意力矩阵，保存热图到 `logs/01_mini_gpt/attention.png`，并在注释中说明每一行代表“当前 token 能看到哪些过去 token”。

Run:

```powershell
.\.venv\Scripts\python.exe attention_sandbox.py
```

Expected: 热图下三角有值、上三角为 0；每行和为 1。

- [ ] **Step 5：写文档并提交**

写 `docs/03_attention.md`：Q/K/V 的直觉、缩放点积、因果 mask、softmax、张量形状流。

```powershell
git add .
git commit -m "feat(model): add causal self-attention"
```

**学习检查点：**
- Q、K、V 分别可以类比成什么？为什么需要三个不同的线性变换？
- 为什么除以 `sqrt(head_size)`？不除会怎样？
- 为什么 mask 用 `-inf` 而不是 0？如果在 softmax 之后 mask 会怎样？
- 为什么注意力矩阵的每一行和为 1？
- 这个模块的输出形状是什么？和输入相比少了什么维度？

**DoD：** 测试全绿；注意力热图生成；文档完成；提交存在；用户能回答上述问题。

---

### Task 4：M4 多头注意力、FFN 与 Transformer Block

**Files:**
- Create: `gpt_lab/models/transformer.py`
- Create: `tests/test_transformer.py`
- Create: `docs/04_transformer.md`
- Modify: `gpt_lab/models/__init__.py`

**Interfaces:**
- Consumes: `SingleHeadAttention`
- Produces:
  - `MultiHeadAttention(n_embd: int, n_head: int, block_size: int, dropout: float = 0.0)`
  - `FeedForward(n_embd: int, dropout: float = 0.0)`
  - `TransformerBlock(n_embd: int, n_head: int, block_size: int, dropout: float = 0.0)`
  - 三者 `forward(x: Tensor) -> Tensor`，输入输出均为 `[B,T,n_embd]`

- [ ] **Step 1：写失败测试**

`tests/test_transformer.py` 至少包含：

```python
def test_multi_head_shape_and_divisibility():
    mha = MultiHeadAttention(n_embd=16, n_head=4, block_size=8)
    x = torch.randn(2, 8, 16)
    assert mha(x).shape == (2, 8, 16)

    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(n_embd=15, n_head=4, block_size=8)

def test_block_preserves_shape_and_causality():
    torch.manual_seed(0)
    block = TransformerBlock(n_embd=16, n_head=4, block_size=8).eval()
    x = torch.randn(2, 8, 16)
    x2 = x.clone()
    x2[:, 5:] += 10.0
    y1 = block(x)
    y2 = block(x2)
    assert y1.shape == (2, 8, 16)
    assert torch.allclose(y1[:, :5], y2[:, :5], atol=1e-6)
```

- [ ] **Step 2：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_transformer.py -v
```

Expected: FAIL。

- [ ] **Step 3：实现多头注意力**

要求：

- `head_size = n_embd // n_head`，断言 `n_embd % n_head == 0`；
- 用 `nn.ModuleList([SingleHeadAttention(...) for _ in range(n_head)])`；
- 每个 head 输出 `[B,T,head_size]`，`torch.cat(..., dim=-1)` 得到 `[B,T,n_embd]`；
- 再过 `nn.Linear(n_embd, n_embd)` 和 dropout；
- 注释解释：为什么要 concat 后再投影，而不是直接平均。

- [ ] **Step 4：实现 FFN 与 Transformer Block**

要求：

- FFN：`Linear(n_embd, 4*n_embd) -> GELU -> Linear(4*n_embd, n_embd) -> Dropout`；
- Block 使用 Pre-LN：
  ```python
  x = x + self.sa(self.ln1(x))
  x = x + self.ffwd(self.ln2(x))
  ```
- 注释解释：残差解决什么问题、LayerNorm 在做什么、Pre-LN 与 Post-LN 的区别。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_transformer.py -v
.\.venv\Scripts\python.exe -m pytest -q
```

Expected: PASS。

- [ ] **Step 5：写文档并提交**

写 `docs/04_transformer.md`：多头、FFN、残差、LayerNorm、Pre-LN、形状流、参数量估算。

```powershell
git add .
git commit -m "feat(model): add multi-head attention and transformer block"
```

**学习检查点：**
- 多头注意力和单头注意力相比，多了什么能力？为什么不是简单重复？
- FFN 的 `4*n_embd` 扩张比有什么作用？
- 残差连接为什么能帮助训练深层网络？
- LayerNorm 对哪个维度归一化？为什么不是 BatchNorm？
- Pre-LN 和 Post-LN 的区别是什么？为什么 GPT-2 用 Pre-LN？

**DoD：** 测试全绿；文档完成；提交存在；用户能回答上述问题。

---

### Task 5：M5 组装 Mini-GPT、单 batch 过拟合与正式训练

**Files:**
- Create: `gpt_lab/models/gpt.py`
- Create: `gpt_lab/utils/config.py`
- Create: `configs/mini_gpt.yaml`
- Create: `overfit_one_batch.py`
- Create: `train_mini_gpt.py`
- Create: `generate.py`
- Create: `tests/test_gpt.py`, `tests/test_config.py`
- Create: `docs/05_training_and_eval.md`, `docs/06_experiment_report.md`
- Modify: `gpt_lab/models/__init__.py`, `gpt_lab/training/trainer.py`, `pyproject.toml`（加 `pyyaml`）

**Interfaces:**
- Consumes: `TransformerBlock`, `CharDataset`, `CharTokenizer`, `TrainConfig`
- Produces:
  - `GPTConfig` dataclass：`vocab_size, block_size=128, n_layer=4, n_head=6, n_embd=192, dropout=0.0`
  - `MiniGPT(config: GPTConfig)`
  - `MiniGPT.forward(idx: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]`
  - `MiniGPT.generate(idx: Tensor, max_new_tokens: int, temperature: float = 1.0) -> Tensor`
  - `count_parameters(model: nn.Module) -> int`
  - `load_yaml_config(path: Path) -> dict`
  - `GPTConfig.from_dict(data: dict) -> GPTConfig`

- [ ] **Step 1：写 GPT 的失败测试**

`tests/test_gpt.py` 至少包含：

```python
def test_logits_shape_and_scalar_loss():
    cfg = GPTConfig(vocab_size=11, block_size=8, n_layer=1, n_head=1, n_embd=8)
    model = MiniGPT(cfg)
    x = torch.randint(0, 11, (2, 8))
    y = torch.randint(0, 11, (2, 8))
    logits, loss = model(x, y)
    assert logits.shape == (2, 8, 11)
    assert loss.ndim == 0

def test_param_count_matches_formula_for_tiny_config():
    cfg = GPTConfig(vocab_size=11, block_size=4, n_layer=1, n_head=1, n_embd=8)
    model = MiniGPT(cfg)
    expected = 11 * 8 + 4 * 8 + (12 * 8 * 8 + 10 * 8) + 2 * 8
    assert count_parameters(model) == expected
```

参数公式的前提（必须与实现一致）：

- Token Embedding：`V*C`；Position Embedding：`T*C`；
- 每个 Block：`12*C^2 + 10*C`；
  - LN1 `2C`；QKV `3*C^2`（`bias=False`）；输出投影 `C^2 + C`；LN2 `2C`；FFN `8*C^2 + 5C`；
- 最终 LN：`2C`；
- LM Head 与 Token Embedding 绑定，不额外计数。

- [ ] **Step 2：运行测试确认失败**

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_gpt.py -v
```

Expected: FAIL。

- [ ] **Step 3：实现 `MiniGPT`**

要求：

- `token_embedding = nn.Embedding(vocab_size, n_embd)`；
- `position_embedding = nn.Embedding(block_size, n_embd)`；
- `blocks = nn.Sequential(*[TransformerBlock(...) for _ in range(n_layer)])`；
- `ln_f = nn.LayerNorm(n_embd)`；
- `lm_head = nn.Linear(n_embd, vocab_size, bias=False)`；
- 权重绑定：`self.lm_head.weight = self.token_embedding.weight`；
- `forward` 中断言 `T <= block_size`；`logits=[B,T,V]`；loss 用展平后的交叉熵；
- `generate` 每次只保留最后 `block_size` 个 token，再前向。

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_gpt.py -v
```

Expected: PASS。

- [ ] **Step 4：实现配置加载与训练脚本**

`configs/mini_gpt.yaml` 默认值：

```yaml
model:
  block_size: 128
  n_layer: 4
  n_head: 6
  n_embd: 192
  dropout: 0.0
train:
  batch_size: 64
  max_steps: 5000
  eval_interval: 250
  eval_iters: 100
  learning_rate: 3.0e-4
  weight_decay: 0.1
  grad_clip: 1.0
  seed: 1337
```

注意：`vocab_size` 在运行时从 tokenizer 读取并写入 `GPTConfig`；YAML 不硬编码词表大小。

`train_mini_gpt.py` 要求：

- 支持 `--config configs/mini_gpt.yaml`；
- 固定 seed；
- 保存 loss CSV 和曲线；
- 通过 `save_checkpoint(..., metadata={...})` 保存 checkpoint（含 `model_state_dict`、`gpt_config`、`train_config`、`vocab_chars`、`git_commit`）；
- 每 `eval_interval` 生成一次样例并写入日志；
- 训练结束打印最终 train/val loss、`exp(loss)`、耗时、显存峰值（正式的 `perplexity()` 工具在 Task 6 实现）。

- [ ] **Step 5：运行单 batch 过拟合 sanity check**

`overfit_one_batch.py` 用一个小配置（例如 `n_layer=2, n_head=4, n_embd=64, block_size=64`）在固定 batch 上训练 300 步。

Run:

```powershell
.\.venv\Scripts\python.exe overfit_one_batch.py
```

Expected: loss 从约 4.17 降到接近 0（例如 < 0.1）。如果降不下去，先检查数据右移、mask、loss 展平、学习率，不要继续正式训练。

- [ ] **Step 6：运行正式训练**

```powershell
.\.venv\Scripts\python.exe train_mini_gpt.py --config configs/mini_gpt.yaml
```

Expected:
- 参数量约 1.81M（实测并记录）；
- val loss 明显低于 bigram 基线；
- 生成文本具备莎士比亚风格的单词、标点和换行，但不要求语义连贯；
- checkpoint 可加载，固定 seed 可复现样例；
- 记录 GPU 显存峰值和训练耗时。

- [ ] **Step 7：写文档、记录结果、提交**

写 `docs/05_training_and_eval.md`（训练循环、AdamW、梯度裁剪、eval、perplexity）和 `docs/06_experiment_report.md`（配置、loss、样例、显存、耗时、问题）。
把实际结果写入 `experiments/01_mini_gpt/RESULTS.md`。

```powershell
git add .
git commit -m "feat(model): assemble and train mini-gpt"
```

**学习检查点：**
- 一个 token 从 `idx` 到 `logits` 经过了哪些张量形状？
- 为什么 LM Head 可以和 Token Embedding 共享权重？共享后参数量减少了多少？
- 位置编码为什么是“可学习”的？它和 attention 的 mask 分别解决什么问题？
- `generate` 中 temperature 的作用是什么？`temperature=0` 和 `temperature=1` 有什么区别？
- 为什么单 batch 过拟合是有效的 sanity check？
- train loss 和 val loss 的差距说明什么？

**DoD：** 单 batch 过拟合成功；正式训练完成；loss/样例/显存/耗时记录；checkpoint 可加载；文档完成；提交存在。

---

### Task 6：M6 评估、Bigram 对比与 Phase 1 复盘

**Files:**
- Create: `evaluate.py`
- Create: `docs/07_phase1_review.md`
- Modify: `experiments/01_mini_gpt/RESULTS.md`, `docs/06_experiment_report.md`, `README.md`（状态表）, `docs/development-plan.md`（进度表）

**Interfaces:**
- Consumes: 所有前序模块与 checkpoint
- Produces:
  - `perplexity(loss: float) -> float`
  - 评估脚本：加载 bigram/Mini-GPT checkpoint，计算 val loss/perplexity，生成同 prompt 对比样例

- [ ] **Step 1：实现并测试 perplexity**

```python
def test_perplexity_of_uniform_vocab():
    assert perplexity(math.log(65)) == pytest.approx(65.0)
```

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Expected: PASS。

- [ ] **Step 2：实现 `evaluate.py`**

要求：

- 加载两个 checkpoint；
- 在同一个 val split 上计算 loss 和 perplexity；
- 用相同 prompt（例如 `"ROMEO:"`）生成相同长度样例；
- 输出 Markdown 表格到 `experiments/01_mini_gpt/RESULTS.md`。

- [ ] **Step 3：运行评估并写对比结论**

对比：
- 参数量；
- val loss / perplexity；
- 生成样例的可读性；
- 训练耗时和显存；
- 失败案例（重复、乱码、过长单词等）。

- [ ] **Step 4：写 Phase 1 复盘**

`docs/07_phase1_review.md` 至少回答：

1. 哪个模块最难理解？为什么？
2. 哪个 bug 最隐蔽？测试是否提前发现了它？
3. Bigram 和 Mini-GPT 的差距来自哪里？
4. 如果进入 Phase 2（GPT-2），哪些设计需要改变？（BPE、层数、宽度、初始化、学习率调度、数据规模）
5. 下一阶段最想验证的三个问题。

- [ ] **Step 5：更新 README.md 和计划进度**

把 `README.md` 的 Phase 1 状态改为实际状态；把本计划 §9 的 M0-M6 状态、日期、提交号、关键结果填完整。

- [ ] **Step 6：提交**

```powershell
git add .
git commit -m "docs: complete phase 1 evaluation and review"
```

**学习检查点：**
- perplexity 的物理意义是什么？为什么 `exp(loss)` 等于“模型在多少个等概率选项之间犹豫”？
- 为什么 Mini-GPT 的 val loss 能低于 bigram？上下文起了什么作用？
- 如果 val loss 远高于 train loss，你会先检查什么？
- Phase 2 的 GPT-2 与 Phase 1 的 Mini-GPT，架构上最关键的三个差异是什么？

**DoD：** 对比表完成；复盘文档完成；README.md/计划更新；提交存在。

---

## 7. 测试策略

### 7.1 测试分层

| 层级 | 内容 | 运行时机 |
|---|---|---|
| 单元测试 | Tokenizer、split、batch、attention、block、GPT 形状/因果性/参数量 | 每次改动 |
| 训练 smoke test | 单 batch 一步 loss 下降、checkpoint roundtrip | 每次改动 Trainer |
| 过拟合 sanity check | 单 batch 300 步 loss 接近 0 | M5 正式训练前 |
| 集成实验 | Tiny Shakespeare 正式训练、生成、评估 | 每个模块完成后 |

### 7.2 测试约定

- 测试默认在 CPU 上跑；有 CUDA 时额外跑 device 测试。
- 测试不下载数据；用内存中的小文本构造 tokenizer/dataset。
- 固定 seed；涉及随机生成的测试要显式 `torch.manual_seed`。
- 断言优先检查**不变量**：形状、dtype、device、右移关系、因果性、概率和、参数量公式。
- 不为“实现细节”写脆弱测试；测试行为，不测试私有变量。

### 7.3 每次提交前的命令

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe env_check.py
```

涉及数据的改动再加：

```powershell
.\.venv\Scripts\python.exe inspect_data.py
```

---

## 8. 文档与实验记录规范

### 8.1 每个模块文档必须包含

1. 这个模块解决什么问题；
2. 输入/输出张量形状；
3. 关键公式或数据流图；
4. 为什么这样设计（至少 3 个决策）；
5. 常见错误；
6. 实际观察/踩坑记录（开发后补）。

### 8.2 实验记录 `RESULTS.md`

每次正式实验记录：

- 日期、git commit；
- 模型配置、训练配置；
- 数据版本/SHA256；
- train/val loss、perplexity；
- 生成样例；
- 训练耗时、GPU 显存峰值；
- 结论与下一步。

### 8.3 README.md 状态表

每个模块完成后更新 Phase 1 状态；Phase 1 全部完成后，把“当前首要任务”改为 Phase 2 的入口任务。

---

## 9. 进度跟踪

**最后更新：2026-12-01**

| 模块 | 状态 | 开始日期 | 完成日期 | 提交 | 关键结果 | 备注 |
|---|---|---|---|---|---|---|
| M0 环境与骨架 | 已完成 | 2026-11-30 | 2026-12-01 | bf18393, a1a383b, 5123319 | Python 3.12.10；torch 2.15.0+cu132；CUDA True；RTX 3060 12GB；4 tests passed；env check OK；根目录包 + 根目录入口，不安装本地包 | 用户已阅读并确认 |
| M1 数据与 Tokenizer | 已完成 | 2026-12-01 | 2026-12-01 | 971c08f | Tiny Shakespeare 1,115,394 字符；vocab 65；train 1,003,854；val 111,540；22 tests passed；`inspect_data.py` OK | 用户已确认；后续补充了 encode/decode、词表内容、train/val 区别、自监督 next-token 的文档说明 |
| M2 Bigram 基线 | 已完成 | 2026-12-01 | 2026-12-03 | 089fcfa, 305ad56 | 2000 steps，26.72 秒；train 2.9147 / val 2.9263；checkpoint 可加载并生成 | 初始 4.73 因随机初始化；最终 2.93 未完全收敛；训练调参不作为当前学习重点 |
| M3 单头自注意力 | 待验证 | 2026-12-03 | — | 32848bf | 单头 causal attention 实现；6 个 attention 测试；总计 41 tests passed；热图 `logs/01_mini_gpt/attention.png` | 等用户阅读 `attention.py` / `test_attention.py` / `attention_sandbox.py` / `docs/03_attention.md` 后确认 |
| M4 Transformer Block | 未开始 | | | | | |
| M5 Mini-GPT 训练 | 未开始 | | | | | |
| M6 评估与复盘 | 未开始 | | | | | |

**当前下一步：** M3 实现完成，状态为“待验证”。请用户阅读 `gpt_lab/models/attention.py`、`tests/test_attention.py`、`attention_sandbox.py` 和 `docs/03_attention.md`，确认理解后再进入 **M4：多头注意力 + FFN + Transformer Block**。

---

## 10. 风险与应对

| 风险 | 症状 | 应对 |
|---|---|---|
| CUDA wheel 装错 | `torch.cuda.is_available()` 为 False | 确认 Python 3.12、`torch==2.15.0+cu132`、从 PyTorch 专用 index 安装；重装前先卸载 CPU wheel |
| Windows 路径/编码 | 文件找不到、中文乱码 | 全部用 `pathlib.Path`；文本 I/O 显式 UTF-8 |
| 数据下载失败 | 无法访问 GitHub raw | 手动下载到 `data/raw/tinyshakespeare.txt`，脚本校验 SHA256；文档记录来源 |
| 训练太慢 | 每步耗时高 | 降低 `n_layer/n_embd/block_size/batch_size`；先用单 batch 过拟合验证正确性 |
| loss 为 NaN | 训练几步后爆炸 | 降低学习率；检查 mask 的 `-inf`、softmax 维度、数据 id 范围、梯度裁剪 |
| 过拟合/欠拟合 | train/val 差距大或都高 | 调整 dropout、模型规模、训练步数；先确认数据管道正确 |
| 范围蔓延 | 想提前加 BPE/AMP/TensorBoard | 记住 Phase 1 只做字符级 Mini-GPT；新想法写入 Phase 2 待办，不插入当前计划 |
| 计划与代码脱节 | 文档描述和实现不一致 | 每个 Task 结束时按 §0.3 更新计划、README.md、模块文档、RESULTS |

---

## 11. 变更记录

| 日期 | 变更 | 原因 | 影响 |
|---|---|---|---|
| 2026-11-30 | 初始计划创建 | 用户确认路线 A、原生 Windows 环境、模块化教学库 | Phase 1 按 M0-M6 执行 |
| 2026-11-30 | 固定 Tiny Shakespeare SHA256 与数据统计 | 保证数据可复现 | M1 下载脚本使用固定校验值 |
| 2026-11-30 | 计划文件写入仓库 `docs/development-plan.md` | 用户切换到执行模式，要求先落盘计划 | 后续以仓库版本为准；Task 0 不再复制 |
| 2026-12-01 | 工程结构简化为根目录包 + 根目录入口 | 用户觉得架构复杂，不希望安装本地项目 | 删除 `src/`、`run.ps1`、`PYTHONPATH`；`gpt_lab/` 与入口脚本放根目录；pytest 用 `pythonpath=["."]`；命令改为 `.\.venv\Scripts\python.exe ...` |
| 2026-12-01 | M2 代码与单元测试完成，正式训练暂缓 | 用户要求先只做代码测试，确认后再训练 | 提交 `089fcfa`；训练完成后再补 `RESULTS.md` 和 M2 状态 |
| 2026-12-03 | 学习范围调整为“架构优先，训练后置” | 用户训练基础不足，当前重点是 Transformer 架构 | 新增 `docs/learning-path.md`；训练只做最小 smoke test；优化器/反向传播/超参数等暂缓 |
| 2026-12-03 | M2 正式训练完成 | 用户要求走完流程，但学习重点仍在架构 | 2000 步，26.72 秒，train 2.9147 / val 2.9263；checkpoint 可加载；训练调参暂缓 |
| 2026-12-03 | M3 单头 causal attention 实现完成 | 架构优先学习路径 | 6 个 attention 测试；41 total tests；热图生成；等待用户确认后进入 M4 |
| 2026-12-04 | `README` 重命名为 `README.md` | 原文件名没有 `.md`，GitHub 不按 Markdown 渲染 | 文件内容不变；GitHub 可正常渲染标题、表格、代码块 |

---

## 12. 当前状态与下一步

- M0、M1、M2 已完成。
- M2 正式训练已完成：2000 步，训练 26.72 秒，train loss 2.9147，val loss 2.9263，checkpoint 可加载生成。
- M3 单头 causal attention 已实现：6 个 attention 测试，41 total tests passed，热图已生成；状态为“待验证”。
- 学习范围已调整为 **架构优先，训练后置**，详见 `docs/learning-path.md`。
- 当前重点：Transformer 架构（attention、mask、FFN、残差、LayerNorm、位置编码、Mini-GPT）。

下一步：

1. 用户阅读 `gpt_lab/models/attention.py`、`tests/test_attention.py`、`attention_sandbox.py`、`docs/03_attention.md`。
2. 确认后进入 **M4：多头 attention + FFN + 残差 + LayerNorm + Transformer Block**。
3. 训练细节（优化器、学习率、反向传播理论、超参数）暂缓，后续单独开 training track。

> 执行方式：**Native（当前会话逐模块实现）**。这是学习型项目，需要频繁解释代码、回答“为什么”、根据你的理解调整节奏。
