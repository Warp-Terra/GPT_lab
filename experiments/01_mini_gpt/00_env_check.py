"""M0 环境检查：确认 Python、PyTorch、CUDA 和自动微分都能正常工作。

运行：
    uv run python experiments/01_mini_gpt/00_env_check.py

这个脚本不是“import 成功就算通过”，而是会在 GPU 上真正做一次
矩阵乘法和反向传播，确保 CUDA kernel 与 autograd 都可用。
"""

from __future__ import annotations

import platform
import sys

import torch

from gpt_lab.utils.device import get_device


def main() -> None:
    print("=" * 72)
    print("GPT_lab 环境检查")
    print("=" * 72)
    print(f"Python      : {sys.version.split()[0]}")
    print(f"Platform    : {platform.platform()}")
    print(f"PyTorch     : {torch.__version__}")
    print(f"CUDA (torch): {torch.version.cuda}")
    print(f"cuDNN       : {torch.backends.cudnn.version()}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print()
        print("CUDA 不可用。请确认：")
        print("1. 安装的是 CUDA 版 PyTorch，而不是 PyPI 的 CPU wheel；")
        print("2. Python 是 3.12，虚拟环境是项目下的 .venv；")
        print("3. 重新安装 torch：")
        print(
            "   uv pip install --force-reinstall torch==2.15.0 "
            "--index-url https://download.pytorch.org/whl/cu132"
        )
        raise SystemExit(1)

    device = get_device(verbose=False)
    props = torch.cuda.get_device_properties(device)
    print(f"Device      : {device}")
    print(f"GPU         : {props.name}")
    print(f"GPU memory  : {props.total_memory / 1024**3:.2f} GiB")

    # 在目标设备上做一次真实的 matmul + backward。
    # requires_grad=True 让 PyTorch 记录计算图，backward 后检查梯度是否存在。
    a = torch.randn(1024, 1024, device=device, requires_grad=True)
    b = torch.randn(1024, 1024, device=device, requires_grad=True)
    loss = (a @ b).mean()
    loss.backward()

    # CUDA 是异步执行的：不同步的话，打印时 kernel 可能还没跑完，
    # 显存/耗时数据会不准确。同步后再读取结果。
    torch.cuda.synchronize()

    loss_value = loss.item()
    grad_norm = a.grad.norm().item()
    memory_allocated = torch.cuda.memory_allocated(device) / 1024**2

    print(f"loss        : {loss_value:.6f}")
    print(f"a.grad norm : {grad_norm:.6f}")
    print(f"memory alloc: {memory_allocated:.2f} MiB")

    assert torch.isfinite(loss), "loss 不是有限值"
    assert torch.isfinite(a.grad).all(), "梯度中出现 NaN/Inf"
    print()
    print("OK: CUDA matmul + autograd 验证通过。")


if __name__ == "__main__":
    main()
