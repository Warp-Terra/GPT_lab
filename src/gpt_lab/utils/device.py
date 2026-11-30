"""设备选择工具。

训练代码不应该到处写 `if cuda else cpu`。把选择逻辑集中在这里：

- 有 CUDA 就用 CUDA；
- 没有 CUDA 就回退到 CPU。

CPU 回退不是“可有可无”的：它让测试、代码阅读和小规模调试在没有 GPU 的
机器上也能进行。正式训练时 CPU 会慢很多，但正确的代码应该能在两种设备上
跑通。
"""

from __future__ import annotations

import torch


def get_device(verbose: bool = True) -> torch.device:
    """返回当前可用的 torch.device。

    Args:
        verbose: 为 True 时打印设备名称和显存信息。

    Returns:
        `torch.device("cuda")`（CUDA 可用）或 `torch.device("cpu")`。
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        if verbose:
            props = torch.cuda.get_device_properties(0)
            total_gib = props.total_memory / 1024**3
            print(f"[device] 使用 CUDA: {props.name} ({total_gib:.2f} GiB)")
        return device

    if verbose:
        print("[device] CUDA 不可用，回退到 CPU。")
        print("[device] 测试和小模型可以跑，但正式训练会明显变慢。")
    return torch.device("cpu")
