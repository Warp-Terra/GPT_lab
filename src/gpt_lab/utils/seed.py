"""随机种子工具。

深度学习训练里随机性来自多个地方：Python 的 random、NumPy 的随机数、
PyTorch 的 CPU/CUDA 随机数。只设置 `torch.manual_seed` 不足以让整个流程
可复现，所以这里统一设置。

注意：固定 seed 只能保证“同一环境、同一版本、同一设备”下尽可能一致。
CUDA 上有些算子本身是非确定性的（例如某些原子加操作），cuDNN 也可能选择
不同算法。因此实验记录仍要保存配置、版本和 git commit，不能只依赖 seed。
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """设置 Python、NumPy 和 PyTorch 的随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # 只有存在 CUDA 时才需要设置所有 GPU 的种子；没有 CUDA 时调用也安全，
    # 但显式判断能让读者清楚这一步在做什么。
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
