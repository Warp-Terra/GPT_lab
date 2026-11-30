import random

import numpy as np
import torch

from gpt_lab.utils.device import get_device
from gpt_lab.utils.seed import set_seed


def test_get_device_returns_available_device():
    device = get_device(verbose=False)
    assert isinstance(device, torch.device)
    if torch.cuda.is_available():
        assert device.type == "cuda"
    else:
        assert device.type == "cpu"


def test_set_seed_is_deterministic_for_torch():
    set_seed(123)
    first = torch.randn(8)
    set_seed(123)
    second = torch.randn(8)
    assert torch.equal(first, second)


def test_set_seed_is_deterministic_for_python_random():
    set_seed(123)
    first = random.random()
    set_seed(123)
    second = random.random()
    assert first == second


def test_set_seed_is_deterministic_for_numpy():
    set_seed(123)
    first = np.random.rand()
    set_seed(123)
    second = np.random.rand()
    assert first == second
