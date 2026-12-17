"""数值稳定的激活函数。"""

import torch

ALPHA = 0.01


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    z = torch.exp(torch.where(x >= 0, -x, x))
    return torch.where(x >= 0, 1 / (1 + z), z / (1 + z))


def tanh(x: torch.Tensor) -> torch.Tensor:
    z = torch.exp(torch.where(x >= 0, -2 * x, 2 * x))
    return torch.where(x >= 0, 1 - z, z - 1) / (1 + z)


def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x > 0, x, torch.zeros_like(x))


def leaky_relu(x: torch.Tensor, alpha: float = ALPHA) -> torch.Tensor:
    return torch.where(x > 0, x, alpha * x)
