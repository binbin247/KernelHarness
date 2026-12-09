"""Compute-bound task: Square Matrix Multiplication (KernelBench L1 #1, BF16)."""

import math

import torch
import torch.nn as nn


class Model(nn.Module):
    """Single square matrix multiplication C = A @ B."""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A, B)


N = 2048 * 2


def get_inputs() -> list[torch.Tensor]:
    scale = 1.0 / math.sqrt(N)
    A = torch.randn(N, N, dtype=torch.bfloat16)
    B = torch.randn(N, N, dtype=torch.bfloat16) * scale
    return [A, B]


def get_init_inputs() -> list[object]:
    return []
