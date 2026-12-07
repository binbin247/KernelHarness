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


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = Model(*get_init_inputs()).to(device).eval()
    inputs = [t.to(device) for t in get_inputs()]
    with torch.no_grad():
        out = model(*inputs)
    print(f"matmul_gemm output: {tuple(out.shape)} {out.dtype} on {device}")
