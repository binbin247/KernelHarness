"""Compute-bound task: Square Matrix Multiplication (KernelBench L1 #1, BF16)."""

import math

import torch

TASK_META: dict[str, object] = {
    "name": "matmul_gemm",
    "bound": "compute",
    "source": "KernelBench level1/1_Square_matrix_multiplication_.py (BF16)",
    "dtype": "bfloat16",
    "atol": 2e-2,
    "rtol": 2e-2,
    "description": (
        "Compute C = A @ B for BF16 matrices using FP32 accumulation "
        "(AI ~1365 FLOPs/Byte on 4096^2, well above L40S ridge point ~419 FLOPs/Byte)."
    ),
}

MAIN_SHAPE = (4096, 4096, 4096)  # (M, K, N), matching KernelBench N = 2048 * 2
EDGE_SHAPES = (
    (513, 1025, 769),
    (128, 3584, 256),
)


def ref_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference PyTorch matrix multiplication C = A @ B."""
    return torch.matmul(a, b)


def _make_inputs(
    shape: tuple[int, int, int],
    seed: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k, n = shape
    scale = 1.0 / math.sqrt(k)
    gen = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16)
    b = torch.randn((k, n), generator=gen, device=device, dtype=torch.bfloat16) * scale
    return (a, b)


def get_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Primary benchmark inputs (4096x4096 BF16 GEMM, ~137.4 GFLOPs)."""
    return _make_inputs(MAIN_SHAPE, seed=seed)


def get_edge_inputs(seed: int = 0) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Non-power-of-two boundary shapes to verify tiling and K-loop masking."""
    return [
        _make_inputs(shape, seed=seed + i + 1) for i, shape in enumerate(EDGE_SHAPES)
    ]


if __name__ == "__main__":
    inputs = get_inputs(seed=0)
    out = ref_fn(*inputs)
    print(f"{TASK_META['name']} main output: {tuple(out.shape)} {out.dtype}")
    for idx, edge in enumerate(get_edge_inputs(seed=0)):
        edge_out = ref_fn(*edge)
        print(f"{TASK_META['name']} edge[{idx}] output: {tuple(edge_out.shape)}")
