"""Compute-bound + Epilogue fusion task (adapted from KernelBench L2 #95, BF16)."""

import math

import torch
import torch.nn.functional as F

TASK_META: dict[str, object] = {
    "name": "gemm_epilogue",
    "bound": "compute+epilogue",
    "source": "KernelBench level2/95_Matmul_Add_Swish_Tanh_GELU_Hardtanh.py (BF16)",
    "dtype": "bfloat16",
    "atol": 2e-2,
    "rtol": 2e-2,
    "description": (
        "Compute hardtanh(gelu(tanh(swish(x @ weight + bias))), -1, 1) in BF16. "
        "GEMM body is compute-bound (AI ~1170 FLOPs/Byte); fusing the 6-step "
        "epilogue into GEMM registers eliminates ~800 MB of intermediate DRAM I/O."
    ),
}

MAIN_SHAPE = (4096, 2048, 8192)  # (M, K, N): ~137.4 GFLOPs GEMM, 64 MiB output
EDGE_SHAPES = (
    (513, 1025, 769),
    (128, 1536, 3584),
)


def ref_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    """Reference PyTorch GEMM + Bias + Swish + Tanh + GELU + Hardtanh."""
    y = torch.matmul(x, weight) + bias
    y = torch.sigmoid(y) * y
    y = torch.tanh(y)
    y = F.gelu(y)
    return torch.clamp(y, min=-1.0, max=1.0)


def _make_inputs(
    shape: tuple[int, int, int],
    seed: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k, n = shape
    scale = 1.0 / math.sqrt(k)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((m, k), generator=gen, device=device, dtype=torch.bfloat16)
    weight = (
        torch.randn((k, n), generator=gen, device=device, dtype=torch.bfloat16) * scale
    )
    bias = torch.randn((n,), generator=gen, device=device, dtype=torch.bfloat16) * 0.1
    return (x, weight, bias)


def get_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Primary benchmark inputs (4096x2048 @ 2048x8192 + 6-step epilogue)."""
    return _make_inputs(MAIN_SHAPE, seed=seed)


def get_edge_inputs(
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Non-power-of-two boundary shapes to verify tiling and epilogue masking."""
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
