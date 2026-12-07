"""Memory-bound task: Fused Residual Add + RMSNorm (adapted from KernelBench L1 #36)."""

import torch

TASK_META: dict[str, object] = {
    "name": "add_rmsnorm",
    "bound": "memory",
    "source": "KernelBench level1/36_RMSNorm_.py (adapted to LLM residual + RMSNorm)",
    "dtype": "bfloat16",
    "atol": 1e-2,
    "rtol": 1e-2,
    "description": (
        "Compute y = rmsnorm(x + residual, weight, eps) along the last dimension "
        "in FP32 accumulation and cast back to BF16."
    ),
}

MAIN_SHAPE = (32, 2048, 4096)
EDGE_SHAPES = (
    (17, 513, 3584),
    (4, 127, 4096),
)


def ref_fn(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference PyTorch implementation of fused residual add + RMSNorm."""
    hidden = (x + residual).float()
    rms = torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (hidden * rms).to(x.dtype) * weight


def _make_inputs(
    shape: tuple[int, int, int],
    seed: int,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16)
    residual = torch.randn(shape, generator=gen, device=device, dtype=torch.bfloat16)
    weight = torch.randn(shape[-1], generator=gen, device=device, dtype=torch.bfloat16)
    return (x, residual, weight)


def get_inputs(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Primary benchmark inputs (total DRAM traffic ~1.5 GiB >> 96 MB L2)."""
    return _make_inputs(MAIN_SHAPE, seed=seed)


def get_edge_inputs(
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Non-power-of-two boundary shapes to verify masking and stride handling."""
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
