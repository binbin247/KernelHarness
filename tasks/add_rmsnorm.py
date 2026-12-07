"""Memory-bound task: Fused Residual Add + RMSNorm (KernelBench format, BF16)."""

import torch
import torch.nn as nn


class Model(nn.Module):
    """Fused residual addition followed by RMSNorm along the last dimension."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        hidden = (x + residual).float()
        rms = torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (hidden * rms).to(x.dtype) * self.weight


batch_size = 32
seq_len = 2048
hidden_size = 4096
eps = 1e-6


def get_inputs() -> list[torch.Tensor]:
    x = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16)
    residual = torch.randn(batch_size, seq_len, hidden_size, dtype=torch.bfloat16)
    return [x, residual]


def get_init_inputs() -> list[object]:
    return [hidden_size, eps]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = Model(*get_init_inputs()).to(device).eval()
    inputs = [t.to(device) for t in get_inputs()]
    with torch.no_grad():
        out = model(*inputs)
    print(f"add_rmsnorm output: {tuple(out.shape)} {out.dtype} on {device}")
