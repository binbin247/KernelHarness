"""Compute-bound + Epilogue fusion task (KernelBench L2 #95, BF16)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    """GEMM + Bias + Swish + Tanh + GELU + Hardtanh."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.matmul(x)
        x = torch.sigmoid(x) * x
        x = torch.tanh(x)
        x = F.gelu(x)
        return F.hardtanh(x, min_val=-1.0, max_val=1.0)


batch_size = 4096
in_features = 2048
out_features = 8192


def get_inputs() -> list[torch.Tensor]:
    x = torch.randn(batch_size, in_features, dtype=torch.bfloat16)
    return [x]


def get_init_inputs() -> list[object]:
    return [in_features, out_features]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = Model(*get_init_inputs()).to(device).eval()
    inputs = [t.to(device) for t in get_inputs()]
    with torch.no_grad():
        out = model(*inputs)
    print(f"gemm_epilogue output: {tuple(out.shape)} {out.dtype} on {device}")
