"""Minimal fused Triton ModelNew fixture for `tasks/add_rmsnorm.py`."""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    stride_row,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    offset = row * stride_row + cols

    x = tl.load(x_ptr + offset, mask=mask, other=0.0)
    res = tl.load(res_ptr + offset, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)

    hidden = (x + res).to(tl.float32)
    mean_sq = tl.sum(hidden * hidden, axis=0) / n_cols
    rstd = tl.math.rsqrt(mean_sq + eps)
    out = (hidden * rstd).to(x.dtype) * w
    tl.store(out_ptr + offset, out, mask=mask)


class ModelNew(nn.Module):
    """Fused residual add + RMSNorm implemented with a single Triton kernel."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        x_2d = x.contiguous().view(-1, x.shape[-1])
        res_2d = residual.contiguous().view(-1, residual.shape[-1])
        out = torch.empty_like(x_2d)
        n_rows, n_cols = x_2d.shape
        block_size = triton.next_power_of_2(n_cols)
        _add_rmsnorm_kernel[(n_rows,)](
            x_2d,
            res_2d,
            self.weight,
            out,
            x_2d.stride(0),
            n_cols,
            self.eps,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
        return out.view_as(x)
