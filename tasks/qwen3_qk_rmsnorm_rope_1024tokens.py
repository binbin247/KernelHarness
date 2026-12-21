"""Memory-bound task: Fused Q/K RMSNorm + NeoX RoPE for Qwen3-0.6B (FP16).

Requirements for downstream TEI AOT injection:
- Fuse Q RMSNorm, K RMSNorm, and NeoX RoPE for both Q and K into ONE `@triton.jit`
  kernel so each transformer layer launches a single CUDA kernel.
- Keep `num_tokens` (dim 0 of q, k, cos, sin) as a dynamic runtime integer argument
  (NOT `tl.constexpr`) so one compiled kernel serves any `num_tokens` in [1, 16384].
- Load all 128 elements of each `(token, head)` row before storing outputs so the
  kernel is alias-safe when invoked in-place (`q_out == q`, `k_out == k`).
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    """Per-head Q/K RMSNorm followed by NeoX rotary position embedding."""

    def __init__(
        self,
        num_q_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.eps = eps
        self.q_weight = nn.Parameter(torch.randn(head_dim, dtype=torch.float16))
        self.k_weight = nn.Parameter(torch.randn(head_dim, dtype=torch.float16))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_f = q.float()
        q_rms = torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        q_n = (q_f * q_rms * self.q_weight.float()).to(torch.float16)

        k_f = k.float()
        k_rms = torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        k_n = (k_f * k_rms * self.k_weight.float()).to(torch.float16)

        half = self.head_dim // 2
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q1, q2 = q_n[..., :half], q_n[..., half:]
        q_out = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
        k1, k2 = k_n[..., :half], k_n[..., half:]
        k_out = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
        return q_out, k_out


num_tokens = 1024
num_q_heads = 16
num_kv_heads = 8
head_dim = 128
eps = 1e-6


def get_inputs() -> list[torch.Tensor]:
    q = torch.randn(num_tokens, num_q_heads, head_dim, dtype=torch.float16)
    k = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=torch.float16)
    angles = torch.randn(num_tokens, head_dim // 2, dtype=torch.float32)
    cos = torch.cos(angles).to(torch.float16)
    sin = torch.sin(angles).to(torch.float16)
    return [q, k, cos, sin]


def get_init_inputs() -> list[object]:
    return [num_q_heads, num_kv_heads, head_dim, eps]
