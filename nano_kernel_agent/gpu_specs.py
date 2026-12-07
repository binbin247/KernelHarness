"""Dynamic GPU probing with lightweight static datasheet supplements."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class GpuSupplement:
    """Datasheet fields unavailable from torch.cuda.get_device_properties."""

    memory_type: str
    peak_memory_bw_gbps: float
    peak_fp32_tflops: float
    peak_fp16_tflops: float
    peak_fp8_tflops: float | None = None


@dataclass(frozen=True, slots=True)
class GpuProfile:
    """Combined runtime device properties, optional datasheet peaks, and playbook."""

    name: str
    sm_arch: str
    architecture: str
    sm_count: int
    memory_gb: float
    l2_cache_bytes: int
    l2_cache_mb: float
    max_threads_per_sm: int
    shared_mem_per_block_kb: int
    shared_mem_per_sm_kb: int
    regs_per_sm: int
    playbook: str
    memory_type: str | None = None
    peak_memory_bw_gbps: float | None = None
    peak_fp32_tflops: float | None = None
    peak_fp16_tflops: float | None = None
    peak_fp8_tflops: float | None = None

    def to_prompt(self) -> str:
        """Render concise hardware facts and architecture rules for LLM prompts."""
        mem_desc = f"{self.memory_gb:.1f} GiB"
        if self.memory_type:
            mem_desc = f"{mem_desc} ({self.memory_type})"

        lines = [
            f"- GPU: {self.name} ({self.architecture}, `{self.sm_arch}`)",
            f"- SMs: {self.sm_count} | Max Threads/SM: {self.max_threads_per_sm}",
            f"- Memory: {mem_desc} | L2 Cache: {self.l2_cache_mb:.1f} MiB",
            (
                f"- Shared Mem: {self.shared_mem_per_block_kb} KB/block "
                f"({self.shared_mem_per_sm_kb} KB/SM) | Regs/SM: {self.regs_per_sm}"
            ),
        ]
        if self.peak_memory_bw_gbps is not None:
            lines.append(
                f"- Peak Memory Bandwidth: {self.peak_memory_bw_gbps:.0f} GB/s"
            )

        compute_parts: list[str] = []
        if self.peak_fp32_tflops is not None:
            compute_parts.append(f"FP32 {self.peak_fp32_tflops:.1f}")
        if self.peak_fp16_tflops is not None:
            compute_parts.append(f"FP16/BF16 TC {self.peak_fp16_tflops:.1f}")
        if self.peak_fp8_tflops is not None:
            compute_parts.append(f"FP8 TC {self.peak_fp8_tflops:.1f}")
        if compute_parts:
            lines.append(f"- Peak Dense Compute (TFLOPS): {', '.join(compute_parts)}")

        lines.append(f"- Architecture Guidance:\n{self.playbook}")
        return "\n".join(lines)


ARCH_NAMES: Mapping[str, str] = MappingProxyType(
    {
        "sm_80": "Ampere",
        "sm_86": "Ampere",
        "sm_89": "Ada Lovelace",
        "sm_90": "Hopper",
        "sm_100": "Blackwell",
    }
)

_DEFAULT_PLAYBOOK = (
    "  * Coalesce global loads/stores and vectorize contiguous accesses.\n"
    "  * Keep per-block shared memory and register pressure within SM limits.\n"
    "  * Tune BLOCK sizes, num_warps, and num_stages via @triton.autotune."
)

ARCH_PLAYBOOKS: Mapping[str, str] = MappingProxyType(
    {
        "sm_89": (
            "  * Ada Lovelace (`sm_89`): NO Hopper TMA, WGMMA, or thread-block"
            " clusters.\n"
            "  * High compute-to-bandwidth ratio (GDDR6): prioritize fusion,"
            " vectorized loads, and minimizing DRAM round-trips.\n"
            "  * Large L2 cache (e.g., 96 MiB on L40S): use PID swizzling /"
            " tiled reuse for GEMM-like workloads.\n"
            "  * Keep block shared memory <= 96 KB and tune num_stages (2-4)"
            " to avoid register/SMEM occupancy cliffs."
        ),
        "sm_90": (
            "  * Hopper (`sm_90`): large SMEM (up to 228 KB/SM) supports larger"
            " tiles and deeper pipelines (num_stages=3-5).\n"
            "  * Maximize Tensor Core utilization and L2 tile grouping for"
            " compute-bound matmul/epilogue kernels.\n"
            "  * Keep global loads coalesced and avoid unnecessary sync stalls."
        ),
        "sm_80": (
            "  * Ampere (`sm_80`): HBM2e bandwidth with up to 164 KB/SM SMEM;"
            " no FP8 Tensor Cores or Hopper TMA.\n"
            "  * Favor cp.async software pipelining (num_stages=3-4) and"
            " vectorized contiguous memory access."
        ),
        "sm_86": (
            "  * Ampere (`sm_86`): GDDR6X with <= 100 KB/SM SMEM; no FP8"
            " Tensor Cores or Hopper TMA.\n"
            "  * Favor fusion, coalesced vectorized access, and moderate"
            " num_stages (2-3) to preserve occupancy."
        ),
    }
)

# Ordered most-specific first; all TFLOPS values are dense (non-sparse).
_SKU_SUPPLEMENTS: tuple[tuple[tuple[str, ...], GpuSupplement], ...] = (
    (
        ("l40s",),
        GpuSupplement("GDDR6", 864.0, 91.6, 362.05, 733.0),
    ),
    (
        ("h800", "pcie"),
        GpuSupplement("HBM2e", 2000.0, 51.0, 756.5, 1513.0),
    ),
    (
        ("h800",),
        GpuSupplement("HBM3", 3350.0, 67.0, 989.5, 1979.0),
    ),
    (
        ("h100", "pcie"),
        GpuSupplement("HBM2e", 2000.0, 51.0, 756.5, 1513.0),
    ),
    (
        ("h100", "nvl"),
        GpuSupplement("HBM3", 3900.0, 60.0, 835.5, 1671.0),
    ),
    (
        ("h100",),
        GpuSupplement("HBM3", 3350.0, 67.0, 989.5, 1979.0),
    ),
    (
        ("a100", "pcie", "80gb"),
        GpuSupplement("HBM2e", 1935.0, 19.5, 312.0),
    ),
    (
        ("a100", "80gb"),
        GpuSupplement("HBM2e", 2039.0, 19.5, 312.0),
    ),
    (
        ("a100", "40gb"),
        GpuSupplement("HBM2e", 1555.0, 19.5, 312.0),
    ),
    (
        ("rtx", "4090"),
        GpuSupplement("GDDR6X", 1008.0, 82.6, 330.3, 660.6),
    ),
    (
        ("rtx", "3090"),
        GpuSupplement("GDDR6X", 936.0, 35.6, 142.0),
    ),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def lookup_gpu_supplement(gpu_name: str) -> GpuSupplement | None:
    """Match a runtime GPU name against lightweight static datasheet entries."""
    tokens = set(_TOKEN_RE.findall(gpu_name.lower()))
    for required, supplement in _SKU_SUPPLEMENTS:
        if all(tok in tokens for tok in required):
            return supplement
    return None


def get_arch_playbook(sm_arch: str) -> str:
    """Return architecture-specific Triton optimization guidance."""
    return ARCH_PLAYBOOKS.get(sm_arch, _DEFAULT_PLAYBOOK)


def build_gpu_profile(
    *,
    name: str,
    major: int,
    minor: int,
    sm_count: int,
    total_memory_bytes: int,
    l2_cache_bytes: int,
    max_threads_per_sm: int,
    shared_mem_per_block_bytes: int,
    shared_mem_per_sm_bytes: int,
    regs_per_sm: int,
) -> GpuProfile:
    """Merge runtime GPU properties with optional static datasheet supplements."""
    sm_arch = f"sm_{major}{minor}"
    supplement = lookup_gpu_supplement(name)
    return GpuProfile(
        name=name,
        sm_arch=sm_arch,
        architecture=ARCH_NAMES.get(sm_arch, f"CUDA {sm_arch}"),
        sm_count=sm_count,
        memory_gb=total_memory_bytes / (1024**3),
        l2_cache_bytes=l2_cache_bytes,
        l2_cache_mb=l2_cache_bytes / (1024**2),
        max_threads_per_sm=max_threads_per_sm,
        shared_mem_per_block_kb=shared_mem_per_block_bytes // 1024,
        shared_mem_per_sm_kb=shared_mem_per_sm_bytes // 1024,
        regs_per_sm=regs_per_sm,
        playbook=get_arch_playbook(sm_arch),
        memory_type=supplement.memory_type if supplement else None,
        peak_memory_bw_gbps=supplement.peak_memory_bw_gbps if supplement else None,
        peak_fp32_tflops=supplement.peak_fp32_tflops if supplement else None,
        peak_fp16_tflops=supplement.peak_fp16_tflops if supplement else None,
        peak_fp8_tflops=supplement.peak_fp8_tflops if supplement else None,
    )


def probe_gpu_profile(device: int = 0) -> GpuProfile:
    """Probe active CUDA device properties and attach optional static peaks."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device not available for GPU probing")

    props = torch.cuda.get_device_properties(device)
    smem_block = getattr(
        props, "shared_memory_per_block_optin", props.shared_memory_per_block
    )
    return build_gpu_profile(
        name=props.name,
        major=props.major,
        minor=props.minor,
        sm_count=props.multi_processor_count,
        total_memory_bytes=props.total_memory,
        l2_cache_bytes=props.L2_cache_size,
        max_threads_per_sm=props.max_threads_per_multi_processor,
        shared_mem_per_block_bytes=smem_block,
        shared_mem_per_sm_bytes=props.shared_memory_per_multiprocessor,
        regs_per_sm=props.regs_per_multiprocessor,
    )


if __name__ == "__main__":
    print(probe_gpu_profile().to_prompt())
