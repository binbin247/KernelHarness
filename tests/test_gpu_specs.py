"""Unit tests for dynamic GPU profile construction and static SKU matching."""

from nano_kernel_agent.gpu_specs import (
    build_gpu_profile,
    get_arch_playbook,
    lookup_gpu_supplement,
)


def test_lookup_known_skus_with_driver_name_variants() -> None:
    l40s = lookup_gpu_supplement("NVIDIA L40S")
    assert l40s is not None
    assert l40s.memory_type == "GDDR6"
    assert l40s.peak_memory_bw_gbps == 864.0
    assert l40s.peak_fp16_tflops == 362.05
    assert l40s.peak_fp8_tflops == 733.0

    h800_sxm = lookup_gpu_supplement("NVIDIA H800 80GB HBM3")
    assert h800_sxm is not None
    assert h800_sxm.peak_memory_bw_gbps == 3350.0

    h800_pcie = lookup_gpu_supplement("NVIDIA H800 PCIe")
    assert h800_pcie is not None
    assert h800_pcie.peak_memory_bw_gbps == 2000.0

    a100_sxm = lookup_gpu_supplement("NVIDIA A100-SXM4-80GB")
    assert a100_sxm is not None
    assert a100_sxm.peak_memory_bw_gbps == 2039.0
    assert a100_sxm.peak_fp8_tflops is None

    rtx3090 = lookup_gpu_supplement("NVIDIA GeForce RTX 3090")
    assert rtx3090 is not None
    assert rtx3090.peak_memory_bw_gbps == 936.0


def test_unknown_gpu_falls_back_gracefully() -> None:
    assert lookup_gpu_supplement("NVIDIA Custom Future GPU 128GB") is None

    profile = build_gpu_profile(
        name="NVIDIA Custom Future GPU 128GB",
        major=12,
        minor=0,
        sm_count=200,
        total_memory_bytes=128 * 1024**3,
        l2_cache_bytes=128 * 1024**2,
        max_threads_per_sm=2048,
        shared_mem_per_block_bytes=164 * 1024,
        shared_mem_per_sm_bytes=228 * 1024,
        regs_per_sm=65536,
    )
    assert profile.sm_arch == "sm_120"
    assert profile.peak_memory_bw_gbps is None
    assert profile.memory_type is None
    prompt = profile.to_prompt()
    assert "NVIDIA Custom Future GPU 128GB" in prompt
    assert "128.0 MiB" in prompt
    assert "Peak Memory Bandwidth" not in prompt


def test_arch_playbook_distinguishes_ada_and_hopper() -> None:
    assert "NO Hopper TMA" in get_arch_playbook("sm_89")
    assert "228 KB/SM" in get_arch_playbook("sm_90")
