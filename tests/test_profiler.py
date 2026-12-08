"""Offline unit tests for nano_kernel_agent.profiling."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from nano_kernel_agent.profiling import profiler
from nano_kernel_agent.profiling.metric_schema import (
    COMPUTE_SOL,
    MEMORY_SOL,
    NCU_ALL_METRICS,
    NCU_METRIC_KEYS,
    SM_CYCLES,
    TENSOR_CORE,
)
from nano_kernel_agent.profiling.profiler import (
    ProfileResult,
    classify_bottleneck,
    extract_triton_kernel_names,
    next_round_csv_path,
    parse_ncu_raw_csv,
    profile_kernel,
)


def test_metric_schema_is_unified_and_unique() -> None:
    assert len(NCU_ALL_METRICS) == len(NCU_METRIC_KEYS) == 18
    assert len(set(NCU_METRIC_KEYS)) == 18


def test_extract_triton_kernel_names() -> None:
    code = """
import triton
import triton.language as tl

@triton.autotune(configs=[], key=["N"])
@triton.jit
def _fused_rmsnorm(x_ptr):
    pass

@triton.jit(debug=False)
def _helper_kernel(y_ptr):
    pass

def regular_fn(x):
    return x
"""
    assert extract_triton_kernel_names(code) == ("_fused_rmsnorm", "_helper_kernel")
    assert extract_triton_kernel_names("def broken(:\n") == ()


def test_classify_bottleneck_and_roofline_edge_cases() -> None:
    assert classify_bottleneck(12.0, 88.5) == "memory"
    assert classify_bottleneck(86.6, 36.7) == "compute"
    assert classify_bottleneck(42.0, 58.0) == "underutilized"

    no_sol_csv = '"ID","Kernel Name"\n"",""\n"0","dummy_kernel"\n'
    prof = parse_ncu_raw_csv(no_sol_csv)
    assert prof.bottleneck == "unknown" and not prof.at_roofline

    tc_csv = (
        f'"ID","Kernel Name","{COMPUTE_SOL.key}",'
        f'"{MEMORY_SOL.key}","{TENSOR_CORE.key}"\n'
        '"","","%","%","%"\n'
        '"0","gemm","92.5","35.0","86.0"\n'
    )
    tc_prof = parse_ncu_raw_csv(tc_csv)
    assert tc_prof.bottleneck == "compute"
    assert tc_prof.at_roofline and tc_prof.uses_tensor_cores
    tc_prompt = tc_prof.to_prompt()
    assert "Compute SOL=92.5%" in tc_prompt
    assert "Memory SOL=35.0%" in tc_prompt
    assert "Tensor Cores: Active (86.0%)" in tc_prompt


def test_parse_ncu_raw_csv_handles_preamble_commas_units_and_filtering() -> None:
    csv_text = "\n".join(
        [
            "==PROF== Connected to process 12345 (/usr/bin/python3.12)",
            "==PROF== Disconnected from process 12345",
            (
                '"ID","Kernel Name","Block Size","Grid Size",'
                f'"{COMPUTE_SOL.key}","{MEMORY_SOL.key}","{TENSOR_CORE.key}",'
                f'"{SM_CYCLES.key}","dram__bytes_read.sum","dram__bytes_write.sum",'
                '"launch__shared_mem_per_block_allocated"'
            ),
            '"","","","","%","%","%","cycle","byte","byte","byte/block"',
            (
                '"0","void at::native::fill_kernel()","(128, 1, 1)","(64, 1, 1)",'
                '"5.0","20.0","0","999,999","1,048,576","1,048,576","0"'
            ),
            (
                '"1","_add_rmsnorm_kernel","(256, 1, 1)","(1024, 1, 1)",'
                '"14.2","72.0","0","120,000","536,870,912","268,435,456","16,384"'
            ),
            (
                '"2","_add_rmsnorm_kernel","(256, 1, 1)","(65536, 1, 1)",'
                '"18.5","84.6","0","850,500.5","1,073,741,824","536,870,912","32,768"'
            ),
        ]
    )

    profile = parse_ncu_raw_csv(csv_text, target_kernels=("_add_rmsnorm_kernel",))
    assert profile.kernel_name == "_add_rmsnorm_kernel"
    assert profile.grid_size == "(65536, 1, 1)"
    assert profile.kernel_count == 3
    assert profile.bottleneck == "memory"
    assert profile.memory_sol_pct == pytest.approx(84.6)
    assert profile.metrics["launch__shared_mem_per_block_allocated"] == 32768.0

    prompt = profile.to_prompt()
    assert "SM cycles=850,500" in prompt
    assert "1024.00 MiB" in prompt
    assert "32.0 KB" in prompt
    assert "kernels in forward=3" in prompt
    assert "Tensor Cores: Inactive" in prompt
    assert prompt.count("Compute SOL=") == 1

    with pytest.raises(ValueError, match="header"):
        parse_ncu_raw_csv("==PROF== empty\n")

    with pytest.raises(ValueError, match="no profiled kernel"):
        parse_ncu_raw_csv('"ID","Kernel Name"\n"",""\n')


def test_profile_kernel_graceful_fallbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "dummy_task.py"
    task_file.write_text("pass\n", encoding="utf-8")

    monkeypatch.setattr(profiler, "find_ncu_binary", lambda _=None: None)
    no_ncu = profile_kernel(task_path=task_file)
    assert not no_ncu.ok
    assert "not found" in no_ncu.to_prompt()

    monkeypatch.setattr(profiler, "find_ncu_binary", lambda _=None: "/fake/ncu")
    missing_task = profile_kernel(task_path=tmp_path / "missing.py")
    assert not missing_task.ok and "Task file not found" in missing_task.error

    class FakePermProc:
        pid = 999
        returncode = 1

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "==ERROR== ERR_NVGPUCTRPERM: insufficient permissions")

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakePermProc())
    perm_res = profile_kernel(task_path=task_file, csv_path=tmp_path / "perm.csv")
    assert not perm_res.ok and "ERR_NVGPUCTRPERM" in perm_res.error

    killed: list[int] = []

    class FakeTimeoutProc:
        pid = 888
        returncode = -9

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd="ncu", timeout=timeout or 1.0)
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeTimeoutProc())
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, _sig: killed.append(pgid))
    timeout_res = profile_kernel(
        task_path=task_file, timeout_s=5.0, csv_path=tmp_path / "to.csv"
    )
    assert timeout_res == ProfileResult(error="NCU timed out after 5s")
    assert killed == [888]


def test_next_round_csv_path_increments_without_colliding(tmp_path: Path) -> None:
    p1 = next_round_csv_path("add_rmsnorm", output_dir=tmp_path)
    assert p1.name == "add_rmsnorm_round_001.csv"
    p1.write_text("dummy", encoding="utf-8")

    # Simulate a gap (round 001 deleted, round 003 exists) -> next must be 004
    (tmp_path / "add_rmsnorm_round_003.csv").write_text("dummy", encoding="utf-8")
    p1.unlink()
    p_next = next_round_csv_path("add_rmsnorm", output_dir=tmp_path)
    assert p_next.name == "add_rmsnorm_round_004.csv"


@pytest.mark.gpu
def test_profile_kernel_live_ncu_smoke(tmp_path: Path) -> None:
    """End-to-end GPU smoke test profiling Eager and Triton ModelNew with NCU."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    if profiler.find_ncu_binary() is None:
        pytest.skip("ncu binary not found")

    task_file = tmp_path / "mini_scale_add.py"
    task_file.write_text(
        """
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (x + y) * self.weight


def get_inputs() -> list[torch.Tensor]:
    return [
        torch.randn(1024, 1024, dtype=torch.bfloat16),
        torch.randn(1024, 1024, dtype=torch.bfloat16),
    ]


def get_init_inputs() -> list[object]:
    return [1024]
""".lstrip(),
        encoding="utf-8",
    )

    triton_code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mini_scale_add_kernel(
    x_ptr, y_ptr, w_ptr, out_ptr, n_elements, n_cols, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    w = tl.load(w_ptr + (offs % n_cols), mask=mask)
    tl.store(out_ptr + offs, (x + y) * w, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        n_elements = x.numel()
        grid = (triton.cdiv(n_elements, 1024),)
        _mini_scale_add_kernel[grid](
            x, y, self.weight, out, n_elements, x.shape[-1], BLOCK_SIZE=1024
        )
        return out
""".lstrip()

    eager_csv = tmp_path / "eager.csv"
    eager_res = profile_kernel(task_path=task_file, warmup=1, csv_path=eager_csv)
    assert eager_res.ok, eager_res.error
    assert eager_res.profile is not None
    assert eager_res.csv_path == eager_csv.resolve() and eager_csv.is_file()
    assert eager_res.profile.kernel_count >= 1
    assert COMPUTE_SOL.key in eager_res.profile.metrics
    assert MEMORY_SOL.key in eager_res.profile.metrics
    assert SM_CYCLES.key in eager_res.profile.metrics
    print(f"\n[Eager]\n{eager_res.to_prompt()}")

    triton_csv = tmp_path / "triton.csv"
    triton_res = profile_kernel(
        task_path=task_file,
        kernel_code=triton_code,
        warmup=1,
        csv_path=triton_csv,
    )
    assert triton_res.ok, triton_res.error
    assert triton_res.profile is not None
    assert triton_res.csv_path == triton_csv.resolve() and triton_csv.is_file()
    assert "_mini_scale_add_kernel" in triton_res.profile.kernel_name
    assert triton_res.profile.bottleneck in {"memory", "compute", "underutilized"}
    print(f"\n[Triton]\n{triton_res.to_prompt()}")
