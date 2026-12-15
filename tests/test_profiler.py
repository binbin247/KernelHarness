"""Offline unit tests for KernelHarness.profiling."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from KernelHarness.profiling import profiler
from KernelHarness.profiling.metric_schema import (
    COMPUTE_SOL,
    MEMORY_SOL,
    NCU_ALL_METRICS,
    NCU_METRIC_KEYS,
    SM_CYCLES,
    TENSOR_CORE,
)
from KernelHarness.profiling.profiler import (
    ProfileResult,
    classify_bottleneck,
    extract_triton_kernel_names,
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


def test_profile_kernel_without_csv_path_writes_no_persistent_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "dummy_task.py"
    task_file.write_text("pass\n", encoding="utf-8")

    monkeypatch.setattr(profiler, "find_ncu_binary", lambda _=None: "/fake/ncu")

    def fake_popen(cmd: list[str], **_kw: object) -> object:
        log_arg = next(a for a in cmd if a.startswith("--log-file="))
        out_path = Path(log_arg.split("=", 1)[1])
        out_path.write_text(
            f'"ID","Kernel Name","{COMPUTE_SOL.key}","{MEMORY_SOL.key}"\n'
            '"","","%","%"\n'
            '"0","my_kernel","10.0","85.0"\n',
            encoding="utf-8",
        )

        class DoneProc:
            pid = 42
            returncode = 0

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                return ("", "")

        return DoneProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    res = profile_kernel(task_path=task_file)
    assert res.ok and res.csv_path is None
    assert res.profile is not None and res.profile.kernel_name == "my_kernel"


def test_profiler_worker_releases_ref_model_before_loading_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import sys
    from types import ModuleType, SimpleNamespace

    from KernelHarness.profiling import profiler_worker

    events: list[str] = []

    class FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.loaded_state: dict[str, int] | None = None

        def to(self, _dev: str) -> FakeModel:
            return self

        def eval(self) -> FakeModel:
            return self

        def state_dict(self) -> dict[str, int]:
            return {"w": 1}

        def load_state_dict(self, state: dict[str, int], *, strict: bool) -> None:
            assert strict is True
            self.loaded_state = dict(state)
            events.append("load_state_dict")

        def __call__(self, x: object) -> object:
            events.append(f"forward:{self.tag}")
            return x

    class FakeTensor:
        def to(self, _dev: str) -> FakeTensor:
            events.append("input_to_cuda")
            return self

    task_mod = SimpleNamespace(
        get_init_inputs=lambda: [],
        Model=lambda: FakeModel("ref"),
        get_inputs=lambda: (events.append("get_inputs"), [FakeTensor()])[1],
    )
    cand_mod = SimpleNamespace(ModelNew=lambda: FakeModel("cand"))

    def fake_load_module(_path: Path, mod_name: str) -> object:
        return task_mod if "task" in mod_name else cand_mod

    fake_torch = ModuleType("torch")
    fake_torch.manual_seed = lambda _s: None  # type: ignore[attr-defined]
    fake_torch.is_tensor = lambda obj: isinstance(obj, FakeTensor)  # type: ignore[attr-defined]
    fake_torch.no_grad = contextlib.nullcontext  # type: ignore[attr-defined]
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        empty_cache=lambda: events.append("empty_cache"),
        synchronize=lambda: None,
        nvtx=SimpleNamespace(
            range_push=lambda name: events.append(f"nvtx_push:{name}"),
            range_pop=lambda: events.append("nvtx_pop"),
        ),
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(profiler_worker, "load_module", fake_load_module)
    monkeypatch.setattr(
        profiler_worker, "flush_l2_cache", lambda: events.append("flush_l2")
    )

    profiler_worker.run_target(
        tmp_path / "task.py", warmup=1, candidate_path=tmp_path / "cand.py", seed=7
    )
    assert events == [
        "load_state_dict",
        "empty_cache",
        "get_inputs",
        "input_to_cuda",
        "forward:cand",
        "flush_l2",
        f"nvtx_push:{profiler_worker.NVTX_RANGE_NAME}",
        "forward:cand",
        "nvtx_pop",
    ]


@pytest.mark.gpu
def test_profile_kernel_live_ncu_smoke(tmp_path: Path) -> None:
    """End-to-end GPU smoke test on `tasks/add_rmsnorm.py` and its Triton fixture."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")
    if profiler.find_ncu_binary() is None:
        pytest.skip("ncu binary not found")

    repo_root = Path(__file__).resolve().parents[1]
    task_file = repo_root / "tasks" / "add_rmsnorm.py"
    kernel_code = (
        repo_root / "tests" / "fixtures" / "add_rmsnorm_triton.py"
    ).read_text(encoding="utf-8")

    eager_csv = tmp_path / "add_rmsnorm_eager.csv"
    eager_res = profile_kernel(task_path=task_file, warmup=2, csv_path=eager_csv)
    assert eager_res.ok, eager_res.error
    assert eager_res.profile is not None
    assert eager_res.csv_path == eager_csv.resolve() and eager_csv.is_file()
    assert eager_res.profile.kernel_count > 1
    assert COMPUTE_SOL.key in eager_res.profile.metrics
    assert MEMORY_SOL.key in eager_res.profile.metrics
    assert SM_CYCLES.key in eager_res.profile.metrics
    print(f"\n[Eager]\n{eager_res.to_prompt()}")

    triton_csv = tmp_path / "add_rmsnorm_triton.csv"
    triton_res = profile_kernel(
        task_path=task_file,
        kernel_code=kernel_code,
        warmup=2,
        csv_path=triton_csv,
    )
    assert triton_res.ok, triton_res.error
    assert triton_res.profile is not None
    assert triton_res.csv_path == triton_csv.resolve() and triton_csv.is_file()
    assert "_add_rmsnorm_kernel" in triton_res.profile.kernel_name
    assert triton_res.profile.kernel_count == 1
    assert triton_res.profile.bottleneck in {"memory", "compute", "underutilized"}
    print(f"\n[Triton]\n{triton_res.to_prompt()}")


def test_profile_kernel_uses_custom_python_exe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text("class Model: pass\n", encoding="utf-8")
    ext_py = tmp_path / "vllm_venv" / "bin" / "python"
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text("", encoding="utf-8")

    monkeypatch.setattr(profiler, "find_ncu_binary", lambda _b=None: "/usr/bin/ncu")
    captured: dict[str, object] = {}

    def fake_run_ncu(cmd: list[str], env: dict[str, str], timeout_s: float) -> None:
        _ = timeout_s
        captured["cmd"] = cmd
        captured["env"] = env
        for arg in cmd:
            if arg.startswith("--log-file="):
                Path(arg.split("=", 1)[1]).write_text(
                    f'"ID","Kernel Name","{COMPUTE_SOL.key}","{MEMORY_SOL.key}"\n'
                    '"","","%","%"\n'
                    '"0","my_kernel","10.0","85.0"\n',
                    encoding="utf-8",
                )
        return None

    monkeypatch.setattr(profiler, "_run_ncu_command", fake_run_ncu)
    res = profile_kernel(task_path=task_file, python_exe=ext_py)
    assert res.ok, res.error
    cmd = captured["cmd"]
    assert isinstance(cmd, list) and str(ext_py.resolve()) in cmd
