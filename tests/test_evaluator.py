"""Unit and opt-in GPU tests for nano_kernel_agent.evaluation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nano_kernel_agent.evaluation import (
    BaselineResult,
    EvalConfig,
    EvaluationResult,
    benchmark_baselines,
    check_triton_code,
    evaluate_kernel,
)
from nano_kernel_agent.evaluation.evaluator_worker import (
    _select_shape_overrides,
    load_module,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_GEMM_EPILOGUE = """
import torch
import torch.nn as nn
import torch.nn.functional as F  # unused import copied from task should be tolerated
import triton
import triton.language as tl


@triton.autotune(configs=[], key=["M", "N", "K"])
@triton.jit
def _gemm_epilogue_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, M, N, K):
    pass


class ModelNew(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features, dtype=torch.bfloat16)

    def _launch(self, x: torch.Tensor) -> torch.Tensor:
        M, K = x.shape
        N = self.matmul.weight.shape[0]
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
        _gemm_epilogue_kernel[grid](
            x, self.matmul.weight, self.matmul.bias, out, M, N, K
        )
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._launch(x.contiguous())
"""


def test_ast_checker_accepts_valid_triton_models() -> None:
    fixture_code = (
        REPO_ROOT / "tests" / "fixtures" / "add_rmsnorm_triton.py"
    ).read_text(encoding="utf-8")
    assert check_triton_code(fixture_code) is None
    assert check_triton_code(VALID_GEMM_EPILOGUE) is None


@pytest.mark.parametrize(
    ("label", "code", "expected_fragment"),
    [
        ("syntax_error", "def broken(:\n", "SyntaxError"),
        (
            "missing_triton_jit",
            (
                "import torch.nn as nn\nclass ModelNew(nn.Module):\n"
                "    def forward(self, x): return x\n"
            ),
            "@triton.jit",
        ),
        (
            "missing_model_new",
            "import triton\n@triton.jit\ndef _k(x): pass\n",
            "ModelNew",
        ),
        (
            "unlaunched_kernel",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x): return x\n"
            ),
            "never launches",
        ),
        (
            "calls_self_submodule",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.matmul = nn.Linear(4, 4)\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return self.matmul(x)\n"
            ),
            "self.matmul",
        ),
        (
            "calls_submodule_forward",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def __init__(self):\n"
                "        super().__init__()\n"
                "        self.matmul = nn.Linear(4, 4)\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return self.matmul.forward(x)\n"
            ),
            "self.matmul.forward",
        ),
        (
            "calls_functional_api",
            (
                "import torch, torch.nn as nn, torch.nn.functional as F, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return F.gelu(x)\n"
            ),
            "F.gelu",
        ),
        (
            "calls_direct_functional_import",
            (
                "import torch, torch.nn as nn, triton\n"
                "from torch.nn.functional import gelu as g\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return g(x)\n"
            ),
            "g(...)",
        ),
        (
            "calls_torch_matmul",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, a, b):\n"
                "        _k[(1,)](a)\n"
                "        return torch.matmul(a, b)\n"
            ),
            "torch.matmul",
        ),
        (
            "uses_matmul_operator",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, a, b):\n"
                "        _k[(1,)](a)\n"
                "        return a @ b\n"
            ),
            "`@`",
        ),
        (
            "calls_tensor_compute_method",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return x.sigmoid()\n"
            ),
            "x.sigmoid",
        ),
        (
            "calls_torch_ops_aten",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, a, b):\n"
                "        _k[(1,)](a)\n"
                "        return torch.ops.aten.mm(a, b)\n"
            ),
            "torch.ops.aten.mm",
        ),
        (
            "constructs_nn_in_forward",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return nn.GELU()(x)\n"
            ),
            "nn.GELU",
        ),
        (
            "forbidden_import_and_builtin",
            (
                "import subprocess, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return getattr(self, 'matmul')(x)\n"
            ),
            "Forbidden",
        ),
        (
            "cuda_stream_tampering",
            (
                "import torch, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        with torch.cuda.stream(torch.cuda.Stream()):\n"
                "            _k[(1,)](x)\n"
                "        return x\n"
            ),
            "CUDA timing/stream",
        ),
        (
            "stack_frame_inspection",
            (
                "import inspect, torch.nn as nn, triton\n"
                "@triton.jit\ndef _k(x): pass\n"
                "class ModelNew(nn.Module):\n"
                "    def forward(self, x):\n"
                "        _k[(1,)](x)\n"
                "        return globals()['x']\n"
            ),
            "Forbidden",
        ),
    ],
)
def test_ast_checker_rejects_invalid_and_cheating_code(
    label: str, code: str, expected_fragment: str
) -> None:
    err = check_triton_code(code)
    assert err is not None, f"{label} should have been rejected"
    assert expected_fragment in err, f"{label}: {err!r}"


def test_evaluate_kernel_short_circuits_and_handles_worker_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "dummy_task.py"
    task_file.write_text("pass\n", encoding="utf-8")

    missing = evaluate_kernel(task_path=tmp_path / "missing.py", kernel_code="pass")
    assert not missing.passed and missing.stage == "error"

    base_missing = benchmark_baselines(task_path=tmp_path / "missing.py")
    assert not base_missing.ok and "Task file not found" in base_missing.error

    # AST failure must never spawn a subprocess
    def fail_popen(*_a: object, **_kw: object) -> object:
        raise AssertionError("Popen should not be called when AST check fails")

    monkeypatch.setattr(subprocess, "Popen", fail_popen)
    ast_fail = evaluate_kernel(task_path=task_file, kernel_code="def broken(:\n")
    assert not ast_fail.passed and ast_fail.stage == "ast"

    # Worker timeout must kill process group
    killed: list[int] = []

    class FakeTimeoutProc:
        pid = 777
        returncode = -9

        def __init__(self) -> None:
            self.calls = 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout or 1.0)
            return ("", "")

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeTimeoutProc())
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pgid, _sig: killed.append(pgid))
    timeout_res = evaluate_kernel(
        task_path=task_file,
        kernel_code=VALID_GEMM_EPILOGUE,
        config=EvalConfig(timeout_s=3.0),
    )
    assert timeout_res == EvaluationResult(
        passed=False,
        stage="timeout",
        error="Evaluation worker timed out after 3s",
    )
    assert killed == [777]

    # Worker crash without writing JSON
    class FakeCrashProc:
        pid = 555
        returncode = -11

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "CUDA error: illegal memory access")

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: FakeCrashProc())
    crash_res = evaluate_kernel(task_path=task_file, kernel_code=VALID_GEMM_EPILOGUE)
    assert not crash_res.passed and crash_res.stage == "runtime"
    assert "illegal memory access" in crash_res.error

    # Successful JSON round-trip for both evaluate_kernel and benchmark_baselines
    def fake_ok_popen(cmd: list[str], **_kw: object) -> object:
        out_path = Path(cmd[cmd.index("--result-json") + 1])
        mode = cmd[cmd.index("--mode") + 1]
        if mode == "evaluate":
            payload = {
                "passed": True,
                "stage": "passed",
                "error": "",
                "max_abs_diff": 0.015625,
                "max_rel_diff": 0.004,
                "median_ms": 1.25,
            }
        else:
            payload = {
                "eager_ms": 4.2,
                "compile_ms": 1.6,
                "error": "",
                "compile_error": "",
            }
        out_path.write_text(json.dumps(payload), encoding="utf-8")

        class DoneProc:
            pid = 101
            returncode = 0

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                return ("", "")

        return DoneProc()

    monkeypatch.setattr(subprocess, "Popen", fake_ok_popen)
    ok_res = evaluate_kernel(task_path=task_file, kernel_code=VALID_GEMM_EPILOGUE)
    assert ok_res == EvaluationResult(
        passed=True,
        stage="passed",
        error="",
        max_abs_diff=0.015625,
        max_rel_diff=0.004,
        median_ms=1.25,
    )
    base_res = benchmark_baselines(task_path=task_file)
    assert base_res == BaselineResult(eager_ms=4.2, compile_ms=1.6)


def test_load_module_overrides_recomputes_derived_globals_and_registers_sys_modules(
    tmp_path: Path,
) -> None:
    task_file = tmp_path / "derived_task.py"
    task_file.write_text(
        "batch_size: int = 32\n"
        "in_features = 1024\n"
        "N = 2048 * 2\n"
        "out_features = in_features * 2\n"
        "bias_shape = (out_features, 1, 1)\n"
        "kernel_size = 3\n"
        "use_bias = True\n",
        encoding="utf-8",
    )
    mod_name = "_test_nano_derived_mod"
    base = load_module(task_file, mod_name)
    assert sys.modules[mod_name] is base
    assert base.out_features == 2048 and base.N == 4096

    overrides = _select_shape_overrides(task_file, base, is_valid=lambda _ov: True)
    assert overrides == {"batch_size": 11, "in_features": 259, "N": 1027}

    perturbed = load_module(task_file, mod_name, overrides)
    assert sys.modules[mod_name] is perturbed
    assert perturbed.batch_size == 11
    assert perturbed.in_features == 259
    assert perturbed.N == 1027
    assert perturbed.out_features == 518
    assert perturbed.bias_shape == (518, 1, 1)
    assert perturbed.kernel_size == 3
    assert perturbed.use_bias is True
    sys.modules.pop(mod_name, None)


def test_select_shape_overrides_greedily_drops_invalid_globals(tmp_path: Path) -> None:
    task_file = tmp_path / "grouped_task.py"
    task_file.write_text(
        "batch_size = 32\nchannels = 64\nseq_len = 512\ngroups = 8\n",
        encoding="utf-8",
    )
    base = load_module(task_file, "_test_nano_grouped_mod")

    # Reject any override where channels is not divisible by groups=8
    def valid(ov: dict[str, int]) -> bool:
        return ov.get("channels", 64) % 8 == 0

    kept = _select_shape_overrides(task_file, base, is_valid=valid)
    assert kept == {"batch_size": 11, "seq_len": 131}

    no_sizes = tmp_path / "no_sizes.py"
    no_sizes.write_text("dim = 1\nshape = (128, 128)\n", encoding="utf-8")
    no_sizes_mod = load_module(no_sizes, "_test_nano_nosizes_mod")
    assert (
        _select_shape_overrides(no_sizes, no_sizes_mod, is_valid=lambda _: True) == {}
    )
    sys.modules.pop("_test_nano_grouped_mod", None)
    sys.modules.pop("_test_nano_nosizes_mod", None)


@pytest.mark.gpu
def test_evaluate_kernel_and_baselines_live_gpu_smoke() -> None:
    """End-to-end GPU test verifying fixture, error stages, and baselines."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    task_file = REPO_ROOT / "tasks" / "add_rmsnorm.py"
    fixture_code = (
        REPO_ROOT / "tests" / "fixtures" / "add_rmsnorm_triton.py"
    ).read_text(encoding="utf-8")

    # 1. Valid Triton fixture must pass multi-seed correctness and benchmark
    res = evaluate_kernel(
        task_path=task_file,
        kernel_code=fixture_code,
        config=EvalConfig(seeds=(0, 1, 2), warmup=5, repeat=20),
    )
    assert res.passed, f"[{res.stage}] {res.error}"
    assert res.stage == "passed"
    assert res.median_ms is not None and res.median_ms > 0.0
    assert res.max_abs_diff is not None

    # 2. Numerically wrong Triton kernel must fail at correctness stage
    wrong_code = fixture_code.replace(
        "tl.store(out_ptr + offset, out, mask=mask)",
        "tl.store(out_ptr + offset, out * 0.0, mask=mask)",
    )
    wrong_res = evaluate_kernel(
        task_path=task_file,
        kernel_code=wrong_code,
        config=EvalConfig(seeds=(0,)),
        benchmark=False,
    )
    assert not wrong_res.passed and wrong_res.stage == "correctness"
    assert "Value mismatch" in wrong_res.error

    # 3. Missing weight parameter must fail at init (load_state_dict) stage
    bad_init_code = fixture_code.replace(
        "self.weight = nn.Parameter(torch.randn(hidden_size, dtype=torch.bfloat16))",
        "self.w = nn.Parameter(torch.randn(hidden_size, dtype=torch.bfloat16))",
    ).replace("self.weight", "self.w")
    bad_init_res = evaluate_kernel(
        task_path=task_file,
        kernel_code=bad_init_code,
        config=EvalConfig(seeds=(0,)),
        benchmark=False,
    )
    assert not bad_init_res.passed and bad_init_res.stage == "init"

    # 3b. Kernel hardcoding hidden_size=4096 must fail on perturbed shapes
    hardcoded_code = fixture_code.replace(
        "mean_sq = tl.sum(hidden * hidden, axis=0) / n_cols",
        "mean_sq = tl.sum(hidden * hidden, axis=0) / 4096",
    )
    hardcoded_res = evaluate_kernel(
        task_path=task_file,
        kernel_code=hardcoded_code,
        config=EvalConfig(seeds=(0,)),
        benchmark=False,
    )
    assert not hardcoded_res.passed and hardcoded_res.stage == "correctness"
    assert "shapes{" in hardcoded_res.error

    # 4. Baselines (Eager + torch.compile)
    base = benchmark_baselines(
        task_path=task_file, config=EvalConfig(warmup=5, repeat=20)
    )
    assert base.ok, base.error
    assert base.eager_ms is not None and base.eager_ms > 0.0
    compile_s = f"{base.compile_ms:.3f} ms" if base.compile_ms is not None else "n/a"
    print(
        f"\n[add_rmsnorm] Eager={base.eager_ms:.3f} ms | "
        f"torch.compile={compile_s} | Triton={res.median_ms:.3f} ms"
    )
