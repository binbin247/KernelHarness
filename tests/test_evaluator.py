"""Unit and opt-in GPU tests for KernelHarness.evaluation."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from KernelHarness.evaluation import (
    BaselineResult,
    EvalConfig,
    EvaluationResult,
    benchmark_baselines,
    check_triton_code,
    evaluate_kernel,
    evaluator_worker,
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


def test_compare_outputs_chunked_preserves_inputs_and_detects_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(evaluator_worker, "_COMPARE_CHUNK_ELEMS", 4)

    ref = torch.tensor([-2.0, -1.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    ref_orig = ref.clone()
    cand = ref + 1e-5
    cand_orig = cand.clone()

    err, max_abs, max_rel = evaluator_worker._compare_outputs(
        ref, cand, label="seed=0", atol=1e-4, rtol=1e-4
    )
    assert err is None
    expected_abs = float((cand - ref).abs().max().item())
    assert max_abs == pytest.approx(expected_abs)
    assert max_rel > 0.0
    assert torch.equal(ref, ref_orig) and torch.equal(cand, cand_orig)

    # Value mismatch in a later chunk is caught
    bad = ref.clone()
    bad[-1] += 1.0
    err_bad, bad_abs, _ = evaluator_worker._compare_outputs(
        ref, bad, label="seed=0", atol=1e-4, rtol=1e-4
    )
    assert err_bad is not None and "Value mismatch" in err_bad
    assert bad_abs == pytest.approx(1.0)

    # Non-finite in a later chunk is caught
    nan_cand = ref.clone()
    nan_cand[-2] = float("nan")
    err_nan, _, _ = evaluator_worker._compare_outputs(
        ref, nan_cand, label="seed=0", atol=1e-4, rtol=1e-4
    )
    assert err_nan is not None and "Non-finite" in err_nan


def test_worker_isolates_triton_and_inductor_cache_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from KernelHarness.evaluation import evaluator

    task_file = tmp_path / "dummy_task.py"
    task_file.write_text("pass\n", encoding="utf-8")
    seen_env: dict[str, str] = {}

    def fake_run_isolated(
        cmd: object, *, env: dict[str, str], timeout_s: float
    ) -> tuple[int, str, str]:
        _ = (cmd, timeout_s)
        seen_env.update(env)
        args = list(cmd)  # type: ignore[arg-type]
        res_path = Path(args[args.index("--result-json") + 1])
        res_path.write_text('{"eager_ms": 1.0, "compile_ms": 0.8}', encoding="utf-8")
        return (0, "", "")

    monkeypatch.setattr(evaluator, "run_isolated", fake_run_isolated)
    res = benchmark_baselines(task_path=task_file)
    assert res.ok
    triton_dir = Path(seen_env["TRITON_CACHE_DIR"])
    inductor_dir = Path(seen_env["TORCHINDUCTOR_CACHE_DIR"])
    assert triton_dir.name == ".triton_cache"
    assert inductor_dir.name == ".inductor_cache"
    assert triton_dir.parent == inductor_dir.parent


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


def test_build_worker_pythonpath_isolates_external_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from KernelHarness.evaluation.evaluator import (
        build_worker_pythonpath,
        resolve_python_exe,
    )

    ext_py = tmp_path / "ext_venv" / "bin" / "python"
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text("", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", "/custom/plugin")
    pp = build_worker_pythonpath(ext_py)
    parts = pp.split(os.pathsep)
    assert parts[0] == str(REPO_ROOT)
    assert "/custom/plugin" in parts
    host_site = [p for p in sys.path if "site-packages" in p]
    for sp in host_site:
        assert sp not in parts
    link_py = tmp_path / "symlink_venv" / "bin" / "python"
    link_py.parent.mkdir(parents=True)
    link_py.symlink_to(ext_py)
    assert resolve_python_exe(link_py) == os.path.abspath(link_py)


def test_evaluate_and_baseline_forward_python_exe_and_custom_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from KernelHarness.evaluation import evaluator

    task_file = tmp_path / "task.py"
    task_file.write_text("class Model: pass\n", encoding="utf-8")
    ext_py = tmp_path / "venv" / "bin" / "python"
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text("", encoding="utf-8")

    seen_cmds: list[list[str]] = []

    def fake_run_isolated(
        cmd: object, *, env: dict[str, str], timeout_s: float
    ) -> tuple[int, str, str]:
        _ = (env, timeout_s)
        args = [str(x) for x in cmd]  # type: ignore[union-attr]
        seen_cmds.append(args)
        res_path = Path(args[args.index("--result-json") + 1])
        if "baseline" in args:
            res_path.write_text(
                json.dumps(
                    {
                        "eager_ms": 2.0,
                        "compile_ms": 1.5,
                        "custom_ms": 0.9,
                        "custom_label": "vLLM",
                        "eager_per_shape_ms": {"decode": 0.5, "prefill": 3.5},
                        "custom_per_shape_ms": {"decode": 0.2, "prefill": 1.6},
                    }
                ),
                encoding="utf-8",
            )
        else:
            res_path.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "stage": "passed",
                        "median_ms": 0.7,
                        "per_shape_ms": {"decode": 0.15, "prefill": 1.25},
                    }
                ),
                encoding="utf-8",
            )
        return (0, "", "")

    monkeypatch.setattr(evaluator, "run_isolated", fake_run_isolated)
    cfg = EvalConfig(python_exe=ext_py, check_cuda_graph=True)
    base = benchmark_baselines(task_path=task_file, config=cfg)
    assert base.ok and base.custom_ms == 0.9 and base.reference_ms == 0.9
    assert base.custom_label == "vLLM"
    assert base.custom_per_shape_ms == {"decode": 0.2, "prefill": 1.6}
    assert seen_cmds[0][0] == str(ext_py.resolve())

    ev = evaluate_kernel(
        task_path=task_file, kernel_code=VALID_GEMM_EPILOGUE, config=cfg
    )
    assert ev.passed and ev.median_ms == 0.7
    assert ev.per_shape_ms == {"decode": 0.15, "prefill": 1.25}
    assert seen_cmds[1][0] == str(ext_py.resolve())
    assert "--check-cuda-graph" in seen_cmds[1]


@pytest.mark.gpu
def test_multishape_cudagraph_custom_baseline_and_ext_venv_live_gpu(
    tmp_path: Path,
) -> None:
    """Live GPU test for multi-shape, CUDA Graph, custom baseline, and vLLM venv."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    task_file = tmp_path / "add_rmsnorm_vllm_style.py"
    task_file.write_text(
        """
import torch
import torch.nn as nn

BASELINE_LABEL = "vLLM-Ref"
CHECK_CUDA_GRAPH = True


class Model(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.randn(hidden_size, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        hidden = (x + residual).float()
        rms = torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (hidden * rms).to(x.dtype) * self.weight


class BaselineModel(Model):
    pass


def get_init_inputs() -> list[object]:
    return [1024, 1e-6]


def get_inputs() -> list[torch.Tensor]:
    return [
        torch.randn(4, 128, 1024, dtype=torch.bfloat16),
        torch.randn(4, 128, 1024, dtype=torch.bfloat16),
    ]


def get_test_inputs() -> list[list[torch.Tensor]]:
    return [
        [
            torch.randn(1, 1, 1024, dtype=torch.bfloat16),
            torch.randn(1, 1, 1024, dtype=torch.bfloat16),
        ],
        [
            torch.randn(1, 7, 1024, dtype=torch.bfloat16),
            torch.randn(1, 7, 1024, dtype=torch.bfloat16),
        ],
    ]


def get_benchmark_cases() -> list[tuple[str, float, list[torch.Tensor]]]:
    return [
        (
            "decode_t4",
            0.7,
            [
                torch.randn(1, 4, 1024, dtype=torch.bfloat16),
                torch.randn(1, 4, 1024, dtype=torch.bfloat16),
            ],
        ),
        (
            "prefill_t512",
            0.3,
            [
                torch.randn(1, 512, 1024, dtype=torch.bfloat16),
                torch.randn(1, 512, 1024, dtype=torch.bfloat16),
            ],
        ),
    ]
""",
        encoding="utf-8",
    )

    fixture_code = (
        REPO_ROOT / "tests" / "fixtures" / "add_rmsnorm_triton.py"
    ).read_text(encoding="utf-8")

    # 1. Valid Triton kernel passes multi-shape, CUDA Graph, and weighted benchmark
    res = evaluate_kernel(
        task_path=task_file,
        kernel_code=fixture_code,
        config=EvalConfig(seeds=(0, 1), warmup=3, repeat=10, check_cuda_graph=True),
    )
    assert res.passed, f"[{res.stage}] {res.error}"
    assert res.median_ms is not None and res.median_ms > 0.0
    assert set(res.per_shape_ms.keys()) == {"decode_t4", "prefill_t512"}

    # 2. Host sync (.item()) during forward must fail CUDA Graph check
    host_sync_code = fixture_code.replace(
        "out = torch.empty_like(x_2d)",
        "_ = float(x_2d[0, 0].item())\n        out = torch.empty_like(x_2d)",
    )
    sync_res = evaluate_kernel(
        task_path=task_file,
        kernel_code=host_sync_code,
        config=EvalConfig(seeds=(0,), check_cuda_graph=True),
        benchmark=False,
    )
    assert not sync_res.passed and sync_res.stage == "cudagraph"

    # 3. Custom baseline + weighted per-shape measurements
    base = benchmark_baselines(
        task_path=task_file, config=EvalConfig(warmup=3, repeat=10)
    )
    assert base.ok, base.error
    assert base.custom_ms is not None and base.custom_ms > 0.0
    assert base.custom_label == "vLLM-Ref"
    assert base.reference_ms == base.custom_ms
    assert set(base.custom_per_shape_ms.keys()) == {"decode_t4", "prefill_t512"}

    # 4. Cross-venv evaluation + NCU profiling inside targets/vllm/.venv
    vllm_py = REPO_ROOT / "targets" / "vllm" / ".venv" / "bin" / "python"
    if vllm_py.is_file():
        from KernelHarness.profiling import profile_kernel

        ext_res = evaluate_kernel(
            task_path=task_file,
            kernel_code=fixture_code,
            config=EvalConfig(
                seeds=(0,),
                warmup=3,
                repeat=10,
                python_exe=vllm_py,
                check_cuda_graph=True,
            ),
        )
        assert ext_res.passed, f"[{ext_res.stage}] {ext_res.error}"
        prof = profile_kernel(
            task_path=task_file,
            kernel_code=fixture_code,
            warmup=2,
            python_exe=vllm_py,
        )
        assert prof.ok and prof.profile is not None, prof.error
        print(
            f"\n[vLLM venv] Triton={ext_res.median_ms:.3f} ms "
            f"(per_shape={ext_res.per_shape_ms}) | "
            f"NCU={prof.profile.bottleneck} {prof.profile.efficiency_pct:.1f}% SOL"
        )
