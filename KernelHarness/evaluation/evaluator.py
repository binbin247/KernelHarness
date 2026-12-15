"""Subprocess-isolated Triton kernel evaluator and CUDA latency benchmarker."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from KernelHarness.evaluation.ast_checker import check_triton_code


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Shared correctness and benchmarking settings for evaluation workers."""

    seeds: tuple[int, ...] = (0, 1, 2)
    warmup: int = 10
    repeat: int = 50
    timeout_s: float = 120.0
    atol: float | None = None
    rtol: float | None = None
    python_exe: Path | None = None
    check_cuda_graph: bool = False
    skip_compile_baseline: bool = False


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Outcome of AST anti-cheat, multi-seed correctness, and optional benchmarking."""

    passed: bool
    stage: str
    error: str = ""
    max_abs_diff: float | None = None
    max_rel_diff: float | None = None
    median_ms: float | None = None
    per_shape_ms: dict[str, float] = field(default_factory=dict)

    def feedback(self, max_chars: int = 3000) -> str:
        """Format full error feedback (tail-truncated) for LLM repair/reflexion."""
        err = self.error.strip()
        if len(err) > max_chars:
            err = f"...[truncated]\n{err[-max_chars:]}"
        return f"[{self.stage}] {err}"

    def summary(self, max_chars: int = 180) -> str:
        """Format a single-line error summary for status logs and history."""
        lines = [ln.strip() for ln in self.error.splitlines() if ln.strip()]
        tail = lines[-1] if lines else "unknown error"
        return f"[{self.stage}] {tail[:max_chars]}"


@dataclass(frozen=True, slots=True)
class BaselineResult:
    """Reference median latencies (ms) for Eager, compile, and custom baseline."""

    eager_ms: float | None = None
    compile_ms: float | None = None
    custom_ms: float | None = None
    custom_label: str = ""
    error: str = ""
    compile_error: str = ""
    custom_error: str = ""
    eager_per_shape_ms: dict[str, float] = field(default_factory=dict)
    custom_per_shape_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.eager_ms is not None

    @property
    def reference_ms(self) -> float | None:
        return self.custom_ms if self.custom_ms is not None else self.eager_ms


def _opt_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _float_map(value: object) -> dict[str, float]:
    if not isinstance(value, Mapping):
        return {}
    return {
        k: fv
        for k, v in value.items()
        if isinstance(k, str) and (fv := _opt_float(v)) is not None
    }


def run_isolated(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_s: float,
) -> tuple[int | None, str, str]:
    """Run cmd in a new session; return (rc, stdout, stderr) or rc=None on timeout."""
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        return (None, "", "")
    return (proc.returncode, stdout, stderr)


def resolve_python_exe(python_exe: str | Path | None) -> str:
    """Return absolute target Python path preserving venv symlinks."""
    return os.path.abspath(python_exe) if python_exe is not None else sys.executable


def build_worker_pythonpath(python_exe: str | Path | None) -> str:
    """Build `PYTHONPATH` without leaking host site-packages into external venvs."""
    repo_root = str(Path(__file__).resolve().parents[2])
    if python_exe is None or os.path.abspath(python_exe) == os.path.abspath(
        sys.executable
    ):
        return os.pathsep.join([repo_root, *sys.path])
    existing = os.environ.get("PYTHONPATH", "")
    return os.pathsep.join([repo_root, *(p for p in existing.split(os.pathsep) if p)])


def _run_worker(
    worker_args: Sequence[str],
    *,
    result_path: Path,
    triton_cache_dir: Path,
    timeout_s: float,
    python_exe: str | Path | None = None,
) -> tuple[dict[str, object] | None, str, str]:
    """Execute evaluator_worker in its own process group.

    Returns `(payload, error_stage, error_message)`.
    """
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(triton_cache_dir)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(triton_cache_dir.parent / ".inductor_cache")
    env["PYTHONPATH"] = build_worker_pythonpath(python_exe)
    cmd = [
        resolve_python_exe(python_exe),
        "-m",
        "KernelHarness.evaluation.evaluator_worker",
        *worker_args,
        "--result-json",
        str(result_path),
    ]
    rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
    if rc is None:
        return (
            None,
            "timeout",
            f"Evaluation worker timed out after {timeout_s:.0f}s",
        )

    if result_path.is_file():
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return (None, "error", f"Failed to parse worker JSON: {exc}")
        if isinstance(data, dict):
            return (data, "", "")

    raw_err = (stderr or stdout).strip()
    return (
        None,
        "runtime",
        f"Evaluation worker crashed (rc={rc}): {raw_err[-600:]}",
    )


def evaluate_kernel(
    *,
    task_path: str | Path,
    kernel_code: str,
    config: EvalConfig | None = None,
    benchmark: bool = True,
) -> EvaluationResult:
    """Evaluate candidate Triton `ModelNew` via AST checks and isolated GPU worker."""
    cfg = config or EvalConfig()
    if not (task_file := Path(task_path).resolve()).is_file():
        return EvaluationResult(
            passed=False, stage="error", error=f"Task file not found: {task_file}"
        )

    if ast_err := check_triton_code(kernel_code):
        return EvaluationResult(passed=False, stage="ast", error=ast_err)

    with tempfile.TemporaryDirectory(prefix="KernelHarness_eval_") as tmp:
        tmp_dir = Path(tmp)
        cand_path = tmp_dir / "candidate.py"
        cand_path.write_text(kernel_code, encoding="utf-8")
        result_path = tmp_dir / "result.json"

        worker_args = [
            "--mode",
            "evaluate",
            "--task",
            str(task_file),
            "--kernel",
            str(cand_path),
            "--seeds",
            ",".join(str(s) for s in cfg.seeds),
            "--warmup",
            str(cfg.warmup),
            "--repeat",
            str(cfg.repeat),
        ]
        if cfg.atol is not None:
            worker_args.extend(["--atol", str(cfg.atol)])
        if cfg.rtol is not None:
            worker_args.extend(["--rtol", str(cfg.rtol)])
        if cfg.check_cuda_graph:
            worker_args.append("--check-cuda-graph")
        if not benchmark:
            worker_args.append("--no-benchmark")

        data, err_stage, err_msg = _run_worker(
            worker_args,
            result_path=result_path,
            triton_cache_dir=tmp_dir / ".triton_cache",
            timeout_s=cfg.timeout_s,
            python_exe=cfg.python_exe,
        )
        if data is None:
            return EvaluationResult(passed=False, stage=err_stage, error=err_msg)

        return EvaluationResult(
            passed=bool(data.get("passed", False)),
            stage=str(data.get("stage") or "error"),
            error=str(data.get("error") or ""),
            max_abs_diff=_opt_float(data.get("max_abs_diff")),
            max_rel_diff=_opt_float(data.get("max_rel_diff")),
            median_ms=_opt_float(data.get("median_ms")),
            per_shape_ms=_float_map(data.get("per_shape_ms")),
        )


def benchmark_baselines(
    *,
    task_path: str | Path,
    config: EvalConfig | None = None,
    timeout_s: float = 180.0,
) -> BaselineResult:
    """Measure PyTorch Eager and `torch.compile` median latencies in a worker."""
    if not (task_file := Path(task_path).resolve()).is_file():
        return BaselineResult(error=f"Task file not found: {task_file}")

    cfg = config or EvalConfig()
    seed = cfg.seeds[0] if cfg.seeds else 0
    with tempfile.TemporaryDirectory(prefix="KernelHarness_base_") as tmp:
        tmp_dir = Path(tmp)
        result_path = tmp_dir / "baseline.json"
        worker_args = [
            "--mode",
            "baseline",
            "--task",
            str(task_file),
            "--seeds",
            str(seed),
            "--warmup",
            str(cfg.warmup),
            "--repeat",
            str(cfg.repeat),
        ]
        if cfg.skip_compile_baseline:
            worker_args.append("--skip-compile")
        data, _err_stage, err_msg = _run_worker(
            worker_args,
            result_path=result_path,
            triton_cache_dir=tmp_dir / ".triton_cache",
            timeout_s=timeout_s,
            python_exe=cfg.python_exe,
        )
        if data is None:
            return BaselineResult(error=err_msg)

        return BaselineResult(
            eager_ms=_opt_float(data.get("eager_ms")),
            compile_ms=_opt_float(data.get("compile_ms")),
            custom_ms=_opt_float(data.get("custom_ms")),
            custom_label=str(data.get("custom_label") or ""),
            error=str(data.get("error") or ""),
            compile_error=str(data.get("compile_error") or ""),
            custom_error=str(data.get("custom_error") or ""),
            eager_per_shape_ms=_float_map(data.get("eager_per_shape_ms")),
            custom_per_shape_ms=_float_map(data.get("custom_per_shape_ms")),
        )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and benchmark a Triton ModelNew or measure baselines."
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--kernel",
        type=Path,
        default=None,
        help="Optional candidate ModelNew file (omit to benchmark baselines only)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--repeat", type=int, default=50, help="Timed iterations")
    parser.add_argument(
        "--python-exe",
        type=Path,
        default=None,
        help="Optional target Python executable for worker execution",
    )
    parser.add_argument(
        "--check-cuda-graph",
        action="store_true",
        help="Verify CUDA Graph capture and mutated-input replay",
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    eval_cfg = EvalConfig(
        warmup=ns.warmup,
        repeat=ns.repeat,
        python_exe=ns.python_exe,
        check_cuda_graph=ns.check_cuda_graph,
    )
    if ns.kernel is None:
        base = benchmark_baselines(task_path=ns.task, config=eval_cfg)
        if not base.ok:
            print(f"Baseline failed: {base.error}", file=sys.stderr)
            return 1
        compile_str = (
            f"{base.compile_ms:.3f} ms"
            if base.compile_ms is not None
            else f"unavailable ({base.compile_error})"
        )
        custom_str = (
            f" | {base.custom_label or 'custom'}: {base.custom_ms:.3f} ms"
            if base.custom_ms is not None
            else ""
        )
        print(
            f"Eager: {base.eager_ms:.3f} ms | torch.compile: {compile_str}{custom_str}"
        )
        return 0

    code = ns.kernel.read_text(encoding="utf-8")
    res = evaluate_kernel(task_path=ns.task, kernel_code=code, config=eval_cfg)
    if not res.passed:
        print(f"FAILED [{res.stage}]: {res.error}", file=sys.stderr)
        return 1
    ms_str = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
    abs_str = f"{res.max_abs_diff:.6g}" if res.max_abs_diff is not None else "n/a"
    rel_str = f"{res.max_rel_diff:.6g}" if res.max_rel_diff is not None else "n/a"
    print(f"PASSED | median={ms_str} | max_abs_diff={abs_str} | max_rel_diff={rel_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
