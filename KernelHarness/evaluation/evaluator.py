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
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Outcome of AST anti-cheat, multi-seed correctness, and optional benchmarking."""

    passed: bool
    stage: str
    error: str = ""
    max_abs_diff: float | None = None
    max_rel_diff: float | None = None
    median_ms: float | None = None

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
    """Reference median latencies (ms) for PyTorch Eager and torch.compile."""

    eager_ms: float | None = None
    compile_ms: float | None = None
    error: str = ""
    compile_error: str = ""

    @property
    def ok(self) -> bool:
        return self.eager_ms is not None


def _opt_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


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


def _run_worker(
    worker_args: Sequence[str],
    *,
    result_path: Path,
    triton_cache_dir: Path,
    timeout_s: float,
) -> tuple[dict[str, object] | None, str, str]:
    """Execute evaluator_worker in its own process group.

    Returns `(payload, error_stage, error_message)`.
    """
    env = os.environ.copy()
    env["TRITON_CACHE_DIR"] = str(triton_cache_dir)
    env["TORCHINDUCTOR_CACHE_DIR"] = str(triton_cache_dir.parent / ".inductor_cache")
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).resolve().parents[2]), *sys.path]
    )
    cmd = [
        sys.executable,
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
        if not benchmark:
            worker_args.append("--no-benchmark")

        data, err_stage, err_msg = _run_worker(
            worker_args,
            result_path=result_path,
            triton_cache_dir=tmp_dir / ".triton_cache",
            timeout_s=cfg.timeout_s,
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
        data, _err_stage, err_msg = _run_worker(
            worker_args,
            result_path=result_path,
            triton_cache_dir=tmp_dir / ".triton_cache",
            timeout_s=timeout_s,
        )
        if data is None:
            return BaselineResult(error=err_msg)

        return BaselineResult(
            eager_ms=_opt_float(data.get("eager_ms")),
            compile_ms=_opt_float(data.get("compile_ms")),
            error=str(data.get("error") or ""),
            compile_error=str(data.get("compile_error") or ""),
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
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    eval_cfg = EvalConfig(warmup=ns.warmup, repeat=ns.repeat)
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
        print(f"Eager: {base.eager_ms:.3f} ms | torch.compile: {compile_str}")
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
