"""Phase 1: Synthesize and iteratively repair a Triton ModelNew from PyTorch."""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nano_kernel_agent.evaluation import (
    EvaluationResult,
    evaluate_kernel,
)
from nano_kernel_agent.gpu_specs import GpuProfile, probe_gpu_profile
from nano_kernel_agent.llm import LlmClient, LlmConfig
from nano_kernel_agent.prompts import (
    CodeExtractionError,
    extract_python_code,
    render_prompt,
)

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_OUTPUT_ROOT = Path("runs") / "synthesized"
_MAX_ERROR_CHARS = 3000
_MAX_PRIOR_ERRORS = 4


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    """Configuration for Phase 1 Triton synthesis and repair."""

    max_repair_rounds: int = 5
    eval_seeds: tuple[int, ...] = DEFAULT_SEEDS
    eval_warmup: int = 10
    eval_repeat: int = 50
    eval_timeout_s: float = 120.0
    atol: float | None = None
    rtol: float | None = None

    def __post_init__(self) -> None:
        if self.max_repair_rounds < 0:
            raise ValueError("max_repair_rounds must be >= 0")


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Single synthesis or repair attempt with its evaluation outcome."""

    attempt: int
    code: str
    eval_result: EvaluationResult


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    """Final outcome of Phase 1 synthesis and repair."""

    passed: bool
    code: str
    eval_result: EvaluationResult
    attempts: tuple[AttemptRecord, ...]
    output_dir: Path | None = None


def make_run_dir(task_name: str, root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Build a timestamped per-run archive directory `<root>/<task>_<timestamp>`."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / f"{task_name}_{ts}").resolve()


def _extract_task_description(source: str) -> str:
    try:
        return (ast.get_docstring(ast.parse(source)) or "").strip()
    except SyntaxError:
        return ""


def _format_error_feedback(res: EvaluationResult) -> str:
    err = res.error.strip()
    if len(err) > _MAX_ERROR_CHARS:
        err = f"...[truncated]\n{err[-_MAX_ERROR_CHARS:]}"
    return f"[{res.stage}] {err}"


def _summarize_error(attempt: int, res: EvaluationResult) -> str:
    lines = [ln.strip() for ln in res.error.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "unknown error"
    return f"attempt {attempt} [{res.stage}]: {tail[:200]}"


def _save_code(path: Path, code: str) -> None:
    path.write_text(code.rstrip() + "\n", encoding="utf-8")


def synthesize_kernel(
    *,
    task_path: str | Path,
    llm: LlmClient,
    gpu_profile: GpuProfile | None = None,
    config: SynthesisConfig | None = None,
    output_dir: str | Path | None = None,
    on_attempt: Callable[[AttemptRecord], None] | None = None,
) -> SynthesisResult:
    """Synthesize a verified pure-Triton `ModelNew` from a KernelBench task."""
    task_file = Path(task_path).resolve()
    if not task_file.is_file():
        raise FileNotFoundError(f"Task file not found: {task_file}")

    cfg = config or SynthesisConfig()
    profile = gpu_profile or probe_gpu_profile()
    ref_source = task_file.read_text(encoding="utf-8")
    task_description = _extract_task_description(ref_source)
    gpu_prompt = profile.to_prompt()
    system_prompt = render_prompt("system")

    run_dir: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

    attempts: list[AttemptRecord] = []
    prior_errors: list[str] = []
    last_code = ""
    last_error_feedback = ""
    last_summary = ""

    for attempt in range(cfg.max_repair_rounds + 1):
        if not last_code:
            user_prompt = render_prompt(
                "synthesis",
                {
                    "gpu_prompt": gpu_prompt,
                    "ref_source": ref_source,
                    "task_description": task_description,
                },
            )
        else:
            user_prompt = render_prompt(
                "repair",
                {
                    "gpu_prompt": gpu_prompt,
                    "ref_source": ref_source,
                    "failed_code": last_code,
                    "error_feedback": last_error_feedback,
                    "prior_errors": prior_errors[-_MAX_PRIOR_ERRORS:],
                },
            )

        try:
            response = llm.complete(user_prompt, system_prompt=system_prompt)
        except Exception as exc:
            eval_res = EvaluationResult(passed=False, stage="llm", error=str(exc))
            rec = AttemptRecord(attempt=attempt, code=last_code, eval_result=eval_res)
            attempts.append(rec)
            if on_attempt is not None:
                on_attempt(rec)
            return SynthesisResult(
                passed=False,
                code=last_code,
                eval_result=eval_res,
                attempts=tuple(attempts),
                output_dir=run_dir,
            )

        try:
            code = extract_python_code(response.text)
        except CodeExtractionError as exc:
            eval_res = EvaluationResult(passed=False, stage="extract", error=str(exc))
            rec = AttemptRecord(attempt=attempt, code="", eval_result=eval_res)
            attempts.append(rec)
            if on_attempt is not None:
                on_attempt(rec)
            if last_summary:
                prior_errors.append(last_summary)
            last_error_feedback = _format_error_feedback(eval_res)
            last_summary = _summarize_error(attempt, eval_res)
            continue

        if run_dir is not None:
            _save_code(run_dir / f"attempt_{attempt:02d}.py", code)

        eval_res = evaluate_kernel(
            task_path=task_file,
            kernel_code=code,
            seeds=cfg.eval_seeds,
            atol=cfg.atol,
            rtol=cfg.rtol,
            warmup=cfg.eval_warmup,
            repeat=cfg.eval_repeat,
            timeout_s=cfg.eval_timeout_s,
        )
        rec = AttemptRecord(attempt=attempt, code=code, eval_result=eval_res)
        attempts.append(rec)
        if on_attempt is not None:
            on_attempt(rec)

        if eval_res.passed:
            if run_dir is not None:
                _save_code(run_dir / "best.py", code)
            return SynthesisResult(
                passed=True,
                code=code,
                eval_result=eval_res,
                attempts=tuple(attempts),
                output_dir=run_dir,
            )

        if last_summary:
            prior_errors.append(last_summary)
        last_code = code
        last_error_feedback = _format_error_feedback(eval_res)
        last_summary = _summarize_error(attempt, eval_res)

    return SynthesisResult(
        passed=False,
        code=last_code,
        eval_result=attempts[-1].eval_result,
        attempts=tuple(attempts),
        output_dir=run_dir,
    )


def configure_utf8_stdio() -> None:
    """Configure stdout/stderr to UTF-8 so Unicode output works on ASCII locales."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def format_attempt(rec: AttemptRecord) -> str:
    """Format one synthesis/repair attempt into a concise one-line status string."""
    res = rec.eval_result
    kind = "synthesis" if rec.attempt == 0 else f"repair {rec.attempt}"
    if res.passed:
        ms_s = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
        return f"[{kind}] PASSED | median={ms_s}"
    summary = _summarize_error(rec.attempt, res).split(": ", 1)[-1]
    return f"[{kind}] FAILED [{res.stage}]: {summary}"


def _print_attempt(rec: AttemptRecord) -> None:
    print(format_attempt(rec), flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthesize and verify a Triton ModelNew from a KernelBench task."
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=5,
        help="Maximum repair rounds after initial synthesis (default: 5)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Benchmark warmup runs")
    parser.add_argument("--repeat", type=int, default=50, help="Benchmark timed runs")
    parser.add_argument(
        "--out",
        nargs="?",
        const=DEFAULT_OUTPUT_ROOT,
        default=None,
        type=Path,
        help=(
            "Archive attempt_*.py and best.py into <dir>/<task>_<timestamp>/ "
            "(pass bare `--out` to use runs/synthesized/)"
        ),
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_stdio()
    ns = _parse_args(argv)
    if not ns.task.is_file():
        print(f"Task file not found: {ns.task}", file=sys.stderr)
        return 1

    llm = LlmClient(LlmConfig.from_env())
    gpu = probe_gpu_profile()
    print(f"GPU: {gpu.name} ({gpu.sm_arch}) | Model: {llm.config.model}", flush=True)

    cfg = SynthesisConfig(
        max_repair_rounds=ns.max_repairs,
        eval_warmup=ns.warmup,
        eval_repeat=ns.repeat,
    )
    run_dir = make_run_dir(ns.task.stem, ns.out) if ns.out is not None else None
    result = synthesize_kernel(
        task_path=ns.task,
        llm=llm,
        gpu_profile=gpu,
        config=cfg,
        output_dir=run_dir,
        on_attempt=_print_attempt,
    )
    print(f"LLM usage: {llm.total_usage}", flush=True)

    if result.output_dir is not None:
        print(f"Saved synthesis archive: {result.output_dir}", flush=True)

    if not result.passed:
        print(
            f"Synthesis failed after {len(result.attempts)} attempts "
            f"[{result.eval_result.stage}]: {result.eval_result.error}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
