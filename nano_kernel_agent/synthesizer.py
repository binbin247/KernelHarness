"""Phase 1: Synthesize and iteratively repair a Triton ModelNew from PyTorch."""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nano_kernel_agent.evaluation import (
    EvalConfig,
    EvaluationResult,
    evaluate_kernel,
)
from nano_kernel_agent.gpu_specs import GpuProfile, probe_gpu_profile
from nano_kernel_agent.llm import LlmClient
from nano_kernel_agent.prompts import (
    CodeExtractionError,
    extract_python_code,
    render_prompt,
)

_MAX_ERROR_CHARS = 3000
_MAX_PRIOR_ERRORS = 4


@dataclass(frozen=True, slots=True)
class SynthesisConfig:
    """Configuration for Phase 1 Triton synthesis and repair."""

    max_repair_rounds: int = 5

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
    eval_config: EvalConfig | None = None,
    output_dir: str | Path | None = None,
    on_attempt: Callable[[AttemptRecord], None] | None = None,
) -> SynthesisResult:
    """Synthesize a verified pure-Triton `ModelNew` from a KernelBench task."""
    task_file = Path(task_path).resolve()
    if not task_file.is_file():
        raise FileNotFoundError(f"Task file not found: {task_file}")

    cfg = config or SynthesisConfig()
    eval_cfg = eval_config or EvalConfig()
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
            config=eval_cfg,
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
