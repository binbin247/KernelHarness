"""Phase 2: Hardware-guided NCU Roofline optimization loop for Triton kernels."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nano_kernel_agent.evaluation import EvaluationResult, evaluate_kernel
from nano_kernel_agent.gpu_specs import GpuProfile, probe_gpu_profile
from nano_kernel_agent.llm import LlmClient, LlmConfig
from nano_kernel_agent.profiling import ProfileResult, profile_kernel
from nano_kernel_agent.prompts import (
    BottleneckDiagnosis,
    CodeExtractionError,
    Reflexion,
    extract_hypothesis,
    extract_python_code,
    format_reflexions,
    parse_diagnosis,
    parse_reflexion,
    render_prompt,
)

DEFAULT_SEEDS: tuple[int, ...] = (0, 1, 2)
DEFAULT_OUTPUT_ROOT = Path("runs") / "optimized"
_MAX_ERROR_CHARS = 3000
_MAX_HISTORY_ITEMS = 6


@dataclass(frozen=True, slots=True)
class OptimizationConfig:
    """Configuration for Phase 2 NCU-guided iterative optimization."""

    max_rounds: int = 5
    patience: int = 3
    min_improvement_pct: float = 1.0
    max_repair_per_round: int = 1
    eval_seeds: tuple[int, ...] = DEFAULT_SEEDS
    eval_warmup: int = 10
    eval_repeat: int = 50
    eval_timeout_s: float = 120.0
    profile_warmup: int = 3
    profile_timeout_s: float = 120.0
    atol: float | None = None
    rtol: float | None = None

    def __post_init__(self) -> None:
        if self.max_rounds < 0:
            raise ValueError("max_rounds must be >= 0")
        if self.patience < 1:
            raise ValueError("patience must be >= 1")
        if self.max_repair_per_round < 0:
            raise ValueError("max_repair_per_round must be >= 0")


@dataclass(frozen=True, slots=True)
class OptRoundRecord:
    """Outcome of a single Phase 2 optimization round."""

    round_idx: int
    hypothesis: str
    before_ms: float
    after_ms: float | None
    accepted: bool
    code: str
    eval_result: EvaluationResult
    profile_result: ProfileResult | None = None
    diagnosis: BottleneckDiagnosis | None = None
    reflexion: Reflexion | None = None


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Final outcome of Phase 2 optimization."""

    initial_ms: float | None
    best_ms: float | None
    best_code: str
    stop_reason: str
    rounds: tuple[OptRoundRecord, ...]
    best_profile: ProfileResult | None = None
    output_dir: Path | None = None

    @property
    def ok(self) -> bool:
        return self.initial_ms is not None and self.best_ms is not None

    @property
    def speedup(self) -> float:
        if self.initial_ms and self.best_ms and self.best_ms > 0:
            return self.initial_ms / self.best_ms
        return 1.0


def make_run_dir(task_name: str, root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Build a timestamped per-run archive directory `<root>/<task>_<timestamp>`."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / f"{task_name}_{ts}").resolve()


def _save_code(path: Path, code: str) -> None:
    path.write_text(code.rstrip() + "\n", encoding="utf-8")


def _truncate_error(res: EvaluationResult) -> str:
    err = res.error.strip()
    if len(err) > _MAX_ERROR_CHARS:
        err = f"...[truncated]\n{err[-_MAX_ERROR_CHARS:]}"
    return f"[{res.stage}] {err}"


def _short_error(res: EvaluationResult) -> str:
    lines = [ln.strip() for ln in res.error.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "unknown error"
    return f"[{res.stage}] {tail[:180]}"


def _should_stop_at_roofline(
    profile_res: ProfileResult | None,
    completed_rounds: int,
) -> bool:
    """Safety fuse: stop only after >=1 round and on a single-kernel >=92% SOL fit."""
    return (
        completed_rounds >= 1
        and profile_res is not None
        and profile_res.profile is not None
        and profile_res.profile.at_roofline
        and profile_res.profile.kernel_count == 1
    )


def _format_attempt_history(rounds: Sequence[OptRoundRecord]) -> str:
    lines: list[str] = []
    for rec in rounds[-_MAX_HISTORY_ITEMS:]:
        hyp = rec.hypothesis or "(no hypothesis)"
        if rec.accepted and rec.after_ms is not None:
            gain = (rec.before_ms - rec.after_ms) / rec.before_ms * 100.0
            status = (
                f"ACCEPTED ({rec.before_ms:.4f} -> {rec.after_ms:.4f} ms, +{gain:.1f}%)"
            )
        elif rec.eval_result.passed and rec.after_ms is not None:
            status = (
                f"REJECTED ({rec.before_ms:.4f} -> {rec.after_ms:.4f} ms, "
                "no significant speedup)"
            )
        else:
            status = f"FAILED ({_short_error(rec.eval_result)})"
        lines.append(f"- Round {rec.round_idx}: {hyp} => {status}")
    return "\n".join(lines)


def _diagnose_kernel(
    *,
    llm: LlmClient,
    system_prompt: str,
    gpu_prompt: str,
    profile_report: str,
    kernel_code: str,
) -> BottleneckDiagnosis | None:
    prompt = render_prompt(
        "diagnose",
        {
            "gpu_prompt": gpu_prompt,
            "profile_report": profile_report,
            "kernel_code": kernel_code,
        },
    )
    try:
        resp = llm.complete(prompt, system_prompt=system_prompt)
    except Exception:
        return None
    return parse_diagnosis(resp.text)


def _reflect_on_round(
    *,
    llm: LlmClient,
    system_prompt: str,
    hypothesis: str,
    before_ms: float,
    after_ms: float | None,
    error: str,
    profile_report: str,
) -> Reflexion | None:
    prompt = render_prompt(
        "reflexion",
        {
            "hypothesis": hypothesis or "(unspecified)",
            "before_ms": before_ms,
            "after_ms": after_ms,
            "error": error,
            "profile_report": profile_report,
        },
    )
    try:
        resp = llm.complete(prompt, system_prompt=system_prompt)
    except Exception:
        return None
    return parse_reflexion(resp.text)


def _eval(task_file: Path, code: str, cfg: OptimizationConfig) -> EvaluationResult:
    return evaluate_kernel(
        task_path=task_file,
        kernel_code=code,
        seeds=cfg.eval_seeds,
        atol=cfg.atol,
        rtol=cfg.rtol,
        warmup=cfg.eval_warmup,
        repeat=cfg.eval_repeat,
        timeout_s=cfg.eval_timeout_s,
    )


def _evaluate_with_repair(
    *,
    task_file: Path,
    cand_code: str,
    llm: LlmClient,
    system_prompt: str,
    gpu_prompt: str,
    ref_source: str,
    cfg: OptimizationConfig,
    round_idx: int,
    emit: Callable[[str], None],
) -> tuple[str, EvaluationResult]:
    """Evaluate candidate and allow up to `max_repair_per_round` quick repairs."""
    code = cand_code
    emit(f"[round {round_idx}] evaluating candidate on GPU...")
    eval_res = _eval(task_file, code, cfg)
    for repair_idx in range(1, cfg.max_repair_per_round + 1):
        if eval_res.passed:
            break
        emit(
            f"[round {round_idx}] repairing candidate "
            f"({repair_idx}/{cfg.max_repair_per_round})..."
        )
        repair_prompt = render_prompt(
            "repair",
            {
                "gpu_prompt": gpu_prompt,
                "ref_source": ref_source,
                "failed_code": code,
                "error_feedback": _truncate_error(eval_res),
                "prior_errors": [],
            },
        )
        try:
            resp = llm.complete(repair_prompt, system_prompt=system_prompt)
            code = extract_python_code(resp.text)
        except Exception:
            break
        emit(f"[round {round_idx}] evaluating repaired candidate on GPU...")
        eval_res = _eval(task_file, code, cfg)
    return (code, eval_res)


def _profile_best(
    *,
    task_file: Path,
    kernel_code: str,
    cfg: OptimizationConfig,
    round_idx: int,
    run_dir: Path | None,
    emit: Callable[[str], None],
) -> ProfileResult:
    """Run NCU profiling on the current best kernel and emit a concise summary."""
    csv_path = (
        run_dir / f"round_{round_idx:02d}_ncu.csv" if run_dir is not None else None
    )
    emit(f"[round {round_idx}] profiling current best with NCU...")
    prof = profile_kernel(
        task_path=task_file,
        kernel_code=kernel_code,
        warmup=cfg.profile_warmup,
        timeout_s=cfg.profile_timeout_s,
        csv_path=csv_path,
        save_csv=run_dir is not None,
    )
    if prof.ok and prof.profile is not None:
        kp = prof.profile
        emit(
            f"[round {round_idx}] profiled: {kp.bottleneck.upper()} "
            f"{kp.efficiency_pct:.1f}% SOL, kernels={kp.kernel_count}"
        )
    else:
        emit(f"[round {round_idx}] profiling unavailable: {prof.error}")
    return prof


def _propose_and_evaluate(
    *,
    task_file: Path,
    ref_source: str,
    gpu_prompt: str,
    system_prompt: str,
    best_code: str,
    best_ms: float,
    baseline_ms: float,
    profile_report: str,
    diagnosis: BottleneckDiagnosis | None,
    rounds: Sequence[OptRoundRecord],
    reflexions: Sequence[Reflexion],
    llm: LlmClient,
    cfg: OptimizationConfig,
    round_idx: int,
    run_dir: Path | None,
    emit: Callable[[str], None],
) -> tuple[str, str, EvaluationResult]:
    """Generate one candidate, evaluate with optional repair, and archive."""
    opt_prompt = render_prompt(
        "optimize",
        {
            "gpu_prompt": gpu_prompt,
            "ref_source": ref_source,
            "best_ms": best_ms,
            "baseline_ms": baseline_ms,
            "best_code": best_code,
            "profile_report": profile_report,
            "diagnosis": diagnosis.to_prompt() if diagnosis else "",
            "attempt_history": _format_attempt_history(rounds),
            "reflexion_summary": format_reflexions(reflexions),
        },
    )

    hypothesis = ""
    cand_code = ""
    emit(f"[round {round_idx}] optimizing kernel with LLM...")
    try:
        opt_resp = llm.complete(opt_prompt, system_prompt=system_prompt)
    except Exception as exc:
        eval_res = EvaluationResult(passed=False, stage="llm", error=str(exc))
        return (hypothesis, cand_code, eval_res)

    hypothesis = extract_hypothesis(opt_resp.text)
    try:
        cand_code = extract_python_code(opt_resp.text)
    except CodeExtractionError as exc:
        eval_res = EvaluationResult(passed=False, stage="extract", error=str(exc))
        return (hypothesis, cand_code, eval_res)

    cand_code, eval_res = _evaluate_with_repair(
        task_file=task_file,
        cand_code=cand_code,
        llm=llm,
        system_prompt=system_prompt,
        gpu_prompt=gpu_prompt,
        ref_source=ref_source,
        cfg=cfg,
        round_idx=round_idx,
        emit=emit,
    )

    if run_dir is not None and cand_code:
        _save_code(run_dir / f"round_{round_idx:02d}.py", cand_code)
    return (hypothesis, cand_code, eval_res)


def optimize_kernel(
    *,
    task_path: str | Path,
    initial_code: str,
    llm: LlmClient,
    gpu_profile: GpuProfile | None = None,
    initial_ms: float | None = None,
    baseline_ms: float | None = None,
    config: OptimizationConfig | None = None,
    output_dir: str | Path | None = None,
    on_round: Callable[[OptRoundRecord], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> OptimizationResult:
    """Iteratively optimize a verified Triton `ModelNew` using NCU feedback."""
    task_file = Path(task_path).resolve()
    if not task_file.is_file():
        raise FileNotFoundError(f"Task file not found: {task_file}")

    cfg = config or OptimizationConfig()
    profile = gpu_profile or probe_gpu_profile()
    ref_source = task_file.read_text(encoding="utf-8")
    gpu_prompt = profile.to_prompt()
    system_prompt = render_prompt("system")

    run_dir: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        _save_code(run_dir / "initial.py", initial_code)

    def emit(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

    if initial_ms is None:
        emit("[init] evaluating initial kernel...")
        init_eval = _eval(task_file, initial_code, cfg)
        if not init_eval.passed or init_eval.median_ms is None:
            return OptimizationResult(
                initial_ms=None,
                best_ms=None,
                best_code=initial_code,
                stop_reason="initial_eval_failed",
                rounds=(),
                output_dir=run_dir,
            )
        initial_ms = init_eval.median_ms
        emit(f"[init] initial={initial_ms:.3f} ms")

    best_code = initial_code
    best_ms = initial_ms
    ref_baseline_ms = baseline_ms if baseline_ms is not None else initial_ms
    if run_dir is not None:
        _save_code(run_dir / "best.py", best_code)

    best_profile: ProfileResult | None = None
    best_diagnosis: BottleneckDiagnosis | None = None
    need_reprofile = True
    stale_rounds = 0
    rounds: list[OptRoundRecord] = []
    reflexions: list[Reflexion] = []
    stop_reason = "max_rounds"

    for round_idx in range(1, cfg.max_rounds + 1):
        if need_reprofile:
            best_profile = _profile_best(
                task_file=task_file,
                kernel_code=best_code,
                cfg=cfg,
                round_idx=round_idx,
                run_dir=run_dir,
                emit=emit,
            )
            need_reprofile = False
        if _should_stop_at_roofline(best_profile, len(rounds)):
            stop_reason = "at_roofline"
            break
        if best_diagnosis is None and best_profile is not None and best_profile.ok:
            emit(f"[round {round_idx}] diagnosing bottleneck with LLM...")
            best_diagnosis = _diagnose_kernel(
                llm=llm,
                system_prompt=system_prompt,
                gpu_prompt=gpu_prompt,
                profile_report=best_profile.to_prompt(),
                kernel_code=best_code,
            )
            if best_diagnosis is not None:
                emit(
                    f"[round {round_idx}] diagnosis "
                    f"[{best_diagnosis.category}]: {best_diagnosis.summary}"
                )

        profile_report = (
            best_profile.to_prompt()
            if best_profile is not None
            else "NCU profiling unavailable"
        )
        hypothesis, cand_code, eval_res = _propose_and_evaluate(
            task_file=task_file,
            ref_source=ref_source,
            gpu_prompt=gpu_prompt,
            system_prompt=system_prompt,
            best_code=best_code,
            best_ms=best_ms,
            baseline_ms=ref_baseline_ms,
            profile_report=profile_report,
            diagnosis=best_diagnosis,
            rounds=rounds,
            reflexions=reflexions,
            llm=llm,
            cfg=cfg,
            round_idx=round_idx,
            run_dir=run_dir,
            emit=emit,
        )

        before_ms = best_ms
        round_profile = best_profile
        round_diagnosis = best_diagnosis
        after_ms = eval_res.median_ms if eval_res.passed else None
        accepted = after_ms is not None and after_ms < before_ms * (
            1.0 - cfg.min_improvement_pct / 100.0
        )

        reflexion: Reflexion | None = None
        if accepted and after_ms is not None:
            best_code, best_ms = cand_code, after_ms
            best_profile = None
            best_diagnosis = None
            need_reprofile, stale_rounds = True, 0
            if run_dir is not None:
                _save_code(run_dir / "best.py", best_code)
        else:
            stale_rounds += 1
            if eval_res.stage != "llm":
                err_text = "" if eval_res.passed else _truncate_error(eval_res)
                emit(f"[round {round_idx}] reflecting on round with LLM...")
                reflexion = _reflect_on_round(
                    llm=llm,
                    system_prompt=system_prompt,
                    hypothesis=hypothesis,
                    before_ms=before_ms,
                    after_ms=after_ms,
                    error=err_text,
                    profile_report=profile_report,
                )
                if reflexion is not None:
                    reflexions.append(reflexion)

        rec = OptRoundRecord(
            round_idx=round_idx,
            hypothesis=hypothesis,
            before_ms=before_ms,
            after_ms=after_ms,
            accepted=accepted,
            code=cand_code,
            eval_result=eval_res,
            profile_result=round_profile,
            diagnosis=round_diagnosis,
            reflexion=reflexion,
        )
        rounds.append(rec)
        if on_round is not None:
            on_round(rec)

        if stale_rounds >= cfg.patience:
            stop_reason = "converged"
            break

    return OptimizationResult(
        initial_ms=initial_ms,
        best_ms=best_ms,
        best_code=best_code,
        stop_reason=stop_reason,
        rounds=tuple(rounds),
        best_profile=best_profile,
        output_dir=run_dir,
    )


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _print_status(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def format_round(rec: OptRoundRecord) -> str:
    """Format one optimization round into a concise one-line status string."""
    hyp = f" | {rec.hypothesis}" if rec.hypothesis else ""
    if rec.accepted and rec.after_ms is not None:
        gain = (rec.before_ms - rec.after_ms) / rec.before_ms * 100.0
        return (
            f"[round {rec.round_idx}] ACCEPTED "
            f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms (+{gain:.1f}%){hyp}"
        )
    if rec.eval_result.passed and rec.after_ms is not None:
        return (
            f"[round {rec.round_idx}] REJECTED "
            f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms{hyp}"
        )
    return f"[round {rec.round_idx}] FAILED {_short_error(rec.eval_result)}{hyp}"


def _print_round(rec: OptRoundRecord) -> None:
    print(format_round(rec), flush=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimize an existing Triton ModelNew with NCU Roofline feedback."
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--kernel",
        type=Path,
        required=True,
        help="Path to verified initial Triton ModelNew file",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Maximum optimization rounds (default: 5)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Stop after this many consecutive rounds without improvement (default: 3)",
    )
    parser.add_argument(
        "--min-improvement-pct",
        type=float,
        default=1.0,
        help="Minimum speedup percentage required to accept a candidate (default: 1.0)",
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
            "Archive round_*.py, round_*_ncu.csv, and best.py into "
            "<dir>/<task>_<timestamp>/ (pass bare `--out` to use runs/optimized/)"
        ),
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    ns = _parse_args(argv)
    if not ns.task.is_file():
        print(f"Task file not found: {ns.task}", file=sys.stderr)
        return 1
    if not ns.kernel.is_file():
        print(f"Kernel file not found: {ns.kernel}", file=sys.stderr)
        return 1

    llm = LlmClient(LlmConfig.from_env())
    gpu = probe_gpu_profile()
    initial_code = ns.kernel.read_text(encoding="utf-8")
    print(f"GPU: {gpu.name} ({gpu.sm_arch}) | Model: {llm.config.model}", flush=True)

    cfg = OptimizationConfig(
        max_rounds=ns.max_rounds,
        patience=ns.patience,
        min_improvement_pct=ns.min_improvement_pct,
        eval_warmup=ns.warmup,
        eval_repeat=ns.repeat,
    )
    run_dir = make_run_dir(ns.task.stem, ns.out) if ns.out is not None else None
    result = optimize_kernel(
        task_path=ns.task,
        initial_code=initial_code,
        llm=llm,
        gpu_profile=gpu,
        config=cfg,
        output_dir=run_dir,
        on_round=_print_round,
        on_status=_print_status,
    )
    print(f"LLM usage: {llm.total_usage}", flush=True)

    if result.output_dir is not None:
        print(f"Saved optimization archive: {result.output_dir}", flush=True)

    if not result.ok:
        print(f"Optimization aborted: {result.stop_reason}", file=sys.stderr)
        return 1

    print(
        f"Done ({result.stop_reason}) | initial={result.initial_ms:.3f} ms -> "
        f"best={result.best_ms:.3f} ms ({result.speedup:.2f}x)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
