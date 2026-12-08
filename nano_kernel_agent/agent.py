"""End-to-end nano-KernelAgent orchestrator (Baseline -> Phase 1 -> Phase 2)."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nano_kernel_agent.evaluation import (
    BaselineResult,
    EvalConfig,
    benchmark_baselines,
    evaluate_kernel,
)
from nano_kernel_agent.gpu_specs import GpuProfile, probe_gpu_profile
from nano_kernel_agent.llm import LlmClient, LlmUsage
from nano_kernel_agent.optimizer import (
    OptimizationConfig,
    OptimizationResult,
    OptRoundRecord,
    optimize_kernel,
)
from nano_kernel_agent.synthesizer import (
    AttemptRecord,
    SynthesisConfig,
    SynthesisResult,
    synthesize_kernel,
)

DEFAULT_RUNS_ROOT = Path("runs")


@dataclass(frozen=True, slots=True)
class AgentConfig:
    """Unified configuration composing Baseline, Phase 1, and Phase 2 settings."""

    synthesis: SynthesisConfig = SynthesisConfig()
    optimization: OptimizationConfig = OptimizationConfig()
    eval: EvalConfig = EvalConfig()
    baseline_timeout_s: float = 180.0


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Complete outcome of an end-to-end nano-KernelAgent run."""

    task_name: str
    task_path: Path
    gpu_profile: GpuProfile
    baseline: BaselineResult
    synthesis: SynthesisResult | None
    optimization: OptimizationResult | None
    best_code: str
    best_ms: float | None
    llm_usage: LlmUsage
    output_dir: Path | None = None
    completed: bool = True

    @property
    def ok(self) -> bool:
        return self.best_ms is not None and bool(self.best_code)

    @property
    def initial_triton_ms(self) -> float | None:
        if self.synthesis is not None and self.synthesis.passed:
            return self.synthesis.eval_result.median_ms
        if self.optimization is not None:
            return self.optimization.initial_ms
        return self.best_ms

    @property
    def speedup_vs_eager(self) -> float | None:
        if self.baseline.eager_ms and self.best_ms and self.best_ms > 0:
            return self.baseline.eager_ms / self.best_ms
        return None

    @property
    def speedup_vs_compile(self) -> float | None:
        if self.baseline.compile_ms and self.best_ms and self.best_ms > 0:
            return self.baseline.compile_ms / self.best_ms
        return None

    def to_trace_dict(self) -> dict[str, object]:
        """Serialize run metadata, phase logs, and speedups for `trace.json`."""
        synth_dict: dict[str, object] | None = None
        if self.synthesis is not None:
            synth_dict = {
                "passed": self.synthesis.passed,
                "attempts": [
                    {
                        "attempt": a.attempt,
                        "passed": a.eval_result.passed,
                        "stage": a.eval_result.stage,
                        "median_ms": a.eval_result.median_ms,
                        "max_abs_diff": a.eval_result.max_abs_diff,
                        "max_rel_diff": a.eval_result.max_rel_diff,
                        "error": a.eval_result.error,
                    }
                    for a in self.synthesis.attempts
                ],
            }

        opt_dict: dict[str, object] | None = None
        if self.optimization is not None:
            opt_rounds: list[dict[str, object]] = []
            for r in self.optimization.rounds:
                kp = r.profile_result.profile if r.profile_result else None
                opt_rounds.append(
                    {
                        "round_idx": r.round_idx,
                        "hypothesis": r.hypothesis,
                        "before_ms": r.before_ms,
                        "after_ms": r.after_ms,
                        "accepted": r.accepted,
                        "eval_stage": r.eval_result.stage,
                        "eval_error": r.eval_result.error,
                        "kernel_count": kp.kernel_count if kp else None,
                        "bottleneck": kp.bottleneck if kp else None,
                        "efficiency_pct": kp.efficiency_pct if kp else None,
                        "diagnosis_summary": r.diagnosis.summary if r.diagnosis else "",
                        "avoid_patterns": (
                            list(r.reflexion.avoid_patterns) if r.reflexion else []
                        ),
                    }
                )
            opt_dict = {
                "initial_ms": self.optimization.initial_ms,
                "best_ms": self.optimization.best_ms,
                "speedup": self.optimization.speedup,
                "stop_reason": self.optimization.stop_reason,
                "rounds": opt_rounds,
            }

        return {
            "task_name": self.task_name,
            "task_path": str(self.task_path),
            "gpu": {
                "name": self.gpu_profile.name,
                "sm_arch": self.gpu_profile.sm_arch,
                "architecture": self.gpu_profile.architecture,
                "sm_count": self.gpu_profile.sm_count,
                "memory_gb": round(self.gpu_profile.memory_gb, 2),
                "l2_cache_mb": round(self.gpu_profile.l2_cache_mb, 2),
            },
            "baseline": {
                "eager_ms": self.baseline.eager_ms,
                "compile_ms": self.baseline.compile_ms,
                "error": self.baseline.error,
                "compile_error": self.baseline.compile_error,
            },
            "synthesis": synth_dict,
            "optimization": opt_dict,
            "summary": {
                "ok": self.ok,
                "completed": self.completed,
                "initial_triton_ms": self.initial_triton_ms,
                "best_ms": self.best_ms,
                "speedup_vs_eager": self.speedup_vs_eager,
                "speedup_vs_compile": self.speedup_vs_compile,
                "llm_usage": {
                    "prompt_tokens": self.llm_usage.prompt_tokens,
                    "completion_tokens": self.llm_usage.completion_tokens,
                    "total_tokens": self.llm_usage.total_tokens,
                },
            },
        }


def make_run_dir(task_name: str, root: Path = DEFAULT_RUNS_ROOT) -> Path:
    """Build a timestamped experiment directory `<root>/<task>_<timestamp>`."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / f"{task_name}_{ts}").resolve()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically replace `path` via a sibling temporary file."""
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_artifacts(run_dir: Path | None, result: AgentResult) -> None:
    if run_dir is None:
        return
    if result.ok:
        _atomic_write_text(run_dir / "best_kernel.py", result.best_code.rstrip() + "\n")
    _atomic_write_text(
        run_dir / "trace.json",
        json.dumps(result.to_trace_dict(), indent=2, ensure_ascii=False) + "\n",
    )


def _load_initial_kernel(
    *,
    task_file: Path,
    init_file: Path,
    cfg: AgentConfig,
    emit: Callable[[str], None],
) -> tuple[str, float | None]:
    """Read a user-provided Triton kernel and evaluate it when Phase 2 is skipped."""
    emit(f"[phase 1] skipped; loaded initial kernel from {init_file.name}")
    initial_code = init_file.read_text(encoding="utf-8")
    if cfg.optimization.max_rounds > 0:
        return (initial_code, None)

    emit("[phase 1] evaluating provided initial kernel...")
    ev = evaluate_kernel(
        task_path=task_file,
        kernel_code=initial_code,
        config=cfg.eval,
    )
    return (initial_code, ev.median_ms if ev.passed else None)


def run_agent(
    *,
    task_path: str | Path,
    llm: LlmClient,
    gpu_profile: GpuProfile | None = None,
    config: AgentConfig | None = None,
    init_kernel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    on_status: Callable[[str], None] | None = None,
    on_synth_attempt: Callable[[AttemptRecord], None] | None = None,
    on_opt_round: Callable[[OptRoundRecord], None] | None = None,
) -> AgentResult:
    """Execute the full nano-KernelAgent pipeline on a KernelBench task."""
    task_file = Path(task_path).resolve()
    if not task_file.is_file():
        raise FileNotFoundError(f"Task file not found: {task_file}")

    init_file: Path | None = None
    if init_kernel_path is not None:
        init_file = Path(init_kernel_path).resolve()
        if not init_file.is_file():
            raise FileNotFoundError(f"Initial kernel file not found: {init_file}")

    cfg = config or AgentConfig()
    profile = gpu_profile or probe_gpu_profile()

    run_dir: Path | None = None
    if output_dir is not None:
        run_dir = Path(output_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

    def emit(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

    # Stage 0: Reference baselines (PyTorch Eager + torch.compile)
    emit("[baseline] measuring PyTorch Eager and torch.compile...")
    baseline = benchmark_baselines(
        task_path=task_file,
        config=cfg.eval,
        timeout_s=cfg.baseline_timeout_s,
    )

    def checkpoint(
        synthesis: SynthesisResult | None = None,
        optimization: OptimizationResult | None = None,
        best_code: str = "",
        best_ms: float | None = None,
        *,
        completed: bool = False,
    ) -> AgentResult:
        """Build the current result and persist it so killed runs keep progress."""
        result = AgentResult(
            task_name=task_file.stem,
            task_path=task_file,
            gpu_profile=profile,
            baseline=baseline,
            synthesis=synthesis,
            optimization=optimization,
            best_code=best_code,
            best_ms=best_ms,
            llm_usage=llm.total_usage,
            output_dir=run_dir,
            completed=completed,
        )
        _write_artifacts(run_dir, result)
        return result

    if not baseline.ok:
        emit(f"[baseline] FAILED: {baseline.error}")
        return checkpoint(completed=True)

    compile_str = (
        f"{baseline.compile_ms:.3f} ms"
        if baseline.compile_ms is not None
        else "unavailable"
    )
    emit(f"[baseline] Eager={baseline.eager_ms:.3f} ms | torch.compile={compile_str}")
    checkpoint()

    # Stage 1: Phase 1 synthesis (or load user-provided initial kernel)
    synthesis: SynthesisResult | None = None
    if init_file is not None:
        initial_code, initial_ms = _load_initial_kernel(
            task_file=task_file,
            init_file=init_file,
            cfg=cfg,
            emit=emit,
        )
    else:
        emit("[phase 1] synthesizing initial Triton kernel...")
        synthesis = synthesize_kernel(
            task_path=task_file,
            llm=llm,
            gpu_profile=profile,
            config=cfg.synthesis,
            eval_config=cfg.eval,
            output_dir=run_dir / "synthesis" if run_dir is not None else None,
            on_attempt=on_synth_attempt,
        )
        if not synthesis.passed:
            return checkpoint(synthesis, completed=True)
        initial_code = synthesis.code
        initial_ms = synthesis.eval_result.median_ms
        checkpoint(synthesis, best_code=initial_code, best_ms=initial_ms)

    if cfg.optimization.max_rounds <= 0:
        return checkpoint(
            synthesis, best_code=initial_code, best_ms=initial_ms, completed=True
        )

    # Stage 2: Phase 2 NCU-guided Roofline optimization
    rounds: list[OptRoundRecord] = []

    def on_round(rec: OptRoundRecord) -> None:
        rounds.append(rec)
        best = next((r for r in reversed(rounds) if r.accepted), None)
        best_code = best.code if best else initial_code
        best_ms = best.after_ms if best else rounds[0].before_ms
        partial = OptimizationResult(
            initial_ms=rounds[0].before_ms,
            best_ms=best_ms,
            best_code=best_code,
            stop_reason="running",
            rounds=tuple(rounds),
        )
        checkpoint(synthesis, partial, best_code, best_ms)
        if on_opt_round is not None:
            on_opt_round(rec)

    emit(
        f"[phase 2] starting NCU-guided optimization "
        f"(max_rounds={cfg.optimization.max_rounds}, "
        f"patience={cfg.optimization.patience})..."
    )
    optimization = optimize_kernel(
        task_path=task_file,
        initial_code=initial_code,
        initial_ms=initial_ms,
        baseline_ms=baseline.eager_ms,
        llm=llm,
        gpu_profile=profile,
        config=cfg.optimization,
        eval_config=cfg.eval,
        output_dir=run_dir / "optimization" if run_dir is not None else None,
        on_round=on_round,
        on_status=on_status,
    )
    if optimization.ok:
        return checkpoint(
            synthesis,
            optimization,
            optimization.best_code,
            optimization.best_ms,
            completed=True,
        )
    if init_file is not None:
        return checkpoint(synthesis, optimization, completed=True)
    return checkpoint(synthesis, optimization, initial_code, initial_ms, completed=True)
