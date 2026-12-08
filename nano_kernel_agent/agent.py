"""End-to-end nano-KernelAgent orchestrator (Baseline -> Phase 1 -> Phase 2)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nano_kernel_agent.evaluation import (
    BaselineResult,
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
    baseline_seed: int = 0
    baseline_warmup: int = 10
    baseline_repeat: int = 50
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


def _write_artifacts(run_dir: Path | None, result: AgentResult) -> None:
    if run_dir is None:
        return
    if result.ok:
        (run_dir / "best_kernel.py").write_text(
            result.best_code.rstrip() + "\n", encoding="utf-8"
        )
    (run_dir / "trace.json").write_text(
        json.dumps(result.to_trace_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _prepare_initial_kernel(
    *,
    task_file: Path,
    init_file: Path | None,
    llm: LlmClient,
    profile: GpuProfile,
    cfg: AgentConfig,
    run_dir: Path | None,
    emit: Callable[[str], None],
    on_synth_attempt: Callable[[AttemptRecord], None] | None,
) -> tuple[SynthesisResult | None, str, float | None]:
    """Load an existing initial kernel or run Phase 1 synthesis.

    Returns `(synthesis_result, initial_code, initial_ms)`.
    """
    if init_file is not None:
        emit(f"[phase 1] skipped; loaded initial kernel from {init_file.name}")
        initial_code = init_file.read_text(encoding="utf-8")
        initial_ms: float | None = None
        if cfg.optimization.max_rounds == 0:
            emit("[phase 1] evaluating provided initial kernel...")
            ev = evaluate_kernel(
                task_path=task_file,
                kernel_code=initial_code,
                seeds=cfg.synthesis.eval_seeds,
                atol=cfg.synthesis.atol,
                rtol=cfg.synthesis.rtol,
                warmup=cfg.synthesis.eval_warmup,
                repeat=cfg.synthesis.eval_repeat,
                timeout_s=cfg.synthesis.eval_timeout_s,
            )
            initial_ms = ev.median_ms if ev.passed else None
        return (None, initial_code, initial_ms)

    emit("[phase 1] synthesizing initial Triton kernel...")
    synthesis = synthesize_kernel(
        task_path=task_file,
        llm=llm,
        gpu_profile=profile,
        config=cfg.synthesis,
        output_dir=run_dir / "synthesis" if run_dir is not None else None,
        on_attempt=on_synth_attempt,
    )
    if not synthesis.passed:
        return (synthesis, "", None)
    return (synthesis, synthesis.code, synthesis.eval_result.median_ms)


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
        seed=cfg.baseline_seed,
        warmup=cfg.baseline_warmup,
        repeat=cfg.baseline_repeat,
        timeout_s=cfg.baseline_timeout_s,
    )
    if not baseline.ok:
        emit(f"[baseline] FAILED: {baseline.error}")
        result = AgentResult(
            task_name=task_file.stem,
            task_path=task_file,
            gpu_profile=profile,
            baseline=baseline,
            synthesis=None,
            optimization=None,
            best_code="",
            best_ms=None,
            llm_usage=llm.total_usage,
            output_dir=run_dir,
        )
        _write_artifacts(run_dir, result)
        return result

    compile_str = (
        f"{baseline.compile_ms:.3f} ms"
        if baseline.compile_ms is not None
        else "unavailable"
    )
    emit(f"[baseline] Eager={baseline.eager_ms:.3f} ms | torch.compile={compile_str}")

    # Stage 1: Phase 1 synthesis (or load user-provided initial kernel)
    synthesis, initial_code, initial_ms = _prepare_initial_kernel(
        task_file=task_file,
        init_file=init_file,
        llm=llm,
        profile=profile,
        cfg=cfg,
        run_dir=run_dir,
        emit=emit,
        on_synth_attempt=on_synth_attempt,
    )
    if synthesis is not None and not synthesis.passed:
        result = AgentResult(
            task_name=task_file.stem,
            task_path=task_file,
            gpu_profile=profile,
            baseline=baseline,
            synthesis=synthesis,
            optimization=None,
            best_code="",
            best_ms=None,
            llm_usage=llm.total_usage,
            output_dir=run_dir,
        )
        _write_artifacts(run_dir, result)
        return result

    # Stage 2: Phase 2 NCU-guided Roofline optimization
    optimization: OptimizationResult | None = None
    best_code = initial_code
    best_ms = initial_ms

    if cfg.optimization.max_rounds > 0:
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
            output_dir=run_dir / "optimization" if run_dir is not None else None,
            on_round=on_opt_round,
            on_status=on_status,
        )
        if optimization.ok:
            best_code = optimization.best_code
            best_ms = optimization.best_ms
        elif init_file is not None:
            best_code = ""
            best_ms = None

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
    )
    _write_artifacts(run_dir, result)
    return result
