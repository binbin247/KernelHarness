"""Unified CLI entrypoint for nano-KernelAgent."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from nano_kernel_agent.agent import (
    DEFAULT_RUNS_ROOT,
    AgentConfig,
    AgentResult,
    make_run_dir,
    run_agent,
)
from nano_kernel_agent.gpu_specs import probe_gpu_profile
from nano_kernel_agent.llm import LlmClient, LlmConfig
from nano_kernel_agent.optimizer import OptimizationConfig, OptRoundRecord
from nano_kernel_agent.synthesizer import AttemptRecord, SynthesisConfig


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _print_status(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _print_synth_attempt(rec: AttemptRecord) -> None:
    res = rec.eval_result
    kind = "synthesis" if rec.attempt == 0 else f"repair {rec.attempt}"
    if res.passed:
        ms_s = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
        _print_status(f"[phase 1 | {kind}] PASSED | median={ms_s}")
    else:
        lines = [ln.strip() for ln in res.error.splitlines() if ln.strip()]
        tail = lines[-1][:180] if lines else "unknown error"
        _print_status(f"[phase 1 | {kind}] FAILED [{res.stage}]: {tail}")


def _print_opt_round(rec: OptRoundRecord) -> None:
    hyp = f" | {rec.hypothesis}" if rec.hypothesis else ""
    if rec.accepted and rec.after_ms is not None:
        gain = (rec.before_ms - rec.after_ms) / rec.before_ms * 100.0
        _print_status(
            f"[round {rec.round_idx}] ACCEPTED "
            f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms (+{gain:.1f}%){hyp}"
        )
    elif rec.eval_result.passed and rec.after_ms is not None:
        _print_status(
            f"[round {rec.round_idx}] REJECTED "
            f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms{hyp}"
        )
    else:
        lines = [ln.strip() for ln in rec.eval_result.error.splitlines() if ln.strip()]
        tail = lines[-1][:180] if lines else "unknown error"
        _print_status(
            f"[round {rec.round_idx}] FAILED [{rec.eval_result.stage}] {tail}{hyp}"
        )


def _fmt_speedup(ref_ms: float | None, target_ms: float | None) -> str:
    if ref_ms and target_ms and target_ms > 0:
        return f"{ref_ms / target_ms:.2f}x"
    return "n/a"


def render_summary(result: AgentResult, console: Console | None = None) -> None:
    """Render a compact benchmark & speedup summary table to the terminal."""
    out = console or Console()
    eager_ms = result.baseline.eager_ms
    compile_ms = result.baseline.compile_ms

    table = Table(title=f"nano-KernelAgent Summary — {result.task_name}")
    table.add_column("Implementation", style="bold")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("vs Eager", justify="right")
    table.add_column("vs torch.compile", justify="right")

    if eager_ms is not None:
        table.add_row(
            "PyTorch Eager",
            f"{eager_ms:.3f}",
            "1.00x",
            _fmt_speedup(compile_ms, eager_ms),
        )
    table.add_row(
        "torch.compile",
        f"{compile_ms:.3f}" if compile_ms is not None else "n/a",
        _fmt_speedup(eager_ms, compile_ms),
        "1.00x" if compile_ms is not None else "n/a",
    )

    init_ms = result.initial_triton_ms
    if init_ms is not None:
        init_label = (
            "Triton (Phase 1)" if result.synthesis is not None else "Triton (Initial)"
        )
        table.add_row(
            init_label,
            f"{init_ms:.3f}",
            _fmt_speedup(eager_ms, init_ms),
            _fmt_speedup(compile_ms, init_ms),
        )

    if result.optimization is not None and result.optimization.ok:
        opt_ms = result.optimization.best_ms
        table.add_row(
            "Triton (Phase 2 Best)",
            f"{opt_ms:.3f}" if opt_ms is not None else "n/a",
            _fmt_speedup(eager_ms, opt_ms),
            _fmt_speedup(compile_ms, opt_ms),
            style="green",
        )

    out.print()
    out.print(table)
    stop_info = (
        f" | stop={result.optimization.stop_reason}"
        if result.optimization is not None
        else ""
    )
    out.print(
        f"GPU: {result.gpu_profile.name} ({result.gpu_profile.sm_arch}){stop_info}"
    )
    out.print(f"LLM usage: {result.llm_usage}")
    if result.output_dir is not None:
        out.print(f"Artifacts: {result.output_dir}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="nano-kernel-agent",
        description="End-to-end pure-Triton kernel synthesis and NCU optimization.",
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--init-kernel",
        type=Path,
        default=None,
        help="Optional existing Triton ModelNew file (skips Phase 1 synthesis)",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=5,
        help="Phase 1 maximum repair rounds (default: 5)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=5,
        help="Phase 2 maximum optimization rounds; 0 skips Phase 2 (default: 5)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Phase 2 patience rounds without improvement (default: 3)",
    )
    parser.add_argument(
        "--min-improvement-pct",
        type=float,
        default=1.0,
        help="Minimum speedup percentage to accept a Phase 2 candidate (default: 1.0)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Benchmark warmup runs")
    parser.add_argument("--repeat", type=int, default=50, help="Benchmark timed runs")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help="Root directory for `<task>_<timestamp>/` run archives (default: runs/)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable writing artifacts (trace.json, kernels, NCU CSVs) to disk",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    _configure_utf8_stdio()
    ns = _parse_args(argv)

    llm = LlmClient(LlmConfig.from_env())
    gpu = probe_gpu_profile()
    _print_status(f"GPU: {gpu.name} ({gpu.sm_arch}) | Model: {llm.config.model}")

    cfg = AgentConfig(
        synthesis=SynthesisConfig(
            max_repair_rounds=ns.max_repairs,
            eval_warmup=ns.warmup,
            eval_repeat=ns.repeat,
        ),
        optimization=OptimizationConfig(
            max_rounds=ns.max_rounds,
            patience=ns.patience,
            min_improvement_pct=ns.min_improvement_pct,
            eval_warmup=ns.warmup,
            eval_repeat=ns.repeat,
        ),
        baseline_warmup=ns.warmup,
        baseline_repeat=ns.repeat,
    )
    run_dir = None if ns.no_save else make_run_dir(ns.task.stem, ns.out)

    result = run_agent(
        task_path=ns.task,
        llm=llm,
        gpu_profile=gpu,
        config=cfg,
        init_kernel_path=ns.init_kernel,
        output_dir=run_dir,
        on_status=_print_status,
        on_synth_attempt=_print_synth_attempt,
        on_opt_round=_print_opt_round,
    )
    render_summary(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
