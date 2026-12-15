"""Unified CLI entrypoint for KernelHarness."""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import traceback
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.table import Table

from KernelHarness.agent import AgentConfig, AgentResult, run_agent
from KernelHarness.evaluation import EvalConfig
from KernelHarness.gpu_specs import probe_gpu_profile
from KernelHarness.llm import LlmClient, LlmConfig
from KernelHarness.optimizer import OptimizationConfig, OptRoundRecord
from KernelHarness.synthesizer import AttemptRecord, SynthesisConfig

DEFAULT_RUNS_ROOT = Path("runs")
_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))"
)


class _TeeStream:
    """Mirror writes to the original stream and a UTF-8 log file without ANSI codes."""

    def __init__(self, console: TextIO, log_file: TextIO) -> None:
        self._console = console
        self._log = log_file

    def write(self, data: str) -> int:
        n = self._console.write(data)
        if data:
            self._log.write(_ANSI_ESCAPE_RE.sub("", data))
            self._log.flush()
        return n

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._console.flush()
        self._log.flush()

    def __getattr__(self, name: str) -> object:
        return getattr(self._console, name)


@contextlib.contextmanager
def _capture_run_log(run_dir: Path | None) -> Iterator[None]:
    """Tee stdout and stderr to `<run_dir>/run.log` while `run_dir` is enabled."""
    if run_dir is None:
        yield
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    with (
        (run_dir / "run.log").open("w", encoding="utf-8") as log_file,
        contextlib.redirect_stdout(_TeeStream(sys.stdout, log_file)),  # type: ignore[type-var]
        contextlib.redirect_stderr(_TeeStream(sys.stderr, log_file)),  # type: ignore[type-var]
    ):
        try:
            yield
        except BaseException as exc:
            if not isinstance(exc, SystemExit):
                log_file.write(traceback.format_exc())
                log_file.flush()
            raise


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _make_run_dir(task_name: str, root: Path = DEFAULT_RUNS_ROOT) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return (root / f"{task_name}_{ts}").resolve()


def _print_status(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def _print_attempt(rec: AttemptRecord) -> None:
    res = rec.eval_result
    kind = "synthesis" if rec.attempt == 0 else f"repair {rec.attempt}"
    if res.passed:
        ms_s = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
        _print_status(f"[phase 1] [{kind}] PASSED | median={ms_s}")
    else:
        _print_status(f"[phase 1] [{kind}] FAILED {res.summary()}")


def _print_round(rec: OptRoundRecord) -> None:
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
        _print_status(
            f"[round {rec.round_idx}] FAILED {rec.eval_result.summary()}{hyp}"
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

    table = Table(title=f"KernelHarness Summary — {result.task_name}")
    table.add_column("Implementation", style="bold")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("vs Eager", justify="right")
    table.add_column("vs torch.compile", justify="right")

    def add_row(label: str, ms: float | None, style: str | None = None) -> None:
        table.add_row(
            label,
            f"{ms:.3f}" if ms is not None else "n/a",
            _fmt_speedup(eager_ms, ms),
            _fmt_speedup(compile_ms, ms),
            style=style,
        )

    if eager_ms is not None:
        add_row("PyTorch Eager", eager_ms)
    add_row("torch.compile", compile_ms)
    if result.baseline.custom_ms is not None:
        add_row(
            result.baseline.custom_label or "Custom Baseline",
            result.baseline.custom_ms,
        )
    if result.initial_triton_ms is not None:
        label = (
            "Triton (Phase 1)" if result.synthesis is not None else "Triton (Initial)"
        )
        add_row(label, result.initial_triton_ms)
    if result.optimization is not None and result.optimization.ok:
        add_row("Triton (Phase 2 Best)", result.optimization.best_ms, style="green")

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
    synth_cfg, opt_cfg, eval_cfg = SynthesisConfig(), OptimizationConfig(), EvalConfig()
    parser = argparse.ArgumentParser(
        prog="KernelHarness",
        description="End-to-end pure-Triton kernel synthesis and NCU optimization.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add = parser.add_argument
    add("--task", type=Path, required=True, help="Path to KernelBench task file")
    add(
        "--init-kernel",
        type=Path,
        default=None,
        help="Existing ModelNew (skip Phase 1)",
    )
    add(
        "--max-repairs",
        type=int,
        default=synth_cfg.max_repair_rounds,
        help="Phase 1 max repairs",
    )
    add(
        "--max-rounds",
        type=int,
        default=opt_cfg.max_rounds,
        help="Phase 2 max rounds (0 skips)",
    )
    add(
        "--patience", type=int, default=opt_cfg.patience, help="Phase 2 patience rounds"
    )
    add(
        "--min-improvement-pct",
        type=float,
        default=opt_cfg.min_improvement_pct,
        help="Minimum speedup pct to accept a Phase 2 candidate",
    )
    add("--warmup", type=int, default=eval_cfg.warmup, help="Benchmark warmup runs")
    add("--repeat", type=int, default=eval_cfg.repeat, help="Benchmark timed runs")
    add(
        "--atol",
        type=float,
        default=eval_cfg.atol,
        help="Absolute tolerance (dtype default)",
    )
    add(
        "--rtol",
        type=float,
        default=eval_cfg.rtol,
        help="Relative tolerance (dtype default)",
    )
    add(
        "--out",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help="Root dir for timestamped run archives",
    )
    add(
        "--run-dir", type=Path, default=None, help="Exact archive dir (overrides --out)"
    )
    add("--no-save", action="store_true", help="Disable writing run artifacts")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    _configure_utf8_stdio()
    ns = _parse_args(argv)
    if not ns.task.is_file():
        print(f"Task file not found: {ns.task}", file=sys.stderr)
        return 1
    if ns.init_kernel is not None and not ns.init_kernel.is_file():
        print(f"Initial kernel file not found: {ns.init_kernel}", file=sys.stderr)
        return 1

    if ns.no_save:
        run_dir: Path | None = None
    elif ns.run_dir is not None:
        run_dir = ns.run_dir.resolve()
    else:
        run_dir = _make_run_dir(ns.task.stem, ns.out)

    with _capture_run_log(run_dir):
        llm = LlmClient(LlmConfig.from_env())
        gpu = probe_gpu_profile()
        _print_status(
            f"Task: {ns.task.name} | GPU: {gpu.name} ({gpu.sm_arch}) "
            f"| Model: {llm.config.model}"
        )

        cfg = AgentConfig(
            synthesis=SynthesisConfig(max_repair_rounds=ns.max_repairs),
            optimization=OptimizationConfig(
                max_rounds=ns.max_rounds,
                patience=ns.patience,
                min_improvement_pct=ns.min_improvement_pct,
            ),
            eval=EvalConfig(
                warmup=ns.warmup,
                repeat=ns.repeat,
                atol=ns.atol,
                rtol=ns.rtol,
            ),
        )

        result = run_agent(
            task_path=ns.task,
            llm=llm,
            gpu_profile=gpu,
            config=cfg,
            init_kernel_path=ns.init_kernel,
            output_dir=run_dir,
            on_status=_print_status,
            on_synth_attempt=_print_attempt,
            on_opt_round=_print_round,
        )
        render_summary(result)
        return 0 if result.ok else 1
