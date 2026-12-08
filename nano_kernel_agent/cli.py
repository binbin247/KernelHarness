"""Unified CLI entrypoint for nano-KernelAgent."""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import threading
import traceback
from collections.abc import Iterable, Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.table import Table

from nano_kernel_agent.agent import (
    DEFAULT_RUNS_ROOT,
    AgentConfig,
    AgentResult,
    make_run_dir,
    run_agent,
)
from nano_kernel_agent.evaluation import EvalConfig
from nano_kernel_agent.gpu_specs import probe_gpu_profile
from nano_kernel_agent.llm import LlmClient, LlmConfig
from nano_kernel_agent.optimizer import OptimizationConfig, OptRoundRecord
from nano_kernel_agent.synthesizer import AttemptRecord, SynthesisConfig

_ANSI_ESCAPE_RE = re.compile(
    r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))"
)


class _TeeStream:
    """Mirror writes to the original stream and a UTF-8 log file without ANSI codes."""

    def __init__(
        self,
        console: TextIO,
        log_file: TextIO,
        lock: threading.Lock,
    ) -> None:
        self._console = console
        self._log = log_file
        self._lock = lock

    def write(self, data: str) -> int:
        n = self._console.write(data)
        if data:
            clean = _ANSI_ESCAPE_RE.sub("", data)
            with self._lock:
                self._log.write(clean)
                self._log.flush()
        return n

    def writelines(self, lines: Iterable[str]) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._console.flush()
        with self._lock:
            self._log.flush()

    def isatty(self) -> bool:
        return self._console.isatty()

    def fileno(self) -> int:
        return self._console.fileno()

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return getattr(self._console, "encoding", None) or "utf-8"

    @property
    def errors(self) -> str | None:
        return getattr(self._console, "errors", None)

    @property
    def closed(self) -> bool:
        return self._console.closed


@contextlib.contextmanager
def _capture_run_log(run_dir: Path | None) -> Iterator[None]:
    """Tee stdout and stderr to `<run_dir>/run.log` while `run_dir` is enabled."""
    if run_dir is None:
        yield
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    lock = threading.Lock()
    with log_path.open("w", encoding="utf-8") as log_file:
        tee_out = _TeeStream(sys.stdout, log_file, lock)
        tee_err = _TeeStream(sys.stderr, log_file, lock)
        with (
            contextlib.redirect_stdout(tee_out),  # type: ignore[type-var]
            contextlib.redirect_stderr(tee_err),  # type: ignore[type-var]
        ):
            try:
                yield
            except BaseException as exc:
                if not isinstance(exc, SystemExit):
                    with lock:
                        log_file.write(traceback.format_exc())
                        log_file.flush()
                raise


def configure_utf8_stdio() -> None:
    """Configure stdout/stderr to UTF-8 so Unicode output works on ASCII locales."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _short_error(stage: str, error: str, max_chars: int = 180) -> str:
    lines = [ln.strip() for ln in error.splitlines() if ln.strip()]
    tail = lines[-1] if lines else "unknown error"
    return f"[{stage}] {tail[:max_chars]}"


def format_attempt(rec: AttemptRecord) -> str:
    """Format one synthesis/repair attempt into a concise one-line status string."""
    res = rec.eval_result
    kind = "synthesis" if rec.attempt == 0 else f"repair {rec.attempt}"
    if res.passed:
        ms_s = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
        return f"[{kind}] PASSED | median={ms_s}"
    return f"[{kind}] FAILED {_short_error(res.stage, res.error)}"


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
    err = _short_error(rec.eval_result.stage, rec.eval_result.error)
    return f"[round {rec.round_idx}] FAILED {err}{hyp}"


def _print_status(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _print_synth_attempt(rec: AttemptRecord) -> None:
    _print_status(f"[phase 1] {format_attempt(rec)}")


def _print_opt_round(rec: OptRoundRecord) -> None:
    _print_status(format_round(rec))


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
        "--atol",
        type=float,
        default=None,
        help="Correctness absolute tolerance (default: dtype-based)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Correctness relative tolerance (default: dtype-based)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RUNS_ROOT,
        help="Root directory for `<task>_<timestamp>/` run archives (default: runs/)",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Exact archive directory for this run (overrides --out timestamp subdir)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable writing artifacts (run.log, trace.json, kernels, NCU CSVs)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit code."""
    configure_utf8_stdio()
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
        run_dir = make_run_dir(ns.task.stem, ns.out)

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
            on_synth_attempt=_print_synth_attempt,
            on_opt_round=_print_opt_round,
        )
        render_summary(result)
        return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
