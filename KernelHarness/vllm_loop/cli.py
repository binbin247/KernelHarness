"""Unified CLI for the automated vLLM optimization closed loop."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from KernelHarness.gpu_specs import probe_gpu_profile
from KernelHarness.llm import LlmClient, LlmConfig
from KernelHarness.vllm_loop.e2e import VerifyConfig, load_target_spec
from KernelHarness.vllm_loop.loop import VllmLoopConfig, VllmLoopResult, run_vllm_loop

DEFAULT_RUNS_ROOT = Path("runs")


def _print_status(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def render_loop_summary(result: VllmLoopResult, console: Console | None = None) -> None:
    """Render a compact summary of attempted candidates and E2E impact."""
    out = console or Console()
    table = Table(title=f"KernelHarness vLLM Loop — {result.target_name}")
    for col, justify in (
        ("Candidate", "left"),
        ("Kind", "left"),
        ("Status", "left"),
        ("Op vs vLLM", "right"),
        ("E2E Delta", "right"),
    ):
        table.add_column(col, justify=justify)  # type: ignore[arg-type]

    for oc in result.outcomes:
        table.add_row(
            oc.candidate.candidate_id,
            oc.candidate.kind,
            oc.status,
            f"{oc.op_speedup_vs_vllm:.2f}x"
            if oc.op_speedup_vs_vllm is not None
            else "n/a",
            f"{oc.e2e_speedup_pct:+.2f}%" if oc.e2e_speedup_pct is not None else "n/a",
            style="green" if oc.status == "accepted" else None,
        )
    out.print()
    out.print(table)
    out.print(f"Accepted ops ({len(result.accepted_ops)}): {list(result.accepted_ops)}")
    out.print(f"Plugin dir: {result.plugin_dir}")
    out.print(f"Trace: {result.output_dir / 'vllm_trace.json'}")


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    cfg = VllmLoopConfig()
    p = argparse.ArgumentParser(
        prog="KernelHarness.vllm_loop",
        description="Automated vLLM discovery, Triton optimization, and E2E loop.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--target", type=Path, required=True, help="Offline vLLM target script"
    )
    p.add_argument("--vllm-python", type=Path, default=None, help="Target vLLM Python")
    p.add_argument("--top-k", type=int, default=cfg.top_k)
    p.add_argument("--min-share-pct", type=float, default=cfg.min_share_pct)
    p.add_argument("--min-op-speedup-pct", type=float, default=cfg.min_op_speedup_pct)
    p.add_argument(
        "--min-e2e-speedup-pct", type=float, default=cfg.verify.min_e2e_speedup_pct
    )
    p.add_argument("--max-opt-rounds", type=int, default=cfg.max_opt_rounds)
    p.add_argument("--prefill-repeats", type=int, default=cfg.prefill_repeats)
    p.add_argument("--decode-repeats", type=int, default=cfg.decode_repeats)
    p.add_argument("--discover-only", action="store_true")
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--out", type=Path, default=DEFAULT_RUNS_ROOT)
    p.add_argument(
        "--resume", type=Path, default=None, help="Resume an existing run dir"
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if callable(reconf := getattr(stream, "reconfigure", None)):
            reconf(encoding="utf-8", errors="replace")

    ns = _parse_args(argv)
    spec = load_target_spec(ns.target, ns.vllm_python)
    run_dir = (
        ns.resume.resolve()
        if ns.resume is not None
        else (
            ns.out / f"vllm_{spec.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        ).resolve()
    )
    res = run_vllm_loop(
        spec,
        llm=LlmClient(LlmConfig.from_env(reasoning_effort=ns.reasoning_effort)),
        output_dir=run_dir,
        gpu_profile=probe_gpu_profile(),
        config=VllmLoopConfig(
            top_k=ns.top_k,
            min_share_pct=ns.min_share_pct,
            min_op_speedup_pct=ns.min_op_speedup_pct,
            max_opt_rounds=ns.max_opt_rounds,
            prefill_repeats=ns.prefill_repeats,
            decode_repeats=ns.decode_repeats,
            discover_only=ns.discover_only,
            verify=VerifyConfig(min_e2e_speedup_pct=ns.min_e2e_speedup_pct),
        ),
        on_status=_print_status,
    )
    render_loop_summary(res)
    return 0 if (res.baseline_e2e and res.baseline_e2e.ok) else 1
