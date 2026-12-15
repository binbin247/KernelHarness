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
from KernelHarness.vllm_loop.loop import VllmLoopConfig, VllmLoopResult, run_vllm_loop
from KernelHarness.vllm_loop.target import load_target_spec
from KernelHarness.vllm_loop.verifier import VerifyConfig

DEFAULT_RUNS_ROOT = Path("runs")


def _print_status(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def render_loop_summary(result: VllmLoopResult, console: Console | None = None) -> None:
    """Render a compact summary of attempted candidates and E2E impact."""
    out = console or Console()
    table = Table(title=f"KernelHarness vLLM Loop — {result.target_name}")
    table.add_column("Candidate", style="bold")
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Op vs vLLM", justify="right")
    table.add_column("E2E Delta", justify="right")

    for oc in result.outcomes:
        op_s = (
            f"{oc.op_speedup_vs_vllm:.2f}x"
            if oc.op_speedup_vs_vllm is not None
            else "n/a"
        )
        e2e_s = (
            f"{oc.e2e_speedup_pct:+.2f}%" if oc.e2e_speedup_pct is not None else "n/a"
        )
        style = "green" if oc.status == "accepted" else None
        table.add_row(
            oc.candidate.candidate_id,
            oc.candidate.kind,
            oc.status,
            op_s,
            e2e_s,
            style=style,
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
    p.add_argument(
        "--vllm-python", type=Path, default=None, help="Target vLLM venv Python"
    )
    p.add_argument("--top-k", type=int, default=cfg.top_k)
    p.add_argument("--min-share-pct", type=float, default=cfg.min_share_pct)
    p.add_argument("--min-op-speedup-pct", type=float, default=cfg.min_op_speedup_pct)
    p.add_argument(
        "--min-e2e-speedup-pct",
        type=float,
        default=cfg.verify.min_e2e_speedup_pct,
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
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            reconf(encoding="utf-8", errors="replace")

    ns = _parse_args(argv)
    spec = load_target_spec(ns.target, ns.vllm_python)
    if ns.resume is not None:
        run_dir = ns.resume.resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = (ns.out / f"vllm_{spec.name}_{ts}").resolve()

    llm = LlmClient(LlmConfig.from_env(reasoning_effort=ns.reasoning_effort))
    gpu = probe_gpu_profile()
    cfg = VllmLoopConfig(
        top_k=ns.top_k,
        min_share_pct=ns.min_share_pct,
        min_op_speedup_pct=ns.min_op_speedup_pct,
        max_opt_rounds=ns.max_opt_rounds,
        prefill_repeats=ns.prefill_repeats,
        decode_repeats=ns.decode_repeats,
        discover_only=ns.discover_only,
        verify=VerifyConfig(min_e2e_speedup_pct=ns.min_e2e_speedup_pct),
    )
    res = run_vllm_loop(
        spec,
        llm=llm,
        output_dir=run_dir,
        gpu_profile=gpu,
        config=cfg,
        on_status=_print_status,
    )
    render_loop_summary(res)
    return 0 if (res.baseline_e2e and res.baseline_e2e.ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
