"""Batch runner for evaluating nano-KernelAgent across KernelBench Level 1 & 2.

Usage examples:
    # Preview selected tasks and GPU assignment without running:
    .venv/bin/python scripts/run_kernelbench.py --level 1 --ids 1-10 --dry-run

    # Run Level 1 tasks 1-10 across GPUs 6 and 7 (resumable by trace.json):
    .venv/bin/python scripts/run_kernelbench.py \\
        --level 1 --ids 1-10 --gpus 6,7 --out runs/kb_l1

    # Run all Level 1 & Level 2 tasks:
    .venv/bin/python scripts/run_kernelbench.py \\
        --level all --gpus 6,7 --out runs/kb_all
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nano_kernel_agent.agent import AgentConfig, run_agent  # noqa: E402
from nano_kernel_agent.gpu_specs import probe_gpu_profile  # noqa: E402
from nano_kernel_agent.llm import LlmClient, LlmConfig  # noqa: E402
from nano_kernel_agent.optimizer import OptimizationConfig, OptRoundRecord  # noqa: E402
from nano_kernel_agent.synthesizer import AttemptRecord, SynthesisConfig  # noqa: E402

DEFAULT_BENCHMARK_DIR = Path("benchmark") / "KernelBench"
DEFAULT_OUT_DIR = Path("runs") / "kernelbench"
_TASK_ID_RE = re.compile(r"^(\d+)_")
_STOP = threading.Event()
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROCS: set[subprocess.Popen[bytes]] = set()

_CSV_FIELDS = (
    "level",
    "task_id",
    "task_name",
    "status",
    "eager_ms",
    "compile_ms",
    "initial_triton_ms",
    "best_ms",
    "speedup_vs_eager",
    "speedup_vs_compile",
    "synth_attempts",
    "opt_rounds",
    "stop_reason",
    "total_tokens",
    "wall_s",
    "error",
)


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """One KernelBench problem entry."""

    level: str
    task_id: int
    path: Path

    @property
    def name(self) -> str:
        return self.path.stem


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _kill_tree(pid: int) -> None:
    """SIGKILL `pid` and all descendants, including workers in their own sessions."""
    children: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            ppid = int(stat.read_text().rsplit(")", 1)[1].split()[1])
            children.setdefault(ppid, []).append(int(stat.parent.name))
    stack = [pid]
    while stack:
        cur = stack.pop()
        stack.extend(children.get(cur, ()))
        with contextlib.suppress(ProcessLookupError):
            os.kill(cur, signal.SIGKILL)


def _stop_and_kill_active() -> None:
    with _ACTIVE_LOCK:
        _STOP.set()
        procs = list(_ACTIVE_PROCS)
    for proc in procs:
        _kill_tree(proc.pid)


def _raise_interrupt(_signum: int, _frame: object) -> None:
    raise KeyboardInterrupt


def parse_id_filter(spec: str | None) -> set[int] | None:
    """Parse `--ids` like `'1,3,10-15'` into a set of integer task IDs."""
    if not spec or not spec.strip():
        return None
    ids: set[int] = set()
    for token in spec.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"Invalid ID range: {part!r}")
            ids.update(range(lo, hi + 1))
        else:
            ids.add(int(part))
    return ids


def discover_tasks(
    benchmark_dir: Path,
    *,
    level: str,
    id_filter: set[int] | None = None,
    limit: int | None = None,
) -> list[TaskSpec]:
    """Collect KernelBench tasks sorted numerically by `(level, task_id)`."""
    levels = ("level1", "level2") if level == "all" else (f"level{level}",)
    tasks: list[TaskSpec] = []
    for lvl in levels:
        lvl_dir = (benchmark_dir / lvl).resolve()
        if not lvl_dir.is_dir():
            raise FileNotFoundError(f"Benchmark level directory not found: {lvl_dir}")
        entries: list[TaskSpec] = []
        for path in lvl_dir.glob("*.py"):
            match = _TASK_ID_RE.match(path.name)
            task_id = int(match.group(1)) if match else 10**9
            if id_filter is not None and task_id not in id_filter:
                continue
            entries.append(TaskSpec(level=lvl, task_id=task_id, path=path))
        entries.sort(key=lambda t: (t.task_id, t.path.name))
        tasks.extend(entries)
    return tasks[:limit] if limit is not None else tasks


def resolve_gpus(explicit: str | None) -> list[str]:
    """Resolve target GPU IDs from `--gpus`, `CUDA_VISIBLE_DEVICES`, or safe default."""
    raw = explicit if explicit is not None else os.getenv("CUDA_VISIBLE_DEVICES", "")
    gpus = [g.strip() for g in raw.split(",") if g.strip()]
    return gpus or ["7"]


def _row_from_trace(
    task: TaskSpec,
    trace_path: Path,
    *,
    wall_s: float | None = None,
    fallback_status: str = "failed",
    fallback_error: str = "",
) -> dict[str, object]:
    """Extract a flat summary row from `<task_dir>/trace.json`."""
    row: dict[str, object] = {
        "level": task.level,
        "task_id": task.task_id,
        "task_name": task.name,
        "status": fallback_status,
        "eager_ms": None,
        "compile_ms": None,
        "initial_triton_ms": None,
        "best_ms": None,
        "speedup_vs_eager": None,
        "speedup_vs_compile": None,
        "synth_attempts": 0,
        "opt_rounds": 0,
        "stop_reason": "",
        "total_tokens": 0,
        "wall_s": round(wall_s, 1) if wall_s is not None else None,
        "error": fallback_error,
    }
    if not trace_path.is_file():
        return row

    try:
        data = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        row["error"] = f"Corrupt trace.json: {exc}"
        return row

    base = data.get("baseline") or {}
    synth = data.get("synthesis") or {}
    opt = data.get("optimization") or {}
    summary = data.get("summary") or {}
    usage = summary.get("llm_usage") or {}

    ok = bool(summary.get("ok"))
    attempts = synth.get("attempts") or []
    opt_rounds = opt.get("rounds") or []

    err = ""
    if not ok:
        if base.get("error"):
            err = f"baseline: {str(base['error']).splitlines()[-1][:160]}"
        elif attempts:
            last_a = attempts[-1]
            err = (
                f"synth[{last_a.get('stage')}]: {str(last_a.get('error') or '')[:160]}"
            )
        elif opt.get("stop_reason"):
            err = f"opt: {opt['stop_reason']}"
        else:
            err = fallback_error

    row.update(
        {
            "status": "ok" if ok else fallback_status,
            "eager_ms": base.get("eager_ms"),
            "compile_ms": base.get("compile_ms"),
            "initial_triton_ms": summary.get("initial_triton_ms"),
            "best_ms": summary.get("best_ms"),
            "speedup_vs_eager": summary.get("speedup_vs_eager"),
            "speedup_vs_compile": summary.get("speedup_vs_compile"),
            "synth_attempts": len(attempts),
            "opt_rounds": len(opt_rounds),
            "stop_reason": opt.get("stop_reason") or "",
            "total_tokens": usage.get("total_tokens", 0),
            "error": err,
        }
    )
    return row


def _geomean(values: Sequence[float]) -> float | None:
    positive = [v for v in values if v > 0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def compute_aggregate(rows: Sequence[dict[str, object]]) -> dict[str, object]:
    """Compute KernelBench-style fast_0, fast_1, and geometric mean speedup."""
    total = len(rows)
    passed_rows = [r for r in rows if r.get("status") == "ok"]
    eager_speedups = [
        float(r["speedup_vs_eager"])
        for r in passed_rows
        if isinstance(r.get("speedup_vs_eager"), (int, float))
    ]
    compile_rows = [r for r in rows if isinstance(r.get("compile_ms"), (int, float))]
    compile_speedups = [
        float(r["speedup_vs_compile"])
        for r in passed_rows
        if isinstance(r.get("speedup_vs_compile"), (int, float))
    ]
    fast_1_eager = sum(1 for s in eager_speedups if s > 1.0)
    fast_1_compile = sum(1 for s in compile_speedups if s > 1.0)
    total_tokens = sum(
        int(r["total_tokens"]) for r in rows if isinstance(r.get("total_tokens"), int)
    )
    return {
        "total_tasks": total,
        "passed": len(passed_rows),
        "fast_0": (len(passed_rows) / total) if total else 0.0,
        "fast_1_eager": (fast_1_eager / total) if total else 0.0,
        "fast_1_compile": (
            (fast_1_compile / len(compile_rows)) if compile_rows else None
        ),
        "geomean_speedup_vs_eager": _geomean(eager_speedups),
        "geomean_speedup_vs_compile": _geomean(compile_speedups),
        "total_tokens": total_tokens,
    }


def write_summary(
    out_dir: Path, rows: Sequence[dict[str, object]]
) -> dict[str, object]:
    """Persist sorted `summary.csv` and `summary.json` under `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        rows,
        key=lambda r: (str(r["level"]), int(str(r["task_id"])), str(r["task_name"])),
    )
    csv_path = out_dir / "summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(ordered)

    aggregate = compute_aggregate(ordered)
    payload = {"aggregate": aggregate, "tasks": ordered}
    (out_dir / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return aggregate


def _print_aggregate_table(aggregate: dict[str, object], out_dir: Path) -> None:
    console = Console()
    table = Table(title="KernelBench Batch Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    total = aggregate["total_tasks"]
    passed = aggregate["passed"]
    fast_0 = float(str(aggregate["fast_0"])) * 100.0
    fast_1_e = float(str(aggregate["fast_1_eager"])) * 100.0
    fast_1_c = aggregate["fast_1_compile"]
    gm_e = aggregate["geomean_speedup_vs_eager"]
    gm_c = aggregate["geomean_speedup_vs_compile"]

    table.add_row("Tasks Passed (fast_0)", f"{passed}/{total} ({fast_0:.1f}%)")
    table.add_row("Faster than Eager (fast_1)", f"{fast_1_e:.1f}%")
    table.add_row(
        "Faster than torch.compile",
        f"{float(str(fast_1_c)) * 100.0:.1f}%" if fast_1_c is not None else "n/a",
    )
    table.add_row(
        "Geomean Speedup vs Eager",
        f"{float(str(gm_e)):.2f}x" if gm_e is not None else "n/a",
    )
    table.add_row(
        "Geomean Speedup vs compile",
        f"{float(str(gm_c)):.2f}x" if gm_c is not None else "n/a",
    )
    table.add_row("Total LLM Tokens", f"{int(str(aggregate['total_tokens'])):,}")

    console.print()
    console.print(table)
    console.print(f"Summary saved: {out_dir / 'summary.csv'}")


def _run_single_worker(ns: argparse.Namespace) -> int:
    """Subprocess entrypoint: run `run_agent` on one task into a fixed output dir."""
    task_file = Path(ns.worker_task).resolve()
    task_out = Path(ns.worker_out).resolve()

    def log(msg: str) -> None:
        print(f"[{_ts()}] {msg}", flush=True)

    def on_synth(rec: AttemptRecord) -> None:
        res = rec.eval_result
        kind = "synthesis" if rec.attempt == 0 else f"repair {rec.attempt}"
        if res.passed:
            ms_s = f"{res.median_ms:.3f} ms" if res.median_ms is not None else "n/a"
            log(f"[phase 1 | {kind}] PASSED | median={ms_s}")
        else:
            lines = [ln.strip() for ln in res.error.splitlines() if ln.strip()]
            tail = lines[-1][:180] if lines else "unknown error"
            log(f"[phase 1 | {kind}] FAILED [{res.stage}]: {tail}")

    def on_opt(rec: OptRoundRecord) -> None:
        hyp = f" | {rec.hypothesis}" if rec.hypothesis else ""
        if rec.accepted and rec.after_ms is not None:
            gain = (rec.before_ms - rec.after_ms) / rec.before_ms * 100.0
            log(
                f"[round {rec.round_idx}] ACCEPTED "
                f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms (+{gain:.1f}%){hyp}"
            )
        elif rec.eval_result.passed and rec.after_ms is not None:
            log(
                f"[round {rec.round_idx}] REJECTED "
                f"{rec.before_ms:.3f} -> {rec.after_ms:.3f} ms{hyp}"
            )
        else:
            lines = [
                ln.strip() for ln in rec.eval_result.error.splitlines() if ln.strip()
            ]
            tail = lines[-1][:180] if lines else "unknown error"
            log(f"[round {rec.round_idx}] FAILED [{rec.eval_result.stage}] {tail}{hyp}")

    llm = LlmClient(LlmConfig.from_env())
    gpu = probe_gpu_profile()
    log(
        f"Task={task_file.name} | GPU={gpu.name} ({gpu.sm_arch}) "
        f"| Model={llm.config.model}"
    )

    cfg = AgentConfig(
        synthesis=SynthesisConfig(
            max_repair_rounds=ns.max_repairs,
            eval_warmup=ns.warmup,
            eval_repeat=ns.repeat,
            atol=ns.atol,
            rtol=ns.rtol,
        ),
        optimization=OptimizationConfig(
            max_rounds=ns.max_rounds,
            patience=ns.patience,
            min_improvement_pct=ns.min_improvement_pct,
            eval_warmup=ns.warmup,
            eval_repeat=ns.repeat,
            atol=ns.atol,
            rtol=ns.rtol,
        ),
        baseline_warmup=ns.warmup,
        baseline_repeat=ns.repeat,
    )
    res = run_agent(
        task_path=task_file,
        llm=llm,
        gpu_profile=gpu,
        config=cfg,
        output_dir=task_out,
        on_status=log,
        on_synth_attempt=on_synth,
        on_opt_round=on_opt,
    )
    return 0 if res.ok else 1


def _run_task_subprocess(
    task: TaskSpec,
    *,
    task_dir: Path,
    gpu_id: str,
    ns: argparse.Namespace,
) -> dict[str, object] | None:
    """Execute one task in a subprocess pinned to `gpu_id`; None if interrupted."""
    task_dir.mkdir(parents=True, exist_ok=True)
    log_path = task_dir / "run.log"
    trace_path = task_dir / "trace.json"
    if trace_path.exists():
        trace_path.unlink()

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_id
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-task",
        str(task.path),
        "--worker-out",
        str(task_dir),
        "--max-repairs",
        str(ns.max_repairs),
        "--max-rounds",
        str(ns.max_rounds),
        "--patience",
        str(ns.patience),
        "--min-improvement-pct",
        str(ns.min_improvement_pct),
        "--warmup",
        str(ns.warmup),
        "--repeat",
        str(ns.repeat),
        "--atol",
        str(ns.atol),
        "--rtol",
        str(ns.rtol),
    ]

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        with _ACTIVE_LOCK:
            if _STOP.is_set():
                return None
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            _ACTIVE_PROCS.add(proc)
        try:
            proc.wait(timeout=ns.task_timeout_s)
        except subprocess.TimeoutExpired:
            _kill_tree(proc.pid)
            proc.wait()
            wall_s = time.monotonic() - t0
            return _row_from_trace(
                task,
                trace_path,
                wall_s=wall_s,
                fallback_status="timeout",
                fallback_error=f"Task timed out after {ns.task_timeout_s:.0f}s",
            )
        finally:
            with _ACTIVE_LOCK:
                _ACTIVE_PROCS.discard(proc)

    if _STOP.is_set() and proc.returncode < 0:
        trace_path.unlink(missing_ok=True)
        return None

    wall_s = time.monotonic() - t0
    fallback_err = (
        "missing trace.json (see run.log)"
        if proc.returncode == 0
        else f"exit rc={proc.returncode} (see run.log)"
    )
    return _row_from_trace(task, trace_path, wall_s=wall_s, fallback_error=fallback_err)


def _format_task_progress(
    done_idx: int,
    total: int,
    gpu_id: str,
    row: dict[str, object],
    *,
    resumed: bool = False,
) -> str:
    tag = "RESUMED" if resumed else f"GPU {gpu_id}"
    status = str(row["status"]).upper()
    label = f"{row['level']}/{row['task_name']}"
    if status == "OK":
        best_ms = row["best_ms"]
        sp_e = row["speedup_vs_eager"]
        sp_c = row["speedup_vs_compile"]
        ms_s = f"{float(str(best_ms)):.3f} ms" if best_ms is not None else "n/a"
        e_s = f"{float(str(sp_e)):.2f}x vs Eager" if sp_e is not None else "n/a"
        c_s = f"{float(str(sp_c)):.2f}x vs compile" if sp_c is not None else "n/a"
        return (
            f"[{_ts()}] [{done_idx}/{total} | {tag}] {label}: "
            f"OK | {ms_s} | {e_s} | {c_s}"
        )
    return f"[{_ts()}] [{done_idx}/{total} | {tag}] {label}: {status} | {row['error']}"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run nano-KernelAgent across KernelBench Level 1 and/or Level 2."
    )
    parser.add_argument(
        "--level",
        choices=("1", "2", "all"),
        default="1",
        help="KernelBench level to run (default: 1)",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Dir with level1/ and level2/ (default: benchmark/KernelBench)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output root for runs and summary.csv/json (default: runs/kernelbench)",
    )
    parser.add_argument(
        "--ids",
        default=None,
        help="Comma-separated problem IDs or ranges, e.g. '1,2,10-15'",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of tasks to run after filtering",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Comma-separated GPU IDs, e.g. '6,7' (default: env or '7')",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run tasks even if trace.json already exists",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected tasks and GPU plan without running",
    )
    parser.add_argument(
        "--task-timeout-s",
        type=float,
        default=10800.0,
        help="Per-task subprocess timeout in seconds (default: 10800)",
    )
    parser.add_argument(
        "--max-repairs", type=int, default=5, help="Phase 1 max repairs"
    )
    parser.add_argument("--max-rounds", type=int, default=5, help="Phase 2 max rounds")
    parser.add_argument("--patience", type=int, default=3, help="Phase 2 patience")
    parser.add_argument(
        "--min-improvement-pct",
        type=float,
        default=1.0,
        help="Minimum speedup pct to accept a Phase 2 candidate (default: 1.0)",
    )
    parser.add_argument("--warmup", type=int, default=10, help="Benchmark warmup runs")
    parser.add_argument("--repeat", type=int, default=50, help="Benchmark timed runs")
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-2,
        help="Correctness absolute tolerance (default: 1e-2, as in KernelBench)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-2,
        help="Correctness relative tolerance (default: 1e-2, as in KernelBench)",
    )

    # Internal single-task worker flags (used by parent dispatcher)
    parser.add_argument(
        "--worker-task", type=Path, default=None, help=argparse.SUPPRESS
    )
    parser.add_argument("--worker-out", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run batch KernelBench evaluation across selected GPUs."""
    _configure_utf8_stdio()
    ns = _parse_args(argv)

    if ns.worker_task is not None and ns.worker_out is not None:
        return _run_single_worker(ns)

    id_filter = parse_id_filter(ns.ids)
    tasks = discover_tasks(
        ns.benchmark_dir, level=ns.level, id_filter=id_filter, limit=ns.limit
    )
    if not tasks:
        print("No matching KernelBench tasks found.", file=sys.stderr)
        return 1

    gpus = resolve_gpus(ns.gpus)
    out_dir = ns.out.resolve()

    if ns.dry_run:
        print(f"Selected {len(tasks)} tasks | GPUs: {gpus} | Out: {out_dir}")
        for t in tasks:
            marker = (
                " [cached]"
                if not ns.force
                and (out_dir / t.level / t.name / "trace.json").is_file()
                else ""
            )
            print(f"  - {t.level}/{t.name}{marker}")
        return 0

    print(
        f"[{_ts()}] Starting KernelBench sweep: {len(tasks)} tasks | "
        f"GPUs={gpus} | out={out_dir}",
        flush=True,
    )

    rows: list[dict[str, object]] = []
    pending: queue.Queue[TaskSpec] = queue.Queue()
    completed_count = 0
    total = len(tasks)
    lock = threading.Lock()

    for task in tasks:
        task_dir = out_dir / task.level / task.name
        trace_path = task_dir / "trace.json"
        if not ns.force and trace_path.is_file():
            row = _row_from_trace(task, trace_path)
            rows.append(row)
            completed_count += 1
            print(
                _format_task_progress(completed_count, total, "-", row, resumed=True),
                flush=True,
            )
        else:
            pending.put(task)

    if rows:
        write_summary(out_dir, rows)

    def worker_loop(gpu_id: str) -> None:
        nonlocal completed_count
        while not _STOP.is_set():
            try:
                task = pending.get_nowait()
            except queue.Empty:
                return
            task_dir = out_dir / task.level / task.name
            print(
                f"[{_ts()}] [START | GPU {gpu_id}] {task.level}/{task.name}",
                flush=True,
            )
            row = _run_task_subprocess(task, task_dir=task_dir, gpu_id=gpu_id, ns=ns)
            if row is None:
                return
            with lock:
                rows.append(row)
                completed_count += 1
                write_summary(out_dir, rows)
                print(
                    _format_task_progress(completed_count, total, gpu_id, row),
                    flush=True,
                )
            pending.task_done()

    # Wait on a semaphore instead of Thread.join(): on Python < 3.13 a Ctrl+C that
    # interrupts join() marks the still-running thread as stopped (bpo-45274).
    finished = threading.Semaphore(0)

    def run_worker(gpu_id: str) -> None:
        try:
            worker_loop(gpu_id)
        finally:
            finished.release()

    signal.signal(signal.SIGTERM, _raise_interrupt)
    for gpu_id in gpus:
        threading.Thread(target=run_worker, args=(gpu_id,), daemon=True).start()
    done = 0
    try:
        while done < len(gpus):
            finished.acquire()
            done += 1
    except KeyboardInterrupt:
        _stop_and_kill_active()
        deadline = time.monotonic() + 30
        while done < len(gpus) and finished.acquire(
            timeout=max(0.0, deadline - time.monotonic())
        ):
            done += 1
        with lock:
            write_summary(out_dir, rows)
        print(
            f"[{_ts()}] Interrupted: killed running tasks (rerun to resume).",
            file=sys.stderr,
            flush=True,
        )
        return 130

    aggregate = write_summary(out_dir, rows)
    _print_aggregate_table(aggregate, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
