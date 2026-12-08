"""Nsight Compute (NCU) profiler and SOL Roofline analyzer."""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import io
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nano_kernel_agent.profiling.metric_schema import (
    COMPUTE_SOL,
    MEMORY_SOL,
    NCU_DETAIL_GROUPS,
    NCU_METRIC_KEYS,
    ROOFLINE_THRESHOLD,
    SM_CYCLES,
    TENSOR_CORE,
    TENSOR_CORE_THRESHOLD,
    UNDERUTILIZED_THRESHOLD,
    MetricSpec,
)
from nano_kernel_agent.profiling.profiler_worker import NVTX_RANGE_NAME

DEFAULT_CSV_DIR = Path("runs") / "ncu"
_ROUND_RE = re.compile(r"_round_(\d+)\.csv$")
_PERM_MARKERS = ("ERR_NVGPUCTRPERM", "profiling permissions", "requires root")


def _format_metric(value: float, unit: str) -> str:
    if unit == "MiB":
        return f"{value / (1024**2):.2f} MiB"
    if unit == "KB":
        return f"{value / 1024:.1f} KB"
    if unit == "%":
        return f"{value:.1f}%"
    if unit == "cycles":
        return f"{value:,.0f}"
    return f"{value:g} {unit}".rstrip()


def _format_spec(spec: MetricSpec, value: float) -> str:
    return f"{spec.label}={_format_metric(value, spec.unit)}"


@dataclass(frozen=True, slots=True)
class KernelProfile:
    """Parsed NCU metrics and Roofline classification for the dominant kernel."""

    kernel_name: str
    grid_size: str
    block_size: str
    kernel_count: int
    compute_sol_pct: float
    memory_sol_pct: float
    efficiency_pct: float
    bottleneck: str
    at_roofline: bool
    uses_tensor_cores: bool
    metrics: Mapping[str, float]

    def to_prompt(self) -> str:
        """Render concise hardware profiling facts for diagnosis/optimization."""
        cycles = self.metrics.get(SM_CYCLES.key)
        cycles_str = (
            f", {_format_spec(SM_CYCLES, cycles)}" if cycles is not None else ""
        )
        tc_pct = self.metrics.get(TENSOR_CORE.key, 0.0)
        tc_status = (
            f"Active ({_format_metric(tc_pct, TENSOR_CORE.unit)})"
            if self.uses_tensor_cores
            else "Inactive"
        )
        lines = [
            f"- Dominant Kernel: `{self.kernel_name}`",
            (
                f"- Launch: grid={self.grid_size}, block={self.block_size}, "
                f"kernels in forward={self.kernel_count}{cycles_str}"
            ),
            (
                f"- Roofline: bottleneck={self.bottleneck.upper()}, "
                f"efficiency={self.efficiency_pct:.1f}% "
                f"({_format_spec(COMPUTE_SOL, self.compute_sol_pct)}, "
                f"{_format_spec(MEMORY_SOL, self.memory_sol_pct)})"
            ),
            (
                f"- {TENSOR_CORE.label}: {tc_status} "
                f"| At Roofline: {'Yes' if self.at_roofline else 'No'}"
            ),
        ]
        for section, specs in NCU_DETAIL_GROUPS:
            formatted = [
                _format_spec(spec, self.metrics[spec.key])
                for spec in specs
                if spec.key in self.metrics
            ]
            if formatted:
                lines.append(f"- {section}: {', '.join(formatted)}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ProfileResult:
    """Result envelope for an NCU profiling run."""

    profile: KernelProfile | None = None
    error: str = ""
    csv_path: Path | None = None

    @property
    def ok(self) -> bool:
        return self.profile is not None

    def to_prompt(self) -> str:
        """Render profiling data or a fallback message if NCU failed."""
        if self.profile is not None:
            return self.profile.to_prompt()
        return f"NCU profiling unavailable: {self.error or 'unknown error'}"


def _parse_float(raw: str | None) -> float | None:
    if not raw or not (cleaned := raw.strip().replace(",", "")):
        return None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def extract_triton_kernel_names(code: str) -> tuple[str, ...]:
    """Return function names decorated with `@triton.jit` in candidate source."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ()
    names: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for dec in node.decorator_list:
            target = dec.func if isinstance(dec, ast.Call) else dec
            if (isinstance(target, ast.Name) and target.id == "jit") or (
                isinstance(target, ast.Attribute) and target.attr == "jit"
            ):
                names.append(node.name)
                break
    return tuple(names)


def classify_bottleneck(
    compute_sol: float,
    memory_sol: float,
    *,
    underutilized_threshold: float = UNDERUTILIZED_THRESHOLD,
) -> str:
    """Classify bottleneck from Compute and Memory SOL percentages."""
    if memory_sol < underutilized_threshold and compute_sol < underutilized_threshold:
        return "underutilized"
    return "memory" if memory_sol >= compute_sol else "compute"


def parse_ncu_raw_csv(
    csv_text: str,
    *,
    target_kernels: Sequence[str] = (),
    underutilized_threshold: float = UNDERUTILIZED_THRESHOLD,
    roofline_threshold: float = ROOFLINE_THRESHOLD,
) -> KernelProfile:
    """Parse `ncu --csv --page=raw --print-units base` output."""
    lines = csv_text.splitlines()
    header_idx = next(
        (i for i, ln in enumerate(lines) if ln.startswith(('"ID",', "ID,"))), None
    )
    if header_idx is None:
        raise ValueError("NCU CSV header not found")

    rows = [
        row
        for row in csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
        if (row.get("ID") or "").strip()
    ]
    if not rows:
        raise ValueError("NCU CSV contains no profiled kernel launches")

    candidates = rows
    if target_kernels:
        matched = [
            row
            for row in rows
            if any(name in (row.get("Kernel Name") or "") for name in target_kernels)
        ]
        if matched:
            candidates = matched

    dominant = max(
        candidates, key=lambda row: _parse_float(row.get(SM_CYCLES.key)) or -1.0
    )
    metrics = {
        key: val
        for key in NCU_METRIC_KEYS
        if (val := _parse_float(dominant.get(key))) is not None
    }
    compute_sol = metrics.get(COMPUTE_SOL.key, 0.0)
    memory_sol = metrics.get(MEMORY_SOL.key, 0.0)
    efficiency = max(compute_sol, memory_sol)
    if COMPUTE_SOL.key not in metrics and MEMORY_SOL.key not in metrics:
        bottleneck = "unknown"
    else:
        bottleneck = classify_bottleneck(
            compute_sol, memory_sol, underutilized_threshold=underutilized_threshold
        )

    return KernelProfile(
        kernel_name=(dominant.get("Kernel Name") or "unknown").strip(),
        grid_size=(dominant.get("Grid Size") or "unknown").strip(),
        block_size=(dominant.get("Block Size") or "unknown").strip(),
        kernel_count=len(rows),
        compute_sol_pct=compute_sol,
        memory_sol_pct=memory_sol,
        efficiency_pct=efficiency,
        bottleneck=bottleneck,
        at_roofline=efficiency >= roofline_threshold,
        uses_tensor_cores=metrics.get(TENSOR_CORE.key, 0.0) >= TENSOR_CORE_THRESHOLD,
        metrics=metrics,
    )


def next_round_csv_path(task_name: str, output_dir: Path = DEFAULT_CSV_DIR) -> Path:
    """Return the next non-colliding per-round CSV path under `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    max_round = 0
    for path in output_dir.glob(f"{task_name}_round_*.csv"):
        if match := _ROUND_RE.search(path.name):
            max_round = max(max_round, int(match.group(1)))
    return (output_dir / f"{task_name}_round_{max_round + 1:03d}.csv").resolve()


def find_ncu_binary(explicit: str | None = None) -> str | None:
    """Locate the Nsight Compute CLI binary."""
    if explicit:
        return explicit if Path(explicit).is_file() else None
    if found := shutil.which("ncu"):
        return found

    default_cuda = Path("/usr/local/cuda/bin/ncu")
    if default_cuda.is_file():
        return str(default_cuda)

    versioned = sorted(Path("/usr/local").glob("cuda*/bin/ncu"), reverse=True)
    return next((str(p) for p in versioned if p.is_file()), None)


def _run_ncu_command(
    cmd: list[str], env: dict[str, str], timeout_s: float
) -> str | None:
    """Run an NCU command in its own process group; return an error message or None."""
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.communicate()
        return f"NCU timed out after {timeout_s:.0f}s"

    if proc.returncode != 0:
        raw_err = (stderr or stdout).strip()
        if any(m.lower() in raw_err.lower() for m in _PERM_MARKERS):
            return f"NCU permission denied (ERR_NVGPUCTRPERM): {raw_err[:300]}"
        return f"NCU failed (rc={proc.returncode}): {raw_err[:400]}"
    return None


def profile_kernel(
    *,
    task_path: str | Path,
    kernel_code: str | None = None,
    warmup: int = 3,
    seed: int = 42,
    timeout_s: float = 120.0,
    ncu_bin: str | None = None,
    csv_path: str | Path | None = None,
    save_csv: bool = True,
) -> ProfileResult:
    """Profile a reference or candidate Triton `ModelNew` kernel with NCU."""
    if (resolved_ncu := find_ncu_binary(ncu_bin)) is None:
        return ProfileResult(error="ncu binary not found")
    if not (task_file := Path(task_path).resolve()).is_file():
        return ProfileResult(error=f"Task file not found: {task_file}")

    saved_csv: Path | None = None
    if csv_path is not None:
        saved_csv = Path(csv_path).resolve()
        saved_csv.parent.mkdir(parents=True, exist_ok=True)
    elif save_csv:
        saved_csv = next_round_csv_path(task_file.stem)

    with tempfile.TemporaryDirectory(prefix="nano_ncu_") as tmp:
        tmp_dir = Path(tmp)
        out_csv = saved_csv if saved_csv is not None else tmp_dir / "ncu.csv"
        worker_args = [
            "--task",
            str(task_file),
            "--warmup",
            str(warmup),
            "--seed",
            str(seed),
        ]
        if kernel_code is not None:
            cand_path = tmp_dir / "candidate.py"
            cand_path.write_text(kernel_code, encoding="utf-8")
            worker_args.extend(["--kernel", str(cand_path)])

        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(tmp_dir / ".triton_cache")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), *sys.path]
        )
        cmd = [
            resolved_ncu,
            "--csv",
            "--page=raw",
            "--print-units",
            "base",
            "--kernel-name-base=demangled",
            "--target-processes=all",
            "--replay-mode=kernel",
            "--nvtx",
            "--nvtx-include",
            f"{NVTX_RANGE_NAME}/",
            f"--log-file={out_csv}",
            f"--metrics={','.join(NCU_METRIC_KEYS)}",
            sys.executable,
            "-m",
            "nano_kernel_agent.profiling.profiler_worker",
            *worker_args,
        ]
        if err := _run_ncu_command(cmd, env, timeout_s):
            return ProfileResult(error=err)
        if not out_csv.is_file():
            return ProfileResult(error="NCU exited 0 without creating CSV")

        try:
            targets = extract_triton_kernel_names(kernel_code) if kernel_code else ()
            profile = parse_ncu_raw_csv(
                out_csv.read_text(encoding="utf-8", errors="replace"),
                target_kernels=targets,
            )
        except ValueError as exc:
            return ProfileResult(error=str(exc))
        return ProfileResult(profile=profile, csv_path=saved_csv)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile a KernelBench task or candidate Triton ModelNew with NCU."
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--kernel", type=Path, default=None, help="Optional candidate ModelNew file"
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="Warmup iterations before profiling"
    )
    parser.add_argument("--seed", type=int, default=42, help="Torch random seed")
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
        help="Output NCU CSV path (default: runs/ncu/<task>_round_NNN.csv)",
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)

    kernel_code = ns.kernel.read_text(encoding="utf-8") if ns.kernel else None
    result = profile_kernel(
        task_path=ns.task,
        kernel_code=kernel_code,
        warmup=ns.warmup,
        seed=ns.seed,
        csv_path=ns.csv_path,
    )
    print(result.to_prompt())
    if result.csv_path is not None:
        print(f"- Saved CSV: {result.csv_path}", file=sys.stderr)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
