"""Nsight Compute (NCU) profiler and SOL Roofline analyzer."""

from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import importlib.util
import io
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

NVTX_RANGE_NAME = "nano_target"
UNDERUTILIZED_THRESHOLD = 60.0
ROOFLINE_THRESHOLD = 92.0
TENSOR_CORE_THRESHOLD = 5.0

COMPUTE_SOL_KEY = "sm__throughput.avg.pct_of_peak_sustained_elapsed"
MEMORY_SOL_KEY = "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"
TENSOR_CORE_KEY = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
CYCLES_KEY = "sm__cycles_active.avg"

# Non-SOL detail sections rendered below the Roofline summary; base units enforced via
# `ncu --print-units base` so MiB/KB formatting scales raw bytes deterministically.
NCU_DETAIL_GROUPS: tuple[tuple[str, tuple[tuple[str, str, str], ...]], ...] = (
    (
        "Memory & Cache",
        (
            ("dram__throughput.avg.pct_of_peak_sustained_elapsed", "DRAM SOL", "%"),
            ("dram__bytes_read.sum", "DRAM Read", "MiB"),
            ("dram__bytes_write.sum", "DRAM Write", "MiB"),
            ("l1tex__t_sector_hit_rate.pct", "L1 Hit", "%"),
            ("lts__t_sector_hit_rate.pct", "L2 Hit", "%"),
            (
                "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
                "Global Load Coalescing",
                "%",
            ),
        ),
    ),
    (
        "Occupancy & Launch Limits",
        (
            ("sm__warps_active.avg.pct_of_peak_sustained_active", "Active Warps", "%"),
            ("launch__registers_per_thread", "Regs/Thread", ""),
            ("launch__shared_mem_per_block_allocated", "SMEM/Block", "KB"),
            ("launch__occupancy_limit_registers", "Reg Limit", "blocks/SM"),
            ("launch__occupancy_limit_shared_mem", "SMEM Limit", "blocks/SM"),
        ),
    ),
    (
        "Warp Stalls",
        (
            (
                "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
                "Long Scoreboard (DRAM)",
                "%",
            ),
            (
                "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct",
                "Short Scoreboard (SMEM/L1)",
                "%",
            ),
            (
                "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
                "Barrier",
                "%",
            ),
        ),
    ),
)

NCU_METRIC_KEYS: tuple[str, ...] = (
    COMPUTE_SOL_KEY,
    MEMORY_SOL_KEY,
    TENSOR_CORE_KEY,
    CYCLES_KEY,
    *(key for _, items in NCU_DETAIL_GROUPS for key, _, _ in items),
)

_PERM_MARKERS = ("ERR_NVGPUCTRPERM", "profiling permissions", "requires root")


def _format_metric(value: float, unit: str) -> str:
    if unit == "MiB":
        return f"{value / (1024**2):.2f} MiB"
    if unit == "KB":
        return f"{value / 1024:.1f} KB"
    if unit == "%":
        return f"{value:.1f}%"
    return f"{value:g} {unit}".rstrip()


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
        cycles = self.metrics.get(CYCLES_KEY)
        cycles_str = f", SM cycles={cycles:,.0f}" if cycles is not None else ""
        tc_pct = self.metrics.get(TENSOR_CORE_KEY, 0.0)
        tc_status = f"Active ({tc_pct:.1f}%)" if self.uses_tensor_cores else "Inactive"
        lines = [
            f"- Dominant Kernel: `{self.kernel_name}`",
            (
                f"- Launch: grid={self.grid_size}, block={self.block_size}, "
                f"kernels in forward={self.kernel_count}{cycles_str}"
            ),
            (
                f"- Roofline: bottleneck={self.bottleneck.upper()}, "
                f"efficiency={self.efficiency_pct:.1f}% "
                f"(Compute SOL={self.compute_sol_pct:.1f}%, "
                f"Memory SOL={self.memory_sol_pct:.1f}%)"
            ),
            (
                f"- Tensor Cores: {tc_status} "
                f"| At Roofline: {'Yes' if self.at_roofline else 'No'}"
            ),
        ]
        for section, items in NCU_DETAIL_GROUPS:
            formatted = [
                f"{label}={_format_metric(self.metrics[key], unit)}"
                for key, label, unit in items
                if key in self.metrics
            ]
            if formatted:
                lines.append(f"- {section}: {', '.join(formatted)}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ProfileResult:
    """Result envelope for an NCU profiling run."""

    profile: KernelProfile | None = None
    error: str = ""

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
        candidates, key=lambda row: _parse_float(row.get(CYCLES_KEY)) or -1.0
    )
    metrics = {
        key: val
        for key in NCU_METRIC_KEYS
        if (val := _parse_float(dominant.get(key))) is not None
    }
    compute_sol = metrics.get(COMPUTE_SOL_KEY, 0.0)
    memory_sol = metrics.get(MEMORY_SOL_KEY, 0.0)
    efficiency = max(compute_sol, memory_sol)
    if COMPUTE_SOL_KEY not in metrics and MEMORY_SOL_KEY not in metrics:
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
        uses_tensor_cores=metrics.get(TENSOR_CORE_KEY, 0.0) >= TENSOR_CORE_THRESHOLD,
        metrics=metrics,
    )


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


def _import_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _flush_l2_cache() -> None:
    import torch

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    flush_bytes = max(int(l2_bytes * 3), 32 * 1024 * 1024)
    torch.empty(flush_bytes, dtype=torch.uint8, device="cuda").zero_()
    torch.cuda.synchronize()


def _run_worker(
    task_path: Path, warmup: int, candidate_path: Path | None = None
) -> None:
    import torch

    task_mod = _import_module(task_path, "_nano_prof_task")
    torch.manual_seed(0)
    init_inputs = list(task_mod.get_init_inputs())
    ref_model = task_mod.Model(*init_inputs).cuda().eval()
    inputs = [t.cuda() if torch.is_tensor(t) else t for t in task_mod.get_inputs()]

    if candidate_path is not None:
        cand_mod = _import_module(candidate_path, "_nano_prof_candidate")
        torch.manual_seed(0)
        target = cand_mod.ModelNew(*init_inputs).cuda().eval()
        if ref_state := ref_model.state_dict():
            target.load_state_dict(ref_state, strict=True)
    else:
        target = ref_model

    with torch.no_grad():
        for _ in range(warmup):
            _ = target(*inputs)
    torch.cuda.synchronize()

    _flush_l2_cache()

    torch.cuda.nvtx.range_push(NVTX_RANGE_NAME)
    with torch.no_grad():
        _ = target(*inputs)
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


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
    timeout_s: float = 120.0,
    ncu_bin: str | None = None,
) -> ProfileResult:
    """Profile a reference or candidate Triton `ModelNew` kernel with NCU."""
    if (resolved_ncu := find_ncu_binary(ncu_bin)) is None:
        return ProfileResult(error="ncu binary not found")
    if not (task_file := Path(task_path).resolve()).is_file():
        return ProfileResult(error=f"Task file not found: {task_file}")

    with tempfile.TemporaryDirectory(prefix="nano_ncu_") as tmp:
        tmp_dir = Path(tmp)
        csv_path = tmp_dir / "ncu_raw.csv"
        worker_args = ["--worker", str(task_file), "--warmup", str(warmup)]
        if kernel_code is not None:
            cand_path = tmp_dir / "candidate.py"
            cand_path.write_text(kernel_code, encoding="utf-8")
            worker_args.extend(["--kernel", str(cand_path)])

        env = os.environ.copy()
        env["TRITON_CACHE_DIR"] = str(tmp_dir / ".triton_cache")
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parent.parent), *sys.path]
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
            f"--log-file={csv_path}",
            f"--metrics={','.join(NCU_METRIC_KEYS)}",
            sys.executable,
            "-m",
            "nano_kernel_agent.profiler",
            *worker_args,
        ]
        if err := _run_ncu_command(cmd, env, timeout_s):
            return ProfileResult(error=err)
        if not csv_path.is_file():
            return ProfileResult(error="NCU exited 0 without creating CSV")

        try:
            targets = extract_triton_kernel_names(kernel_code) if kernel_code else ()
            profile = parse_ncu_raw_csv(
                csv_path.read_text(encoding="utf-8", errors="replace"),
                target_kernels=targets,
            )
        except ValueError as exc:
            return ProfileResult(error=str(exc))
        return ProfileResult(profile=profile)


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Profile a KernelBench task or candidate Triton ModelNew with NCU."
    )
    parser.add_argument("task", type=Path, help="Path to KernelBench task file")
    parser.add_argument(
        "--kernel", type=Path, default=None, help="Optional candidate ModelNew file"
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="Warmup iterations before profiling"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ns = parser.parse_args(argv)

    if ns.worker:
        _run_worker(ns.task, ns.warmup, ns.kernel)
        return 0

    kernel_code = ns.kernel.read_text(encoding="utf-8") if ns.kernel else None
    result = profile_kernel(
        task_path=ns.task, kernel_code=kernel_code, warmup=ns.warmup
    )
    print(result.to_prompt())
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
