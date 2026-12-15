"""Dual-track vLLM discovery profiler: nsys (CUDA Graph GPU timings) + FX/shapes."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from KernelHarness.evaluation.evaluator import run_isolated
from KernelHarness.vllm_loop.discovery_plugin import write_discovery_plugin
from KernelHarness.vllm_loop.target import (
    TargetSpec,
    build_target_env,
    load_target_spec,
)

_GEMM_MARKERS = (
    "nvjet",
    "cutlass",
    "cublas",
    "gemm",
    "xmma",
    "marlin",
    "w8a8",
    "fp8_blockwise",
    "fp8_scaled_mm",
    "deep_gemm",
    "humming",
)
_ATTN_MARKERS = (
    "flash_fwd",
    "flash_attn",
    "fmha",
    "paged_attention",
    "flashinfer",
    "batchprefill",
    "batchdecode",
)
_NCCL_MARKERS = ("nccl", "allreduce", "allgather", "reducescatter")
_TRITON_MARKERS = (
    "triton",
    "chunk_gated_delta",
    "fused_recurrent",
    "fused_gdn",
    "gdn_",
    "solve_tril",
    "prepare_wy",
    "recompute_w_u",
    "l2norm",
    "chunk_fwd_kernel",
    "_causal_conv1d",
    "_fused_gdn",
)
_VLLM_CUDA_MARKERS = (
    "vllm::",
    "rms_norm",
    "rotary_embedding",
    "silu_and_mul",
    "act_and_mul",
    "scaled_fp8_quant",
    "dynamic_per_token",
    "causal_conv1d",
    "fused_add_rms",
    "reshape_and_cache",
    "fused_sigmoid_gate",
)
_TORCH_OP_MARKERS = (
    "at::native::",
    "elementwise_kernel",
    "vectorized_elementwise",
    "reduce_kernel",
    "catarraybatchedcopy",
    "index_elementwise",
    "unrolled_elementwise",
    "distribution_elementwise",
)
_MEM_MARKERS = ("memcpy", "memset", "copy_kernel", "direct_copy")

_STAGE_NVTX = {
    "kh_vllm_prefill": "prefill",
    "kh_vllm_decode_b1": "decode_b1",
    "kh_vllm_decode_b4": "decode_b4",
}


def find_nsys_binary(explicit: str | None = None) -> str | None:
    """Locate the Nsight Systems CLI binary."""
    if explicit:
        return explicit if Path(explicit).is_file() else None
    if found := shutil.which("nsys"):
        return found
    default_cuda = Path("/usr/local/cuda/bin/nsys")
    if default_cuda.is_file():
        return str(default_cuda)
    versioned = sorted(Path("/usr/local").glob("cuda*/bin/nsys"), reverse=True)
    return next((str(p) for p in versioned if p.is_file()), None)


def categorize_kernel(name: str) -> str:
    """Classify a CUDA kernel name into a coarse optimization category."""
    low = name.lower()
    if any(m in low for m in _NCCL_MARKERS):
        return "nccl"
    if any(m in low for m in _ATTN_MARKERS):
        return "attention"
    if any(m in low for m in _TRITON_MARKERS):
        return "triton"
    if any(m in low for m in _VLLM_CUDA_MARKERS) or "rmsnorm" in low:
        return "vllm_cuda"
    if "gemma" not in low and any(m in low for m in _GEMM_MARKERS):
        return "gemm"
    if any(m in low for m in _TORCH_OP_MARKERS):
        return "torch_op"
    if any(m in low for m in _MEM_MARKERS):
        return "memory"
    return "other"


def is_triton_optimizable(category: str) -> bool:
    """Return True for categories realistic for pure-Triton replacement or fusion."""
    return category not in {"gemm", "attention", "nccl"}


def _shorten_kernel_name(name: str, max_len: int = 120) -> str:
    clean = " ".join(name.split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


@dataclass(frozen=True, slots=True)
class KernelStat:
    """Aggregated GPU timing statistics for one CUDA kernel."""

    name: str
    short_name: str
    category: str
    total_ms: float
    pct_total: float
    calls: int
    mean_us: float
    min_us: float
    max_us: float
    sample_grid: str
    sample_block: str


@dataclass(frozen=True, slots=True)
class KernelChain:
    """Repeated back-to-back non-GEMM kernel sequence observed on GPU."""

    kernels: tuple[str, ...]
    categories: tuple[str, ...]
    occurrences: int
    total_ms: float
    mean_us: float


@dataclass(frozen=True, slots=True)
class NsysReport:
    """Parsed GPU kernel breakdown and consecutive fusion chains from nsys SQLite."""

    total_gpu_ms: float
    total_kernel_calls: int
    category_ms: dict[str, float]
    kernels: tuple[KernelStat, ...]
    stage_totals_ms: dict[str, float]
    stage_kernels: dict[str, tuple[KernelStat, ...]]
    chains: tuple[KernelChain, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "total_gpu_ms": round(self.total_gpu_ms, 4),
            "total_kernel_calls": self.total_kernel_calls,
            "category_ms": {k: round(v, 4) for k, v in self.category_ms.items()},
            "kernels": [asdict(k) for k in self.kernels],
            "stage_totals_ms": {
                k: round(v, 4) for k, v in self.stage_totals_ms.items()
            },
            "stage_kernels": {
                stage: [asdict(k) for k in klist]
                for stage, klist in self.stage_kernels.items()
            },
            "chains": [asdict(c) for c in self.chains],
        }


@dataclass(frozen=True, slots=True)
class DiscoveryReport:
    """Combined dual-track discovery output for hotspot selection and extraction."""

    target_name: str
    target_path: str
    vllm_python: str
    nsys: NsysReport | None
    inventory: list[dict[str, object]] = field(default_factory=list)
    shapes: dict[str, list[dict[str, object]]] = field(default_factory=dict)
    fx_graphs: list[dict[str, object]] = field(default_factory=list)
    torch_prof: list[dict[str, object]] = field(default_factory=list)
    nsys_error: str = ""
    trace_error: str = ""

    @property
    def ok(self) -> bool:
        return self.nsys is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "target_path": self.target_path,
            "vllm_python": self.vllm_python,
            "nsys": self.nsys.to_dict() if self.nsys else None,
            "inventory": self.inventory,
            "shapes": self.shapes,
            "fx_graphs": self.fx_graphs,
            "torch_prof": self.torch_prof,
            "nsys_error": self.nsys_error,
            "trace_error": self.trace_error,
        }


def _aggregate_rows(
    rows: Sequence[tuple[str, str, int, str, str]],
) -> tuple[float, dict[str, float], tuple[KernelStat, ...]]:
    """Aggregate `(demangled, short, dur_ns, grid, block)` tuples into stats."""
    total_ns = sum(r[2] for r in rows)
    total_ms = total_ns / 1e6
    grouped: dict[str, list[tuple[str, int, str, str]]] = defaultdict(list)
    for demangled, short, dur_ns, grid, block in rows:
        grouped[demangled].append((short, dur_ns, grid, block))

    cat_ns: dict[str, int] = defaultdict(int)
    stats: list[KernelStat] = []
    for name, items in grouped.items():
        durs = [x[1] for x in items]
        k_ns = sum(durs)
        cat = categorize_kernel(name)
        cat_ns[cat] += k_ns
        k_ms = k_ns / 1e6
        pct = (k_ns / total_ns * 100.0) if total_ns > 0 else 0.0
        stats.append(
            KernelStat(
                name=name,
                short_name=_shorten_kernel_name(items[0][0] or name),
                category=cat,
                total_ms=round(k_ms, 4),
                pct_total=round(pct, 2),
                calls=len(durs),
                mean_us=round(k_ns / len(durs) / 1e3, 2),
                min_us=round(min(durs) / 1e3, 2),
                max_us=round(max(durs) / 1e3, 2),
                sample_grid=items[0][2],
                sample_block=items[0][3],
            )
        )
    stats.sort(key=lambda s: s.total_ms, reverse=True)
    cat_ms = {
        k: round(v / 1e6, 4)
        for k, v in sorted(cat_ns.items(), key=lambda kv: kv[1], reverse=True)
    }
    return (total_ms, cat_ms, tuple(stats))


def _extract_chains(
    timeline: Sequence[tuple[int, int, str, str]],
    *,
    max_gap_ns: int = 80_000,
    min_occurrences: int = 4,
    top_n: int = 20,
) -> tuple[KernelChain, ...]:
    """Find frequent consecutive length-2/3 Triton-optimizable kernel chains."""
    chain_counts: Counter[tuple[str, ...]] = Counter()
    chain_dur_ns: dict[tuple[str, ...], int] = defaultdict(int)
    chain_cats: dict[tuple[str, ...], tuple[str, ...]] = {}

    n = len(timeline)
    for i in range(n):
        _s0, _e0, _k0, c0 = timeline[i]
        if not is_triton_optimizable(c0):
            continue
        for length in (2, 3):
            if i + length > n:
                continue
            window = timeline[i : i + length]
            if not all(is_triton_optimizable(w[3]) for w in window):
                continue
            if any(
                window[j + 1][0] - window[j][1] > max_gap_ns for j in range(length - 1)
            ):
                continue
            names = tuple(w[2] for w in window)
            if len(set(names)) == 1:
                continue
            dur = sum(w[1] - w[0] for w in window)
            chain_counts[names] += 1
            chain_dur_ns[names] += dur
            chain_cats[names] = tuple(w[3] for w in window)

    chains: list[KernelChain] = []
    for names, occ in chain_counts.items():
        if occ < min_occurrences:
            continue
        tot_ns = chain_dur_ns[names]
        chains.append(
            KernelChain(
                kernels=names,
                categories=chain_cats[names],
                occurrences=occ,
                total_ms=round(tot_ns / 1e6, 4),
                mean_us=round(tot_ns / occ / 1e3, 2),
            )
        )
    chains.sort(key=lambda c: c.total_ms, reverse=True)
    return tuple(chains[:top_n])


def _load_stage_windows(
    conn: sqlite3.Connection, strings: dict[int, str]
) -> dict[str, list[tuple[int, int]]]:
    windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    if "NVTX_EVENTS" not in tables:
        return windows

    cols = {r[1] for r in conn.execute("PRAGMA table_info(NVTX_EVENTS)").fetchall()}
    if "start" not in cols or "end" not in cols:
        return windows

    has_text = "text" in cols
    has_text_id = "textId" in cols
    select_cols = ["start", "end"]
    if has_text:
        select_cols.append("text")
    if has_text_id:
        select_cols.append("textId")

    query = f"SELECT {', '.join(select_cols)} FROM NVTX_EVENTS WHERE end IS NOT NULL"
    for row in conn.execute(query):
        start_ns, end_ns = int(row[0]), int(row[1])
        idx = 2
        label = ""
        if has_text:
            label = str(row[idx] or "")
            idx += 1
        if not label and has_text_id and row[idx] is not None:
            label = strings.get(int(row[idx]), "")
        if label in _STAGE_NVTX and end_ns > start_ns:
            windows[_STAGE_NVTX[label]].append((start_ns, end_ns))
    return windows


def parse_nsys_sqlite(sqlite_path: str | Path) -> NsysReport:
    """Parse an exported nsys SQLite database into kernel stats and fusion chains."""
    db_path = Path(sqlite_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"nsys SQLite not found: {db_path}")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        strings = {
            int(r[0]): str(r[1])
            for r in conn.execute("SELECT id, value FROM StringIds")
        }
        stage_windows = _load_stage_windows(conn, strings)

        k_rows = conn.execute(
            """
            SELECT start, end, shortName, demangledName,
                   gridX, gridY, gridZ, blockX, blockY, blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL
            ORDER BY start ASC
            """
        ).fetchall()

    all_rows: list[tuple[str, str, int, str, str]] = []
    stage_rows: dict[str, list[tuple[str, str, int, str, str]]] = defaultdict(list)
    timeline: list[tuple[int, int, str, str]] = []

    for (
        start_ns,
        end_ns,
        short_id,
        demangled_id,
        gx,
        gy,
        gz,
        bx,
        by,
        bz,
    ) in k_rows:
        dur_ns = int(end_ns) - int(start_ns)
        if dur_ns <= 0:
            continue
        short_name = strings.get(int(short_id), "") if short_id is not None else ""
        demangled = (
            strings.get(int(demangled_id), "") if demangled_id is not None else ""
        )
        name = demangled or short_name or f"kernel_{short_id}"
        grid = f"({gx},{gy},{gz})"
        block = f"({bx},{by},{bz})"
        rec = (name, short_name or name, dur_ns, grid, block)
        all_rows.append(rec)

        cat = categorize_kernel(name)
        timeline.append(
            (
                int(start_ns),
                int(end_ns),
                _shorten_kernel_name(short_name or name, 72),
                cat,
            )
        )

        mid = (int(start_ns) + int(end_ns)) // 2
        for stage, intervals in stage_windows.items():
            if any(lo <= mid <= hi for lo, hi in intervals):
                stage_rows[stage].append(rec)

    total_ms, cat_ms, kernels = _aggregate_rows(all_rows)
    stage_totals: dict[str, float] = {}
    stage_kernels: dict[str, tuple[KernelStat, ...]] = {}
    for stage, srows in stage_rows.items():
        s_ms, _, s_stats = _aggregate_rows(srows)
        stage_totals[stage] = round(s_ms, 4)
        stage_kernels[stage] = s_stats[:30]

    chains = _extract_chains(timeline)
    return NsysReport(
        total_gpu_ms=round(total_ms, 4),
        total_kernel_calls=len(all_rows),
        category_ms=cat_ms,
        kernels=kernels[:80],
        stage_totals_ms=stage_totals,
        stage_kernels=stage_kernels,
        chains=chains,
    )


def format_discovery_markdown(report: DiscoveryReport) -> str:
    """Render a concise human- and LLM-readable summary of a DiscoveryReport."""
    lines = [
        f"# vLLM Discovery Report — `{report.target_name}`",
        "",
        f"- Target: `{report.target_path}`",
        f"- vLLM Python: `{report.vllm_python}`",
    ]
    if report.nsys is not None:
        ns = report.nsys
        lines.extend(
            [
                (
                    f"- Total Measured GPU Time: **{ns.total_gpu_ms:.2f} ms** "
                    f"({ns.total_kernel_calls} kernel launches)"
                ),
                "",
                "## GPU Time by Category",
                "",
                "| Category | Time (ms) | Share (%) | Triton-Optimizable |",
                "| :--- | ---: | ---: | :---: |",
            ]
        )
        for cat, ms in ns.category_ms.items():
            pct = (ms / ns.total_gpu_ms * 100.0) if ns.total_gpu_ms > 0 else 0.0
            opt = "Yes" if is_triton_optimizable(cat) else "No"
            lines.append(f"| `{cat}` | {ms:.2f} | {pct:.1f}% | {opt} |")

        if ns.stage_totals_ms:
            lines.extend(["", "## GPU Time by Stage (NVTX)", ""])
            for st, ms in ns.stage_totals_ms.items():
                lines.append(f"- `{st}`: **{ms:.2f} ms**")

        lines.extend(
            [
                "",
                "## Top Non-GEMM / Non-Attention Kernels (Triton Candidates)",
                "",
                "| # | Category | Total (ms) | Share | Calls | Mean (µs) | Kernel |",
                "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        opt_kernels = [k for k in ns.kernels if is_triton_optimizable(k.category)]
        for idx, k in enumerate(opt_kernels[:25], 1):
            lines.append(
                f"| {idx} | `{k.category}` | {k.total_ms:.3f} | {k.pct_total:.2f}% "
                f"| {k.calls} | {k.mean_us:.1f} | `{k.short_name}` |"
            )

        if ns.chains:
            lines.extend(
                [
                    "",
                    "## Top Repeated Consecutive Kernel Chains (Fusion Candidates)",
                    "",
                    "| # | Occ | Total (ms) | Mean (µs) | Chain |",
                    "| ---: | ---: | ---: | ---: | :--- |",
                ]
            )
            for idx, ch in enumerate(ns.chains[:15], 1):
                seq = " -> ".join(f"`{k}`" for k in ch.kernels)
                lines.append(
                    f"| {idx} | {ch.occurrences} | {ch.total_ms:.3f} "
                    f"| {ch.mean_us:.1f} | {seq} |"
                )

    if report.inventory:
        custom_ops = [
            m
            for m in report.inventory
            if m.get("is_custom_op") or m.get("is_pluggable_layer")
        ]
        lines.extend(
            [
                "",
                f"## Registered vLLM CustomOps ({len(custom_ops)} unique)",
                "",
                "| Class | Registered Name | Count | Triton Hint | Sample Path |",
                "| :--- | :--- | ---: | :---: | :--- |",
            ]
        )
        for m in custom_ops[:30]:
            lines.append(
                f"| `{m['class_name']}` | `{m.get('registered_name', '')}` "
                f"| {m['count']} | {m.get('uses_triton_hint', False)} "
                f"| `{m['sample_path']}` |"
            )

    if report.fx_graphs:
        lines.extend(
            [
                "",
                f"## Captured PostGrad FX Graphs: {len(report.fx_graphs)} graph(s)",
            ]
        )
    return "\n".join(lines) + "\n"


def _run_nsys_track(
    spec: TargetSpec,
    *,
    output_dir: Path,
    nsys_bin: str,
    timeout_s: float,
) -> tuple[NsysReport | None, str]:
    rep_base = output_dir / "vllm_profile"
    rep_file = Path(f"{rep_base}.nsys-rep")
    sqlite_file = output_dir / "vllm_profile.sqlite"
    worker_json = output_dir / "nsys_worker.json"

    env = build_target_env(spec, single_process=True)
    cmd = [
        nsys_bin,
        "profile",
        "--trace=cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--cuda-event-trace=false",
        "--cuda-graph-trace=node",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--stats=false",
        "--force-overwrite=true",
        "-o",
        str(rep_base),
        str(spec.vllm_python),
        "-m",
        "KernelHarness.vllm_loop._target_worker",
        "--mode",
        "e2e",
        "--target",
        str(spec.target_path),
        "--result-json",
        str(worker_json),
        "--prefill-repeats",
        "1",
        "--decode-repeats",
        "1",
        "--nvtx-window",
    ]
    rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
    if rc is None:
        return (None, f"nsys profile timed out after {timeout_s:.0f}s")
    if rc != 0 or not rep_file.is_file():
        tail = (stderr or stdout).strip()[-1200:]
        return (None, f"nsys profile failed (rc={rc}): {tail}")

    export_cmd = [
        nsys_bin,
        "export",
        "--type=sqlite",
        "--force-overwrite=true",
        "-o",
        str(sqlite_file),
        str(rep_file),
    ]
    rc2, out2, err2 = run_isolated(export_cmd, env=env, timeout_s=300.0)
    if rc2 != 0 or not sqlite_file.is_file():
        tail = (err2 or out2).strip()[-800:]
        return (None, f"nsys export failed (rc={rc2}): {tail}")

    try:
        return (parse_nsys_sqlite(sqlite_file), "")
    except Exception as exc:
        return (None, f"Failed to parse nsys SQLite: {exc}")


def _run_trace_track(
    spec: TargetSpec,
    *,
    output_dir: Path,
    timeout_s: float,
) -> tuple[
    list[dict[str, object]],
    dict[str, list[dict[str, object]]],
    list[dict[str, object]],
    list[dict[str, object]],
    str,
]:
    with tempfile.TemporaryDirectory(prefix="kh_disc_plugin_") as tmp:
        tmp_dir = Path(tmp)
        plugin_dir = tmp_dir / "plugin"
        plugin_name = write_discovery_plugin(plugin_dir)
        cache_root = tmp_dir / "cache"
        result_json = output_dir / "trace_worker.json"

        env = build_target_env(
            spec,
            plugin_dir=plugin_dir,
            plugin_name=plugin_name,
            cache_root=cache_root,
            single_process=True,
            extra_env={"KH_DISCOVERY_OUT_DIR": str(output_dir)},
        )
        cmd = [
            str(spec.vllm_python),
            "-m",
            "KernelHarness.vllm_loop._target_worker",
            "--mode",
            "trace",
            "--target",
            str(spec.target_path),
            "--result-json",
            str(result_json),
            "--discovery-dir",
            str(output_dir),
        ]
        rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
        if rc is None:
            return ([], {}, [], [], f"Trace discovery timed out after {timeout_s:.0f}s")
        if rc != 0:
            err_msg = (stderr or stdout).strip()[-1200:]
            if result_json.is_file():
                try:
                    data = json.loads(result_json.read_text(encoding="utf-8"))
                    err_msg = str(data.get("error") or err_msg)
                except Exception:
                    pass
            return ([], {}, [], [], f"Trace discovery failed (rc={rc}): {err_msg}")

    def _load_json(name: str, default: object) -> object:
        p = output_dir / name
        if not p.is_file():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    inventory = _load_json("inventory.json", [])
    shapes = _load_json("shapes.json", {})
    torch_prof = _load_json("torch_prof.json", [])
    fx_graphs: list[dict[str, object]] = []
    fx_path = output_dir / "fx_graphs.jsonl"
    if fx_path.is_file():
        for line in fx_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                fx_graphs.append(json.loads(line))
    return (
        inventory if isinstance(inventory, list) else [],
        shapes if isinstance(shapes, dict) else {},
        fx_graphs,
        torch_prof if isinstance(torch_prof, list) else [],
        "",
    )


def run_discovery(
    spec: TargetSpec,
    *,
    output_dir: str | Path,
    nsys_bin: str | None = None,
    timeout_s: float = 900.0,
    run_trace: bool = True,
) -> DiscoveryReport:
    """Run dual-track discovery (nsys GPU timing + FX/inventory/shape trace)."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    resolved_nsys = find_nsys_binary(nsys_bin)
    if resolved_nsys is None:
        nsys_report, nsys_err = (None, "nsys binary not found")
    else:
        nsys_report, nsys_err = _run_nsys_track(
            spec, output_dir=out_dir, nsys_bin=resolved_nsys, timeout_s=timeout_s
        )

    inventory: list[dict[str, object]] = []
    shapes: dict[str, list[dict[str, object]]] = {}
    fx_graphs: list[dict[str, object]] = []
    torch_prof: list[dict[str, object]] = []
    trace_err = ""
    if run_trace:
        inventory, shapes, fx_graphs, torch_prof, trace_err = _run_trace_track(
            spec, output_dir=out_dir, timeout_s=timeout_s
        )

    report = DiscoveryReport(
        target_name=spec.name,
        target_path=str(spec.target_path),
        vllm_python=str(spec.vllm_python),
        nsys=nsys_report,
        inventory=inventory,
        shapes=shapes,
        fx_graphs=fx_graphs,
        torch_prof=torch_prof,
        nsys_error=nsys_err,
        trace_error=trace_err,
    )
    (out_dir / "discovery_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_dir / "discovery_report.md").write_text(
        format_discovery_markdown(report), encoding="utf-8"
    )
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run vLLM dual-track hotspot discovery.")
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--vllm-python", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skip-trace", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    spec = load_target_spec(ns.target, ns.vllm_python)
    report = run_discovery(spec, output_dir=ns.out, run_trace=not ns.skip_trace)
    print(format_discovery_markdown(report))
    if not report.ok:
        print(f"nsys error: {report.nsys_error}", file=sys.stderr)
        return 1
    if report.trace_error:
        print(f"trace warning: {report.trace_error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
