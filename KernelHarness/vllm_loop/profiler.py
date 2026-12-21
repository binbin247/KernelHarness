"""Dual-track vLLM discovery profiler: nsys (CUDA Graph GPU timings) + FX/shapes."""

from __future__ import annotations

import argparse
import contextlib
import json
import sqlite3
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from KernelHarness.evaluation.evaluator import run_isolated
from KernelHarness.profiling.profiler import find_cuda_tool
from KernelHarness.vllm_loop.e2e import (
    TargetSpec,
    build_target_env,
    load_target_spec,
    write_general_plugin_dist_info,
)

DISCOVERY_PLUGIN_NAME = "kh_discovery"

_DISCOVERY_PLUGIN_SOURCE = r"""
from __future__ import annotations

import json
import os
from pathlib import Path

_REGISTERED = False


def _serialize_node(node) -> dict[str, object]:
    val = (getattr(node, "meta", {}) or {}).get("val")
    shapes: list[object] = []
    dtypes: list[str] = []

    def _collect(item) -> None:
        if hasattr(item, "shape") and hasattr(item, "dtype"):
            shapes.append([str(d) for d in item.shape])
            dtypes.append(str(item.dtype))
        elif isinstance(item, (list, tuple)):
            for sub in item:
                _collect(sub)

    if val is not None:
        _collect(val)
    args_repr = [
        f"%{a.name}" if hasattr(a, "name") and hasattr(a, "op") else repr(a)[:80]
        for a in getattr(node, "args", ())
    ]
    return {
        "name": str(getattr(node, "name", "")),
        "op": str(getattr(node, "op", "")),
        "target": str(getattr(node, "target", "")),
        "args": args_repr[:8],
        "shapes": shapes[:4],
        "dtypes": dtypes[:4],
    }


def _install_fx_dumper() -> None:
    from vllm.compilation.passes.inductor_pass import InductorPass, get_pass_context
    from vllm.compilation.passes.pass_manager import PostGradPassManager

    if getattr(PostGradPassManager, "_kh_discovery_wrapped", False):
        return

    class _KhFxDumpPass(InductorPass):
        def uuid(self) -> str:
            return "kh_discovery_fx_dump_v1"

        def __call__(self, graph) -> None:
            if not (out_dir := os.environ.get("KH_DISCOVERY_OUT_DIR")):
                return
            try:
                compile_range = str(get_pass_context().compile_range)
            except Exception:
                compile_range = "unknown"
            nodes = [_serialize_node(n) for n in graph.nodes]
            out_path = Path(out_dir) / "fx_graphs.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "compile_range": compile_range,
                            "num_nodes": len(nodes),
                            "nodes": nodes,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    orig_configure = PostGradPassManager.configure

    def _wrapped_configure(self, config) -> None:
        orig_configure(self, config)
        if not any(type(p).__name__ == "_KhFxDumpPass" for p in self.passes):
            self.add(_KhFxDumpPass())

    PostGradPassManager.configure = _wrapped_configure
    PostGradPassManager._kh_discovery_wrapped = True


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    if os.environ.get("KH_DISCOVERY_OUT_DIR"):
        _install_fx_dumper()
"""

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


def write_discovery_plugin(plugin_dir: Path) -> str:
    """Create a temporary `vllm.general_plugins` package for FX graph discovery."""
    plugin_dir.mkdir(parents=True, exist_ok=True)
    write_general_plugin_dist_info(
        plugin_dir,
        dist_name=DISCOVERY_PLUGIN_NAME,
        entry_name=DISCOVERY_PLUGIN_NAME,
        entry_target=f"{DISCOVERY_PLUGIN_NAME}_plugin:register",
    )
    (plugin_dir / f"{DISCOVERY_PLUGIN_NAME}_plugin.py").write_text(
        _DISCOVERY_PLUGIN_SOURCE.lstrip(), encoding="utf-8"
    )
    return DISCOVERY_PLUGIN_NAME


def find_nsys_binary(explicit: str | None = None) -> str | None:
    """Locate the Nsight Systems CLI binary."""
    return find_cuda_tool("nsys", explicit)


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


def _shorten(name: str, max_len: int = 120) -> str:
    clean = " ".join(name.split())
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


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
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> NsysReport:
        return cls(
            total_gpu_ms=float(raw["total_gpu_ms"]),  # type: ignore[arg-type]
            total_kernel_calls=int(raw["total_kernel_calls"]),  # type: ignore[arg-type]
            category_ms={k: float(v) for k, v in raw["category_ms"].items()},  # type: ignore[union-attr]
            kernels=tuple(KernelStat(**k) for k in raw["kernels"]),  # type: ignore[union-attr]
            stage_totals_ms={k: float(v) for k, v in raw["stage_totals_ms"].items()},  # type: ignore[union-attr]
            stage_kernels={
                st: tuple(KernelStat(**k) for k in kl)
                for st, kl in raw["stage_kernels"].items()  # type: ignore[union-attr]
            },
            chains=tuple(
                KernelChain(
                    kernels=tuple(c["kernels"]),
                    categories=tuple(c["categories"]),
                    occurrences=int(c["occurrences"]),
                    total_ms=float(c["total_ms"]),
                    mean_us=float(c["mean_us"]),
                )
                for c in raw.get("chains", [])  # type: ignore[union-attr]
            ),
        )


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
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> DiscoveryReport:
        nsys_raw = raw.get("nsys")
        return cls(
            target_name=str(raw["target_name"]),
            target_path=str(raw["target_path"]),
            vllm_python=str(raw["vllm_python"]),
            nsys=NsysReport.from_dict(nsys_raw)
            if isinstance(nsys_raw, Mapping)
            else None,
            inventory=list(raw.get("inventory", [])),  # type: ignore[arg-type]
            shapes=dict(raw.get("shapes", {})),  # type: ignore[arg-type]
            fx_graphs=list(raw.get("fx_graphs", [])),  # type: ignore[arg-type]
            torch_prof=list(raw.get("torch_prof", [])),  # type: ignore[arg-type]
            nsys_error=str(raw.get("nsys_error", "")),
            trace_error=str(raw.get("trace_error", "")),
        )


def _aggregate_rows(
    rows: Sequence[tuple[str, str, int, str, str]],
) -> tuple[float, dict[str, float], tuple[KernelStat, ...]]:
    total_ns = sum(r[2] for r in rows)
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
        stats.append(
            KernelStat(
                name=name,
                short_name=_shorten(items[0][0] or name),
                category=cat,
                total_ms=round(k_ns / 1e6, 4),
                pct_total=round(k_ns / total_ns * 100.0, 2) if total_ns > 0 else 0.0,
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
    return (round(total_ns / 1e6, 4), cat_ms, tuple(stats))


def _extract_chains(
    timeline: Sequence[tuple[int, int, str, str]],
    *,
    max_gap_ns: int = 80_000,
    min_occurrences: int = 4,
    top_n: int = 20,
) -> tuple[KernelChain, ...]:
    counts: Counter[tuple[str, ...]] = Counter()
    dur_ns: dict[tuple[str, ...], int] = defaultdict(int)
    cats: dict[tuple[str, ...], tuple[str, ...]] = {}
    n = len(timeline)

    for i in range(n):
        if not is_triton_optimizable(timeline[i][3]):
            continue
        for length in (2, 3):
            if i + length > n:
                continue
            win = timeline[i : i + length]
            if not all(is_triton_optimizable(w[3]) for w in win):
                continue
            if any(win[j + 1][0] - win[j][1] > max_gap_ns for j in range(length - 1)):
                continue
            names = tuple(w[2] for w in win)
            if len(set(names)) == 1:
                continue
            counts[names] += 1
            dur_ns[names] += sum(w[1] - w[0] for w in win)
            cats[names] = tuple(w[3] for w in win)

    chains = [
        KernelChain(
            kernels=names,
            categories=cats[names],
            occurrences=occ,
            total_ms=round(dur_ns[names] / 1e6, 4),
            mean_us=round(dur_ns[names] / occ / 1e3, 2),
        )
        for names, occ in counts.items()
        if occ >= min_occurrences
    ]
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
    if not {"start", "end"} <= cols:
        return windows

    has_text, has_id = "text" in cols, "textId" in cols
    sel = [
        "start",
        "end",
        *(["text"] if has_text else []),
        *(["textId"] if has_id else []),
    ]
    for row in conn.execute(
        f"SELECT {', '.join(sel)} FROM NVTX_EVENTS WHERE end IS NOT NULL"
    ):
        start_ns, end_ns = int(row[0]), int(row[1])
        idx = 2
        label = ""
        if has_text:
            label = str(row[idx] or "")
            idx += 1
        if not label and has_id and row[idx] is not None:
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
            "SELECT start, end, shortName, demangledName, "
            "gridX, gridY, gridZ, blockX, blockY, blockZ "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start ASC"
        ).fetchall()

    all_rows: list[tuple[str, str, int, str, str]] = []
    stage_rows: dict[str, list[tuple[str, str, int, str, str]]] = defaultdict(list)
    timeline: list[tuple[int, int, str, str]] = []

    for s_ns, e_ns, short_id, dem_id, gx, gy, gz, bx, by, bz in k_rows:
        dur_ns = int(e_ns) - int(s_ns)
        if dur_ns <= 0:
            continue
        short = strings.get(int(short_id), "") if short_id is not None else ""
        dem = strings.get(int(dem_id), "") if dem_id is not None else ""
        name = dem or short or f"kernel_{short_id}"
        rec = (name, short or name, dur_ns, f"({gx},{gy},{gz})", f"({bx},{by},{bz})")
        all_rows.append(rec)
        timeline.append(
            (int(s_ns), int(e_ns), _shorten(short or name, 72), categorize_kernel(name))
        )
        mid = (int(s_ns) + int(e_ns)) // 2
        for stage, intervals in stage_windows.items():
            if any(lo <= mid <= hi for lo, hi in intervals):
                stage_rows[stage].append(rec)

    total_ms, cat_ms, kernels = _aggregate_rows(all_rows)
    stage_totals: dict[str, float] = {}
    stage_kernels: dict[str, tuple[KernelStat, ...]] = {}
    for stage, srows in stage_rows.items():
        s_ms, _, s_stats = _aggregate_rows(srows)
        stage_totals[stage] = s_ms
        stage_kernels[stage] = s_stats[:30]

    return NsysReport(
        total_gpu_ms=total_ms,
        total_kernel_calls=len(all_rows),
        category_ms=cat_ms,
        kernels=kernels[:80],
        stage_totals_ms=stage_totals,
        stage_kernels=stage_kernels,
        chains=_extract_chains(timeline),
    )


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    out.extend("| " + " | ".join(r) + " |" for r in rows)
    return out


def format_discovery_markdown(report: DiscoveryReport) -> str:
    """Render a compact Markdown summary of a DiscoveryReport."""
    lines = [
        f"# vLLM Discovery Report — `{report.target_name}`",
        "",
        f"- Target: `{report.target_path}` | Python: `{report.vllm_python}`",
    ]
    if ns := report.nsys:
        lines.extend(
            [
                (
                    f"- Total GPU Time: **{ns.total_gpu_ms:.2f} ms** "
                    f"({ns.total_kernel_calls} launches)"
                ),
                "",
                "## GPU Time by Category",
                "",
                *_md_table(
                    ("Category", "Time (ms)", "Share", "Optimizable"),
                    [
                        (
                            f"`{cat}`",
                            f"{ms:.2f}",
                            (
                                f"{ms / ns.total_gpu_ms * 100.0:.1f}%"
                                if ns.total_gpu_ms
                                else "0.0%"
                            ),
                            "Yes" if is_triton_optimizable(cat) else "No",
                        )
                        for cat, ms in ns.category_ms.items()
                    ],
                ),
            ]
        )
        if ns.stage_totals_ms:
            lines.extend(
                [
                    "",
                    "## GPU Time by Stage",
                    *(
                        f"- `{st}`: **{ms:.2f} ms**"
                        for st, ms in ns.stage_totals_ms.items()
                    ),
                ]
            )
        opt_k = [k for k in ns.kernels if is_triton_optimizable(k.category)][:25]
        lines.extend(
            [
                "",
                "## Top Non-GEMM / Non-Attention Kernels",
                "",
                *_md_table(
                    (
                        "#",
                        "Category",
                        "Total (ms)",
                        "Share",
                        "Calls",
                        "Mean (µs)",
                        "Kernel",
                    ),
                    [
                        (
                            str(i),
                            f"`{k.category}`",
                            f"{k.total_ms:.3f}",
                            f"{k.pct_total:.2f}%",
                            str(k.calls),
                            f"{k.mean_us:.1f}",
                            f"`{k.short_name}`",
                        )
                        for i, k in enumerate(opt_k, 1)
                    ],
                ),
            ]
        )
        if ns.chains:
            lines.extend(
                [
                    "",
                    "## Top Repeated Kernel Chains (Fusion Candidates)",
                    "",
                    *_md_table(
                        ("#", "Occ", "Total (ms)", "Mean (µs)", "Chain"),
                        [
                            (
                                str(i),
                                str(c.occurrences),
                                f"{c.total_ms:.3f}",
                                f"{c.mean_us:.1f}",
                                " -> ".join(f"`{k}`" for k in c.kernels),
                            )
                            for i, c in enumerate(ns.chains[:15], 1)
                        ],
                    ),
                ]
            )
    custom_ops = [
        m
        for m in report.inventory
        if m.get("is_custom_op") or m.get("is_pluggable_layer")
    ]
    if custom_ops:
        lines.extend(
            [
                "",
                f"## Registered vLLM CustomOps ({len(custom_ops)} unique)",
                "",
                *_md_table(
                    ("Class", "Registered", "Count", "Triton", "Sample Path"),
                    [
                        (
                            f"`{m['class_name']}`",
                            f"`{m.get('registered_name', '')}`",
                            str(m["count"]),
                            str(m.get("uses_triton_hint", False)),
                            f"`{m['sample_path']}`",
                        )
                        for m in custom_ops[:30]
                    ],
                ),
            ]
        )
    return "\n".join(lines) + "\n"


def _run_nsys_track(
    spec: TargetSpec, *, output_dir: Path, nsys_bin: str, timeout_s: float
) -> tuple[NsysReport | None, str]:
    rep_base = output_dir / "vllm_profile"
    rep_file, sqlite_file = (
        Path(f"{rep_base}.nsys-rep"),
        output_dir / "vllm_profile.sqlite",
    )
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
        str(output_dir / "nsys_worker.json"),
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
        return (
            None,
            f"nsys profile failed (rc={rc}): {(stderr or stdout).strip()[-1200:]}",
        )

    rc2, out2, err2 = run_isolated(
        [
            nsys_bin,
            "export",
            "--type=sqlite",
            "--force-overwrite=true",
            "-o",
            str(sqlite_file),
            str(rep_file),
        ],
        env=env,
        timeout_s=300.0,
    )
    if rc2 != 0 or not sqlite_file.is_file():
        return (None, f"nsys export failed (rc={rc2}): {(err2 or out2).strip()[-800:]}")
    try:
        return (parse_nsys_sqlite(sqlite_file), "")
    except Exception as exc:
        return (None, f"Failed to parse nsys SQLite: {exc}")


def _run_trace_track(
    spec: TargetSpec, *, output_dir: Path, timeout_s: float
) -> tuple[
    list[dict[str, object]],
    dict[str, list[dict[str, object]]],
    list[dict[str, object]],
    list[dict[str, object]],
    str,
]:
    with tempfile.TemporaryDirectory(prefix="kh_disc_plugin_") as tmp:
        tmp_dir = Path(tmp)
        plugin_name = write_discovery_plugin(tmp_dir / "plugin")
        result_json = output_dir / "trace_worker.json"
        env = build_target_env(
            spec,
            plugin_dir=tmp_dir / "plugin",
            plugin_name=plugin_name,
            cache_root=tmp_dir / "cache",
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
            err = (stderr or stdout).strip()[-1200:]
            if result_json.is_file():
                with contextlib.suppress(Exception):
                    raw_err = json.loads(result_json.read_text(encoding="utf-8"))
                    err = str(raw_err.get("error") or err)
            return ([], {}, [], [], f"Trace discovery failed (rc={rc}): {err}")

    def _load(name: str, default: object) -> object:
        p = output_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else default

    fx_path = output_dir / "fx_graphs.jsonl"
    fx_graphs = (
        [
            json.loads(ln)
            for ln in fx_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if fx_path.is_file()
        else []
    )
    inv, shp, prof = (
        _load("inventory.json", []),
        _load("shapes.json", {}),
        _load("torch_prof.json", []),
    )
    return (
        inv if isinstance(inv, list) else [],
        shp if isinstance(shp, dict) else {},
        fx_graphs,
        prof if isinstance(prof, list) else [],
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
    if (resolved := find_nsys_binary(nsys_bin)) is None:
        nsys_rep, nsys_err = (None, "nsys binary not found")
    else:
        nsys_rep, nsys_err = _run_nsys_track(
            spec, output_dir=out_dir, nsys_bin=resolved, timeout_s=timeout_s
        )

    inv, shapes, fx_graphs, tprof, trace_err = (
        _run_trace_track(spec, output_dir=out_dir, timeout_s=timeout_s)
        if run_trace
        else ([], {}, [], [], "")
    )
    report = DiscoveryReport(
        target_name=spec.name,
        target_path=str(spec.target_path),
        vllm_python=str(spec.vllm_python),
        nsys=nsys_rep,
        inventory=inv,
        shapes=shapes,
        fx_graphs=fx_graphs,
        torch_prof=tprof,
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
    p = argparse.ArgumentParser(
        prog="KernelHarness.vllm_loop.profiler",
        description="Run dual-track vLLM hotspot discovery (nsys + FX/shapes).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--target", type=Path, required=True, help="Offline vLLM target script"
    )
    p.add_argument(
        "--vllm-python", type=Path, default=None, help="Target vLLM Python executable"
    )
    p.add_argument(
        "--out", type=Path, required=True, help="Output directory for discovery files"
    )
    p.add_argument("--nsys-bin", default=None, help="Explicit path to the nsys binary")
    p.add_argument(
        "--timeout-s", type=float, default=900.0, help="Per-track timeout in seconds"
    )
    p.add_argument(
        "--skip-trace",
        action="store_true",
        help="Run nsys track only and skip FX/inventory/shape trace",
    )
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    spec = load_target_spec(ns.target, ns.vllm_python)
    report = run_discovery(
        spec,
        output_dir=ns.out,
        nsys_bin=ns.nsys_bin,
        timeout_s=ns.timeout_s,
        run_trace=not ns.skip_trace,
    )
    print(format_discovery_markdown(report))
    if not report.ok:
        print(f"nsys error: {report.nsys_error}", file=sys.stderr)
        return 1
    if report.trace_error:
        print(f"trace warning: {report.trace_error}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
