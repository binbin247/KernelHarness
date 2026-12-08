"""Subprocess GPU worker for correctness verification and CUDA benchmarking."""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import traceback
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


def _import_module(path: Path, module_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _default_tolerances(dtype: Any) -> tuple[float, float]:
    import torch

    if dtype in (torch.bfloat16, torch.float16):
        return (2e-2, 2e-2)
    if dtype in (torch.float32, torch.float64):
        return (1e-4, 1e-4)
    return (0.0, 0.0)


def _to_cuda(items: Sequence[Any]) -> list[Any]:
    import torch

    return [t.to("cuda") if torch.is_tensor(t) else t for t in items]


def _clone_inputs(items: Sequence[Any]) -> list[Any]:
    import torch

    return [t.clone() if torch.is_tensor(t) else t for t in items]


def _normalize_outputs(out: Any) -> tuple[Any, ...]:
    if isinstance(out, (tuple, list)):
        return tuple(out)
    return (out,)


def _collect_edge_cases(task_mod: ModuleType) -> list[tuple[str, list[Any]]]:
    import torch

    if not hasattr(task_mod, "get_edge_inputs"):
        return []
    raw = task_mod.get_edge_inputs()
    if not raw:
        return []
    # Support either a single input-list `[tensor, ...]` or a list of input-lists
    if isinstance(raw, (list, tuple)) and all(
        isinstance(case, (list, tuple)) for case in raw
    ):
        return [(f"edge[{i}]", list(case)) for i, case in enumerate(raw)]
    if isinstance(raw, (list, tuple)) and any(torch.is_tensor(x) for x in raw):
        return [("edge[0]", list(raw))]
    return []


def _benchmark_cuda(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    *,
    warmup: int,
    repeat: int,
) -> float:
    """Measure median GPU kernel latency in ms with dynamic L2 cache flushing."""
    import torch

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    flush_bytes = max(int(l2_bytes * 3), 32 * 1024 * 1024)
    flush_buf = torch.empty(flush_bytes, dtype=torch.uint8, device="cuda")

    with torch.no_grad():
        for _ in range(warmup):
            _ = fn(*inputs)
    torch.cuda.synchronize()

    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeat)
    ]
    with torch.no_grad():
        for start_ev, end_ev in events:
            flush_buf.zero_()
            start_ev.record()
            _ = fn(*inputs)
            end_ev.record()
    torch.cuda.synchronize()

    times_ms = [start_ev.elapsed_time(end_ev) for start_ev, end_ev in events]
    return float(statistics.median(times_ms))


def run_verify(
    *,
    task_path: Path,
    kernel_path: Path,
    seeds: Sequence[int],
    atol: float | None,
    rtol: float | None,
    warmup: int,
    repeat: int,
    benchmark: bool,
) -> dict[str, Any]:
    """Verify candidate ModelNew correctness across seeds and optionally benchmark."""
    import torch

    try:
        task_mod = _import_module(task_path, "_nano_verify_task")
        cand_mod = _import_module(kernel_path, "_nano_verify_candidate")
    except Exception:
        return {"passed": False, "stage": "compile", "error": traceback.format_exc()}

    if not hasattr(cand_mod, "ModelNew"):
        return {
            "passed": False,
            "stage": "compile",
            "error": "Candidate module does not export `ModelNew`",
        }

    try:
        init_seed = seeds[0] if seeds else 0
        torch.manual_seed(init_seed)
        torch.cuda.manual_seed_all(init_seed)
        init_inputs = list(task_mod.get_init_inputs())
        ref_model = task_mod.Model(*init_inputs).to("cuda").eval()

        torch.manual_seed(init_seed)
        torch.cuda.manual_seed_all(init_seed)
        cand_model = cand_mod.ModelNew(*init_inputs).to("cuda").eval()
        if ref_state := ref_model.state_dict():
            cand_model.load_state_dict(ref_state, strict=True)
    except Exception:
        return {"passed": False, "stage": "init", "error": traceback.format_exc()}

    cases: list[tuple[str, list[Any]]] = []
    for seed in seeds:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cases.append((f"seed={seed}", list(task_mod.get_inputs())))
    cases.extend(_collect_edge_cases(task_mod))

    worst_abs = 0.0
    worst_rel = 0.0
    bench_inputs: list[Any] | None = None

    for label, raw_inputs in cases:
        gpu_inputs = _to_cuda(raw_inputs)
        if bench_inputs is None:
            bench_inputs = _clone_inputs(gpu_inputs)
        cand_inputs = _clone_inputs(gpu_inputs)

        with torch.no_grad():
            ref_out = ref_model(*gpu_inputs)
        torch.cuda.synchronize()

        try:
            with torch.no_grad():
                cand_out = cand_model(*cand_inputs)
            torch.cuda.synchronize()
        except Exception:
            return {
                "passed": False,
                "stage": "runtime",
                "error": f"Candidate failed on {label}:\n{traceback.format_exc()}",
            }

        ref_tensors = _normalize_outputs(ref_out)
        cand_tensors = _normalize_outputs(cand_out)
        if len(ref_tensors) != len(cand_tensors):
            return {
                "passed": False,
                "stage": "correctness",
                "error": (
                    f"Output count mismatch on {label}: "
                    f"expected {len(ref_tensors)}, got {len(cand_tensors)}"
                ),
            }

        for idx, (ref_t, cand_t) in enumerate(
            zip(ref_tensors, cand_tensors, strict=True)
        ):
            if not torch.is_tensor(cand_t):
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": f"Output[{idx}] on {label} is not a Tensor",
                }
            if cand_t.shape != ref_t.shape:
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": (
                        f"Shape mismatch on {label} output[{idx}]: "
                        f"expected {tuple(ref_t.shape)}, got {tuple(cand_t.shape)}"
                    ),
                }
            if cand_t.device != ref_t.device:
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": (
                        f"Device mismatch on {label} output[{idx}]: "
                        f"expected {ref_t.device}, got {cand_t.device}"
                    ),
                }
            if cand_t.dtype != ref_t.dtype:
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": (
                        f"Dtype mismatch on {label} output[{idx}]: "
                        f"expected {ref_t.dtype}, got {cand_t.dtype}"
                    ),
                }
            if torch.isfinite(ref_t).all() and not torch.isfinite(cand_t).all():
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": f"Non-finite (NaN/Inf) output on {label} output[{idx}]",
                }

            default_a, default_r = _default_tolerances(ref_t.dtype)
            tol_a = default_a if atol is None else atol
            tol_r = default_r if rtol is None else rtol

            diff = (cand_t.float() - ref_t.float()).abs()
            max_abs = float(diff.max().item()) if diff.numel() else 0.0
            denom = ref_t.float().abs() + 1e-8
            max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
            worst_abs = max(worst_abs, max_abs)
            worst_rel = max(worst_rel, max_rel)

            if not torch.allclose(cand_t, ref_t, atol=tol_a, rtol=tol_r):
                return {
                    "passed": False,
                    "stage": "correctness",
                    "error": (
                        f"Value mismatch on {label} output[{idx}]: "
                        f"max_abs_diff={max_abs:.6g}, max_rel_diff={max_rel:.6g} "
                        f"(atol={tol_a}, rtol={tol_r})"
                    ),
                    "max_abs_diff": worst_abs,
                    "max_rel_diff": worst_rel,
                }

    median_ms: float | None = None
    if benchmark and bench_inputs is not None:
        try:
            median_ms = _benchmark_cuda(
                cand_model, bench_inputs, warmup=warmup, repeat=repeat
            )
        except Exception:
            return {
                "passed": False,
                "stage": "runtime",
                "error": f"Benchmark failed:\n{traceback.format_exc()}",
                "max_abs_diff": worst_abs,
                "max_rel_diff": worst_rel,
            }

    return {
        "passed": True,
        "stage": "passed",
        "error": "",
        "max_abs_diff": worst_abs,
        "max_rel_diff": worst_rel,
        "median_ms": median_ms,
    }


def run_baseline(
    *,
    task_path: Path,
    seed: int,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    """Measure PyTorch Eager and torch.compile median latencies in ms."""
    import torch

    try:
        task_mod = _import_module(task_path, "_nano_verify_task")
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        init_inputs = list(task_mod.get_init_inputs())
        ref_model = task_mod.Model(*init_inputs).to("cuda").eval()
        inputs = _to_cuda(list(task_mod.get_inputs()))
        eager_ms = _benchmark_cuda(ref_model, inputs, warmup=warmup, repeat=repeat)
    except Exception:
        return {"eager_ms": None, "compile_ms": None, "error": traceback.format_exc()}

    compile_ms: float | None = None
    compile_error = ""
    try:
        compiled = torch.compile(ref_model)
        compile_ms = _benchmark_cuda(compiled, inputs, warmup=warmup, repeat=repeat)
    except Exception as exc:
        compile_error = str(exc)

    return {
        "eager_ms": eager_ms,
        "compile_ms": compile_ms,
        "error": "",
        "compile_error": compile_error,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Subprocess GPU worker for kernel verification and benchmarking."
    )
    parser.add_argument(
        "--mode", choices=("verify", "baseline"), required=True, help="Worker mode"
    )
    parser.add_argument(
        "--task", type=Path, required=True, help="Path to KernelBench task file"
    )
    parser.add_argument(
        "--kernel", type=Path, default=None, help="Path to candidate ModelNew file"
    )
    parser.add_argument(
        "--result-json", type=Path, required=True, help="Output JSON result path"
    )
    parser.add_argument(
        "--seeds", default="0,1,2", help="Comma-separated random seeds for verification"
    )
    parser.add_argument("--atol", type=float, default=None, help="Absolute tolerance")
    parser.add_argument("--rtol", type=float, default=None, help="Relative tolerance")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--repeat", type=int, default=50, help="Timed iterations")
    parser.add_argument(
        "--no-benchmark",
        action="store_true",
        help="Skip CUDA benchmarking after correctness passes",
    )
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    seeds = [int(s.strip()) for s in ns.seeds.split(",") if s.strip()]
    if ns.mode == "verify":
        if ns.kernel is None:
            payload: dict[str, Any] = {
                "passed": False,
                "stage": "error",
                "error": "--kernel is required in verify mode",
            }
        else:
            payload = run_verify(
                task_path=ns.task,
                kernel_path=ns.kernel,
                seeds=seeds or [0],
                atol=ns.atol,
                rtol=ns.rtol,
                warmup=ns.warmup,
                repeat=ns.repeat,
                benchmark=not ns.no_benchmark,
            )
    else:
        payload = run_baseline(
            task_path=ns.task,
            seed=seeds[0] if seeds else 0,
            warmup=ns.warmup,
            repeat=ns.repeat,
        )

    ns.result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
