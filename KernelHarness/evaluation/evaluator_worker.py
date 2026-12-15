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

_COMPARE_CHUNK_ELEMS = 16 * 1024 * 1024


def load_module(path: Path, module_name: str) -> ModuleType:
    """Load a Python file as a module and register it in `sys.modules`."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _seed_all(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _fail(
    stage: str,
    error: str,
    *,
    max_abs_diff: float | None = None,
    max_rel_diff: float | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {"passed": False, "stage": stage, "error": error}
    if max_abs_diff is not None:
        payload["max_abs_diff"] = max_abs_diff
    if max_rel_diff is not None:
        payload["max_rel_diff"] = max_rel_diff
    return payload


def _default_tolerances(dtype: object) -> tuple[float, float]:
    import torch

    if dtype in (torch.bfloat16, torch.float16):
        return (2e-2, 2e-2)
    if dtype in (torch.float32, torch.float64):
        return (1e-4, 1e-4)
    return (0.0, 0.0)


def _to_cuda(items: Sequence[object], *, clone_cuda: bool = False) -> list[object]:
    import torch

    out: list[object] = []
    for item in items:
        if not torch.is_tensor(item):
            out.append(item)
        elif item.is_cuda:
            out.append(item.clone() if clone_cuda else item)
        else:
            out.append(item.to("cuda"))
    return out


def _as_output_tuple(out: object) -> tuple[object, ...]:
    if isinstance(out, (tuple, list)):
        return tuple(out)
    return (out,)


def flush_l2_cache() -> None:
    import torch

    l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
    flush_bytes = max(int(l2_bytes * 3), 32 * 1024 * 1024)
    torch.empty(flush_bytes, dtype=torch.uint8, device="cuda").zero_()


def _benchmark_cuda(
    fn: Callable[..., object],
    inputs: Sequence[object],
    *,
    warmup: int,
    repeat: int,
) -> float:
    """Measure median GPU kernel latency in ms with dynamic L2 cache flushing."""
    import torch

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
            flush_l2_cache()
            start_ev.record()
            _ = fn(*inputs)
            end_ev.record()
    torch.cuda.synchronize()

    times_ms = [start_ev.elapsed_time(end_ev) for start_ev, end_ev in events]
    return float(statistics.median(times_ms))


def _compare_outputs(
    ref_tensors: object,
    cand_tensors: object,
    *,
    label: str,
    atol: float | None,
    rtol: float | None,
) -> tuple[str | None, float, float]:
    """Compare reference and candidate outputs; return `(error, max_abs, max_rel)`."""
    import torch

    ref_tensors = _as_output_tuple(ref_tensors)
    cand_tensors = _as_output_tuple(cand_tensors)
    if len(ref_tensors) != len(cand_tensors):
        msg = (
            f"Output count mismatch on {label}: "
            f"expected {len(ref_tensors)}, got {len(cand_tensors)}"
        )
        return (msg, 0.0, 0.0)

    worst_abs, worst_rel = 0.0, 0.0
    for idx, (ref_t, cand_t) in enumerate(zip(ref_tensors, cand_tensors, strict=True)):
        prefix = f"{label} output[{idx}]"
        if not torch.is_tensor(cand_t):
            return (f"Output[{idx}] on {label} is not a Tensor", worst_abs, worst_rel)
        for name, expected, got in (
            ("Shape", tuple(ref_t.shape), tuple(cand_t.shape)),
            ("Device", ref_t.device, cand_t.device),
            ("Dtype", ref_t.dtype, cand_t.dtype),
        ):
            if got != expected:
                msg = f"{name} mismatch on {prefix}: expected {expected}, got {got}"
                return (msg, worst_abs, worst_rel)
        default_a, default_r = _default_tolerances(ref_t.dtype)
        tol_a = default_a if atol is None else atol
        tol_r = default_r if rtol is None else rtol

        max_abs, max_rel = 0.0, 0.0
        ref_all_finite = True
        cand_all_finite = True
        all_close = True
        numel = ref_t.numel()
        if numel:
            ref_flat = ref_t.reshape(-1)
            cand_flat = cand_t.reshape(-1)
            for start in range(0, numel, _COMPARE_CHUNK_ELEMS):
                end = min(start + _COMPARE_CHUNK_ELEMS, numel)
                r_chunk = ref_flat[start:end]
                c_chunk = cand_flat[start:end]
                if ref_all_finite and not bool(torch.isfinite(r_chunk).all()):
                    ref_all_finite = False
                if cand_all_finite and not bool(torch.isfinite(c_chunk).all()):
                    cand_all_finite = False
                if all_close and not bool(
                    torch.allclose(c_chunk, r_chunk, atol=tol_a, rtol=tol_r)
                ):
                    all_close = False
                diff = (c_chunk.float() - r_chunk.float()).abs_()
                max_abs = max(max_abs, float(diff.max().item()))
                denom = r_chunk.float().abs().add_(1e-8)
                max_rel = max(max_rel, float(diff.div_(denom).max().item()))

        if ref_all_finite and not cand_all_finite:
            return (f"Non-finite (NaN/Inf) output on {prefix}", worst_abs, worst_rel)

        worst_abs, worst_rel = max(worst_abs, max_abs), max(worst_rel, max_rel)
        if not all_close:
            msg = (
                f"Value mismatch on {prefix}: "
                f"max_abs_diff={max_abs:.6g}, max_rel_diff={max_rel:.6g} "
                f"(atol={tol_a}, rtol={tol_r})"
            )
            return (msg, worst_abs, worst_rel)

    return (None, worst_abs, worst_rel)


def _verify_correctness(
    task_mod: ModuleType,
    ref_model: Callable[..., object],
    cand_model: Callable[..., object],
    *,
    seeds: Sequence[int],
    atol: float | None,
    rtol: float | None,
) -> tuple[dict[str, object] | None, float, float]:
    """Run both models across seeds, releasing inputs/outputs promptly to cap VRAM.

    Returns `(failure_payload, max_abs_diff, max_rel_diff)`.
    """
    import torch

    worst_abs, worst_rel = 0.0, 0.0

    for seed in seeds:
        label = f"seed={seed}"
        _seed_all(seed)
        raw_inputs = list(task_mod.get_inputs())
        ref_inputs = _to_cuda(raw_inputs, clone_cuda=True)

        with torch.no_grad():
            ref_out = ref_model(*ref_inputs)
        torch.cuda.synchronize()
        del ref_inputs

        cand_inputs = _to_cuda(raw_inputs)
        del raw_inputs
        try:
            with torch.no_grad():
                cand_out = cand_model(*cand_inputs)
            torch.cuda.synchronize()
        except Exception:
            err_msg = f"Candidate failed on {label}:\n{traceback.format_exc()}"
            return (_fail("runtime", err_msg), worst_abs, worst_rel)
        finally:
            del cand_inputs

        err, case_abs, case_rel = _compare_outputs(
            ref_out, cand_out, label=label, atol=atol, rtol=rtol
        )
        del ref_out, cand_out
        torch.cuda.empty_cache()
        worst_abs = max(worst_abs, case_abs)
        worst_rel = max(worst_rel, case_rel)
        if err is not None:
            failure = _fail(
                "correctness", err, max_abs_diff=worst_abs, max_rel_diff=worst_rel
            )
            return (failure, worst_abs, worst_rel)

    return (None, worst_abs, worst_rel)


def run_evaluate(
    *,
    task_path: Path,
    kernel_path: Path,
    seeds: Sequence[int],
    atol: float | None,
    rtol: float | None,
    warmup: int,
    repeat: int,
    benchmark: bool,
) -> dict[str, object]:
    """Verify candidate ModelNew correctness across seeds and optionally benchmark."""
    try:
        task_mod = load_module(task_path, "_KernelHarness_eval_task")
        cand_mod = load_module(kernel_path, "_KernelHarness_eval_candidate")
    except Exception:
        return _fail("compile", traceback.format_exc())

    if not hasattr(cand_mod, "ModelNew"):
        return _fail("compile", "Candidate module does not export `ModelNew`")

    try:
        init_seed = seeds[0] if seeds else 0
        _seed_all(init_seed)
        init_inputs = list(task_mod.get_init_inputs())
        ref_model = task_mod.Model(*init_inputs).to("cuda").eval()

        _seed_all(init_seed)
        cand_model = cand_mod.ModelNew(*init_inputs).to("cuda").eval()
        if ref_state := ref_model.state_dict():
            cand_model.load_state_dict(ref_state, strict=True)
    except Exception:
        return _fail("init", traceback.format_exc())

    failure, worst_abs, worst_rel = _verify_correctness(
        task_mod,
        ref_model,
        cand_model,
        seeds=seeds,
        atol=atol,
        rtol=rtol,
    )
    del ref_model
    if failure is not None:
        return failure

    median_ms: float | None = None
    if benchmark:
        try:
            _seed_all(init_seed)
            bench_inputs = _to_cuda(list(task_mod.get_inputs()))
            median_ms = _benchmark_cuda(
                cand_model, bench_inputs, warmup=warmup, repeat=repeat
            )
        except Exception:
            return _fail(
                "runtime",
                f"Benchmark failed:\n{traceback.format_exc()}",
                max_abs_diff=worst_abs,
                max_rel_diff=worst_rel,
            )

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
) -> dict[str, object]:
    """Measure PyTorch Eager and torch.compile median latencies in ms."""
    import torch

    try:
        task_mod = load_module(task_path, "_KernelHarness_eval_task")
        _seed_all(seed)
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
        description="Subprocess GPU worker for kernel evaluation and benchmarking."
    )
    parser.add_argument(
        "--mode", choices=("evaluate", "baseline"), required=True, help="Worker mode"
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
        "--seeds", default="0,1,2", help="Comma-separated random seeds for evaluation"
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
    if ns.mode == "evaluate":
        if ns.kernel is None:
            payload = _fail("error", "--kernel is required in evaluate mode")
        else:
            payload = run_evaluate(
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
