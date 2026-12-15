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


def _verify_case(
    ref_model: Callable[..., object],
    cand_model: Callable[..., object],
    raw_inputs: Sequence[object],
    *,
    label: str,
    atol: float | None,
    rtol: float | None,
    worst_abs: float,
    worst_rel: float,
) -> tuple[dict[str, object] | None, float, float]:
    import torch

    ref_inputs = _to_cuda(raw_inputs, clone_cuda=True)
    with torch.no_grad():
        ref_out = ref_model(*ref_inputs)
    torch.cuda.synchronize()
    del ref_inputs

    cand_inputs = _to_cuda(raw_inputs, clone_cuda=True)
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


def _collect_benchmark_cases(
    task_mod: ModuleType, *, seed: int
) -> list[tuple[str, float, list[object]]]:
    _seed_all(seed)
    if callable(getter := getattr(task_mod, "get_benchmark_cases", None)):
        cases = [
            (str(name), float(weight), list(inputs))
            for name, weight, inputs in getter()
        ]
        if not cases or any(w <= 0 for _, w, _ in cases):
            raise ValueError(
                "get_benchmark_cases() must return non-empty positive weights"
            )
        return cases
    return [("default", 1.0, list(task_mod.get_inputs()))]


def _benchmark_cases(
    fn: Callable[..., object],
    cases: Sequence[tuple[str, float, Sequence[object]]],
    *,
    warmup: int,
    repeat: int,
) -> tuple[float, dict[str, float]]:
    per_shape: dict[str, float] = {}
    for name, _weight, raw_inputs in cases:
        cuda_inputs = _to_cuda(raw_inputs, clone_cuda=True)
        per_shape[name] = _benchmark_cuda(fn, cuda_inputs, warmup=warmup, repeat=repeat)
        del cuda_inputs
    total_w = sum(w for _, w, _ in cases)
    weighted_ms = sum(w * per_shape[name] for name, w, _ in cases) / total_w
    if len(cases) == 1 and cases[0][0] == "default":
        return (weighted_ms, {})
    return (weighted_ms, per_shape)


def _verify_correctness(
    task_mod: ModuleType,
    ref_model: Callable[..., object],
    cand_model: Callable[..., object],
    *,
    seeds: Sequence[int],
    atol: float | None,
    rtol: float | None,
) -> tuple[dict[str, object] | None, float, float]:
    """Run both models across seeds and optional extra shapes, releasing VRAM promptly.

    Returns `(failure_payload, max_abs_diff, max_rel_diff)`.
    """
    worst_abs, worst_rel = 0.0, 0.0

    for seed in seeds:
        _seed_all(seed)
        raw_inputs = list(task_mod.get_inputs())
        failure, worst_abs, worst_rel = _verify_case(
            ref_model,
            cand_model,
            raw_inputs,
            label=f"seed={seed}",
            atol=atol,
            rtol=rtol,
            worst_abs=worst_abs,
            worst_rel=worst_rel,
        )
        del raw_inputs
        if failure is not None:
            return (failure, worst_abs, worst_rel)

    base_seed = seeds[0] if seeds else 0
    if callable(extra_getter := getattr(task_mod, "get_test_inputs", None)):
        _seed_all(base_seed)
        for idx, extra_case in enumerate(extra_getter()):
            failure, worst_abs, worst_rel = _verify_case(
                ref_model,
                cand_model,
                list(extra_case),
                label=f"shape[{idx}]",
                atol=atol,
                rtol=rtol,
                worst_abs=worst_abs,
                worst_rel=worst_rel,
            )
            if failure is not None:
                return (failure, worst_abs, worst_rel)

    if callable(getattr(task_mod, "get_benchmark_cases", None)):
        for name, _weight, bench_inputs in _collect_benchmark_cases(
            task_mod, seed=base_seed
        ):
            failure, worst_abs, worst_rel = _verify_case(
                ref_model,
                cand_model,
                bench_inputs,
                label=f"bench[{name}]",
                atol=atol,
                rtol=rtol,
                worst_abs=worst_abs,
                worst_rel=worst_rel,
            )
            if failure is not None:
                return (failure, worst_abs, worst_rel)

    return (None, worst_abs, worst_rel)


def _verify_cuda_graph(
    task_mod: ModuleType,
    ref_model: Callable[..., object],
    cand_model: Callable[..., object],
    *,
    seed: int,
    atol: float | None,
    rtol: float | None,
    worst_abs: float,
    worst_rel: float,
) -> tuple[dict[str, object] | None, float, float]:
    """Verify candidate captures cleanly in CUDAGraph and replays mutated inputs."""
    import torch

    _seed_all(seed)
    init_raw = list(task_mod.get_inputs())
    _seed_all(seed + 10007)
    replay_raw = list(task_mod.get_inputs())

    static_inputs = _to_cuda(init_raw, clone_cuda=True)
    replay_inputs = _to_cuda(replay_raw, clone_cuda=True)
    try:
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream), torch.no_grad():
            for _ in range(3):
                _ = cand_model(*_to_cuda(init_raw, clone_cuda=True))
        torch.cuda.current_stream().wait_stream(side_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            static_out = cand_model(*static_inputs)

        for dst, src in zip(static_inputs, replay_inputs, strict=True):
            if torch.is_tensor(dst) and torch.is_tensor(src):
                dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
    except Exception:
        err_msg = f"CUDA Graph capture/replay failed:\n{traceback.format_exc()}"
        return (
            _fail("cudagraph", err_msg, max_abs_diff=worst_abs, max_rel_diff=worst_rel),
            worst_abs,
            worst_rel,
        )

    with torch.no_grad():
        ref_out = ref_model(*_to_cuda(replay_raw, clone_cuda=True))
    torch.cuda.synchronize()
    err, cg_abs, cg_rel = _compare_outputs(
        ref_out, static_out, label="cuda_graph_replay", atol=atol, rtol=rtol
    )
    del graph, static_inputs, static_out, replay_inputs, ref_out
    torch.cuda.empty_cache()
    worst_abs = max(worst_abs, cg_abs)
    worst_rel = max(worst_rel, cg_rel)
    if err is not None:
        return (
            _fail("cudagraph", err, max_abs_diff=worst_abs, max_rel_diff=worst_rel),
            worst_abs,
            worst_rel,
        )
    return (None, worst_abs, worst_rel)


def _build_custom_baseline(
    task_mod: ModuleType,
    ref_model: object,
    init_inputs: Sequence[object],
) -> tuple[Callable[..., object], str] | None:
    label = str(getattr(task_mod, "BASELINE_LABEL", "") or "custom")
    if callable(builder := getattr(task_mod, "build_baseline_model", None)):
        built = builder(ref_model)
        if isinstance(built, tuple) and len(built) == 2:
            return (built[0], str(built[1]))
        return (built, label)
    if (base_cls := getattr(task_mod, "BaselineModel", None)) is not None:
        model = base_cls(*init_inputs).to("cuda").eval()
        if ref_state := ref_model.state_dict():
            model.load_state_dict(ref_state, strict=True)
        return (model, label)
    return None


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
    check_cuda_graph: bool = False,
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
    if failure is not None:
        del ref_model
        return failure

    do_cg = check_cuda_graph or bool(getattr(task_mod, "CHECK_CUDA_GRAPH", False))
    if do_cg:
        failure, worst_abs, worst_rel = _verify_cuda_graph(
            task_mod,
            ref_model,
            cand_model,
            seed=init_seed,
            atol=atol,
            rtol=rtol,
            worst_abs=worst_abs,
            worst_rel=worst_rel,
        )
        if failure is not None:
            del ref_model
            return failure
    del ref_model

    median_ms: float | None = None
    per_shape_ms: dict[str, float] = {}
    if benchmark:
        try:
            cases = _collect_benchmark_cases(task_mod, seed=init_seed)
            median_ms, per_shape_ms = _benchmark_cases(
                cand_model, cases, warmup=warmup, repeat=repeat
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
        "per_shape_ms": per_shape_ms,
    }


def run_baseline(
    *,
    task_path: Path,
    seed: int,
    warmup: int,
    repeat: int,
    skip_compile: bool = False,
) -> dict[str, object]:
    """Measure PyTorch Eager, optional custom baseline, and torch.compile latencies."""
    import torch

    try:
        task_mod = load_module(task_path, "_KernelHarness_eval_task")
        _seed_all(seed)
        init_inputs = list(task_mod.get_init_inputs())
        ref_model = task_mod.Model(*init_inputs).to("cuda").eval()
        cases = _collect_benchmark_cases(task_mod, seed=seed)
        eager_ms, eager_per_shape = _benchmark_cases(
            ref_model, cases, warmup=warmup, repeat=repeat
        )
    except Exception:
        return {"eager_ms": None, "compile_ms": None, "error": traceback.format_exc()}

    custom_ms: float | None = None
    custom_label = ""
    custom_error = ""
    custom_per_shape: dict[str, float] = {}
    try:
        built = _build_custom_baseline(task_mod, ref_model, init_inputs)
        if built is not None:
            custom_model, custom_label = built
            custom_ms, custom_per_shape = _benchmark_cases(
                custom_model, cases, warmup=warmup, repeat=repeat
            )
    except Exception as exc:
        custom_error = str(exc)

    compile_ms: float | None = None
    compile_error = ""
    do_skip = skip_compile or bool(getattr(task_mod, "SKIP_COMPILE_BASELINE", False))
    if not do_skip:
        try:
            compiled = torch.compile(ref_model)
            compile_ms, _ = _benchmark_cases(
                compiled, cases, warmup=warmup, repeat=repeat
            )
        except Exception as exc:
            compile_error = str(exc)

    return {
        "eager_ms": eager_ms,
        "compile_ms": compile_ms,
        "custom_ms": custom_ms,
        "custom_label": custom_label,
        "error": "",
        "compile_error": compile_error,
        "custom_error": custom_error,
        "eager_per_shape_ms": eager_per_shape,
        "custom_per_shape_ms": custom_per_shape,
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
    parser.add_argument(
        "--check-cuda-graph",
        action="store_true",
        help="Verify CUDA Graph capture and mutated-input replay",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Skip torch.compile baseline measurement",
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
                check_cuda_graph=ns.check_cuda_graph,
            )
    else:
        payload = run_baseline(
            task_path=ns.task,
            seed=seeds[0] if seeds else 0,
            warmup=ns.warmup,
            repeat=ns.repeat,
            skip_compile=ns.skip_compile,
        )

    ns.result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
