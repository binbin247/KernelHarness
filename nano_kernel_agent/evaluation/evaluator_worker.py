"""Subprocess GPU worker for correctness verification and CUDA benchmarking."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import statistics
import sys
import traceback
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType

_MIN_PERTURB_SIZE = 16


def _extract_top_level_binding(node: ast.stmt) -> tuple[str, ast.expr] | None:
    """Return `(name, value_expr)` for module-level single-target assignments."""
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return (node.targets[0].id, node.value)
    if (
        isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.value is not None
    ):
        return (node.target.id, node.value)
    return None


def load_module(
    path: Path,
    module_name: str,
    overrides: Mapping[str, int] | None = None,
) -> ModuleType:
    """Load a Python file as a module, optionally overriding top-level int globals."""
    if not overrides:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to load module from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        return module

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        binding = _extract_top_level_binding(node)
        if binding is None or binding[0] not in overrides:
            continue
        new_val = ast.copy_location(ast.Constant(overrides[binding[0]]), binding[1])
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            node.value = new_val
    ast.fix_missing_locations(tree)

    module = ModuleType(module_name)
    module.__file__ = str(path)
    sys.modules[module_name] = module
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def _find_size_globals(task_path: Path, base_mod: ModuleType) -> dict[str, int]:
    """Find independent module-level int globals (>= 16) for shape testing."""
    tree = ast.parse(task_path.read_text(encoding="utf-8"), filename=str(task_path))
    candidates: dict[str, bool] = {}
    for node in tree.body:
        binding = _extract_top_level_binding(node)
        if binding is None:
            continue
        name, value_expr = binding
        if name.startswith("_"):
            continue
        has_name_ref = any(isinstance(sub, ast.Name) for sub in ast.walk(value_expr))
        candidates[name] = not has_name_ref

    sizes: dict[str, int] = {}
    mod_vars = vars(base_mod)
    for name, is_independent in candidates.items():
        if not is_independent:
            continue
        val = mod_vars.get(name)
        if type(val) is int and val >= _MIN_PERTURB_SIZE:
            sizes[name] = val
    return sizes


def _select_shape_overrides(
    task_path: Path,
    base_mod: ModuleType,
    *,
    is_valid: Callable[[dict[str, int]], bool],
) -> dict[str, int]:
    """Greedily pick non-power-of-2 smaller shape overrides accepted by the ref."""
    sizes = _find_size_globals(task_path, base_mod)
    if not sizes:
        return {}
    full = {name: val // 4 + 3 for name, val in sizes.items()}
    if is_valid(full):
        return full
    kept: dict[str, int] = {}
    for name, val in full.items():
        trial = {**kept, name: val}
        if is_valid(trial):
            kept = trial
    return kept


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


def _to_cuda(items: Sequence[object]) -> list[object]:
    import torch

    return [t.to("cuda") if torch.is_tensor(t) else t for t in items]


def _clone_inputs(items: Sequence[object]) -> list[object]:
    import torch

    return [t.clone() if torch.is_tensor(t) else t for t in items]


def _as_output_tuple(out: object) -> tuple[object, ...]:
    if isinstance(out, (tuple, list)):
        return tuple(out)
    return (out,)


def _flush_l2_cache() -> None:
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
            _flush_l2_cache()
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
        if torch.isfinite(ref_t).all() and not torch.isfinite(cand_t).all():
            return (f"Non-finite (NaN/Inf) output on {prefix}", worst_abs, worst_rel)

        default_a, default_r = _default_tolerances(ref_t.dtype)
        tol_a = default_a if atol is None else atol
        tol_r = default_r if rtol is None else rtol

        diff = (cand_t.float() - ref_t.float()).abs()
        if diff.numel():
            max_abs = float(diff.max().item())
            max_rel = float((diff / (ref_t.float().abs() + 1e-8)).max().item())
        else:
            max_abs, max_rel = 0.0, 0.0
        worst_abs, worst_rel = max(worst_abs, max_abs), max(worst_rel, max_rel)

        if not torch.allclose(cand_t, ref_t, atol=tol_a, rtol=tol_r):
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
    label_prefix: str | None = None,
) -> tuple[dict[str, object] | None, list[object] | None, float, float]:
    """Run both models across seeds and compare outputs.

    Returns `(failure_payload, bench_inputs, max_abs_diff, max_rel_diff)`.
    """
    import torch

    worst_abs, worst_rel = 0.0, 0.0
    bench_inputs: list[object] | None = None

    for seed in seeds:
        label = label_prefix if label_prefix is not None else f"seed={seed}"
        _seed_all(seed)
        gpu_inputs = _to_cuda(list(task_mod.get_inputs()))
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
            err_msg = f"Candidate failed on {label}:\n{traceback.format_exc()}"
            return (_fail("runtime", err_msg), bench_inputs, worst_abs, worst_rel)

        err, case_abs, case_rel = _compare_outputs(
            ref_out, cand_out, label=label, atol=atol, rtol=rtol
        )
        worst_abs = max(worst_abs, case_abs)
        worst_rel = max(worst_rel, case_rel)
        if err is not None:
            failure = _fail(
                "correctness", err, max_abs_diff=worst_abs, max_rel_diff=worst_rel
            )
            return (failure, bench_inputs, worst_abs, worst_rel)

    return (None, bench_inputs, worst_abs, worst_rel)


def _verify_perturbed_shape(
    task_path: Path,
    base_mod: ModuleType,
    cand_mod: ModuleType,
    *,
    seed: int,
    atol: float | None,
    rtol: float | None,
) -> tuple[dict[str, object] | None, float, float]:
    """Verify candidate on one smaller non-power-of-2 perturbed shape case."""
    import torch

    def reference_runs(overrides: dict[str, int]) -> bool:
        try:
            mod = load_module(task_path, "_nano_eval_task_probe", overrides)
            _seed_all(seed)
            init_inputs = list(mod.get_init_inputs())
            model = mod.Model(*init_inputs).to("cuda").eval()
            inputs = _to_cuda(list(mod.get_inputs()))
            with torch.no_grad():
                model(*inputs)
            torch.cuda.synchronize()
            return True
        except Exception:
            return False
        finally:
            torch.cuda.empty_cache()

    overrides = _select_shape_overrides(task_path, base_mod, is_valid=reference_runs)
    if not overrides:
        return (None, 0.0, 0.0)

    shape_desc = ", ".join(f"{k}={v}" for k, v in overrides.items())
    label = f"shapes{{{shape_desc}}}"
    try:
        perturbed_mod = load_module(task_path, "_nano_eval_task_perturbed", overrides)
        _seed_all(seed)
        init_inputs = list(perturbed_mod.get_init_inputs())
        ref_model = perturbed_mod.Model(*init_inputs).to("cuda").eval()
        try:
            _seed_all(seed)
            cand_model = cand_mod.ModelNew(*init_inputs).to("cuda").eval()
            if ref_state := ref_model.state_dict():
                cand_model.load_state_dict(ref_state, strict=True)
        except Exception:
            msg = f"Candidate init failed on {label}:\n{traceback.format_exc()}"
            return (_fail("init", msg), 0.0, 0.0)

        failure, _, case_abs, case_rel = _verify_correctness(
            perturbed_mod,
            ref_model,
            cand_model,
            seeds=(seed,),
            atol=atol,
            rtol=rtol,
            label_prefix=label,
        )
        return (failure, case_abs, case_rel)
    finally:
        torch.cuda.empty_cache()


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
        task_mod = load_module(task_path, "_nano_eval_task")
        cand_mod = load_module(kernel_path, "_nano_eval_candidate")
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

    failure, bench_inputs, worst_abs, worst_rel = _verify_correctness(
        task_mod,
        ref_model,
        cand_model,
        seeds=seeds,
        atol=atol,
        rtol=rtol,
    )
    if failure is not None:
        return failure

    shape_failure, shape_abs, shape_rel = _verify_perturbed_shape(
        task_path,
        task_mod,
        cand_mod,
        seed=init_seed,
        atol=atol,
        rtol=rtol,
    )
    worst_abs = max(worst_abs, shape_abs)
    worst_rel = max(worst_rel, shape_rel)
    if shape_failure is not None:
        return shape_failure

    median_ms: float | None = None
    if benchmark and bench_inputs is not None:
        try:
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
        task_mod = load_module(task_path, "_nano_eval_task")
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
