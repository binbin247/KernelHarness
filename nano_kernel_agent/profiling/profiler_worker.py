"""Subprocess GPU worker invoked under Nsight Compute (NCU)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

NVTX_RANGE_NAME = "nano_target"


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


def run_target(
    task_path: Path,
    warmup: int = 3,
    candidate_path: Path | None = None,
    seed: int = 42,
) -> None:
    """Warm up, flush L2, and run one NVTX-scoped forward pass for NCU."""
    import torch

    task_mod = _import_module(task_path, "_nano_prof_task")
    torch.manual_seed(seed)
    init_inputs = list(task_mod.get_init_inputs())
    ref_model = task_mod.Model(*init_inputs).to("cuda").eval()
    inputs = [t.to("cuda") if torch.is_tensor(t) else t for t in task_mod.get_inputs()]

    if candidate_path is not None:
        cand_mod = _import_module(candidate_path, "_nano_prof_candidate")
        torch.manual_seed(seed)
        target = cand_mod.ModelNew(*init_inputs).to("cuda").eval()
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


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Execute one NVTX-scoped forward pass under NCU."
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
    return parser.parse_args(argv)


def _main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    run_target(ns.task, warmup=ns.warmup, candidate_path=ns.kernel, seed=ns.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
