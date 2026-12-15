"""Subprocess worker executed inside the target vLLM Python environment."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

_SCALAR_ATTRS = (
    "hidden_size",
    "intermediate_size",
    "eps",
    "variance_epsilon",
    "head_dim",
    "head_size",
    "rotary_dim",
    "group_size",
    "norm_before_gate",
    "num_heads",
    "num_kv_heads",
    "num_k_heads",
    "num_v_heads",
    "head_k_dim",
    "head_v_dim",
    "conv_kernel_size",
    "is_neox_style",
    "attn_output_gate",
)


def _load_target(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("_kh_vllm_target", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load target script: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_kh_vllm_target"] = mod
    spec.loader.exec_module(mod)
    return mod


def _extract_prompt_outputs(
    outputs: Sequence[object], *, stage: str, max_logprob_steps: int = 24
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for idx, req_out in enumerate(outputs):
        comp = req_out.outputs[0]  # type: ignore[attr-defined]
        token_ids = [int(t) for t in comp.token_ids]
        step_lps: list[dict[str, float]] = []
        raw_lps = comp.logprobs or []
        for lp_dict in raw_lps[:max_logprob_steps]:
            if not lp_dict:
                step_lps.append({})
                continue
            step_lps.append(
                {str(int(tok)): float(info.logprob) for tok, info in lp_dict.items()}
            )
        records.append(
            {
                "stage": stage,
                "prompt_idx": idx,
                "prompt_len": len(getattr(req_out, "prompt_token_ids", []) or []),
                "token_ids": token_ids,
                "top_logprobs": step_lps,
            }
        )
    return records


def _timed_stage(
    llm: object,
    prompts: Sequence[str],
    sampling_params: object,
    *,
    nvtx_name: str,
    repeats: int,
    count_prompt_tokens: bool,
) -> tuple[dict[str, object], list[object]]:
    import torch

    runs_ms: list[float] = []
    last_outputs: list[object] = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(nvtx_name)
        t0 = time.perf_counter()
        last_outputs = list(llm.generate(prompts, sampling_params, use_tqdm=False))  # type: ignore[attr-defined]
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        torch.cuda.nvtx.range_pop()
        runs_ms.append(elapsed_ms)

    if count_prompt_tokens:
        total_tokens = sum(
            len(getattr(o, "prompt_token_ids", []) or []) for o in last_outputs
        )
    else:
        total_tokens = sum(len(o.outputs[0].token_ids) for o in last_outputs)  # type: ignore[attr-defined]
    median_ms = float(statistics.median(runs_ms))
    tok_per_s = (total_tokens / (median_ms / 1000.0)) if median_ms > 0 else 0.0
    timing = {
        "median_ms": median_ms,
        "runs_ms": runs_ms,
        "total_tokens": int(total_tokens),
        "tok_per_s": tok_per_s,
    }
    return (timing, last_outputs)


def _read_plugin_status() -> tuple[bool, dict[str, object]]:
    status_path = os.environ.get("KH_PLUGIN_STATUS_FILE")
    if status_path and Path(status_path).is_file():
        try:
            data = json.loads(Path(status_path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return (True, data)
        except Exception:
            pass
    try:
        from vllm.model_executor import custom_op

        oot = sorted(custom_op.op_registry_oot.keys())
        if oot:
            return (True, {"oot_ops": oot})
    except Exception:
        pass
    return (False, {})


def _run_e2e(
    target_path: Path,
    *,
    prefill_repeats: int,
    decode_repeats: int,
    nvtx_window: bool,
) -> dict[str, object]:
    import torch
    from vllm import LLM, SamplingParams

    t_start = time.perf_counter()
    mod = _load_target(target_path)
    llm_kwargs = dict(mod.LLM_KWARGS)
    llm = LLM(**llm_kwargs)

    try:
        prefill_prompts = list(mod.get_prefill_prompts())
        decode_prompts = list(mod.get_decode_prompts())
        pf_sp = SamplingParams(**dict(mod.get_sampling_params("prefill")))
        d1_sp = SamplingParams(**dict(mod.get_sampling_params("decode_b1")))
        d4_sp = SamplingParams(**dict(mod.get_sampling_params("decode_b4")))

        # Warmup BOTH prefill (large T) and decode (small T) outside measurement window
        # so multi-branch Triton kernels JIT-compile every specialization before timing.
        _ = llm.generate(
            prefill_prompts[-1:],
            SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
            use_tqdm=False,
        )
        _ = llm.generate(
            decode_prompts[:1],
            SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True),
            use_tqdm=False,
        )
        torch.cuda.synchronize()

        if nvtx_window:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push("kh_vllm_measure")
        try:
            pf_timing, pf_out = _timed_stage(
                llm,
                prefill_prompts,
                pf_sp,
                nvtx_name="kh_vllm_prefill",
                repeats=prefill_repeats,
                count_prompt_tokens=True,
            )
            d1_timing, d1_out = _timed_stage(
                llm,
                decode_prompts[:1],
                d1_sp,
                nvtx_name="kh_vllm_decode_b1",
                repeats=decode_repeats,
                count_prompt_tokens=False,
            )
            d4_timing, d4_out = _timed_stage(
                llm,
                decode_prompts,
                d4_sp,
                nvtx_name="kh_vllm_decode_b4",
                repeats=decode_repeats,
                count_prompt_tokens=False,
            )
        finally:
            if nvtx_window:
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()

        outputs = [
            *_extract_prompt_outputs(pf_out, stage="prefill"),
            *_extract_prompt_outputs(d1_out, stage="decode_b1"),
            *_extract_prompt_outputs(d4_out, stage="decode_b4"),
        ]
        plugin_loaded, plugin_manifest = _read_plugin_status()
        cudagraph_enabled = not bool(llm_kwargs.get("enforce_eager", False))
        return {
            "ok": True,
            "error": "",
            "prefill": pf_timing,
            "decode_b1": d1_timing,
            "decode_b4": d4_timing,
            "outputs": outputs,
            "plugin_loaded": plugin_loaded,
            "plugin_manifest": plugin_manifest,
            "cudagraph_enabled": cudagraph_enabled,
            "wall_s": round(time.perf_counter() - t_start, 2),
        }
    finally:
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _module_source_info(cls: type) -> tuple[str, int | None, bool]:
    try:
        src_file = inspect.getsourcefile(cls) or ""
        lines, lineno = inspect.getsourcelines(cls)
        uses_triton = any("triton" in ln.lower() for ln in lines)
        return (src_file, int(lineno), uses_triton)
    except (OSError, TypeError):
        return ("", None, False)


def _tensor_desc(obj: object) -> dict[str, object] | None:
    import torch

    if torch.is_tensor(obj):
        return {
            "shape": list(obj.shape),
            "dtype": str(obj.dtype).replace("torch.", ""),
            "stride": list(obj.stride()),
            "contiguous": bool(obj.is_contiguous()),
        }
    return None


def _run_trace(target_path: Path, *, discovery_dir: Path) -> dict[str, object]:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.custom_op import CustomOp, PluggableLayer

    discovery_dir.mkdir(parents=True, exist_ok=True)
    mod = _load_target(target_path)
    llm_kwargs = dict(mod.LLM_KWARGS)
    llm = LLM(**llm_kwargs)

    shape_log: dict[str, list[dict[str, object]]] = {}
    inventory_out: dict[str, dict[str, object]] = {}
    hook_handles: list[object] = []

    def _inspect_and_hook(model: object) -> dict[str, object]:
        for name, sub in model.named_modules():  # type: ignore[attr-defined]
            cls = type(sub)
            cls_name = cls.__name__
            is_custom_op = isinstance(sub, CustomOp)
            is_pluggable = isinstance(sub, PluggableLayer)
            is_leaf = len(list(sub.children())) == 0
            if not (is_custom_op or is_pluggable or is_leaf):
                continue

            params = {
                pname: {
                    "shape": list(p.shape),
                    "dtype": str(p.dtype).replace("torch.", ""),
                }
                for pname, p in sub.named_parameters(recurse=False)
            }
            attrs = {
                k: getattr(sub, k)
                for k in _SCALAR_ATTRS
                if hasattr(sub, k)
                and isinstance(getattr(sub, k), (int, float, bool, str))
            }
            sig_key = (
                f"{cls_name}|"
                f"{json.dumps(attrs, sort_keys=True)}|"
                f"{json.dumps(params, sort_keys=True)}"
            )
            if sig_key in inventory_out:
                inventory_out[sig_key]["count"] = (
                    int(inventory_out[sig_key]["count"]) + 1  # type: ignore[arg-type]
                )
                continue

            src_file, lineno, uses_triton = _module_source_info(cls)
            entry: dict[str, object] = {
                "class_name": cls_name,
                "module_qualname": f"{cls.__module__}.{cls_name}",
                "sample_path": name,
                "count": 1,
                "is_custom_op": is_custom_op,
                "is_pluggable_layer": is_pluggable,
                "registered_name": getattr(cls, "name", ""),
                "source_file": src_file,
                "source_line": lineno,
                "uses_triton_hint": uses_triton,
                "attrs": attrs,
                "params": params,
            }
            inventory_out[sig_key] = entry
            if is_custom_op or is_pluggable or "norm" in cls_name.lower():
                shape_key = f"{cls_name}@{name}"
                seen: set[str] = set()
                shape_log[shape_key] = []

                def _make_hook(sk: str, seen_set: set[str]):
                    def _pre_hook(_m: object, args: tuple[object, ...]) -> None:
                        if len(seen_set) >= 24:
                            return
                        descs = [d for a in args if (d := _tensor_desc(a)) is not None]
                        if not descs:
                            return
                        key = json.dumps(descs, sort_keys=True)
                        if key not in seen_set:
                            seen_set.add(key)
                            shape_log[sk].append({"inputs": descs})

                    return _pre_hook

                hook_handles.append(
                    sub.register_forward_pre_hook(_make_hook(shape_key, seen))
                )
        return {"num_unique_modules": len(inventory_out)}

    try:
        llm.apply_model(_inspect_and_hook)
        prefill_prompts = list(mod.get_prefill_prompts())[:2]
        decode_prompts = list(mod.get_decode_prompts())
        trace_sp = SamplingParams(**dict(mod.get_sampling_params("trace")))
        pf_sp = SamplingParams(**dict(mod.get_sampling_params("prefill")))

        # Warmup
        _ = llm.generate(decode_prompts[:1], trace_sp, use_tqdm=False)
        torch.cuda.synchronize()

        prof_rows: list[dict[str, object]] = []
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
        ) as prof:
            _ = llm.generate(prefill_prompts, pf_sp, use_tqdm=False)
            _ = llm.generate(decode_prompts, trace_sp, use_tqdm=False)
            torch.cuda.synchronize()

        for evt in prof.key_averages(group_by_input_shape=True):
            cuda_us = float(
                getattr(evt, "device_time_total", 0.0)
                or getattr(evt, "cuda_time_total", 0.0)
                or 0.0
            )
            self_cuda_us = float(
                getattr(evt, "self_device_time_total", 0.0)
                or getattr(evt, "self_cuda_time_total", 0.0)
                or 0.0
            )
            if cuda_us <= 0.0 and self_cuda_us <= 0.0:
                continue
            prof_rows.append(
                {
                    "name": str(evt.key),
                    "count": int(evt.count),
                    "cuda_total_ms": round(cuda_us / 1000.0, 4),
                    "self_cuda_ms": round(self_cuda_us / 1000.0, 4),
                    "input_shapes": [list(s) for s in (evt.input_shapes or [])][:6],
                }
            )
        prof_rows.sort(key=lambda r: float(r["self_cuda_ms"]), reverse=True)

        inv_list = sorted(
            inventory_out.values(),
            key=lambda x: int(x["count"]),
            reverse=True,  # type: ignore[arg-type]
        )
        (discovery_dir / "inventory.json").write_text(
            json.dumps(inv_list, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (discovery_dir / "shapes.json").write_text(
            json.dumps(shape_log, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (discovery_dir / "torch_prof.json").write_text(
            json.dumps(prof_rows[:120], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {
            "ok": True,
            "error": "",
            "unique_modules": len(inv_list),
            "shape_keys": len([k for k, v in shape_log.items() if v]),
            "torch_prof_ops": len(prof_rows),
        }
    finally:
        for h in hook_handles:
            h.remove()  # type: ignore[attr-defined]
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolated vLLM offline target worker.")
    p.add_argument("--mode", choices=("e2e", "trace"), required=True)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--result-json", type=Path, required=True)
    p.add_argument("--prefill-repeats", type=int, default=3)
    p.add_argument("--decode-repeats", type=int, default=2)
    p.add_argument("--nvtx-window", action="store_true")
    p.add_argument("--discovery-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(argv)
    try:
        if ns.mode == "e2e":
            payload = _run_e2e(
                ns.target.resolve(),
                prefill_repeats=ns.prefill_repeats,
                decode_repeats=ns.decode_repeats,
                nvtx_window=ns.nvtx_window,
            )
        else:
            if ns.discovery_dir is None:
                raise ValueError("--discovery-dir is required for trace mode")
            payload = _run_trace(
                ns.target.resolve(), discovery_dir=ns.discovery_dir.resolve()
            )
    except Exception:
        payload = {"ok": False, "error": traceback.format_exc()}

    ns.result_json.parent.mkdir(parents=True, exist_ok=True)
    ns.result_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
