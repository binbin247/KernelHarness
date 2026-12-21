"""Subprocess worker executed inside the target vLLM Python environment."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import statistics
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

from KernelHarness.evaluation.evaluator_worker import (
    _build_custom_baseline,
    _seed_all,
    _verify_correctness,
    load_module,
)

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


def _extract_prompt_outputs(
    outputs: Sequence[object], *, stage: str, max_logprob_steps: int = 24
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for idx, req_out in enumerate(outputs):
        comp = req_out.outputs[0]  # type: ignore[attr-defined]
        step_lps = [
            {str(int(tok)): float(info.logprob) for tok, info in lp.items()}
            if lp
            else {}
            for lp in (comp.logprobs or [])[:max_logprob_steps]
        ]
        records.append(
            {
                "stage": stage,
                "prompt_idx": idx,
                "prompt_len": len(getattr(req_out, "prompt_token_ids", []) or []),
                "token_ids": [int(t) for t in comp.token_ids],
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
        runs_ms.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.nvtx.range_pop()

    total_tokens = (
        sum(len(getattr(o, "prompt_token_ids", []) or []) for o in last_outputs)
        if count_prompt_tokens
        else sum(len(o.outputs[0].token_ids) for o in last_outputs)  # type: ignore[attr-defined]
    )
    median_ms = float(statistics.median(runs_ms))
    return (
        {
            "median_ms": median_ms,
            "runs_ms": runs_ms,
            "total_tokens": int(total_tokens),
            "tok_per_s": (total_tokens / (median_ms / 1000.0))
            if median_ms > 0
            else 0.0,
        },
        last_outputs,
    )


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

        if oot := sorted(custom_op.op_registry_oot.keys()):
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

    t0 = time.perf_counter()
    mod = load_module(target_path, "_kh_vllm_target")
    llm_kwargs = dict(mod.LLM_KWARGS)
    llm = LLM(**llm_kwargs)
    try:
        prefill_prompts = list(mod.get_prefill_prompts())
        decode_prompts = list(mod.get_decode_prompts())
        pf_sp = SamplingParams(**dict(mod.get_sampling_params("prefill")))
        d1_sp = SamplingParams(**dict(mod.get_sampling_params("decode_b1")))
        d4_sp = SamplingParams(**dict(mod.get_sampling_params("decode_b4")))

        # Warm up both prefill (large T) and decode (small T) before timing.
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

        plugin_loaded, plugin_manifest = _read_plugin_status()
        return {
            "ok": True,
            "error": "",
            "prefill": pf_timing,
            "decode_b1": d1_timing,
            "decode_b4": d4_timing,
            "outputs": [
                *_extract_prompt_outputs(pf_out, stage="prefill"),
                *_extract_prompt_outputs(d1_out, stage="decode_b1"),
                *_extract_prompt_outputs(d4_out, stage="decode_b4"),
            ],
            "plugin_loaded": plugin_loaded,
            "plugin_manifest": plugin_manifest,
            "cudagraph_enabled": not bool(llm_kwargs.get("enforce_eager", False)),
            "wall_s": round(time.perf_counter() - t0, 2),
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
        return (src_file, int(lineno), any("triton" in ln.lower() for ln in lines))
    except (OSError, TypeError):
        return ("", None, False)


def _run_trace(target_path: Path, *, discovery_dir: Path) -> dict[str, object]:
    import torch
    from vllm import LLM, SamplingParams
    from vllm.model_executor.custom_op import CustomOp, PluggableLayer

    discovery_dir.mkdir(parents=True, exist_ok=True)
    mod = load_module(target_path, "_kh_vllm_target")
    llm = LLM(**dict(mod.LLM_KWARGS))

    shape_log: dict[str, list[dict[str, object]]] = {}
    inventory: dict[str, dict[str, object]] = {}
    handles: list[object] = []

    def _inspect_and_hook(model: object) -> None:
        for name, sub in model.named_modules():  # type: ignore[attr-defined]
            cls = type(sub)
            is_custom = isinstance(sub, CustomOp)
            is_plug = isinstance(sub, PluggableLayer)
            if not (is_custom or is_plug or len(list(sub.children())) == 0):
                continue
            params = {
                pn: {
                    "shape": list(p.shape),
                    "dtype": str(p.dtype).replace("torch.", ""),
                }
                for pn, p in sub.named_parameters(recurse=False)
            }
            attrs = {
                k: v
                for k in _SCALAR_ATTRS
                if isinstance((v := getattr(sub, k, None)), (int, float, bool, str))
            }
            sig = (
                f"{cls.__name__}|{json.dumps(attrs, sort_keys=True)}"
                f"|{json.dumps(params, sort_keys=True)}"
            )
            if sig in inventory:
                inventory[sig]["count"] = int(inventory[sig]["count"]) + 1  # type: ignore[arg-type]
                continue
            src_file, lineno, uses_triton = _module_source_info(cls)
            inventory[sig] = {
                "class_name": cls.__name__,
                "module_qualname": f"{cls.__module__}.{cls.__name__}",
                "sample_path": name,
                "count": 1,
                "is_custom_op": is_custom,
                "is_pluggable_layer": is_plug,
                "registered_name": getattr(cls, "name", ""),
                "source_file": src_file,
                "source_line": lineno,
                "uses_triton_hint": uses_triton,
                "attrs": attrs,
                "params": params,
            }
            if is_custom or is_plug or "norm" in cls.__name__.lower():
                skey = f"{cls.__name__}@{name}"
                seen: set[str] = set()
                shape_log[skey] = []

                def _hook(
                    _m: object, args: tuple[object, ...], _sk=skey, _sn=seen
                ) -> None:
                    if len(_sn) >= 24:
                        return
                    descs = [
                        {
                            "shape": list(a.shape),
                            "dtype": str(a.dtype).replace("torch.", ""),
                            "stride": list(a.stride()),
                            "contiguous": bool(a.is_contiguous()),
                        }
                        for a in args
                        if torch.is_tensor(a)
                    ]
                    if descs and (k := json.dumps(descs, sort_keys=True)) not in _sn:
                        _sn.add(k)
                        shape_log[_sk].append({"inputs": descs})

                handles.append(sub.register_forward_pre_hook(_hook))

    try:
        llm.apply_model(_inspect_and_hook)
        pf_prompts = list(mod.get_prefill_prompts())[:2]
        dec_prompts = list(mod.get_decode_prompts())
        trace_sp = SamplingParams(**dict(mod.get_sampling_params("trace")))
        pf_sp = SamplingParams(**dict(mod.get_sampling_params("prefill")))

        _ = llm.generate(dec_prompts[:1], trace_sp, use_tqdm=False)
        torch.cuda.synchronize()

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
        ) as prof:
            _ = llm.generate(pf_prompts, pf_sp, use_tqdm=False)
            _ = llm.generate(dec_prompts, trace_sp, use_tqdm=False)
            torch.cuda.synchronize()

        prof_rows: list[dict[str, object]] = []
        for evt in prof.key_averages(group_by_input_shape=True):
            c_us = float(
                getattr(evt, "device_time_total", 0.0)
                or getattr(evt, "cuda_time_total", 0.0)
                or 0.0
            )
            sc_us = float(
                getattr(evt, "self_device_time_total", 0.0)
                or getattr(evt, "self_cuda_time_total", 0.0)
                or 0.0
            )
            if c_us > 0.0 or sc_us > 0.0:
                prof_rows.append(
                    {
                        "name": str(evt.key),
                        "count": int(evt.count),
                        "cuda_total_ms": round(c_us / 1000.0, 4),
                        "self_cuda_ms": round(sc_us / 1000.0, 4),
                        "input_shapes": [list(s) for s in (evt.input_shapes or [])][:6],
                    }
                )
        prof_rows.sort(key=lambda r: float(r["self_cuda_ms"]), reverse=True)
        inv_list = sorted(
            inventory.values(),
            key=lambda x: int(x["count"]),
            reverse=True,  # type: ignore[arg-type]
        )
        for fname, payload in (
            ("inventory.json", inv_list),
            ("shapes.json", shape_log),
            ("torch_prof.json", prof_rows[:120]),
        ):
            (discovery_dir / fname).write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        return {
            "ok": True,
            "error": "",
            "unique_modules": len(inv_list),
            "shape_keys": sum(1 for v in shape_log.values() if v),
            "torch_prof_ops": len(prof_rows),
        }
    finally:
        for h in handles:
            h.remove()  # type: ignore[attr-defined]
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_preflight(task_path: Path) -> dict[str, object]:
    """Verify BaselineModel matches Model across all shapes in target vLLM venv."""
    task_mod = load_module(task_path, "_kh_preflight_task")
    _seed_all(0)
    init_inputs = list(task_mod.get_init_inputs())
    ref_model = task_mod.Model(*init_inputs).to("cuda").eval()
    built = _build_custom_baseline(task_mod, ref_model, init_inputs)
    if built is None:
        return {
            "ok": False,
            "error": "Task must define `build_baseline_model` or `BaselineModel`",
        }
    base_model, _ = built
    failure, _, _ = _verify_correctness(
        task_mod, ref_model, base_model, seeds=(0,), atol=None, rtol=None
    )
    if failure is not None:
        return {"ok": False, "error": str(failure.get("error") or "Preflight mismatch")}
    return {"ok": True, "error": ""}


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Isolated target-venv vLLM worker.")
    p.add_argument("--mode", choices=("e2e", "trace", "preflight"), required=True)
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
        elif ns.mode == "trace":
            if ns.discovery_dir is None:
                raise ValueError("--discovery-dir is required for trace mode")
            payload = _run_trace(
                ns.target.resolve(), discovery_dir=ns.discovery_dir.resolve()
            )
        else:
            payload = _run_preflight(ns.target.resolve())
    except Exception:
        payload = {"ok": False, "error": traceback.format_exc()}

    ns.result_json.parent.mkdir(parents=True, exist_ok=True)
    ns.result_json.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
