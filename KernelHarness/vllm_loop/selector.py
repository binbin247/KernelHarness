"""Hotspot filtering and LLM-assisted optimization candidate planning."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from KernelHarness.gpu_specs import GpuProfile
from KernelHarness.llm import LlmClient
from KernelHarness.vllm_loop.profiler import (
    DiscoveryReport,
    KernelStat,
    is_triton_optimizable,
)

InjectionStrategy = Literal[
    "custom_op_oot",
    "pluggable_layer_oot",
    "fx_fusion_pass",
    "module_method_hook",
]


@dataclass(frozen=True, slots=True)
class OptimizationCandidate:
    """One ranked optimization opportunity discovered in a vLLM model."""

    candidate_id: str
    kind: Literal["single_op", "fusion"]
    title: str
    priority: int
    target_class: str
    target_registered_name: str
    injection_strategy: InjectionStrategy
    vllm_source_file: str
    vllm_source_symbol: str
    kernel_names: tuple[str, ...]
    estimated_gpu_ms: float
    estimated_gpu_share_pct: float
    is_existing_triton: bool
    rationale: str
    fusion_chain: tuple[str, ...] = ()
    observed_shapes: list[dict[str, object]] = field(default_factory=list)
    stage_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> OptimizationCandidate:
        return cls(
            candidate_id=str(data["candidate_id"]),
            kind="fusion" if data.get("kind") == "fusion" else "single_op",
            title=str(data.get("title", "")),
            priority=int(data.get("priority", 1)),  # type: ignore[arg-type]
            target_class=str(data.get("target_class", "")),
            target_registered_name=str(data.get("target_registered_name", "")),
            injection_strategy=str(  # type: ignore[arg-type]
                data.get("injection_strategy", "custom_op_oot")
            ),
            vllm_source_file=str(data.get("vllm_source_file", "")),
            vllm_source_symbol=str(data.get("vllm_source_symbol", "")),
            kernel_names=tuple(str(x) for x in data.get("kernel_names", [])),  # type: ignore[union-attr]
            estimated_gpu_ms=float(data.get("estimated_gpu_ms", 0.0)),  # type: ignore[arg-type]
            estimated_gpu_share_pct=float(
                data.get("estimated_gpu_share_pct", 0.0)  # type: ignore[arg-type]
            ),
            is_existing_triton=bool(data.get("is_existing_triton", False)),
            rationale=str(data.get("rationale", "")),
            fusion_chain=tuple(str(x) for x in data.get("fusion_chain", [])),  # type: ignore[union-attr]
            observed_shapes=list(data.get("observed_shapes", [])),  # type: ignore[arg-type]
            stage_ms={
                str(k): float(v)  # type: ignore[arg-type]
                for k, v in (data.get("stage_ms", {}) or {}).items()  # type: ignore[union-attr]
            },
        )


class _PlannedCandidate(BaseModel):
    candidate_id: str = Field(min_length=2, max_length=64)
    kind: Literal["single_op", "fusion"]
    title: str
    priority: int = Field(ge=1)
    target_class: str = ""
    target_registered_name: str = ""
    injection_strategy: InjectionStrategy = "custom_op_oot"
    vllm_source_file: str = ""
    vllm_source_symbol: str = ""
    kernel_names: list[str] = Field(default_factory=list)
    estimated_gpu_ms: float = 0.0
    estimated_gpu_share_pct: float = 0.0
    is_existing_triton: bool = False
    rationale: str = ""
    fusion_chain: list[str] = Field(default_factory=list)


class _SelectionPayload(BaseModel):
    candidates: list[_PlannedCandidate] = Field(default_factory=list)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug[:48] or "candidate"


def summarize_fx_chains(
    fx_graphs: Sequence[dict[str, object]], *, top_n: int = 20
) -> list[dict[str, object]]:
    """Extract frequent adjacent non-GEMM op pairs from captured PostGrad FX graphs."""
    pair_counts: Counter[tuple[str, str]] = Counter()
    skip_markers = (
        "aten.mm",
        "aten.addmm",
        "aten.bmm",
        "scaled_mm",
        "_gemm",
        "gemm_",
        "fp8_gemm",
        "linear",
        "attention",
        "unified_attention",
        "getitem",
        "view",
        "reshape",
        "transpose",
        "permute",
        "slice",
        "split",
    )
    for g in fx_graphs:
        nodes = g.get("nodes", [])
        if not isinstance(nodes, list):
            continue
        op_nodes = [
            n
            for n in nodes
            if isinstance(n, dict)
            and n.get("op") in {"call_function", "call_method"}
            and not any(m in str(n.get("target", "")).lower() for m in skip_markers)
        ]
        by_name = {str(n.get("name", "")): n for n in op_nodes}
        for node in op_nodes:
            tgt = str(node.get("target", ""))
            for arg in node.get("args", []):
                if isinstance(arg, str) and arg.startswith("%"):
                    parent = by_name.get(arg[1:])
                    if parent is not None:
                        ptgt = str(parent.get("target", ""))
                        if ptgt and tgt and ptgt != tgt:
                            pair_counts[(ptgt, tgt)] += 1

    return [
        {"from_op": a, "to_op": b, "count": cnt}
        for (a, b), cnt in pair_counts.most_common(top_n)
    ]


def _stage_ms_for_kernels(
    report: DiscoveryReport, kernel_names: Sequence[str]
) -> dict[str, float]:
    if report.nsys is None or not kernel_names:
        return {}
    needles = [n.lower() for n in kernel_names if n]
    out: dict[str, float] = {}
    for stage, klist in report.nsys.stage_kernels.items():
        ms = sum(
            k.total_ms
            for k in klist
            if any(nd in k.name.lower() or nd in k.short_name.lower() for nd in needles)
        )
        if ms > 0:
            out[stage] = round(ms, 4)
    return out


def _shapes_for_class(
    report: DiscoveryReport, class_name: str
) -> list[dict[str, object]]:
    if not class_name:
        return []
    low = class_name.lower()
    matched: list[dict[str, object]] = []
    for key, entries in report.shapes.items():
        if key.lower().startswith(f"{low}@") or low in key.lower():
            matched.extend(entries[:8])
    return matched[:12]


def _inventory_lookup(
    report: DiscoveryReport, class_name: str, reg_name: str
) -> dict[str, object] | None:
    for item in report.inventory:
        if class_name and str(item.get("class_name", "")) == class_name:
            return item
        if reg_name and str(item.get("registered_name", "")) == reg_name:
            return item
    return None


def _build_selector_prompt(
    report: DiscoveryReport,
    gpu_profile: GpuProfile,
    *,
    top_k: int,
    min_share_pct: float,
    exclude_ids: Sequence[str],
) -> str:
    assert report.nsys is not None
    opt_kernels = [
        k
        for k in report.nsys.kernels
        if is_triton_optimizable(k.category) and k.pct_total >= min_share_pct
    ][:25]
    kernels_json = [
        {
            "short_name": k.short_name,
            "category": k.category,
            "total_ms": k.total_ms,
            "pct_total": k.pct_total,
            "calls": k.calls,
            "mean_us": k.mean_us,
        }
        for k in opt_kernels
    ]
    chains_json = [
        {
            "kernels": list(c.kernels),
            "occurrences": c.occurrences,
            "total_ms": c.total_ms,
            "mean_us": c.mean_us,
        }
        for c in report.nsys.chains[:12]
    ]
    custom_ops = [
        {
            "class_name": m.get("class_name"),
            "registered_name": m.get("registered_name"),
            "count": m.get("count"),
            "is_custom_op": m.get("is_custom_op"),
            "is_pluggable_layer": m.get("is_pluggable_layer"),
            "uses_triton_hint": m.get("uses_triton_hint"),
            "source_file": m.get("source_file"),
            "attrs": m.get("attrs"),
            "params": m.get("params"),
        }
        for m in report.inventory
        if m.get("is_custom_op") or m.get("is_pluggable_layer")
    ][:30]
    fx_pairs = summarize_fx_chains(report.fx_graphs, top_n=15)
    torch_ops = report.torch_prof[:25]

    return (
        "You are a senior vLLM and Triton GPU optimization planner.\n"
        f"Target GPU: {gpu_profile.name} ({gpu_profile.sm_arch}), "
        f"L2={gpu_profile.l2_cache_mb:.0f} MiB.\n"
        f"Model target: {report.target_name} | Total measured GPU time: "
        f"{report.nsys.total_gpu_ms:.2f} ms.\n\n"
        "Select up to "
        f"{top_k} highest-value pure-Triton optimization candidates from the real "
        "vLLM profiling evidence below.\n"
        "Rules:\n"
        "1. NEVER pick GEMM / cuBLAS / CUTLASS / FlashAttention / NCCL kernels.\n"
        "2. Prefer TWO categories:\n"
        "   - `single_op`: high-share vLLM CustomOp or Triton kernel replaceable via "
        "`custom_op_oot`, `pluggable_layer_oot`, or `module_method_hook`.\n"
        "   - `fusion`: 2-3 adjacent memory-bound ops that appear back-to-back in GPU "
        "chains / PostGrad FX pairs and can be fused into ONE Triton kernel via "
        "`fx_fusion_pass` or `module_method_hook`.\n"
        "3. Set `is_existing_triton=true` when vLLM already implements the op in "
        "Triton (enabling Phase 2 NCU warm-start).\n"
        "4. Populate `target_class`, `target_registered_name`, and `vllm_source_file` "
        "strictly from the CustomOps inventory below (do not invent paths).\n"
        f"5. Skip already-attempted candidate_ids: {list(exclude_ids)}.\n\n"
        "### Non-GEMM Hotspot Kernels (nsys, CUDA Graph ON)\n"
        f"```json\n{json.dumps(kernels_json, indent=2)}\n```\n\n"
        "### Repeated Consecutive GPU Kernel Chains (nsys)\n"
        f"```json\n{json.dumps(chains_json, indent=2)}\n```\n\n"
        "### Registered vLLM CustomOps / PluggableLayers\n"
        f"```json\n{json.dumps(custom_ops, indent=2)}\n```\n\n"
        "### Adjacent Non-GEMM PostGrad FX Op Pairs\n"
        f"```json\n{json.dumps(fx_pairs, indent=2)}\n```\n\n"
        "### Top torch.profiler Ops (with input shapes)\n"
        f"```json\n{json.dumps(torch_ops, indent=2)}\n```\n\n"
        "Return ONLY a JSON block matching schema:\n"
        '{"candidates": [{"candidate_id": "...", "kind": "single_op|fusion", '
        '"title": "...", "priority": 1, "target_class": "...", '
        '"target_registered_name": "...", '
        '"injection_strategy": "custom_op_oot|pluggable_layer_oot|'
        'fx_fusion_pass|module_method_hook", "vllm_source_file": "...", '
        '"vllm_source_symbol": "...", "kernel_names": ["..."], '
        '"estimated_gpu_ms": 0.0, "estimated_gpu_share_pct": 0.0, '
        '"is_existing_triton": false, "rationale": "...", "fusion_chain": []}]}'
    )


def _extract_json_object(text: str) -> dict[str, object] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _fallback_candidates(
    report: DiscoveryReport,
    *,
    top_k: int,
    min_share_pct: float,
    exclude_ids: set[str],
) -> list[OptimizationCandidate]:
    """Deterministic fallback mapping top nsys kernels to vLLM CustomOps."""
    if report.nsys is None:
        return []
    opt_kernels: list[KernelStat] = [
        k
        for k in report.nsys.kernels
        if is_triton_optimizable(k.category) and k.pct_total >= min_share_pct
    ]
    out: list[OptimizationCandidate] = []
    seen_ids = set(exclude_ids)
    for k in opt_kernels:
        if len(out) >= top_k:
            break
        k_low = k.short_name.lower()
        matched_inv: dict[str, object] | None = None
        for item in report.inventory:
            if not (item.get("is_custom_op") or item.get("is_pluggable_layer")):
                continue
            cname = str(item.get("class_name", "")).lower()
            rname = str(item.get("registered_name", "")).lower()
            if (rname and rname in k_low) or (cname and cname in k_low):
                matched_inv = item
                break
        cid = _slugify(
            str(matched_inv.get("registered_name") or matched_inv.get("class_name"))
            if matched_inv
            else k.short_name
        )
        if cid in seen_ids:
            continue
        seen_ids.add(cid)
        cls_name = str(matched_inv.get("class_name", "")) if matched_inv else ""
        reg_name = str(matched_inv.get("registered_name", "")) if matched_inv else ""
        strategy: InjectionStrategy = (
            "custom_op_oot"
            if matched_inv and matched_inv.get("is_custom_op")
            else (
                "pluggable_layer_oot"
                if matched_inv and matched_inv.get("is_pluggable_layer")
                else "module_method_hook"
            )
        )
        out.append(
            OptimizationCandidate(
                candidate_id=cid,
                kind="single_op",
                title=f"Optimize {cls_name or k.short_name}",
                priority=len(out) + 1,
                target_class=cls_name,
                target_registered_name=reg_name,
                injection_strategy=strategy,
                vllm_source_file=(
                    str(matched_inv.get("source_file", "")) if matched_inv else ""
                ),
                vllm_source_symbol=cls_name,
                kernel_names=(k.short_name,),
                estimated_gpu_ms=k.total_ms,
                estimated_gpu_share_pct=k.pct_total,
                is_existing_triton=(
                    k.category == "triton"
                    or bool(matched_inv and matched_inv.get("uses_triton_hint"))
                ),
                rationale=(
                    f"Deterministic fallback: {k.pct_total:.2f}% of GPU time "
                    f"({k.total_ms:.2f} ms over {k.calls} calls)."
                ),
                observed_shapes=_shapes_for_class(report, cls_name),
                stage_ms=_stage_ms_for_kernels(report, (k.short_name,)),
            )
        )
    return out


def select_hotspots(
    report: DiscoveryReport,
    *,
    llm: LlmClient | None,
    gpu_profile: GpuProfile,
    top_k: int = 5,
    min_share_pct: float = 0.3,
    exclude_ids: Sequence[str] = (),
) -> list[OptimizationCandidate]:
    """Rank top pure-Triton single-op and fusion candidates from discovery data."""
    if report.nsys is None:
        return []
    excluded = {_slugify(x) for x in exclude_ids}

    if llm is not None:
        prompt = _build_selector_prompt(
            report,
            gpu_profile,
            top_k=top_k,
            min_share_pct=min_share_pct,
            exclude_ids=sorted(excluded),
        )
        try:
            resp = llm.complete(
                prompt,
                system_prompt=(
                    "You analyze real vLLM GPU profiles and emit valid JSON plans."
                ),
            )
            raw = _extract_json_object(resp.text)
            if raw is not None:
                parsed = _SelectionPayload.model_validate(raw)
                selected: list[OptimizationCandidate] = []
                seen = set(excluded)
                for item in sorted(parsed.candidates, key=lambda c: c.priority):
                    cid = _slugify(item.candidate_id)
                    if cid in seen:
                        continue
                    seen.add(cid)
                    inv = _inventory_lookup(
                        report, item.target_class, item.target_registered_name
                    )
                    src_file = item.vllm_source_file or (
                        str(inv.get("source_file", "")) if inv else ""
                    )
                    cls_name = item.target_class or (
                        str(inv.get("class_name", "")) if inv else ""
                    )
                    reg_name = item.target_registered_name or (
                        str(inv.get("registered_name", "")) if inv else ""
                    )
                    knames = tuple(item.kernel_names)
                    selected.append(
                        OptimizationCandidate(
                            candidate_id=cid,
                            kind=item.kind,
                            title=item.title,
                            priority=len(selected) + 1,
                            target_class=cls_name,
                            target_registered_name=reg_name,
                            injection_strategy=item.injection_strategy,
                            vllm_source_file=src_file,
                            vllm_source_symbol=item.vllm_source_symbol or cls_name,
                            kernel_names=knames,
                            estimated_gpu_ms=item.estimated_gpu_ms,
                            estimated_gpu_share_pct=item.estimated_gpu_share_pct,
                            is_existing_triton=(
                                item.is_existing_triton
                                or bool(inv and inv.get("uses_triton_hint"))
                            ),
                            rationale=item.rationale,
                            fusion_chain=tuple(item.fusion_chain),
                            observed_shapes=_shapes_for_class(report, cls_name),
                            stage_ms=_stage_ms_for_kernels(report, knames),
                        )
                    )
                    if len(selected) >= top_k:
                        break
                if selected:
                    return selected
        except Exception:
            pass

    return _fallback_candidates(
        report, top_k=top_k, min_share_pct=min_share_pct, exclude_ids=excluded
    )
