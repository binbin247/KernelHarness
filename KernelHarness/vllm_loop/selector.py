"""Hotspot filtering and LLM-assisted optimization candidate planning."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from KernelHarness.gpu_specs import GpuProfile
from KernelHarness.llm import LlmClient
from KernelHarness.prompts import extract_json_object
from KernelHarness.vllm_loop.profiler import DiscoveryReport, is_triton_optimizable

InjectionStrategy = Literal[
    "custom_op_oot",
    "pluggable_layer_oot",
    "fx_fusion_pass",
    "module_method_hook",
]
_VALID_STRATEGIES = frozenset(
    {"custom_op_oot", "pluggable_layer_oot", "fx_fusion_pass", "module_method_hook"}
)
_FX_SKIP_MARKERS = (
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
    def from_dict(cls, data: Mapping[str, object]) -> OptimizationCandidate:
        raw_strat = str(data.get("injection_strategy", "custom_op_oot"))
        strat: InjectionStrategy = (
            raw_strat if raw_strat in _VALID_STRATEGIES else "custom_op_oot"  # type: ignore[assignment]
        )
        return cls(
            candidate_id=str(data["candidate_id"]),
            kind="fusion" if data.get("kind") == "fusion" else "single_op",
            title=str(data.get("title", "")),
            priority=max(1, int(data.get("priority", 1))),  # type: ignore[arg-type]
            target_class=str(data.get("target_class", "")),
            target_registered_name=str(data.get("target_registered_name", "")),
            injection_strategy=strat,
            vllm_source_file=str(data.get("vllm_source_file", "")),
            vllm_source_symbol=str(data.get("vllm_source_symbol", "")),
            kernel_names=tuple(str(x) for x in data.get("kernel_names", [])),  # type: ignore[union-attr]
            estimated_gpu_ms=float(data.get("estimated_gpu_ms", 0.0)),  # type: ignore[arg-type]
            estimated_gpu_share_pct=float(data.get("estimated_gpu_share_pct", 0.0)),  # type: ignore[arg-type]
            is_existing_triton=bool(data.get("is_existing_triton", False)),
            rationale=str(data.get("rationale", "")),
            fusion_chain=tuple(str(x) for x in data.get("fusion_chain", [])),  # type: ignore[union-attr]
            observed_shapes=list(data.get("observed_shapes", [])),  # type: ignore[arg-type]
            stage_ms={
                str(k): float(v)  # type: ignore[arg-type]
                for k, v in (data.get("stage_ms") or {}).items()  # type: ignore[union-attr]
            },
        )


def _slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")[:48] or "cand"


def find_inventory_entry(
    report: DiscoveryReport, class_name: str, reg_name: str = ""
) -> dict[str, object] | None:
    """Locate the matching module inventory entry by class or registered op name."""
    for item in report.inventory:
        if class_name and str(item.get("class_name", "")) == class_name:
            return item
        if reg_name and str(item.get("registered_name", "")) == reg_name:
            return item
    return None


def summarize_fx_chains(
    fx_graphs: Sequence[dict[str, object]], *, top_n: int = 20
) -> list[dict[str, object]]:
    """Extract frequent adjacent non-GEMM op pairs from captured PostGrad FX graphs."""
    counts: Counter[tuple[str, str]] = Counter()
    for g in fx_graphs:
        nodes = [
            n
            for n in (g.get("nodes") or [])
            if isinstance(n, dict)
            and n.get("op") in {"call_function", "call_method"}
            and not any(m in str(n.get("target", "")).lower() for m in _FX_SKIP_MARKERS)
        ]
        by_name = {str(n.get("name", "")): n for n in nodes}
        for node in nodes:
            tgt = str(node.get("target", ""))
            for arg in node.get("args", []):
                if (
                    isinstance(arg, str)
                    and arg.startswith("%")
                    and (parent := by_name.get(arg[1:]))
                ):
                    ptgt = str(parent.get("target", ""))
                    if ptgt and tgt and ptgt != tgt:
                        counts[(ptgt, tgt)] += 1
    return [
        {"from_op": a, "to_op": b, "count": cnt}
        for (a, b), cnt in counts.most_common(top_n)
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
    matched = [
        entry
        for key, entries in report.shapes.items()
        if key.lower().startswith(f"{low}@") or low in key.lower()
        for entry in entries[:8]
    ]
    return matched[:12]


def _build_selector_prompt(
    report: DiscoveryReport,
    gpu_profile: GpuProfile,
    *,
    top_k: int,
    min_share_pct: float,
    exclude_ids: Sequence[str],
) -> str:
    assert report.nsys is not None
    opt_k = [
        {
            "short_name": k.short_name,
            "category": k.category,
            "total_ms": k.total_ms,
            "pct_total": k.pct_total,
            "calls": k.calls,
            "mean_us": k.mean_us,
        }
        for k in report.nsys.kernels
        if is_triton_optimizable(k.category) and k.pct_total >= min_share_pct
    ][:25]
    chains = [asdict(c) for c in report.nsys.chains[:12]]
    custom_ops = [
        {
            k: m.get(k)
            for k in (
                "class_name",
                "registered_name",
                "count",
                "is_custom_op",
                "is_pluggable_layer",
                "uses_triton_hint",
                "source_file",
                "attrs",
                "params",
            )
        }
        for m in report.inventory
        if m.get("is_custom_op") or m.get("is_pluggable_layer")
    ][:30]
    fx_pairs = summarize_fx_chains(report.fx_graphs, top_n=15)

    return (
        "You are a senior vLLM and Triton GPU optimization planner.\n"
        f"GPU: {gpu_profile.name} ({gpu_profile.sm_arch}), "
        f"L2={gpu_profile.l2_cache_mb:.0f} MiB | Model: {report.target_name} | "
        f"Measured GPU time: {report.nsys.total_gpu_ms:.2f} ms.\n\n"
        f"Select up to {top_k} highest-value pure-Triton candidates:\n"
        "1. NEVER pick GEMM / cuBLAS / CUTLASS / FlashAttention / NCCL.\n"
        "2. Pick `single_op` (custom_op_oot / pluggable_layer_oot / "
        "module_method_hook) or `fusion` (2-3 adjacent memory-bound ops via "
        "fx_fusion_pass / module_method_hook).\n"
        "3. Set `is_existing_triton=true` when vLLM already uses Triton.\n"
        "4. Populate `target_class`, `target_registered_name`, `vllm_source_file` "
        "strictly from the inventory below.\n"
        f"5. Skip excluded candidate_ids: {list(exclude_ids)}.\n\n"
        f"### Non-GEMM Kernels\n```json\n{json.dumps(opt_k, indent=2)}\n```\n\n"
        f"### Kernel Chains\n```json\n{json.dumps(chains, indent=2)}\n```\n\n"
        f"### CustomOps\n```json\n{json.dumps(custom_ops, indent=2)}\n```\n\n"
        f"### FX Pairs\n```json\n{json.dumps(fx_pairs, indent=2)}\n```\n\n"
        "### Top torch.profiler Ops\n```json\n"
        f"{json.dumps(report.torch_prof[:25], indent=2)}\n```\n\n"
        'Return ONLY JSON: {"candidates": [{"candidate_id", "kind", "title", '
        '"priority", "target_class", "target_registered_name", '
        '"injection_strategy", "vllm_source_file", "vllm_source_symbol", '
        '"kernel_names", "estimated_gpu_ms", "estimated_gpu_share_pct", '
        '"is_existing_triton", "rationale", "fusion_chain"}]}.'
    )


def _fallback_candidates(
    report: DiscoveryReport, *, top_k: int, min_share_pct: float, excluded: set[str]
) -> list[OptimizationCandidate]:
    if report.nsys is None:
        return []
    out: list[OptimizationCandidate] = []
    seen = set(excluded)
    for k in report.nsys.kernels:
        if len(out) >= top_k:
            break
        if not is_triton_optimizable(k.category) or k.pct_total < min_share_pct:
            continue
        k_low = k.short_name.lower()
        inv = next(
            (
                m
                for m in report.inventory
                if (m.get("is_custom_op") or m.get("is_pluggable_layer"))
                and any(
                    tok and tok in k_low
                    for tok in (
                        str(m.get("registered_name", "")).lower(),
                        str(m.get("class_name", "")).lower(),
                    )
                )
            ),
            None,
        )
        cid = _slugify(
            str(inv.get("registered_name") or inv.get("class_name"))
            if inv
            else k.short_name
        )
        if cid in seen:
            continue
        seen.add(cid)
        cls_name = str(inv.get("class_name", "")) if inv else ""
        strategy: InjectionStrategy = (
            "custom_op_oot"
            if inv and inv.get("is_custom_op")
            else "pluggable_layer_oot"
            if inv and inv.get("is_pluggable_layer")
            else "module_method_hook"
        )
        out.append(
            OptimizationCandidate(
                candidate_id=cid,
                kind="single_op",
                title=f"Optimize {cls_name or k.short_name}",
                priority=len(out) + 1,
                target_class=cls_name,
                target_registered_name=str(inv.get("registered_name", ""))
                if inv
                else "",
                injection_strategy=strategy,
                vllm_source_file=str(inv.get("source_file", "")) if inv else "",
                vllm_source_symbol=cls_name,
                kernel_names=(k.short_name,),
                estimated_gpu_ms=k.total_ms,
                estimated_gpu_share_pct=k.pct_total,
                is_existing_triton=(
                    k.category == "triton" or bool(inv and inv.get("uses_triton_hint"))
                ),
                rationale=f"Fallback: {k.pct_total:.2f}% GPU time ({k.calls} calls).",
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
                system_prompt="Analyze vLLM GPU profiles and emit valid JSON plans.",
            )
            raw = extract_json_object(resp.text)
            items = raw.get("candidates") if isinstance(raw, dict) else None
            if isinstance(items, list):
                selected: list[OptimizationCandidate] = []
                seen = set(excluded)
                ranked = sorted(
                    (
                        x
                        for x in items
                        if isinstance(x, Mapping) and x.get("candidate_id")
                    ),
                    key=lambda x: int(x.get("priority", 99)),  # type: ignore[arg-type]
                )
                for raw_item in ranked:
                    cid = _slugify(str(raw_item["candidate_id"]))
                    if cid in seen:
                        continue
                    seen.add(cid)
                    cand = OptimizationCandidate.from_dict(
                        {**raw_item, "candidate_id": cid}
                    )
                    inv = find_inventory_entry(
                        report, cand.target_class, cand.target_registered_name
                    )
                    cls_name = cand.target_class or (
                        str(inv.get("class_name", "")) if inv else ""
                    )
                    selected.append(
                        OptimizationCandidate(
                            candidate_id=cid,
                            kind=cand.kind,
                            title=cand.title,
                            priority=len(selected) + 1,
                            target_class=cls_name,
                            target_registered_name=cand.target_registered_name
                            or (str(inv.get("registered_name", "")) if inv else ""),
                            injection_strategy=cand.injection_strategy,
                            vllm_source_file=cand.vllm_source_file
                            or (str(inv.get("source_file", "")) if inv else ""),
                            vllm_source_symbol=cand.vllm_source_symbol or cls_name,
                            kernel_names=cand.kernel_names,
                            estimated_gpu_ms=cand.estimated_gpu_ms,
                            estimated_gpu_share_pct=cand.estimated_gpu_share_pct,
                            is_existing_triton=(
                                cand.is_existing_triton
                                or bool(inv and inv.get("uses_triton_hint"))
                            ),
                            rationale=cand.rationale,
                            fusion_chain=cand.fusion_chain,
                            observed_shapes=_shapes_for_class(report, cls_name),
                            stage_ms=_stage_ms_for_kernels(report, cand.kernel_names),
                        )
                    )
                    if len(selected) >= top_k:
                        break
                if selected:
                    return selected
        except Exception:
            pass

    return _fallback_candidates(
        report, top_k=top_k, min_share_pct=min_share_pct, excluded=excluded
    )
