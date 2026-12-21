"""End-to-end automated vLLM discovery -> optimization -> plugin -> E2E loop."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from KernelHarness.agent import AgentConfig, AgentResult, atomic_write_text, run_agent
from KernelHarness.evaluation import EvalConfig
from KernelHarness.gpu_specs import GpuProfile, probe_gpu_profile
from KernelHarness.llm import LlmClient
from KernelHarness.optimizer import OptimizationConfig
from KernelHarness.synthesizer import SynthesisConfig
from KernelHarness.vllm_loop.e2e import (
    E2EResult,
    TargetSpec,
    VerifyConfig,
    run_e2e,
    verify_e2e_result,
)
from KernelHarness.vllm_loop.extractor import extract_task
from KernelHarness.vllm_loop.plugin_builder import (
    PLUGIN_ENTRY_NAME,
    PluginWorkspace,
    build_and_stage_op_patch,
)
from KernelHarness.vllm_loop.profiler import DiscoveryReport, run_discovery
from KernelHarness.vllm_loop.selector import OptimizationCandidate, select_hotspots


@dataclass(frozen=True, slots=True)
class VllmLoopConfig:
    """Configuration for the full automated vLLM optimization closed loop."""

    top_k: int = 5
    min_share_pct: float = 0.3
    min_op_speedup_pct: float = 3.0
    max_op_shape_regression_pct: float = 15.0
    max_synth_repairs: int = 5
    max_opt_rounds: int = 5
    opt_patience: int = 3
    prefill_repeats: int = 3
    decode_repeats: int = 2
    discover_only: bool = False
    verify: VerifyConfig = field(default_factory=VerifyConfig)


@dataclass(frozen=True, slots=True)
class CandidateOutcome:
    """Trace record for one attempted optimization candidate."""

    candidate: OptimizationCandidate
    status: str
    task_path: str = ""
    warmstart_used: bool = False
    vllm_baseline_ms: float | None = None
    triton_best_ms: float | None = None
    op_speedup_vs_vllm: float | None = None
    e2e_speedup_pct: float | None = None
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VllmLoopResult:
    """Final report of an automated vLLM closed-loop optimization run."""

    target_name: str
    output_dir: Path
    plugin_dir: Path
    baseline_e2e: E2EResult | None
    final_e2e: E2EResult | None
    discovery: DiscoveryReport | None
    candidates: tuple[OptimizationCandidate, ...]
    outcomes: tuple[CandidateOutcome, ...]
    accepted_ops: tuple[str, ...]
    completed: bool = True

    def to_trace_dict(self) -> dict[str, object]:
        return {
            "target_name": self.target_name,
            "output_dir": str(self.output_dir),
            "plugin_dir": str(self.plugin_dir),
            "completed": self.completed,
            "accepted_ops": list(self.accepted_ops),
            "baseline_e2e": self.baseline_e2e.to_dict() if self.baseline_e2e else None,
            "final_e2e": self.final_e2e.to_dict() if self.final_e2e else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _write_json(path: Path, payload: dict[str, object]) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _best_per_shape_ms(agent_res: AgentResult) -> dict[str, float]:
    if agent_res.optimization:
        for r in reversed(agent_res.optimization.rounds):
            if r.accepted and r.eval_result.per_shape_ms:
                return dict(r.eval_result.per_shape_ms)
    if agent_res.synthesis:
        return dict(agent_res.synthesis.eval_result.per_shape_ms)
    return {}


def _check_op_gate1(
    *,
    vllm_ms: float | None,
    triton_ms: float | None,
    min_op_speedup_pct: float,
    vllm_per_shape: dict[str, float],
    triton_per_shape: dict[str, float],
    max_shape_regression_pct: float,
) -> tuple[bool, float | None, tuple[str, ...]]:
    """Gate 1: Triton op must clearly beat vLLM baseline without shape regression."""
    if vllm_ms is None or triton_ms is None or triton_ms <= 0:
        return (False, None, ("Missing op latency measurements",))
    speedup = round(vllm_ms / triton_ms, 4)
    gain_pct = (vllm_ms - triton_ms) / vllm_ms * 100.0
    reasons: list[str] = []
    if gain_pct < min_op_speedup_pct:
        reasons.append(
            f"Op speedup {gain_pct:+.1f}% < required {min_op_speedup_pct:+.1f}% "
            f"({vllm_ms:.4f} -> {triton_ms:.4f} ms)"
        )
    for name, base_s in vllm_per_shape.items():
        if (cand_s := triton_per_shape.get(name)) is not None and base_s > 0:
            shape_gain = (base_s - cand_s) / base_s * 100.0
            if shape_gain < -max_shape_regression_pct:
                reasons.append(
                    f"Shape `{name}` regressed {shape_gain:+.1f}% "
                    f"(limit -{max_shape_regression_pct:.1f}%)"
                )
    return (not reasons, speedup, tuple(reasons))


def _run_candidate(
    cand: OptimizationCandidate,
    *,
    spec: TargetSpec,
    discovery: DiscoveryReport,
    current_e2e: E2EResult,
    plugin_ws: PluginWorkspace,
    run_dir: Path,
    llm: LlmClient,
    profile: GpuProfile,
    cfg: VllmLoopConfig,
    emit: Callable[[str], None],
) -> tuple[CandidateOutcome, E2EResult]:
    """Run Stage 3-5 (Extract -> KernelHarness -> Gate 1 -> Plugin -> Gate 2)."""
    cid = cand.candidate_id

    def _outcome(status: str, **kw: object) -> CandidateOutcome:
        return CandidateOutcome(candidate=cand, status=status, **kw)  # type: ignore[arg-type]

    ext = extract_task(
        cand,
        report=discovery,
        llm=llm,
        vllm_python=spec.vllm_python,
        output_dir=run_dir / "tasks",
    )
    if not ext.ok or ext.task_path is None:
        emit(f"[{cid}] extraction failed: {ext.error[:180]}")
        return (_outcome("extract_failed", reasons=(ext.error[:500],)), current_e2e)

    ws_used = ext.warmstart_kernel_path is not None
    emit(f"[{cid}] optimizing with KernelHarness (warmstart={ws_used})...")
    agent_cfg = AgentConfig(
        synthesis=SynthesisConfig(max_repair_rounds=cfg.max_synth_repairs),
        optimization=OptimizationConfig(
            max_rounds=cfg.max_opt_rounds, patience=cfg.opt_patience
        ),
        eval=EvalConfig(
            python_exe=spec.vllm_python,
            check_cuda_graph=True,
            skip_compile_baseline=True,
        ),
    )
    agent_res = run_agent(
        task_path=ext.task_path,
        llm=llm,
        gpu_profile=profile,
        config=agent_cfg,
        init_kernel_path=ext.warmstart_kernel_path,
        output_dir=run_dir / "kernel_runs" / cid,
        on_status=lambda m: emit(f"[{cid}] {m}"),
    )
    common = {"task_path": str(ext.task_path), "warmstart_used": ws_used}
    if not agent_res.ok:
        return (
            _outcome(
                "opt_failed",
                reasons=("KernelHarness did not produce a verified Triton kernel",),
                **common,
            ),
            current_e2e,
        )

    vllm_ms, triton_ms = agent_res.baseline.reference_ms, agent_res.best_ms
    g1_ok, op_speedup, g1_reasons = _check_op_gate1(
        vllm_ms=vllm_ms,
        triton_ms=triton_ms,
        min_op_speedup_pct=cfg.min_op_speedup_pct,
        vllm_per_shape=agent_res.baseline.custom_per_shape_ms,
        triton_per_shape=_best_per_shape_ms(agent_res),
        max_shape_regression_pct=cfg.max_op_shape_regression_pct,
    )
    common.update(
        {
            "vllm_baseline_ms": vllm_ms,
            "triton_best_ms": triton_ms,
            "op_speedup_vs_vllm": op_speedup,
        }
    )
    if not g1_ok:
        emit(f"[{cid}] Gate 1 rejected: {'; '.join(g1_reasons)}")
        return (_outcome("gate1_rejected", reasons=g1_reasons, **common), current_e2e)

    emit(f"[{cid}] Gate 1 PASSED ({op_speedup:.2f}x vs vLLM); building plugin...")
    built_ok, op_rec, build_err = build_and_stage_op_patch(
        plugin_ws,
        candidate=cand,
        best_kernel_code=agent_res.best_code,
        task_path=ext.task_path,
        llm=llm,
        vllm_python=spec.vllm_python,
        op_speedup_vs_vllm=op_speedup,
    )
    if not built_ok or op_rec is None:
        emit(f"[{cid}] plugin build failed: {build_err[:200]}")
        return (
            _outcome("plugin_failed", reasons=(build_err[:500],), **common),
            current_e2e,
        )

    emit(f"[{cid}] running Gate 2 E2E verification on offline vLLM...")
    cand_e2e = run_e2e(
        spec,
        plugin_dir=plugin_ws.plugin_dir,
        plugin_name=PLUGIN_ENTRY_NAME,
        cache_root=run_dir / "e2e_caches" / cid,
        prefill_repeats=cfg.prefill_repeats,
        decode_repeats=cfg.decode_repeats,
    )
    ver_cfg = replace(cfg.verify, require_fx_matches=plugin_ws.active_fx_pass_ids())
    ver = verify_e2e_result(current_e2e, cand_e2e, config=ver_cfg)
    if ver.accepted:
        emit(
            f"[{cid}] Gate 2 ACCEPTED "
            f"(E2E {ver.e2e_speedup_pct:+.2f}%, op {op_speedup:.2f}x)"
        )
        mod_code = (plugin_ws.ops_dir / f"{cid}.py").read_text(encoding="utf-8")
        plugin_ws.stage_op(
            replace(op_rec, e2e_speedup_pct=ver.e2e_speedup_pct), mod_code
        )
        return (
            _outcome("accepted", e2e_speedup_pct=ver.e2e_speedup_pct, **common),
            cand_e2e,
        )

    emit(f"[{cid}] Gate 2 REJECTED (rolling back): {'; '.join(ver.reasons)}")
    plugin_ws.rollback_op(cid)
    return (
        _outcome(
            "gate2_rejected",
            e2e_speedup_pct=ver.e2e_speedup_pct,
            reasons=ver.reasons,
            **common,
        ),
        current_e2e,
    )


def run_vllm_loop(
    spec: TargetSpec,
    *,
    llm: LlmClient,
    output_dir: str | Path,
    gpu_profile: GpuProfile | None = None,
    config: VllmLoopConfig | None = None,
    on_status: Callable[[str], None] | None = None,
) -> VllmLoopResult:
    """Execute the full automated vLLM discovery, optimization, and E2E loop."""
    cfg = config or VllmLoopConfig()
    profile = gpu_profile or probe_gpu_profile()
    run_dir = Path(output_dir).resolve()
    disc_dir = run_dir / "discovery"
    plugin_ws = PluginWorkspace(run_dir / "plugin")
    plugin_ws.ensure_scaffold()
    emit = on_status or (lambda _m: None)

    baseline_e2e: E2EResult | None = None
    final_e2e: E2EResult | None = None
    discovery: DiscoveryReport | None = None
    candidates: list[OptimizationCandidate] = []
    outcomes: list[CandidateOutcome] = []

    def checkpoint(*, completed: bool = False) -> VllmLoopResult:
        res = VllmLoopResult(
            target_name=spec.name,
            output_dir=run_dir,
            plugin_dir=plugin_ws.plugin_dir,
            baseline_e2e=baseline_e2e,
            final_e2e=final_e2e,
            discovery=discovery,
            candidates=tuple(candidates),
            outcomes=tuple(outcomes),
            accepted_ops=tuple(op.candidate_id for op in plugin_ws.list_ops()),
            completed=completed,
        )
        _write_json(run_dir / "vllm_trace.json", res.to_trace_dict())
        return res

    # Stage 1a: E2E baseline (resumable)
    base_e2e_path = disc_dir / "baseline_e2e.json"
    if base_e2e_path.is_file():
        emit("[stage 1] resuming cached E2E baseline...")
        baseline_e2e = E2EResult.from_dict(
            json.loads(base_e2e_path.read_text(encoding="utf-8"))
        )
    else:
        emit("[stage 1] measuring baseline offline vLLM E2E (CUDA Graph ON)...")
        baseline_e2e = run_e2e(
            spec, prefill_repeats=cfg.prefill_repeats, decode_repeats=cfg.decode_repeats
        )
        _write_json(base_e2e_path, baseline_e2e.to_dict())
    if not baseline_e2e.ok:
        emit(f"[stage 1] baseline E2E FAILED: {baseline_e2e.error}")
        return checkpoint(completed=True)
    final_e2e = baseline_e2e

    # Stage 1b: Dual-track discovery (resumable)
    disc_json = disc_dir / "discovery_report.json"
    if disc_json.is_file():
        emit("[stage 1] resuming cached discovery report...")
        discovery = DiscoveryReport.from_dict(
            json.loads(disc_json.read_text(encoding="utf-8"))
        )
    if discovery is None or not discovery.ok:
        emit("[stage 1] running dual-track discovery (nsys + FX/inventory/shapes)...")
        discovery = run_discovery(spec, output_dir=disc_dir)
    if not discovery.ok:
        emit(f"[stage 1] discovery FAILED: {discovery.nsys_error}")
        return checkpoint(completed=True)

    # Stage 2: Hotspot selection
    emit(f"[stage 2] ranking top-{cfg.top_k} pure-Triton candidates...")
    candidates = select_hotspots(
        discovery,
        llm=llm,
        gpu_profile=profile,
        top_k=cfg.top_k,
        min_share_pct=cfg.min_share_pct,
    )
    emit(f"[stage 2] selected {len(candidates)} candidate(s)")
    checkpoint()
    if cfg.discover_only or not candidates:
        return checkpoint(completed=True)

    # Stage 3-5: Candidate loop with cumulative plugin stacking
    current_e2e = baseline_e2e
    for idx, cand in enumerate(candidates, 1):
        emit(
            f"[candidate {idx}/{len(candidates)}] {cand.candidate_id} "
            f"({cand.kind}, {cand.injection_strategy}, "
            f"est={cand.estimated_gpu_share_pct:.2f}%)"
        )
        outcome, current_e2e = _run_candidate(
            cand,
            spec=spec,
            discovery=discovery,
            current_e2e=current_e2e,
            plugin_ws=plugin_ws,
            run_dir=run_dir,
            llm=llm,
            profile=profile,
            cfg=cfg,
            emit=emit,
        )
        final_e2e = current_e2e
        outcomes.append(outcome)
        checkpoint()

    return checkpoint(completed=True)
