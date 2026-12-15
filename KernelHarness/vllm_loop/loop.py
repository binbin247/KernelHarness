"""End-to-end automated vLLM discovery -> optimization -> plugin -> E2E loop."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from KernelHarness.agent import AgentConfig, run_agent
from KernelHarness.evaluation import EvalConfig
from KernelHarness.gpu_specs import GpuProfile, probe_gpu_profile
from KernelHarness.llm import LlmClient
from KernelHarness.optimizer import OptimizationConfig
from KernelHarness.synthesizer import SynthesisConfig
from KernelHarness.vllm_loop.extractor import extract_task
from KernelHarness.vllm_loop.plugin_builder import (
    PLUGIN_ENTRY_NAME,
    PluginOpRecord,
    PluginWorkspace,
    build_and_stage_op_patch,
)
from KernelHarness.vllm_loop.profiler import (
    DiscoveryReport,
    KernelChain,
    KernelStat,
    NsysReport,
    run_discovery,
)
from KernelHarness.vllm_loop.selector import OptimizationCandidate, select_hotspots
from KernelHarness.vllm_loop.target import E2EResult, TargetSpec, run_e2e
from KernelHarness.vllm_loop.verifier import VerifyConfig, verify_e2e_result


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
    """Complete trace for one attempted optimization candidate."""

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
        return {
            "candidate": self.candidate.to_dict(),
            "status": self.status,
            "task_path": self.task_path,
            "warmstart_used": self.warmstart_used,
            "vllm_baseline_ms": self.vllm_baseline_ms,
            "triton_best_ms": self.triton_best_ms,
            "op_speedup_vs_vllm": (
                round(self.op_speedup_vs_vllm, 4)
                if self.op_speedup_vs_vllm is not None
                else None
            ),
            "e2e_speedup_pct": (
                round(self.e2e_speedup_pct, 3)
                if self.e2e_speedup_pct is not None
                else None
            ),
            "reasons": list(self.reasons),
        }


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


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _load_discovery_report(path: Path) -> DiscoveryReport | None:
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    nsys_raw = raw.get("nsys")
    nsys_obj: NsysReport | None = None
    if isinstance(nsys_raw, dict):
        nsys_obj = NsysReport(
            total_gpu_ms=float(nsys_raw["total_gpu_ms"]),
            total_kernel_calls=int(nsys_raw["total_kernel_calls"]),
            category_ms={k: float(v) for k, v in nsys_raw["category_ms"].items()},
            kernels=tuple(KernelStat(**k) for k in nsys_raw["kernels"]),
            stage_totals_ms={
                k: float(v) for k, v in nsys_raw["stage_totals_ms"].items()
            },
            stage_kernels={
                st: tuple(KernelStat(**k) for k in kl)
                for st, kl in nsys_raw["stage_kernels"].items()
            },
            chains=tuple(
                KernelChain(
                    kernels=tuple(c["kernels"]),
                    categories=tuple(c["categories"]),
                    occurrences=int(c["occurrences"]),
                    total_ms=float(c["total_ms"]),
                    mean_us=float(c["mean_us"]),
                )
                for c in nsys_raw.get("chains", [])
            ),
        )
    return DiscoveryReport(
        target_name=str(raw["target_name"]),
        target_path=str(raw["target_path"]),
        vllm_python=str(raw["vllm_python"]),
        nsys=nsys_obj,
        inventory=list(raw.get("inventory", [])),
        shapes=dict(raw.get("shapes", {})),
        fx_graphs=list(raw.get("fx_graphs", [])),
        torch_prof=list(raw.get("torch_prof", [])),
        nsys_error=str(raw.get("nsys_error", "")),
        trace_error=str(raw.get("trace_error", "")),
    )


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
    speedup = vllm_ms / triton_ms
    gain_pct = (vllm_ms - triton_ms) / vllm_ms * 100.0
    reasons: list[str] = []
    if gain_pct < min_op_speedup_pct:
        reasons.append(
            f"Op speedup {gain_pct:+.1f}% < required {min_op_speedup_pct:+.1f}% "
            f"({vllm_ms:.4f} -> {triton_ms:.4f} ms)"
        )
    for shape_name, base_s in vllm_per_shape.items():
        cand_s = triton_per_shape.get(shape_name)
        if cand_s is not None and base_s > 0:
            shape_gain = (base_s - cand_s) / base_s * 100.0
            if shape_gain < -max_shape_regression_pct:
                reasons.append(
                    f"Shape `{shape_name}` regressed {shape_gain:+.1f}% "
                    f"(limit -{max_shape_regression_pct:.1f}%)"
                )
    return (len(reasons) == 0, speedup, tuple(reasons))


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
    run_dir.mkdir(parents=True, exist_ok=True)
    disc_dir = run_dir / "discovery"
    tasks_dir = run_dir / "tasks"
    opt_dir = run_dir / "kernel_runs"
    plugin_ws = PluginWorkspace(run_dir / "plugin")
    plugin_ws.ensure_scaffold()
    trace_path = run_dir / "vllm_trace.json"

    def emit(msg: str) -> None:
        if on_status is not None:
            on_status(msg)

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
        _atomic_write_json(trace_path, res.to_trace_dict())
        return res

    # Stage 1a: E2E Baseline (resumable)
    base_e2e_path = disc_dir / "baseline_e2e.json"
    if base_e2e_path.is_file():
        emit("[stage 1] resuming cached E2E baseline...")
        baseline_e2e = E2EResult.from_dict(
            json.loads(base_e2e_path.read_text(encoding="utf-8"))
        )
    else:
        emit("[stage 1] measuring baseline offline vLLM E2E (CUDA Graph ON)...")
        baseline_e2e = run_e2e(
            spec,
            prefill_repeats=cfg.prefill_repeats,
            decode_repeats=cfg.decode_repeats,
        )
        disc_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(base_e2e_path, baseline_e2e.to_dict())

    if not baseline_e2e.ok:
        emit(f"[stage 1] baseline E2E FAILED: {baseline_e2e.error}")
        return checkpoint(completed=True)
    final_e2e = baseline_e2e

    # Stage 1b: Dual-Track Discovery (resumable)
    disc_json = disc_dir / "discovery_report.json"
    if disc_json.is_file():
        emit("[stage 1] resuming cached discovery report...")
        discovery = _load_discovery_report(disc_json)
    if discovery is None or not discovery.ok:
        emit("[stage 1] running dual-track discovery (nsys + FX/inventory/shapes)...")
        discovery = run_discovery(spec, output_dir=disc_dir)
    if not discovery.ok:
        emit(f"[stage 1] discovery FAILED: {discovery.nsys_error}")
        return checkpoint(completed=True)

    # Stage 2: Hotspot Selection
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

    # Stage 3-5: Iterate candidates with Gate 1 (op) + Gate 2 (E2E) + cumulative plugin
    current_e2e = baseline_e2e
    for idx, cand in enumerate(candidates, 1):
        cid = cand.candidate_id
        emit(
            f"[candidate {idx}/{len(candidates)}] {cid} "
            f"({cand.kind}, {cand.injection_strategy}, "
            f"est={cand.estimated_gpu_share_pct:.2f}%)"
        )

        # Stage 3: Extract & pre-flight validate task
        ext = extract_task(
            cand,
            report=discovery,
            llm=llm,
            vllm_python=spec.vllm_python,
            output_dir=tasks_dir,
        )
        if not ext.ok or ext.task_path is None:
            emit(f"[{cid}] extraction failed: {ext.error[:180]}")
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="extract_failed",
                    reasons=(ext.error[:500],),
                )
            )
            checkpoint()
            continue

        # Stage 4: Reuse KernelHarness core engine inside target vLLM venv
        emit(
            f"[{cid}] optimizing with KernelHarness "
            f"(warmstart={ext.warmstart_kernel_path is not None})..."
        )
        agent_cfg = AgentConfig(
            synthesis=SynthesisConfig(max_repair_rounds=cfg.max_synth_repairs),
            optimization=OptimizationConfig(
                max_rounds=cfg.max_opt_rounds,
                patience=cfg.opt_patience,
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
            output_dir=opt_dir / cid,
            on_status=lambda m, _cid=cid: emit(f"[{_cid}] {m}"),
        )
        if not agent_res.ok:
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="opt_failed",
                    task_path=str(ext.task_path),
                    warmstart_used=ext.warmstart_kernel_path is not None,
                    reasons=("KernelHarness did not produce a verified Triton kernel",),
                )
            )
            checkpoint()
            continue

        vllm_ms = agent_res.baseline.reference_ms
        triton_ms = agent_res.best_ms
        triton_per_shape: dict[str, float] = {}
        if agent_res.optimization and agent_res.optimization.rounds:
            for r in reversed(agent_res.optimization.rounds):
                if r.accepted and r.eval_result.per_shape_ms:
                    triton_per_shape = dict(r.eval_result.per_shape_ms)
                    break
        if not triton_per_shape and agent_res.synthesis:
            triton_per_shape = dict(agent_res.synthesis.eval_result.per_shape_ms)

        g1_ok, op_speedup, g1_reasons = _check_op_gate1(
            vllm_ms=vllm_ms,
            triton_ms=triton_ms,
            min_op_speedup_pct=cfg.min_op_speedup_pct,
            vllm_per_shape=agent_res.baseline.custom_per_shape_ms,
            triton_per_shape=triton_per_shape,
            max_shape_regression_pct=cfg.max_op_shape_regression_pct,
        )
        if not g1_ok:
            emit(f"[{cid}] Gate 1 rejected: {'; '.join(g1_reasons)}")
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="gate1_rejected",
                    task_path=str(ext.task_path),
                    warmstart_used=ext.warmstart_kernel_path is not None,
                    vllm_baseline_ms=vllm_ms,
                    triton_best_ms=triton_ms,
                    op_speedup_vs_vllm=op_speedup,
                    reasons=g1_reasons,
                )
            )
            checkpoint()
            continue

        # Stage 5a: Build & dry-run non-invasive vLLM plugin op
        emit(
            f"[{cid}] Gate 1 PASSED ({op_speedup:.2f}x vs vLLM); "
            "building non-invasive vLLM plugin..."
        )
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
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="plugin_failed",
                    task_path=str(ext.task_path),
                    warmstart_used=ext.warmstart_kernel_path is not None,
                    vllm_baseline_ms=vllm_ms,
                    triton_best_ms=triton_ms,
                    op_speedup_vs_vllm=op_speedup,
                    reasons=(build_err[:500],),
                )
            )
            checkpoint()
            continue

        # Stage 5b: E2E verification with isolated Inductor/vLLM cache
        emit(f"[{cid}] running Gate 2 E2E verification on offline vLLM...")
        cache_dir = run_dir / "e2e_caches" / cid
        cand_e2e = run_e2e(
            spec,
            plugin_dir=plugin_ws.plugin_dir,
            plugin_name=PLUGIN_ENTRY_NAME,
            cache_root=cache_dir,
            prefill_repeats=cfg.prefill_repeats,
            decode_repeats=cfg.decode_repeats,
        )
        verify_cfg = VerifyConfig(
            min_e2e_speedup_pct=cfg.verify.min_e2e_speedup_pct,
            max_stage_regression_pct=cfg.verify.max_stage_regression_pct,
            min_greedy_match_rate=cfg.verify.min_greedy_match_rate,
            max_logprob_abs_diff=cfg.verify.max_logprob_abs_diff,
            max_logprob_mean_diff=cfg.verify.max_logprob_mean_diff,
            require_plugin_loaded=cfg.verify.require_plugin_loaded,
            require_cudagraph=cfg.verify.require_cudagraph,
            require_fx_matches=plugin_ws.active_fx_pass_ids(),
        )
        ver = verify_e2e_result(current_e2e, cand_e2e, config=verify_cfg)
        if ver.accepted:
            emit(
                f"[{cid}] Gate 2 ACCEPTED "
                f"(E2E {ver.e2e_speedup_pct:+.2f}%, op {op_speedup:.2f}x)"
            )
            # Persist E2E speedup into manifest record
            updated = PluginOpRecord(
                candidate_id=op_rec.candidate_id,
                kind=op_rec.kind,
                injection_strategy=op_rec.injection_strategy,
                target_class=op_rec.target_class,
                code_sha256=op_rec.code_sha256,
                op_speedup_vs_vllm=op_rec.op_speedup_vs_vllm,
                e2e_speedup_pct=ver.e2e_speedup_pct,
            )
            mod_code = (plugin_ws.ops_dir / f"{cid}.py").read_text(encoding="utf-8")
            plugin_ws.stage_op(updated, mod_code)
            current_e2e = cand_e2e
            final_e2e = cand_e2e
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="accepted",
                    task_path=str(ext.task_path),
                    warmstart_used=ext.warmstart_kernel_path is not None,
                    vllm_baseline_ms=vllm_ms,
                    triton_best_ms=triton_ms,
                    op_speedup_vs_vllm=op_speedup,
                    e2e_speedup_pct=ver.e2e_speedup_pct,
                )
            )
        else:
            emit(f"[{cid}] Gate 2 REJECTED (rolling back): {'; '.join(ver.reasons)}")
            plugin_ws.rollback_op(cid)
            outcomes.append(
                CandidateOutcome(
                    candidate=cand,
                    status="gate2_rejected",
                    task_path=str(ext.task_path),
                    warmstart_used=ext.warmstart_kernel_path is not None,
                    vllm_baseline_ms=vllm_ms,
                    triton_best_ms=triton_ms,
                    op_speedup_vs_vllm=op_speedup,
                    e2e_speedup_pct=ver.e2e_speedup_pct,
                    reasons=ver.reasons,
                )
            )
        checkpoint()

    return checkpoint(completed=True)
