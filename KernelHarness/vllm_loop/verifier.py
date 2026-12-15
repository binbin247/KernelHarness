"""End-to-end vLLM verification gate: CUDA Graph, dual accuracy, and E2E speed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from KernelHarness.vllm_loop.target import E2EResult, PromptOutput, StageTiming


@dataclass(frozen=True, slots=True)
class VerifyConfig:
    """Thresholds for Gate 2 end-to-end vLLM acceptance."""

    min_e2e_speedup_pct: float = 0.0
    max_stage_regression_pct: float = 2.0
    min_greedy_match_rate: float = 0.98
    max_logprob_abs_diff: float = 0.15
    max_logprob_mean_diff: float = 0.03
    require_plugin_loaded: bool = True
    require_cudagraph: bool = True
    require_fx_matches: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AccuracyMetrics:
    """Dual accuracy comparison between baseline and plugin E2E runs."""

    total_tokens: int
    matched_tokens: int
    greedy_match_rate: float
    first_token_exact: bool
    compared_logprobs: int
    max_logprob_abs_diff: float
    mean_logprob_abs_diff: float


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Final Gate 2 decision and detailed E2E evidence."""

    accepted: bool
    reasons: tuple[str, ...]
    accuracy: AccuracyMetrics | None
    prefill_speedup_pct: float | None
    decode_b1_speedup_pct: float | None
    decode_b4_speedup_pct: float | None
    e2e_speedup_pct: float | None
    plugin_loaded: bool
    cudagraph_enabled: bool

    def to_dict(self) -> dict[str, object]:
        acc = self.accuracy
        return {
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "accuracy": (
                {
                    "total_tokens": acc.total_tokens,
                    "matched_tokens": acc.matched_tokens,
                    "greedy_match_rate": round(acc.greedy_match_rate, 6),
                    "first_token_exact": acc.first_token_exact,
                    "compared_logprobs": acc.compared_logprobs,
                    "max_logprob_abs_diff": round(acc.max_logprob_abs_diff, 6),
                    "mean_logprob_abs_diff": round(acc.mean_logprob_abs_diff, 6),
                }
                if acc is not None
                else None
            ),
            "prefill_speedup_pct": (
                round(self.prefill_speedup_pct, 3)
                if self.prefill_speedup_pct is not None
                else None
            ),
            "decode_b1_speedup_pct": (
                round(self.decode_b1_speedup_pct, 3)
                if self.decode_b1_speedup_pct is not None
                else None
            ),
            "decode_b4_speedup_pct": (
                round(self.decode_b4_speedup_pct, 3)
                if self.decode_b4_speedup_pct is not None
                else None
            ),
            "e2e_speedup_pct": (
                round(self.e2e_speedup_pct, 3)
                if self.e2e_speedup_pct is not None
                else None
            ),
            "plugin_loaded": self.plugin_loaded,
            "cudagraph_enabled": self.cudagraph_enabled,
        }


def _speedup_pct(base: StageTiming | None, cand: StageTiming | None) -> float | None:
    if base is None or cand is None or base.median_ms <= 0 or cand.median_ms <= 0:
        return None
    return (base.median_ms - cand.median_ms) / base.median_ms * 100.0


def _compare_outputs(
    base_outs: tuple[PromptOutput, ...], cand_outs: tuple[PromptOutput, ...]
) -> AccuracyMetrics:
    base_map = {(o.stage, o.prompt_idx): o for o in base_outs}
    cand_map = {(o.stage, o.prompt_idx): o for o in cand_outs}

    total_toks = 0
    matched_toks = 0
    first_exact = True
    lp_diffs: list[float] = []

    for key, b_out in base_map.items():
        c_out = cand_map.get(key)
        if c_out is None:
            first_exact = False
            total_toks += len(b_out.token_ids)
            continue

        n_tok = min(len(b_out.token_ids), len(c_out.token_ids))
        max_tok = max(len(b_out.token_ids), len(c_out.token_ids))
        total_toks += max_tok
        if n_tok > 0 and b_out.token_ids[0] != c_out.token_ids[0]:
            first_exact = False
        for i in range(n_tok):
            if b_out.token_ids[i] == c_out.token_ids[i]:
                matched_toks += 1

        # Compare top-k logprobs up to the first greedy divergence (or step 0)
        for step_idx in range(min(len(b_out.top_logprobs), len(c_out.top_logprobs))):
            if step_idx > 0 and (
                step_idx - 1 >= n_tok
                or b_out.token_ids[step_idx - 1] != c_out.token_ids[step_idx - 1]
            ):
                break
            b_lp = b_out.top_logprobs[step_idx]
            c_lp = c_out.top_logprobs[step_idx]
            for tok_id, b_val in b_lp.items():
                if tok_id in c_lp:
                    lp_diffs.append(abs(b_val - c_lp[tok_id]))

    match_rate = (matched_toks / total_toks) if total_toks > 0 else 1.0
    max_diff = max(lp_diffs) if lp_diffs else 0.0
    mean_diff = (sum(lp_diffs) / len(lp_diffs)) if lp_diffs else 0.0
    return AccuracyMetrics(
        total_tokens=total_toks,
        matched_tokens=matched_toks,
        greedy_match_rate=match_rate,
        first_token_exact=first_exact,
        compared_logprobs=len(lp_diffs),
        max_logprob_abs_diff=max_diff,
        mean_logprob_abs_diff=mean_diff,
    )


def verify_e2e_result(
    baseline: E2EResult,
    candidate: E2EResult,
    config: VerifyConfig | None = None,
) -> VerificationReport:
    """Apply Gate 2 (CUDA Graph, plugin load, dual accuracy, E2E non-regression)."""
    cfg = config or VerifyConfig()
    reasons: list[str] = []

    if not baseline.ok:
        return VerificationReport(
            accepted=False,
            reasons=(f"Baseline E2E failed: {baseline.error}",),
            accuracy=None,
            prefill_speedup_pct=None,
            decode_b1_speedup_pct=None,
            decode_b4_speedup_pct=None,
            e2e_speedup_pct=None,
            plugin_loaded=candidate.plugin_loaded,
            cudagraph_enabled=candidate.cudagraph_enabled,
        )

    if not candidate.ok:
        return VerificationReport(
            accepted=False,
            reasons=(f"Candidate E2E failed: {candidate.error}",),
            accuracy=None,
            prefill_speedup_pct=None,
            decode_b1_speedup_pct=None,
            decode_b4_speedup_pct=None,
            e2e_speedup_pct=None,
            plugin_loaded=candidate.plugin_loaded,
            cudagraph_enabled=candidate.cudagraph_enabled,
        )

    if cfg.require_plugin_loaded and not candidate.plugin_loaded:
        reasons.append("vLLM plugin did not report as loaded")

    if cfg.require_cudagraph and not candidate.cudagraph_enabled:
        reasons.append("CUDA Graph was disabled or fell back to eager")

    if cfg.require_fx_matches:
        raw_counts = candidate.plugin_manifest.get("fx_match_counts", {})
        counts = raw_counts if isinstance(raw_counts, dict) else {}
        for pass_id in cfg.require_fx_matches:
            if int(counts.get(pass_id, 0)) <= 0:
                reasons.append(f"FX fusion pass `{pass_id}` matched 0 subgraphs")

    acc = _compare_outputs(baseline.outputs, candidate.outputs)
    if acc.greedy_match_rate < cfg.min_greedy_match_rate:
        reasons.append(
            f"Greedy token match {acc.greedy_match_rate:.4f} < "
            f"{cfg.min_greedy_match_rate:.4f}"
        )
    if acc.compared_logprobs > 0:
        if acc.max_logprob_abs_diff > cfg.max_logprob_abs_diff:
            reasons.append(
                f"Max logprob diff {acc.max_logprob_abs_diff:.4f} > "
                f"{cfg.max_logprob_abs_diff:.4f}"
            )
        if acc.mean_logprob_abs_diff > cfg.max_logprob_mean_diff:
            reasons.append(
                f"Mean logprob diff {acc.mean_logprob_abs_diff:.4f} > "
                f"{cfg.max_logprob_mean_diff:.4f}"
            )

    pf_sp = _speedup_pct(baseline.prefill, candidate.prefill)
    d1_sp = _speedup_pct(baseline.decode_b1, candidate.decode_b1)
    d4_sp = _speedup_pct(baseline.decode_b4, candidate.decode_b4)

    # Combined wall-time speedup across all measured stages
    base_total = sum(
        s.median_ms
        for s in (baseline.prefill, baseline.decode_b1, baseline.decode_b4)
        if s is not None
    )
    cand_total = sum(
        s.median_ms
        for s in (candidate.prefill, candidate.decode_b1, candidate.decode_b4)
        if s is not None
    )
    e2e_sp = (
        (base_total - cand_total) / base_total * 100.0
        if base_total > 0 and cand_total > 0
        else None
    )

    if e2e_sp is None:
        reasons.append("Missing E2E latency measurements")
    elif e2e_sp < cfg.min_e2e_speedup_pct:
        reasons.append(
            f"E2E speedup {e2e_sp:+.2f}% < required {cfg.min_e2e_speedup_pct:+.2f}%"
        )

    for stage_name, sp in (
        ("prefill", pf_sp),
        ("decode_b1", d1_sp),
        ("decode_b4", d4_sp),
    ):
        if sp is not None and sp < -cfg.max_stage_regression_pct:
            reasons.append(
                f"Stage `{stage_name}` regressed by {sp:+.2f}% "
                f"(limit -{cfg.max_stage_regression_pct:.1f}%)"
            )

    return VerificationReport(
        accepted=len(reasons) == 0,
        reasons=tuple(reasons),
        accuracy=acc,
        prefill_speedup_pct=pf_sp,
        decode_b1_speedup_pct=d1_sp,
        decode_b4_speedup_pct=d4_sp,
        e2e_speedup_pct=e2e_sp,
        plugin_loaded=candidate.plugin_loaded,
        cudagraph_enabled=candidate.cudagraph_enabled,
    )


def verify_plugin_e2e(
    spec_path: str | Path,
    *,
    baseline: E2EResult,
    plugin_dir: Path,
    plugin_name: str,
    cache_root: Path,
    vllm_python: str | Path | None = None,
    config: VerifyConfig | None = None,
    prefill_repeats: int = 3,
    decode_repeats: int = 2,
) -> tuple[E2EResult, VerificationReport]:
    """Run offline vLLM with plugin active and evaluate Gate 2."""
    from KernelHarness.vllm_loop.target import load_target_spec, run_e2e

    spec = load_target_spec(spec_path, vllm_python)
    cand = run_e2e(
        spec,
        plugin_dir=plugin_dir,
        plugin_name=plugin_name,
        cache_root=cache_root,
        prefill_repeats=prefill_repeats,
        decode_repeats=decode_repeats,
    )
    report = verify_e2e_result(baseline, cand, config=config)
    return (cand, report)
