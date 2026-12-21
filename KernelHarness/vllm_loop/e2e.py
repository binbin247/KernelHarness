"""Offline vLLM E2E target runner and Gate 2 accuracy/latency verification."""

from __future__ import annotations

import ast
import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from KernelHarness.evaluation.evaluator import (
    build_worker_pythonpath,
    resolve_python_exe,
    run_isolated,
)


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """Offline vLLM target script and its target Python interpreter."""

    name: str
    target_path: Path
    vllm_python: Path


@dataclass(frozen=True, slots=True)
class StageTiming:
    """Latency and token throughput for one inference stage."""

    median_ms: float
    runs_ms: tuple[float, ...]
    total_tokens: int
    tok_per_s: float


@dataclass(frozen=True, slots=True)
class PromptOutput:
    """Deterministic greedy tokens and top-k logprobs for E2E accuracy gating."""

    stage: str
    prompt_idx: int
    prompt_len: int
    token_ids: tuple[int, ...]
    top_logprobs: tuple[dict[int, float], ...]


@dataclass(frozen=True, slots=True)
class E2EResult:
    """End-to-end offline vLLM benchmark and accuracy capture outcome."""

    ok: bool
    error: str = ""
    prefill: StageTiming | None = None
    decode_b1: StageTiming | None = None
    decode_b4: StageTiming | None = None
    outputs: tuple[PromptOutput, ...] = ()
    plugin_loaded: bool = False
    plugin_manifest: dict[str, object] = field(default_factory=dict)
    cudagraph_enabled: bool = True
    wall_s: float = 0.0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        for out in data["outputs"]:
            out["top_logprobs"] = [
                {str(k): v for k, v in step.items()} for step in out["top_logprobs"]
            ]
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> E2EResult:
        def _stage(raw: object) -> StageTiming | None:
            if not isinstance(raw, Mapping):
                return None
            return StageTiming(
                median_ms=float(raw["median_ms"]),  # type: ignore[arg-type]
                runs_ms=tuple(float(x) for x in raw.get("runs_ms", [])),  # type: ignore[union-attr]
                total_tokens=int(raw.get("total_tokens", 0)),  # type: ignore[arg-type]
                tok_per_s=float(raw.get("tok_per_s", 0.0)),  # type: ignore[arg-type]
            )

        outs = tuple(
            PromptOutput(
                stage=str(it.get("stage", "")),
                prompt_idx=int(it.get("prompt_idx", 0)),
                prompt_len=int(it.get("prompt_len", 0)),
                token_ids=tuple(int(t) for t in it.get("token_ids", [])),
                top_logprobs=tuple(
                    {int(k): float(v) for k, v in step.items()}
                    for step in it.get("top_logprobs", [])
                    if isinstance(step, Mapping)
                ),
            )
            for it in (data.get("outputs") or [])  # type: ignore[union-attr]
            if isinstance(it, Mapping)
        )
        raw_m = data.get("plugin_manifest")
        return cls(
            ok=bool(data.get("ok", False)),
            error=str(data.get("error", "")),
            prefill=_stage(data.get("prefill")),
            decode_b1=_stage(data.get("decode_b1")),
            decode_b4=_stage(data.get("decode_b4")),
            outputs=outs,
            plugin_loaded=bool(data.get("plugin_loaded", False)),
            plugin_manifest=dict(raw_m) if isinstance(raw_m, Mapping) else {},
            cudagraph_enabled=bool(data.get("cudagraph_enabled", True)),
            wall_s=float(data.get("wall_s", 0.0)),  # type: ignore[arg-type]
        )


def load_target_spec(
    target_path: str | Path, vllm_python: str | Path | None = None
) -> TargetSpec:
    """Resolve an offline vLLM target script and its target Python interpreter."""
    resolved = Path(target_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"vLLM target script not found: {resolved}")

    name = resolved.stem
    try:
        for node in ast.parse(resolved.read_text(encoding="utf-8")).body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
                and any(
                    isinstance(t, ast.Name) and t.id == "TARGET_NAME"
                    for t in node.targets
                )
            ):
                name = node.value.value
    except SyntaxError:
        pass

    sibling = resolved.parent / ".venv" / "bin" / "python"
    if vllm_python is not None:
        py_path = Path(os.path.abspath(vllm_python))
    elif sibling.is_file():
        py_path = Path(os.path.abspath(sibling))
    else:
        py_path = Path(resolve_python_exe(None))
    if not py_path.is_file():
        raise FileNotFoundError(f"Target vLLM Python not found: {py_path}")
    return TargetSpec(name=name, target_path=resolved, vllm_python=py_path)


def build_target_env(
    spec: TargetSpec,
    *,
    plugin_dir: Path | None = None,
    plugin_name: str | None = None,
    cache_root: Path | None = None,
    single_process: bool = False,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build isolated environment variables for target-venv vLLM subprocesses."""
    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.update(
        {
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "PATH": f"{spec.vllm_python.parent}{os.pathsep}{env.get('PATH', '')}",
        }
    )

    base_pp = build_worker_pythonpath(spec.vllm_python)
    pp_parts = [str(plugin_dir.resolve())] if plugin_dir is not None else []
    pp_parts.extend(p for p in base_pp.split(os.pathsep) if p)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    if plugin_name:
        env["VLLM_PLUGINS"] = plugin_name
    elif plugin_dir is None:
        env.pop("VLLM_PLUGINS", None)

    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)
        env["VLLM_CACHE_ROOT"] = str(cache_root / "vllm_cache")
        env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_root / "inductor_cache")
        env["TRITON_CACHE_DIR"] = str(cache_root / "triton_cache")

    if single_process:
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if extra_env:
        env.update(extra_env)
    return env


def run_e2e(
    spec: TargetSpec,
    *,
    plugin_dir: Path | None = None,
    plugin_name: str | None = None,
    cache_root: Path | None = None,
    prefill_repeats: int = 3,
    decode_repeats: int = 2,
    single_process: bool = False,
    timeout_s: float = 900.0,
    extra_env: Mapping[str, str] | None = None,
) -> E2EResult:
    """Run offline vLLM E2E timing and deterministic outputs in a child process."""
    with tempfile.TemporaryDirectory(prefix="kh_vllm_e2e_") as tmp:
        tmp_dir = Path(tmp)
        result_path = tmp_dir / "e2e_result.json"
        merged_extra = {"KH_PLUGIN_STATUS_FILE": str(tmp_dir / "plugin_status.json")}
        if extra_env:
            merged_extra.update(extra_env)

        env = build_target_env(
            spec,
            plugin_dir=plugin_dir,
            plugin_name=plugin_name,
            cache_root=cache_root,
            single_process=single_process,
            extra_env=merged_extra,
        )
        cmd = [
            str(spec.vllm_python),
            "-m",
            "KernelHarness.vllm_loop._target_worker",
            "--mode",
            "e2e",
            "--target",
            str(spec.target_path),
            "--result-json",
            str(result_path),
            "--prefill-repeats",
            str(prefill_repeats),
            "--decode-repeats",
            str(decode_repeats),
        ]
        rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
        if rc is None:
            return E2EResult(
                ok=False, error=f"vLLM E2E timed out after {timeout_s:.0f}s"
            )
        if result_path.is_file():
            try:
                data = json.loads(result_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return E2EResult.from_dict(data)
            except (OSError, json.JSONDecodeError) as exc:
                return E2EResult(ok=False, error=f"Failed to parse E2E JSON: {exc}")
        tail = (stderr or stdout).strip()[-1500:]
        return E2EResult(ok=False, error=f"vLLM E2E worker crashed (rc={rc}): {tail}")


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
    """Gate 2 decision and E2E accuracy/latency metrics."""

    accepted: bool
    reasons: tuple[str, ...]
    accuracy: AccuracyMetrics | None = None
    prefill_speedup_pct: float | None = None
    decode_b1_speedup_pct: float | None = None
    decode_b4_speedup_pct: float | None = None
    e2e_speedup_pct: float | None = None
    plugin_loaded: bool = False
    cudagraph_enabled: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _speedup_pct(base: StageTiming | None, cand: StageTiming | None) -> float | None:
    if base is None or cand is None or base.median_ms <= 0 or cand.median_ms <= 0:
        return None
    return round((base.median_ms - cand.median_ms) / base.median_ms * 100.0, 3)


def _compare_outputs(
    base_outs: tuple[PromptOutput, ...], cand_outs: tuple[PromptOutput, ...]
) -> AccuracyMetrics:
    cand_map = {(o.stage, o.prompt_idx): o for o in cand_outs}
    total_toks = matched_toks = 0
    first_exact = True
    lp_diffs: list[float] = []

    for b_out in base_outs:
        c_out = cand_map.get((b_out.stage, b_out.prompt_idx))
        if c_out is None:
            first_exact = False
            total_toks += len(b_out.token_ids)
            continue

        n_tok = min(len(b_out.token_ids), len(c_out.token_ids))
        total_toks += max(len(b_out.token_ids), len(c_out.token_ids))
        if n_tok > 0 and b_out.token_ids[0] != c_out.token_ids[0]:
            first_exact = False
        matched_toks += sum(
            b_out.token_ids[i] == c_out.token_ids[i] for i in range(n_tok)
        )
        for step in range(min(len(b_out.top_logprobs), len(c_out.top_logprobs))):
            if step > 0 and (
                step - 1 >= n_tok
                or b_out.token_ids[step - 1] != c_out.token_ids[step - 1]
            ):
                break
            c_lp = c_out.top_logprobs[step]
            lp_diffs.extend(
                abs(b_val - c_lp[tok])
                for tok, b_val in b_out.top_logprobs[step].items()
                if tok in c_lp
            )

    return AccuracyMetrics(
        total_tokens=total_toks,
        matched_tokens=matched_toks,
        greedy_match_rate=round(matched_toks / total_toks, 6) if total_toks else 1.0,
        first_token_exact=first_exact,
        compared_logprobs=len(lp_diffs),
        max_logprob_abs_diff=round(max(lp_diffs), 6) if lp_diffs else 0.0,
        mean_logprob_abs_diff=(
            round(sum(lp_diffs) / len(lp_diffs), 6) if lp_diffs else 0.0
        ),
    )


def verify_e2e_result(
    baseline: E2EResult,
    candidate: E2EResult,
    config: VerifyConfig | None = None,
) -> VerificationReport:
    """Apply Gate 2 (plugin load, CUDA Graph, FX match, dual accuracy, E2E speed)."""
    cfg = config or VerifyConfig()
    for label, res in (("Baseline", baseline), ("Candidate", candidate)):
        if not res.ok:
            return VerificationReport(
                accepted=False,
                reasons=(f"{label} E2E failed: {res.error}",),
                plugin_loaded=candidate.plugin_loaded,
                cudagraph_enabled=candidate.cudagraph_enabled,
            )

    reasons: list[str] = []
    if cfg.require_plugin_loaded and not candidate.plugin_loaded:
        reasons.append("vLLM plugin did not report as loaded")
    if cfg.require_cudagraph and not candidate.cudagraph_enabled:
        reasons.append("CUDA Graph was disabled or fell back to eager")

    counts = candidate.plugin_manifest.get("fx_match_counts", {})
    counts_map = counts if isinstance(counts, dict) else {}
    for pass_id in cfg.require_fx_matches:
        if int(counts_map.get(pass_id, 0)) <= 0:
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
    base_tot = sum(
        s.median_ms
        for s in (baseline.prefill, baseline.decode_b1, baseline.decode_b4)
        if s is not None
    )
    cand_tot = sum(
        s.median_ms
        for s in (candidate.prefill, candidate.decode_b1, candidate.decode_b4)
        if s is not None
    )
    e2e_sp = (
        round((base_tot - cand_tot) / base_tot * 100.0, 3)
        if base_tot > 0 and cand_tot > 0
        else None
    )
    if e2e_sp is None:
        reasons.append("Missing E2E latency measurements")
    elif e2e_sp < cfg.min_e2e_speedup_pct:
        reasons.append(
            f"E2E speedup {e2e_sp:+.2f}% < required {cfg.min_e2e_speedup_pct:+.2f}%"
        )
    for name, sp in (("prefill", pf_sp), ("decode_b1", d1_sp), ("decode_b4", d4_sp)):
        if sp is not None and sp < -cfg.max_stage_regression_pct:
            reasons.append(
                f"Stage `{name}` regressed {sp:+.2f}% "
                f"(limit -{cfg.max_stage_regression_pct:.1f}%)"
            )

    return VerificationReport(
        accepted=not reasons,
        reasons=tuple(reasons),
        accuracy=acc,
        prefill_speedup_pct=pf_sp,
        decode_b1_speedup_pct=d1_sp,
        decode_b4_speedup_pct=d4_sp,
        e2e_speedup_pct=e2e_sp,
        plugin_loaded=candidate.plugin_loaded,
        cudagraph_enabled=candidate.cudagraph_enabled,
    )


def write_general_plugin_dist_info(
    plugin_dir: Path, *, dist_name: str, entry_name: str, entry_target: str
) -> None:
    """Write dist-info metadata registering one `vllm.general_plugins` entry point."""
    dist_info = plugin_dir / f"{dist_name}-0.1.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {dist_name}\nVersion: 0.1\n",
        encoding="utf-8",
    )
    (dist_info / "entry_points.txt").write_text(
        f"[vllm.general_plugins]\n{entry_name} = {entry_target}\n",
        encoding="utf-8",
    )
