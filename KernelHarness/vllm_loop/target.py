"""Offline vLLM target specification and isolated subprocess execution."""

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
    """Pointer to an offline vLLM target script and its target Python environment."""

    name: str
    target_path: Path
    vllm_python: Path


@dataclass(frozen=True, slots=True)
class StageTiming:
    """Latency and token throughput measurements for one inference stage."""

    median_ms: float
    runs_ms: tuple[float, ...]
    total_tokens: int
    tok_per_s: float


@dataclass(frozen=True, slots=True)
class PromptOutput:
    """Deterministic generation output and top-k logprobs for E2E accuracy gating."""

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
        return {
            "ok": self.ok,
            "error": self.error,
            "prefill": asdict(self.prefill) if self.prefill else None,
            "decode_b1": asdict(self.decode_b1) if self.decode_b1 else None,
            "decode_b4": asdict(self.decode_b4) if self.decode_b4 else None,
            "outputs": [
                {
                    "stage": o.stage,
                    "prompt_idx": o.prompt_idx,
                    "prompt_len": o.prompt_len,
                    "token_ids": list(o.token_ids),
                    "top_logprobs": [
                        {str(k): v for k, v in step.items()} for step in o.top_logprobs
                    ],
                }
                for o in self.outputs
            ],
            "plugin_loaded": self.plugin_loaded,
            "plugin_manifest": self.plugin_manifest,
            "cudagraph_enabled": self.cudagraph_enabled,
            "wall_s": self.wall_s,
        }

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

        outs: list[PromptOutput] = []
        raw_outs = data.get("outputs", [])
        if isinstance(raw_outs, list):
            for item in raw_outs:
                if not isinstance(item, Mapping):
                    continue
                lps = tuple(
                    {int(k): float(v) for k, v in step.items()}
                    for step in item.get("top_logprobs", [])
                    if isinstance(step, Mapping)
                )
                outs.append(
                    PromptOutput(
                        stage=str(item.get("stage", "")),
                        prompt_idx=int(item.get("prompt_idx", 0)),
                        prompt_len=int(item.get("prompt_len", 0)),
                        token_ids=tuple(int(t) for t in item.get("token_ids", [])),
                        top_logprobs=lps,
                    )
                )
        raw_manifest = data.get("plugin_manifest", {})
        manifest = dict(raw_manifest) if isinstance(raw_manifest, Mapping) else {}
        return cls(
            ok=bool(data.get("ok", False)),
            error=str(data.get("error", "")),
            prefill=_stage(data.get("prefill")),
            decode_b1=_stage(data.get("decode_b1")),
            decode_b4=_stage(data.get("decode_b4")),
            outputs=tuple(outs),
            plugin_loaded=bool(data.get("plugin_loaded", False)),
            plugin_manifest=manifest,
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
        tree = ast.parse(resolved.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Name)
                        and tgt.id == "TARGET_NAME"
                        and isinstance(node.value.value, str)
                    ):
                        name = node.value.value
    except SyntaxError:
        pass

    if vllm_python is not None:
        py_path = Path(os.path.abspath(vllm_python))
    else:
        sibling = resolved.parent / ".venv" / "bin" / "python"
        py_path = (
            Path(os.path.abspath(sibling))
            if sibling.is_file()
            else Path(resolve_python_exe(None))
        )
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
    """Construct isolated environment variables for running the target vLLM worker."""
    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env["VLLM_NO_USAGE_STATS"] = "1"
    env["DO_NOT_TRACK"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    base_pp = build_worker_pythonpath(spec.vllm_python)
    pp_parts = [str(plugin_dir.resolve())] if plugin_dir is not None else []
    pp_parts.extend(p for p in base_pp.split(os.pathsep) if p)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    venv_bin = str(spec.vllm_python.parent)
    env["PATH"] = f"{venv_bin}{os.pathsep}{env.get('PATH', '')}"

    if plugin_name:
        env["VLLM_PLUGINS"] = plugin_name
    elif "VLLM_PLUGINS" in env and plugin_dir is None:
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
        status_path = tmp_dir / "plugin_status.json"
        merged_extra = {"KH_PLUGIN_STATUS_FILE": str(status_path)}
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
