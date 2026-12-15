"""Extract ranked vLLM hotspots into verified multi-shape KernelHarness tasks."""

from __future__ import annotations

import ast
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from KernelHarness.evaluation import EvalConfig, evaluate_kernel
from KernelHarness.evaluation.evaluator import (
    build_worker_pythonpath,
    resolve_python_exe,
    run_isolated,
)
from KernelHarness.llm import LlmClient
from KernelHarness.prompts import CodeExtractionError, extract_python_code
from KernelHarness.vllm_loop.profiler import DiscoveryReport
from KernelHarness.vllm_loop.selector import OptimizationCandidate

_PREFLIGHT_SCRIPT = r"""
import importlib.util, json, sys, traceback
from pathlib import Path
import torch

task_path = Path(sys.argv[1]).resolve()
out_path = Path(sys.argv[2]).resolve()

def _to_cuda(items):
    return [x.to("cuda").clone() if torch.is_tensor(x) else x for x in items]

def _as_tuple(x):
    return tuple(x) if isinstance(x, (tuple, list)) else (x,)

def _tol(dt):
    if dt in (torch.float16, torch.bfloat16):
        return (2e-2, 2e-2)
    if dt in (torch.float32, torch.float64):
        return (1e-4, 1e-4)
    return (0.0, 0.0)

def _check_pair(ref_m, base_m, raw_inputs, label):
    with torch.no_grad():
        r_out = _as_tuple(ref_m(*_to_cuda(raw_inputs)))
        b_out = _as_tuple(base_m(*_to_cuda(raw_inputs)))
    torch.cuda.synchronize()
    if len(r_out) != len(b_out):
        raise ValueError(f"{label}: output count {len(b_out)} != {len(r_out)}")
    for idx, (rt, bt) in enumerate(zip(r_out, b_out, strict=True)):
        if tuple(rt.shape) != tuple(bt.shape) or rt.dtype != bt.dtype:
            raise ValueError(
                f"{label}[{idx}]: shape/dtype mismatch "
                f"{tuple(bt.shape)}/{bt.dtype} vs {tuple(rt.shape)}/{rt.dtype}"
            )
        atol, rtol = _tol(rt.dtype)
        if not torch.allclose(bt, rt, atol=atol, rtol=rtol):
            diff = (bt.float() - rt.float()).abs().max().item()
            raise ValueError(
                f"{label}[{idx}]: BaselineModel != Model "
                f"(max_abs_diff={diff:.6g}, atol={atol}, rtol={rtol})"
            )

try:
    spec = importlib.util.spec_from_file_location("_kh_preflight_task", task_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_kh_preflight_task"] = mod
    spec.loader.exec_module(mod)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    init_inputs = list(mod.get_init_inputs())
    ref_m = mod.Model(*init_inputs).to("cuda").eval()

    if callable(getattr(mod, "build_baseline_model", None)):
        built = mod.build_baseline_model(ref_m)
        base_m = built[0] if isinstance(built, tuple) else built
    elif hasattr(mod, "BaselineModel"):
        base_m = mod.BaselineModel(*init_inputs).to("cuda").eval()
        if ref_m.state_dict():
            base_m.load_state_dict(ref_m.state_dict(), strict=True)
    else:
        raise ValueError("Task must define `build_baseline_model` or `BaselineModel`")

    _check_pair(ref_m, base_m, list(mod.get_inputs()), "get_inputs")
    if callable(getattr(mod, "get_test_inputs", None)):
        for i, case in enumerate(mod.get_test_inputs()):
            _check_pair(ref_m, base_m, list(case), f"test_inputs[{i}]")
    if callable(getattr(mod, "get_benchmark_cases", None)):
        for name, weight, case in mod.get_benchmark_cases():
            if float(weight) <= 0:
                raise ValueError(f"Non-positive weight for benchmark case {name}")
            _check_pair(ref_m, base_m, list(case), f"bench[{name}]")

    out_path.write_text(json.dumps({"ok": True, "error": ""}), encoding="utf-8")
except Exception:
    out_path.write_text(
        json.dumps({"ok": False, "error": traceback.format_exc()}),
        encoding="utf-8",
    )
    sys.exit(1)
"""


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Outcome of extracting and pre-flight validating a vLLM hotspot task."""

    ok: bool
    candidate_id: str
    task_path: Path | None = None
    warmstart_kernel_path: Path | None = None
    attempts: int = 0
    error: str = ""


def read_vllm_source_snippet(
    source_file: str,
    symbol: str,
    *,
    hints: tuple[str, ...] = (),
    max_lines: int = 240,
) -> str:
    """Read source lines of a class/function, prioritizing forward & hinted methods."""
    if not source_file:
        return ""
    path = Path(source_file)
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    hint_tokens = tuple(h.lower().strip("_") for h in hints if h)

    if symbol:
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.ClassDef, ast.FunctionDef))
                    and node.name == symbol
                    and node.lineno
                    and node.end_lineno
                ):
                    start = max(0, node.lineno - 3)
                    end = min(len(lines), node.end_lineno)
                    snippet = lines[start:end]
                    if len(snippet) <= max_lines:
                        return "\n".join(snippet)
                    if isinstance(node, ast.ClassDef):
                        picked: list[str] = lines[start : min(end, node.lineno + 25)]
                        for item in node.body:
                            if (
                                not isinstance(item, ast.FunctionDef)
                                or not item.end_lineno
                            ):
                                continue
                            m_src = "\n".join(lines[item.lineno - 1 : item.end_lineno])
                            m_low = m_src.lower()
                            is_rel = item.name.startswith(
                                ("forward", "_forward")
                            ) or any(ht in m_low for ht in hint_tokens)
                            if is_rel and len(picked) < max_lines:
                                picked.append("# ...")
                                rem = max_lines - len(picked)
                                picked.extend(
                                    lines[item.lineno - 1 : item.end_lineno][:rem]
                                )
                        if len(picked) > 30:
                            return "\n".join(picked[:max_lines])
                    return "\n".join(
                        [
                            *snippet[: max_lines - 10],
                            "# ... [truncated] ...",
                            *snippet[-9:],
                        ]
                    )
        except SyntaxError:
            pass
    return "\n".join(lines[:max_lines])


def compute_stage_weights(stage_ms: dict[str, float]) -> tuple[float, float]:
    """Compute clamped `(decode_weight, prefill_weight)` from nsys stage timings."""
    dec = stage_ms.get("decode_b1", 0.0) + stage_ms.get("decode_b4", 0.0)
    pf = stage_ms.get("prefill", 0.0)
    total = dec + pf
    if total <= 0:
        return (0.6, 0.4)
    dec_w = min(0.8, max(0.2, dec / total))
    return (round(dec_w, 2), round(1.0 - dec_w, 2))


def preflight_validate_task(
    task_path: Path,
    *,
    vllm_python: Path,
    timeout_s: float = 120.0,
) -> tuple[bool, str]:
    """Verify BaselineModel matches Model across all shapes inside target vLLM venv."""
    with tempfile.TemporaryDirectory(prefix="kh_preflight_") as tmp:
        tmp_dir = Path(tmp)
        script_path = tmp_dir / "preflight.py"
        out_path = tmp_dir / "result.json"
        script_path.write_text(_PREFLIGHT_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["PYTHONPATH"] = build_worker_pythonpath(vllm_python)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            resolve_python_exe(vllm_python),
            str(script_path),
            str(task_path.resolve()),
            str(out_path),
        ]
        rc, stdout, stderr = run_isolated(cmd, env=env, timeout_s=timeout_s)
        if rc is None:
            return (False, f"Preflight timed out after {timeout_s:.0f}s")
        if out_path.is_file():
            try:
                data = json.loads(out_path.read_text(encoding="utf-8"))
                return (bool(data.get("ok")), str(data.get("error", "")))
            except (OSError, json.JSONDecodeError) as exc:
                return (False, f"Failed to parse preflight JSON: {exc}")
        tail = (stderr or stdout).strip()[-1000:]
        return (False, f"Preflight crashed (rc={rc}): {tail}")


def _build_extraction_prompt(
    candidate: OptimizationCandidate,
    report: DiscoveryReport,
    *,
    src_snippet: str,
    inv_entry: dict[str, object] | None,
    prev_code: str = "",
    prev_error: str = "",
) -> str:
    _ = report
    dec_w, pf_w = compute_stage_weights(candidate.stage_ms)
    repair_section = ""
    if prev_code and prev_error:
        repair_section = (
            "\n### Previous Attempt Failed Pre-flight Validation\n"
            f"```python\n{prev_code}\n```\n"
            f"Error traceback:\n```\n{prev_error[-2500:]}\n```\n"
            "Fix the task file so `build_baseline_model(ref_model)` matches "
            "`Model` numerically across `get_inputs()`, `get_test_inputs()`, "
            "and `get_benchmark_cases()`.\n"
        )

    return (
        "Generate a self-contained KernelHarness task Python file for the following "
        "vLLM hotspot so KernelHarness can synthesize/optimize a pure-Triton "
        "replacement.\n\n"
        f"### Candidate\n```json\n{json.dumps(candidate.to_dict(), indent=2)}\n```\n\n"
        "### vLLM Module Inventory Entry\n"
        f"```json\n{json.dumps(inv_entry or {}, indent=2)}\n```\n\n"
        "### Observed Runtime Input Shapes\n"
        f"```json\n{json.dumps(candidate.observed_shapes[:8], indent=2)}\n```\n\n"
        "### Reference vLLM Source Snippet\n"
        f"```python\n{src_snippet}\n```\n"
        f"{repair_section}\n"
        "### Strict Task Contract\n"
        "1. Module docstring MUST explicitly state:\n"
        "   - Dynamic token dim (`num_tokens`) MUST be a runtime int, NOT "
        "`tl.constexpr`, covering decode (T=1..8) and prefill (T=1024+).\n"
        "   - CUDA Graph safe (no `.item()`, `.cpu()`, or host sync in forward).\n"
        "   - Exact numerical & BF16/FP16 rounding semantics matching vLLM "
        "(e.g. GemmaRMSNorm `1 + w`, SiluAndMul `silu(gate).to(dtype) * up`) "
        "so 64+ layers accumulate zero logprob drift.\n"
        '2. Set module constants: `BASELINE_LABEL = "vLLM"` and '
        "`CHECK_CUDA_GRAPH = True`.\n"
        "3. Define `class Model(nn.Module)` using pure PyTorch math (no vLLM "
        "import inside `Model.forward`, so `torch.compile` works).\n"
        "4. Define `def build_baseline_model(ref_model: nn.Module) -> nn.Module`:\n"
        "   - Instantiate the ACTUAL vLLM production op/sequence (import vllm inside "
        "this function; set `CompilationConfig(custom_ops=['all'])` or call "
        "`.forward_cuda(...)` directly so vLLM runs its real CUDA/Triton "
        "kernel rather than falling back to `forward_native`).\n"
        "   - Copy all weights cleanly from `ref_model` so both models compute "
        "identical math on identical weights.\n"
        "5. Define `get_init_inputs() -> list[object]` with real model dims/dtypes.\n"
        "6. Define `get_inputs() -> list[torch.Tensor]` (representative shape; "
        "use global `torch.randn` without a hardcoded local Generator seed so "
        "multi-seed and CUDA Graph replay receive distinct random tensors).\n"
        "7. Define `get_test_inputs() -> list[list[torch.Tensor]]` with >= 4 shapes "
        "(decode T=1, T=4; non-pow2 T=7, T=129; prefill).\n"
        "8. Define `get_benchmark_cases()` returning `[(name, weight, inputs), ...]` "
        f"with decode weight ~{dec_w} (T=4) and prefill weight ~{pf_w} (T=1024).\n"
        "9. Output ONLY one complete Python code block (```python ... ```).\n"
    )


def _find_inventory_entry(
    report: DiscoveryReport, candidate: OptimizationCandidate
) -> dict[str, object] | None:
    for item in report.inventory:
        if (
            candidate.target_class
            and str(item.get("class_name", "")) == candidate.target_class
        ):
            return item
        if (
            candidate.target_registered_name
            and str(item.get("registered_name", "")) == candidate.target_registered_name
        ):
            return item
    return None


def extract_warmstart_kernel(
    candidate: OptimizationCandidate,
    *,
    task_path: Path,
    src_snippet: str,
    llm: LlmClient,
    vllm_python: Path,
    output_dir: Path,
) -> Path | None:
    """Wrap an existing vLLM Triton kernel into a verified ModelNew for warm-start."""
    if not candidate.is_existing_triton or not src_snippet.strip():
        return None
    task_src = task_path.read_text(encoding="utf-8")
    prompt = (
        "Wrap the existing vLLM Triton kernel below into a self-contained "
        "pure-Triton `class ModelNew(nn.Module)` matching `Model` in the task file "
        "so KernelHarness Phase 2 can optimize it directly via NCU.\n\n"
        f"### Task File\n```python\n{task_src}\n```\n\n"
        f"### Existing vLLM Triton Source\n```python\n{src_snippet}\n```\n\n"
        "Rules: define `@triton.jit` kernel(s) and top-level `ModelNew(nn.Module)` "
        "with matching parameter names, zero `vllm` imports, zero forbidden torch ops, "
        "and full CUDA Graph + multi-shape compatibility. Return one ```python block."
    )
    try:
        resp = llm.complete(
            prompt,
            system_prompt=(
                "You port vLLM Triton kernels into standalone KernelHarness modules."
            ),
        )
        code = extract_python_code(resp.text)
    except Exception:
        return None

    eval_res = evaluate_kernel(
        task_path=task_path,
        kernel_code=code,
        config=EvalConfig(
            seeds=(0,),
            python_exe=vllm_python,
            check_cuda_graph=True,
        ),
        benchmark=False,
    )
    if not eval_res.passed:
        return None
    ws_path = output_dir / f"warmstart_{candidate.candidate_id}.py"
    ws_path.write_text(code.rstrip() + "\n", encoding="utf-8")
    return ws_path


def extract_task(
    candidate: OptimizationCandidate,
    *,
    report: DiscoveryReport,
    llm: LlmClient,
    vllm_python: Path,
    output_dir: str | Path,
    max_repairs: int = 2,
    try_warmstart: bool = True,
) -> ExtractionResult:
    """Generate and pre-flight validate a KernelHarness task for one vLLM candidate."""
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    task_path = out_dir / f"task_{candidate.candidate_id}.py"

    inv_entry = _find_inventory_entry(report, candidate)
    src_snippet = read_vllm_source_snippet(
        candidate.vllm_source_file,
        candidate.vllm_source_symbol,
        hints=(*candidate.kernel_names, *candidate.fusion_chain),
    )

    prev_code = ""
    prev_error = ""
    for attempt in range(1, max_repairs + 2):
        prompt = _build_extraction_prompt(
            candidate,
            report,
            src_snippet=src_snippet,
            inv_entry=inv_entry,
            prev_code=prev_code,
            prev_error=prev_error,
        )
        try:
            resp = llm.complete(
                prompt,
                system_prompt=(
                    "You extract accurate, self-contained PyTorch + vLLM benchmark "
                    "tasks for automated Triton optimization."
                ),
            )
            code = extract_python_code(resp.text)
        except (CodeExtractionError, Exception) as exc:
            prev_error = str(exc)
            continue

        task_path.write_text(code.rstrip() + "\n", encoding="utf-8")
        ok, err = preflight_validate_task(task_path, vllm_python=vllm_python)
        if ok:
            ws_path = (
                extract_warmstart_kernel(
                    candidate,
                    task_path=task_path,
                    src_snippet=src_snippet,
                    llm=llm,
                    vllm_python=vllm_python,
                    output_dir=out_dir,
                )
                if try_warmstart
                else None
            )
            return ExtractionResult(
                ok=True,
                candidate_id=candidate.candidate_id,
                task_path=task_path,
                warmstart_kernel_path=ws_path,
                attempts=attempt,
            )
        prev_code = code
        prev_error = err

    return ExtractionResult(
        ok=False,
        candidate_id=candidate.candidate_id,
        task_path=task_path if task_path.is_file() else None,
        attempts=max_repairs + 1,
        error=prev_error or "Task extraction failed",
    )
