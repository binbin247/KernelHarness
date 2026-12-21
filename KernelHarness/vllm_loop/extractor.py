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
from KernelHarness.vllm_loop.selector import OptimizationCandidate, find_inventory_entry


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
    if not source_file or not (path := Path(source_file)).is_file():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    hint_tokens = tuple(h.lower().strip("_") for h in hints if h)

    if symbol:
        try:
            for node in ast.walk(ast.parse(text)):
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
                        picked = lines[start : min(end, node.lineno + 25)]
                        for item in node.body:
                            if (
                                not isinstance(item, ast.FunctionDef)
                                or not item.end_lineno
                            ):
                                continue
                            m_lines = lines[item.lineno - 1 : item.end_lineno]
                            m_low = "\n".join(m_lines).lower()
                            if (
                                item.name.startswith(("forward", "_forward"))
                                or any(ht in m_low for ht in hint_tokens)
                            ) and len(picked) < max_lines:
                                picked.append("# ...")
                                picked.extend(m_lines[: max_lines - len(picked)])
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
    if (total := dec + pf) <= 0:
        return (0.6, 0.4)
    dec_w = round(min(0.8, max(0.2, dec / total)), 2)
    return (dec_w, round(1.0 - dec_w, 2))


def preflight_validate_task(
    task_path: Path, *, vllm_python: Path, timeout_s: float = 120.0
) -> tuple[bool, str]:
    """Verify BaselineModel matches Model across all shapes in the target vLLM venv."""
    with tempfile.TemporaryDirectory(prefix="kh_preflight_") as tmp:
        out_path = Path(tmp) / "result.json"
        env = os.environ.copy()
        env["PYTHONPATH"] = build_worker_pythonpath(vllm_python)
        env["PYTHONUNBUFFERED"] = "1"
        cmd = [
            resolve_python_exe(vllm_python),
            "-m",
            "KernelHarness.vllm_loop._target_worker",
            "--mode",
            "preflight",
            "--target",
            str(task_path.resolve()),
            "--result-json",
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
        return (
            False,
            f"Preflight crashed (rc={rc}): {(stderr or stdout).strip()[-1000:]}",
        )


def _build_extraction_prompt(
    candidate: OptimizationCandidate,
    *,
    src_snippet: str,
    inv_entry: dict[str, object] | None,
    prev_code: str = "",
    prev_error: str = "",
) -> str:
    dec_w, pf_w = compute_stage_weights(candidate.stage_ms)
    repair = (
        f"\n### Previous Attempt Failed Pre-flight\n```python\n{prev_code}\n```\n"
        f"Error:\n```\n{prev_error[-2500:]}\n```\n"
        "Fix so `build_baseline_model(ref_model)` matches `Model` on all shapes.\n"
        if prev_code and prev_error
        else ""
    )
    cand_json = json.dumps(candidate.to_dict(), indent=2)
    inv_json = json.dumps(inv_entry or {}, indent=2)
    shapes_json = json.dumps(candidate.observed_shapes[:8], indent=2)
    return (
        "Generate a self-contained KernelHarness task file for this vLLM hotspot.\n\n"
        f"### Candidate\n```json\n{cand_json}\n```\n\n"
        f"### Inventory Entry\n```json\n{inv_json}\n```\n\n"
        f"### Observed Shapes\n```json\n{shapes_json}\n```\n\n"
        f"### vLLM Source Snippet\n```python\n{src_snippet}\n```\n{repair}\n"
        "### Strict Task Contract\n"
        "1. Docstring MUST state: dynamic token dim (NOT `tl.constexpr`), CUDA Graph "
        "safety (no `.item()`/`.cpu()`/host sync), and exact BF16/FP16 rounding "
        "(e.g. GemmaRMSNorm `1 + w`, SiluAndMul `silu(gate).to(dtype) * up`).\n"
        '2. Set `BASELINE_LABEL = "vLLM"` and `CHECK_CUDA_GRAPH = True`.\n'
        "3. `class Model(nn.Module)`: pure PyTorch reference math (no vLLM import).\n"
        "4. `def build_baseline_model(ref_model)`: instantiate the REAL vLLM op "
        "(import vllm inside; use `CompilationConfig(custom_ops=['all'])` or call "
        "`.forward_cuda(...)` directly; copy weights from `ref_model`).\n"
        "5. `get_init_inputs()`, `get_inputs()` (global `torch.randn`, no fixed "
        "Generator seed), `get_test_inputs()` (>=4 decode/non-pow2/prefill shapes), "
        f"`get_benchmark_cases()` with decode ~{dec_w} and prefill ~{pf_w}.\n"
        "6. Output ONLY one complete ```python ... ``` code block.\n"
    )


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
    prompt = (
        "Wrap the existing vLLM Triton kernel below into a self-contained pure-Triton "
        "`class ModelNew(nn.Module)` matching `Model` in the task file.\n\n"
        f"### Task File\n```python\n{task_path.read_text(encoding='utf-8')}\n```\n\n"
        f"### Existing vLLM Triton Source\n```python\n{src_snippet}\n```\n\n"
        "Rules: `@triton.jit` kernel(s) + `ModelNew`, matching parameter names, "
        "no `vllm` imports, CUDA Graph + multi-shape safe. One ```python block."
    )
    try:
        resp = llm.complete(
            prompt,
            system_prompt="Port vLLM Triton kernels to standalone KernelHarness code.",
        )
        code = extract_python_code(resp.text)
    except Exception:
        return None

    eval_res = evaluate_kernel(
        task_path=task_path,
        kernel_code=code,
        config=EvalConfig(seeds=(0,), python_exe=vllm_python, check_cuda_graph=True),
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

    inv_entry = find_inventory_entry(
        report, candidate.target_class, candidate.target_registered_name
    )
    src_snippet = read_vllm_source_snippet(
        candidate.vllm_source_file,
        candidate.vllm_source_symbol,
        hints=(*candidate.kernel_names, *candidate.fusion_chain),
    )

    prev_code = prev_error = ""
    for attempt in range(1, max_repairs + 2):
        prompt = _build_extraction_prompt(
            candidate,
            src_snippet=src_snippet,
            inv_entry=inv_entry,
            prev_code=prev_code,
            prev_error=prev_error,
        )
        try:
            resp = llm.complete(
                prompt,
                system_prompt="You extract accurate PyTorch + vLLM benchmark tasks.",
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
        prev_code, prev_error = code, err

    return ExtractionResult(
        ok=False,
        candidate_id=candidate.candidate_id,
        task_path=task_path if task_path.is_file() else None,
        attempts=max_repairs + 1,
        error=prev_error or "Task extraction failed",
    )
