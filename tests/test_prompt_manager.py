"""Offline unit tests for nano_kernel_agent.prompt_manager (zero OpenAI dependency)."""

from __future__ import annotations

from pathlib import Path

import pytest
from jinja2 import UndefinedError

from nano_kernel_agent.prompt_manager import (
    BottleneckDiagnosis,
    CodeExtractionError,
    Reflexion,
    extract_hypothesis,
    extract_json_object,
    extract_python_code,
    format_reflexions,
    parse_diagnosis,
    parse_reflexion,
    render_prompt,
)

SAMPLE_KERNEL = (
    "import torch\n"
    "import torch.nn as nn\n"
    "import triton\n"
    "import triton.language as tl\n\n"
    "@triton.jit\n"
    "def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
    "    pid = tl.program_id(0)\n"
    "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
    "    mask = offs < n\n"
    "    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)\n\n"
    "class ModelNew(nn.Module):\n"
    "    def forward(self, x, y):\n"
    "        out = torch.empty_like(x)\n"
    "        _add_kernel[(1,)](x, y, out, x.numel(), BLOCK=128)\n"
    "        return out"
)


def test_render_all_templates_and_strict_undefined(tmp_path: Path) -> None:
    assert "ModelNew" in render_prompt("system")

    syn = render_prompt(
        "synthesis",
        {
            "task_description": "Add op",
            "gpu_prompt": "L40S sm_89",
            "ref_source": "def ref_fn(x): return x",
        },
    )
    assert "L40S sm_89" in syn and "Fusion Priority" in syn

    rep = render_prompt(
        "repair",
        {
            "gpu_prompt": "L40S sm_89",
            "ref_source": "def ref_fn(x): return x",
            "failed_code": "def kernel_fn(x): pass",
            "error_feedback": "mask error",
            "prior_errors": ["SyntaxError"],
        },
    )
    assert "mask error" in rep and "SyntaxError" in rep and "unfuse" in rep

    diag = render_prompt(
        "diagnose",
        {
            "gpu_prompt": "L40S sm_89",
            "profile_report": "Memory SOL 88%",
            "kernel_code": SAMPLE_KERNEL,
        },
    )
    assert "Memory SOL 88%" in diag and "recommended_fixes" in diag

    opt = render_prompt(
        "optimize",
        {
            "gpu_prompt": "L40S sm_89",
            "ref_source": "def ref_fn(x): return x",
            "best_code": SAMPLE_KERNEL,
            "best_ms": 1.25,
            "baseline_ms": 2.5,
            "profile_report": "Memory SOL 88%",
            "diagnosis": "",
            "attempt_history": "",
            "reflexion_summary": "",
        },
    )
    assert "1.2500 ms" in opt and "Bottleneck Diagnosis" not in opt

    ref = render_prompt(
        "reflexion",
        {
            "hypothesis": "Increase num_stages",
            "before_ms": 1.25,
            "after_ms": None,
            "error": "OOM",
            "profile_report": "Memory SOL 88%",
        },
    )
    assert "FAILED" in ref and "OOM" in ref

    tpl = tmp_path / "sample.j2"
    tpl.write_text('{"a": 1, "b": "{{ val }}"}', encoding="utf-8")
    assert render_prompt("sample", {"val": "ok"}, templates_dir=tmp_path) == (
        '{"a": 1, "b": "ok"}'
    )
    with pytest.raises(UndefinedError):
        render_prompt("sample", {}, templates_dir=tmp_path)


def test_extract_python_code_and_hypothesis() -> None:
    reply = (
        "<think>Draft:\n```python\nx = 1\n```\n</think>\n"
        "**HYPOTHESIS**: Use PID swizzling with GROUP_SIZE_M=8 for L2 reuse.\n"
        "Example:\n```python\ndef helper():\n    return 42\n```\n"
        f"Final:\n```python\n{SAMPLE_KERNEL}\n```"
    )
    assert extract_python_code(reply) == SAMPLE_KERNEL
    assert extract_python_code(SAMPLE_KERNEL) == SAMPLE_KERNEL
    assert (
        extract_hypothesis(reply)
        == "Use PID swizzling with GROUP_SIZE_M=8 for L2 reuse."
    )
    assert (
        extract_hypothesis("Fuse epilogue.\n```python\npass\n```") == "Fuse epilogue."
    )

    with pytest.raises(CodeExtractionError):
        extract_python_code("<think>only thoughts</think>No code provided.")


def test_parse_diagnosis_and_reflexion_with_fallbacks() -> None:
    diag_raw = (
        "<think>Memory SOL 88%</think>\n"
        '{"category": "MEMORY", "summary": "DRAM limited",'
        ' "root_cause": "Unfused intermediate writes",'
        ' "recommended_fixes": ["Vectorize loads", "FP32 accumulation"]}'
    )
    diag = parse_diagnosis(diag_raw)
    assert diag == BottleneckDiagnosis(
        category="memory",
        summary="DRAM limited",
        root_cause="Unfused intermediate writes",
        recommended_fixes=("Vectorize loads", "FP32 accumulation"),
    )
    assert "Category: MEMORY" in diag.to_prompt()
    assert parse_diagnosis('{"category": "weird"}').category == "underutilized"
    assert parse_diagnosis("not json").category == "underutilized"

    ref_raw = (
        "<think>{not json}</think>\n"
        '{"was_effective": false, "diagnosis_summary": "SMEM {overflow}",'
        ' "lessons": ["Keep SMEM <= 96KB"], "avoid_patterns": ["num_stages=5"],'
        ' "try_patterns": ["num_stages=3"]}'
    )
    assert extract_json_object(ref_raw)["diagnosis_summary"] == "SMEM {overflow}"
    ref = parse_reflexion(ref_raw)
    assert not ref.was_effective
    assert ref.avoid_patterns == ("num_stages=5",)
    assert ref.try_patterns == ("num_stages=3",)

    assert extract_json_object("no json here") is None

    null_diag = parse_diagnosis(
        '{"category": "memory", "summary": null, "root_cause": null}'
    )
    assert null_diag.summary == "" and null_diag.root_cause == ""

    str_bool_ref = parse_reflexion(
        '{"was_effective": "false", "diagnosis_summary": null}'
    )
    assert not str_bool_ref.was_effective and str_bool_ref.diagnosis_summary == ""

    fallback = parse_reflexion("totally broken response")
    assert not fallback.was_effective
    assert "totally broken response" in fallback.diagnosis_summary


def test_format_reflexions_deduplicates_case_insensitively() -> None:
    r1 = Reflexion(False, "slower", ("Check occupancy",), ("num_stages=5",), ("Vec",))
    r2 = Reflexion(
        False,
        "failed",
        ("check occupancy", "FP32 accum"),
        ("NUM_STAGES=5", "BLOCK_M=256"),
        ("vec",),
    )
    summary = format_reflexions([r1, r2])
    assert summary.lower().count("num_stages=5") == 1
    assert "BLOCK_M=256" in summary and "FP32 accum" in summary
    assert format_reflexions([]) == ""
