"""Offline unit tests for nano_kernel_agent.llm."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from jinja2 import UndefinedError

from nano_kernel_agent.llm import (
    DEFAULT_MODEL,
    BottleneckDiagnosis,
    CodeExtractionError,
    LlmClient,
    LlmConfig,
    LlmUsage,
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
    "import triton\n"
    "import triton.language as tl\n\n"
    "@triton.jit\n"
    "def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):\n"
    "    pid = tl.program_id(0)\n"
    "    offs = pid * BLOCK + tl.arange(0, BLOCK)\n"
    "    mask = offs < n\n"
    "    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask), mask=mask)\n\n"
    "def kernel_fn(x, y):\n"
    "    out = torch.empty_like(x)\n"
    "    _add_kernel[(1,)](x, y, out, x.numel(), BLOCK=128)\n"
    "    return out"
)


def test_config_from_env_loads_dotenv_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "OPENAI_API_KEY=test-key\nOPENAI_BASE_URL=https://gw.local/v1\n",
        encoding="utf-8",
    )

    cfg = LlmConfig.from_env(env_path=env_file)
    assert cfg.api_key == "test-key"
    assert cfg.base_url == "https://gw.local/v1"
    assert cfg.model == DEFAULT_MODEL
    assert cfg.temperature is None
    assert LlmConfig.from_env("custom/model", env_path=env_file).model == "custom/model"


def test_config_from_env_requires_api_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LlmConfig.from_env(env_path=empty_env)


def test_render_prompt_and_strict_undefined(tmp_path: Path) -> None:
    assert "kernel_fn" in render_prompt("system")

    tpl = tmp_path / "sample.j2"
    tpl.write_text('{"a": 1, "b": "{{ val }}"}', encoding="utf-8")
    assert render_prompt("sample", {"val": "ok"}, prompts_dir=tmp_path) == (
        '{"a": 1, "b": "ok"}'
    )
    with pytest.raises(UndefinedError):
        render_prompt("sample", {}, prompts_dir=tmp_path)


def test_extract_python_code_handles_thinking_multiple_blocks_and_errors() -> None:
    reply = (
        "<think>Draft:\n```python\nx = 1\n```\n</think>\n"
        "Example:\n```python\ndef helper():\n    return 42\n```\n"
        f"Final:\n```python\n{SAMPLE_KERNEL}\n```"
    )
    assert extract_python_code(reply) == SAMPLE_KERNEL
    assert extract_python_code(SAMPLE_KERNEL) == SAMPLE_KERNEL

    with pytest.raises(CodeExtractionError):
        extract_python_code("<think>only thoughts</think>No code provided.")


def test_extract_hypothesis() -> None:
    reply = (
        "<think>checking NCU</think>\n"
        "**HYPOTHESIS**: Use PID swizzling with GROUP_SIZE_M=8 for L2 reuse.\n"
        "```python\nprint(1)\n```"
    )
    assert (
        extract_hypothesis(reply)
        == "Use PID swizzling with GROUP_SIZE_M=8 for L2 reuse."
    )
    assert (
        extract_hypothesis("Fuse epilogue into registers.\n```python\npass\n```")
        == "Fuse epilogue into registers."
    )


def test_parse_diagnosis_and_reflexion_with_fallbacks() -> None:
    diag_raw = (
        "<think>Memory SOL 88%</think>\n"
        '{"category": "MEMORY", "summary": "DRAM limited",'
        ' "root_cause": "Unfused intermediate writes",'
        ' "recommended_fixes": ["Vectorize loads", "FP32 accumulation"]}'
    )
    diag = parse_diagnosis(diag_raw, usage=LlmUsage(8, 12, 20))
    assert diag == BottleneckDiagnosis(
        category="memory",
        summary="DRAM limited",
        root_cause="Unfused intermediate writes",
        recommended_fixes=("Vectorize loads", "FP32 accumulation"),
        usage=LlmUsage(8, 12, 20),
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
    ref = parse_reflexion(ref_raw, usage=LlmUsage(10, 20, 30))
    assert not ref.was_effective
    assert ref.avoid_patterns == ("num_stages=5",)
    assert ref.try_patterns == ("num_stages=3",)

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


def test_client_all_five_flows_and_thread_safe_usage() -> None:
    cfg = LlmConfig(model=DEFAULT_MODEL, api_key="dummy")
    seen_prompts: list[str] = []

    def fake_complete(messages: list[dict[str, str]]) -> tuple[str, LlmUsage]:
        user_msg = messages[1]["content"]
        seen_prompts.append(user_msg)
        if '"recommended_fixes"' in user_msg:
            diag_json = (
                '{"category": "memory", "summary": "BW bound",'
                ' "root_cause": "Unfused", "recommended_fixes": ["Fuse"]}'
            )
            return diag_json, LlmUsage(5, 5, 10)
        if '"avoid_patterns"' in user_msg:
            ref_json = (
                '{"was_effective": false, "diagnosis_summary": "slower",'
                ' "lessons": ["L1"], "avoid_patterns": ["A1"],'
                ' "try_patterns": ["T1"]}'
            )
            return ref_json, LlmUsage(5, 10, 15)
        reply = f"HYPOTHESIS: Fuse epilogue.\n```python\n{SAMPLE_KERNEL}\n```"
        return reply, LlmUsage(10, 20, 30)

    client = LlmClient(cfg, complete_fn=fake_complete)

    with ThreadPoolExecutor(max_workers=4) as pool:
        codes = list(
            pool.map(
                lambda _: (
                    client.synthesize_kernel(
                        ref_source="def ref_fn(x, y): return x + y",
                        task_description="add",
                        gpu_prompt="L40S sm_89",
                    ).code
                ),
                range(4),
            )
        )
    assert all(c == SAMPLE_KERNEL for c in codes)

    repaired = client.repair_kernel(
        ref_source="def ref_fn(x, y): return x + y",
        failed_code="def kernel_fn(x, y): pass",
        error_feedback="mask error",
        gpu_prompt="L40S sm_89",
        prior_errors=["SyntaxError"],
    )
    assert repaired.code == SAMPLE_KERNEL
    assert "unfuse" in seen_prompts[-1] and "SyntaxError" in seen_prompts[-1]

    diag = client.diagnose_bottleneck(
        gpu_prompt="L40S sm_89",
        profile_report="Memory SOL 88%",
        kernel_code=SAMPLE_KERNEL,
    )
    assert diag.category == "memory"

    opt = client.optimize_kernel(
        ref_source="def ref_fn(x, y): return x + y",
        best_code=SAMPLE_KERNEL,
        best_ms=1.0,
        baseline_ms=2.0,
        profile_report="Memory SOL 88%",
        gpu_prompt="L40S sm_89",
        diagnosis=diag.to_prompt(),
    )
    assert opt.hypothesis == "Fuse epilogue."
    assert "Category: MEMORY" in seen_prompts[-1]
    assert "Accumulated Reflexions" not in seen_prompts[-1]

    ref = client.reflect(
        hypothesis=opt.hypothesis,
        before_ms=1.0,
        after_ms=None,
        profile_report="Memory SOL 88%",
        error="OOM",
    )
    assert ref.avoid_patterns == ("A1",)
    assert "FAILED" in seen_prompts[-1] and "OOM" in seen_prompts[-1]
    assert client.total_usage == LlmUsage(70, 135, 205)
