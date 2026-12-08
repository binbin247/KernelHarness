"""Offline unit tests for nano_kernel_agent.synthesizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from nano_kernel_agent import synthesizer
from nano_kernel_agent.evaluation import EvaluationResult
from nano_kernel_agent.gpu_specs import GpuProfile, build_gpu_profile
from nano_kernel_agent.llm import LlmResponse, LlmUsage
from nano_kernel_agent.synthesizer import (
    AttemptRecord,
    SynthesisConfig,
    synthesize_kernel,
)

SAMPLE_TASK = '''"""Sample task: vector scale."""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


def get_inputs() -> list[torch.Tensor]:
    return [torch.randn(16)]


def get_init_inputs() -> list[object]:
    return []
'''

GOOD_CODE = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _scale_kernel(x_ptr, out_ptr):
    pass

class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _scale_kernel[(1,)](x, x)
        return x
"""


def _fake_gpu() -> GpuProfile:
    return build_gpu_profile(
        name="NVIDIA L40S",
        major=8,
        minor=9,
        sm_count=142,
        total_memory_bytes=48 * 1024**3,
        l2_cache_bytes=96 * 1024**2,
        max_threads_per_sm=1536,
        shared_mem_per_block_bytes=99 * 1024,
        shared_mem_per_sm_bytes=100 * 1024,
        regs_per_sm=65536,
    )


class FakeLlm:
    """Minimal LlmClient double recording prompts and returning scripted replies."""

    def __init__(self, replies: list[str | Exception]) -> None:
        self._replies = list(replies)
        self.prompts: list[tuple[str | None, str]] = []
        self.total_usage = LlmUsage(100, 50, 150)
        self.config = type("Cfg", (), {"model": "fake-model"})()

    def complete(
        self, user_prompt: str, *, system_prompt: str | None = None
    ) -> LlmResponse:
        self.prompts.append((system_prompt, user_prompt))
        item = self._replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return LlmResponse(text=item, usage=LlmUsage(10, 5, 15))


def test_synthesize_passes_on_first_attempt_without_writing_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "vec_scale.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")

    llm = FakeLlm([f"```python\n{GOOD_CODE}\n```"])
    monkeypatch.setattr(
        synthesizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(
            passed=True,
            stage="passed",
            max_abs_diff=0.0,
            max_rel_diff=0.0,
            median_ms=0.42,
        ),
    )

    seen: list[AttemptRecord] = []
    res = synthesize_kernel(
        task_path=task_file,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        on_attempt=seen.append,
    )

    assert res.passed
    assert res.output_dir is None
    assert res.eval_result.median_ms == pytest.approx(0.42)
    assert len(res.attempts) == 1 and len(seen) == 1
    assert "Sample task: vector scale." in llm.prompts[0][1]
    assert "NVIDIA L40S" in llm.prompts[0][1]


def test_synthesize_repairs_across_rounds_and_archives_attempts_and_best(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "vec_scale.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")
    out_dir = tmp_path / "archive"

    bad_v0 = GOOD_CODE.replace("_scale_kernel", "_v0_kernel")
    bad_v1 = GOOD_CODE.replace("_scale_kernel", "_v1_kernel")
    llm = FakeLlm(
        [
            f"```python\n{bad_v0}\n```",
            f"```python\n{bad_v1}\n```",
            f"```python\n{GOOD_CODE}\n```",
        ]
    )
    outcomes = iter(
        [
            EvaluationResult(passed=False, stage="ast", error="Forbidden F.relu"),
            EvaluationResult(
                passed=False,
                stage="runtime",
                error="Traceback...\nValueError: bad stride",
            ),
            EvaluationResult(
                passed=True,
                stage="passed",
                max_abs_diff=1e-4,
                max_rel_diff=1e-4,
                median_ms=1.1,
            ),
        ]
    )
    monkeypatch.setattr(synthesizer, "evaluate_kernel", lambda **_kw: next(outcomes))

    res = synthesize_kernel(
        task_path=task_file,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=SynthesisConfig(max_repair_rounds=5),
        output_dir=out_dir,
    )

    assert res.passed and res.output_dir == out_dir.resolve()
    assert [a.attempt for a in res.attempts] == [0, 1, 2]
    assert "_v0_kernel" in (out_dir / "attempt_00.py").read_text(encoding="utf-8")
    assert "_v1_kernel" in (out_dir / "attempt_01.py").read_text(encoding="utf-8")
    assert "_scale_kernel" in (out_dir / "attempt_02.py").read_text(encoding="utf-8")
    assert (out_dir / "best.py").read_text(encoding="utf-8") == (
        out_dir / "attempt_02.py"
    ).read_text(encoding="utf-8")

    # Attempt 1 prompt: latest error is attempt 0; Recent Prior Failures absent
    repair1_prompt = llm.prompts[1][1]
    assert "_v0_kernel" in repair1_prompt
    assert "[ast] Forbidden F.relu" in repair1_prompt
    assert "Recent Prior Failures" not in repair1_prompt

    # Attempt 2 prompt: latest error is attempt 1; attempt 0 moves into Prior Failures
    repair2_prompt = llm.prompts[2][1]
    assert "_v1_kernel" in repair2_prompt
    assert "[runtime]" in repair2_prompt and "ValueError: bad stride" in repair2_prompt
    assert "Recent Prior Failures" in repair2_prompt
    assert "attempt 0 [ast]: Forbidden F.relu" in repair2_prompt


def test_synthesize_handles_extract_failure_llm_error_and_failed_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "vec_scale.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")

    # Extraction failure on attempt 0 retries synthesis.j2, then succeeds on attempt 1
    llm_extract = FakeLlm(["no code here", f"```python\n{GOOD_CODE}\n```"])
    monkeypatch.setattr(
        synthesizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=True, stage="passed", median_ms=0.5),
    )
    res_extract = synthesize_kernel(
        task_path=task_file,
        llm=llm_extract,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=SynthesisConfig(max_repair_rounds=2),
    )
    assert res_extract.passed
    assert res_extract.attempts[0].eval_result.stage == "extract"
    assert "Previous Failed Implementation" not in llm_extract.prompts[1][1]

    # LLM exception terminates cleanly with stage="llm"
    llm_err = FakeLlm([RuntimeError("gateway 502")])
    res_err = synthesize_kernel(
        task_path=task_file,
        llm=llm_err,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
    )
    assert not res_err.passed and res_err.eval_result.stage == "llm"
    assert "gateway 502" in res_err.eval_result.error

    # Exhausting max_repair_rounds archives failed attempts without writing best.py
    fail_dir = tmp_path / "failed_run"
    llm_exhaust = FakeLlm([f"```python\n{GOOD_CODE}\n```"] * 3)
    monkeypatch.setattr(
        synthesizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(
            passed=False, stage="correctness", error="Value mismatch"
        ),
    )
    res_exhaust = synthesize_kernel(
        task_path=task_file,
        llm=llm_exhaust,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=SynthesisConfig(max_repair_rounds=2),
        output_dir=fail_dir,
    )
    assert not res_exhaust.passed
    assert len(res_exhaust.attempts) == 3
    assert res_exhaust.eval_result.stage == "correctness"
    assert (fail_dir / "attempt_00.py").is_file()
    assert (fail_dir / "attempt_01.py").is_file()
    assert (fail_dir / "attempt_02.py").is_file()
    assert not (fail_dir / "best.py").exists()

    with pytest.raises(FileNotFoundError):
        synthesize_kernel(
            task_path=tmp_path / "missing.py",
            llm=llm_exhaust,  # type: ignore[arg-type]
            gpu_profile=_fake_gpu(),
        )
    with pytest.raises(ValueError, match="max_repair_rounds"):
        SynthesisConfig(max_repair_rounds=-1)


def test_synthesizer_cli_archives_only_when_out_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "vec_scale.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")
    out_root = tmp_path / "synthesized"

    monkeypatch.setattr(synthesizer.LlmConfig, "from_env", lambda: object())
    monkeypatch.setattr(
        synthesizer,
        "LlmClient",
        lambda _cfg: FakeLlm([f"```python\n{GOOD_CODE}\n```"]),
    )
    monkeypatch.setattr(synthesizer, "probe_gpu_profile", _fake_gpu)
    monkeypatch.setattr(
        synthesizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=True, stage="passed", median_ms=0.8),
    )

    # Without --out: nothing written to out_root
    assert synthesizer._main(["--task", str(task_file)]) == 0
    assert not out_root.exists()

    # With --out <root>: archives attempt_00.py and best.py in timestamped subdir
    assert synthesizer._main(["--task", str(task_file), "--out", str(out_root)]) == 0
    run_dirs = list(out_root.glob("vec_scale_*"))
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "attempt_00.py").is_file()
    assert (run_dirs[0] / "best.py").is_file()

    # Bare --out uses DEFAULT_OUTPUT_ROOT (redirected via monkeypatch to tmp_path)
    default_root = tmp_path / "default_runs"
    monkeypatch.setattr(synthesizer, "DEFAULT_OUTPUT_ROOT", default_root)
    assert synthesizer._main(["--task", str(task_file), "--out"]) == 0
    assert len(list(default_root.glob("vec_scale_*"))) == 1
