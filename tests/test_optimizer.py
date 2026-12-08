"""Offline unit tests for nano_kernel_agent.optimizer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nano_kernel_agent import optimizer
from nano_kernel_agent.evaluation import EvaluationResult
from nano_kernel_agent.gpu_specs import GpuProfile, build_gpu_profile
from nano_kernel_agent.llm import LlmResponse, LlmUsage
from nano_kernel_agent.optimizer import (
    OptimizationConfig,
    OptRoundRecord,
    optimize_kernel,
)
from nano_kernel_agent.profiling import KernelProfile, ProfileResult
from nano_kernel_agent.profiling.metric_schema import (
    COMPUTE_SOL,
    MEMORY_SOL,
    SM_CYCLES,
)

SAMPLE_TASK = '''"""Sample task: add + scale."""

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

INIT_CODE = """import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def _init_kernel(x_ptr):
    pass

class ModelNew(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _init_kernel[(1,)](x)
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


def _fake_profile(
    *,
    kernel_count: int = 1,
    memory_sol: float = 85.0,
    compute_sol: float = 10.0,
    at_roofline: bool = False,
) -> ProfileResult:
    prof = KernelProfile(
        kernel_name="_init_kernel",
        grid_size="(1024, 1, 1)",
        block_size="(256, 1, 1)",
        kernel_count=kernel_count,
        compute_sol_pct=compute_sol,
        memory_sol_pct=memory_sol,
        efficiency_pct=max(compute_sol, memory_sol),
        bottleneck="memory",
        at_roofline=at_roofline,
        uses_tensor_cores=False,
        metrics={
            COMPUTE_SOL.key: compute_sol,
            MEMORY_SOL.key: memory_sol,
            SM_CYCLES.key: 100_000.0,
            "dram__bytes_read.sum": 1024.0 * 1024**2,
            "dram__bytes_write.sum": 512.0 * 1024**2,
        },
    )
    return ProfileResult(profile=prof)


def _diag_json(summary: str = "Memory bandwidth bound") -> str:
    return json.dumps(
        {
            "category": "memory",
            "summary": summary,
            "root_cause": "Two-pass global reads inflate DRAM Read to 2048 MiB",
            "recommended_fixes": ["Fuse into single register-resident pass"],
        }
    )


def _reflex_json(avoid: str = "num_warps=16 increases barrier stalls") -> str:
    return json.dumps(
        {
            "was_effective": False,
            "diagnosis_summary": "Higher warp count increased barrier stall",
            "lessons": ["Keep warps modest for row reduction"],
            "avoid_patterns": [avoid],
            "try_patterns": ["Try num_warps=4 with vectorized loads"],
        }
    )


class FakeLlm:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.total_usage = LlmUsage(200, 100, 300)
        self.config = type("Cfg", (), {"model": "fake-model"})()

    def complete(
        self, user_prompt: str, *, system_prompt: str | None = None
    ) -> LlmResponse:
        self.prompts.append(user_prompt)
        return LlmResponse(text=self._replies.pop(0), usage=LlmUsage(10, 5, 15))


def test_roofline_fuse_never_stops_round0_and_requires_single_kernel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")

    # Initial kernel ALREADY has at_roofline=True & kernel_count=1:
    # must still execute Round 1! Round 1 improves latency (2.5 -> 2.0 ms),
    # then Round 2 re-profiles the new single kernel (>=92% SOL) and stops.
    v1_code = INIT_CODE.replace("_init_kernel", "_single_pass_kernel")
    llm = FakeLlm(
        [
            _diag_json("Redundant two-pass DRAM reads"),
            f"HYPOTHESIS: Eliminate second DRAM read pass\n```python\n{v1_code}\n```",
        ]
    )
    prof_calls: list[str] = []

    def fake_profile(**kw: object) -> ProfileResult:
        prof_calls.append(str(kw["kernel_code"]))
        return _fake_profile(kernel_count=1, memory_sol=94.0, at_roofline=True)

    monkeypatch.setattr(optimizer, "profile_kernel", fake_profile)
    monkeypatch.setattr(
        optimizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=True, stage="passed", median_ms=2.0),
    )

    res = optimize_kernel(
        task_path=task_file,
        initial_code=INIT_CODE,
        initial_ms=2.5,
        baseline_ms=16.0,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=OptimizationConfig(max_rounds=5, patience=3),
    )

    assert res.ok
    assert res.stop_reason == "at_roofline"
    assert len(res.rounds) == 1 and res.rounds[0].accepted
    assert res.best_ms == pytest.approx(2.0)
    assert res.speedup == pytest.approx(1.25)
    assert len(prof_calls) == 2
    assert "DRAM Read" in llm.prompts[0]


def test_multi_kernel_faster_candidate_accepted_and_does_not_trip_roofline_fuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")

    splitk_code = INIT_CODE.replace("_init_kernel", "_splitk_kernel")
    slower_code = INIT_CODE.replace("_init_kernel", "_slower_kernel")
    llm = FakeLlm(
        [
            _diag_json("Low SM occupancy"),
            f"HYPOTHESIS: Split-K 2-kernel reduction\n```python\n{splitk_code}\n```",
            _diag_json("Two-kernel split-k still has 2nd kernel overhead"),
            f"HYPOTHESIS: Try larger tile\n```python\n{slower_code}\n```",
            _reflex_json("Avoid oversized tile"),
        ]
    )
    # Dominant kernel reports 95% SOL (at_roofline=True) BUT kernel_count=2:
    # must NOT stop at Roofline; instead continues and exits via patience=1.
    monkeypatch.setattr(
        optimizer,
        "profile_kernel",
        lambda **_kw: _fake_profile(kernel_count=2, memory_sol=95.0, at_roofline=True),
    )
    evals = iter(
        [
            EvaluationResult(passed=True, stage="passed", median_ms=1.5),
            EvaluationResult(passed=True, stage="passed", median_ms=1.6),
        ]
    )
    monkeypatch.setattr(optimizer, "evaluate_kernel", lambda **_kw: next(evals))

    res = optimize_kernel(
        task_path=task_file,
        initial_code=INIT_CODE,
        initial_ms=2.0,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=OptimizationConfig(max_rounds=5, patience=1),
    )

    assert res.stop_reason == "converged"
    assert len(res.rounds) == 2
    assert res.rounds[0].accepted and res.best_ms == pytest.approx(1.5)
    assert "_splitk_kernel" in res.best_code
    assert not res.rounds[1].accepted


def test_patience_convergence_reuses_profile_and_feeds_reflexion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")

    cand1 = INIT_CODE.replace("_init_kernel", "_bad_v1")
    cand2 = INIT_CODE.replace("_init_kernel", "_bad_v2")
    llm = FakeLlm(
        [
            _diag_json(),
            f"HYPOTHESIS: Use num_warps=16\n```python\n{cand1}\n```",
            _reflex_json("Avoid num_warps=16"),
            f"HYPOTHESIS: Use num_warps=4\n```python\n{cand2}\n```",
            _reflex_json("Avoid num_warps=4"),
        ]
    )
    prof_count = 0

    def fake_profile(**_kw: object) -> ProfileResult:
        nonlocal prof_count
        prof_count += 1
        return _fake_profile(kernel_count=1, memory_sol=80.0, at_roofline=False)

    monkeypatch.setattr(optimizer, "profile_kernel", fake_profile)
    # Round 1: within 1% noise margin (2.00 -> 1.995) -> rejected
    # Round 2: slower (2.10) -> rejected -> patience=2 triggers converged
    evals = iter(
        [
            EvaluationResult(passed=True, stage="passed", median_ms=1.995),
            EvaluationResult(passed=True, stage="passed", median_ms=2.10),
        ]
    )
    monkeypatch.setattr(optimizer, "evaluate_kernel", lambda **_kw: next(evals))

    seen: list[OptRoundRecord] = []
    statuses: list[str] = []
    res = optimize_kernel(
        task_path=task_file,
        initial_code=INIT_CODE,
        initial_ms=2.0,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=OptimizationConfig(
            max_rounds=5, patience=2, min_improvement_pct=1.0, max_repair_per_round=0
        ),
        on_round=seen.append,
        on_status=statuses.append,
    )

    assert res.stop_reason == "converged"
    assert prof_count == 1  # Cached profile reused on round 2 since best did not change
    assert len(seen) == 2 and all(not r.accepted for r in seen)
    assert res.best_ms == pytest.approx(2.0)
    # Round 2 optimize prompt (prompts[3]) must contain round 1 history + reflexion
    assert "Avoid num_warps=16" in llm.prompts[3]
    assert "Round 1: Use num_warps=16 => REJECTED" in llm.prompts[3]
    joined_status = "\n".join(statuses)
    for stage in ("profiling", "diagnosing", "optimizing", "evaluating", "reflecting"):
        assert stage in joined_status


def test_micro_repair_recovers_candidate_and_cli_archives_only_with_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")
    init_file = tmp_path / "init.py"
    init_file.write_text(INIT_CODE, encoding="utf-8")
    out_root = tmp_path / "opt_runs"

    broken_code = INIT_CODE.replace("_init_kernel", "_broken_opt")
    fixed_code = INIT_CODE.replace("_init_kernel", "_fixed_opt")

    def make_llm(_cfg: object) -> FakeLlm:
        return FakeLlm(
            [
                f"HYPOTHESIS: Vectorize load\n```python\n{broken_code}\n```",
                f"```python\n{fixed_code}\n```",
            ]
        )

    monkeypatch.setattr(optimizer.LlmConfig, "from_env", lambda: object())
    monkeypatch.setattr(optimizer, "LlmClient", make_llm)
    monkeypatch.setattr(optimizer, "probe_gpu_profile", _fake_gpu)
    # Simulate NCU unavailable -> skips diagnose LLM call gracefully
    monkeypatch.setattr(
        optimizer,
        "profile_kernel",
        lambda **kw: ProfileResult(error="ncu unavailable"),
    )

    def make_eval_seq() -> object:
        seq = iter(
            [
                # Initial eval inside optimize_kernel (since initial_ms=None in CLI)
                EvaluationResult(passed=True, stage="passed", median_ms=2.5),
                # Round 1 initial candidate fails compile -> triggers 1 micro-repair
                EvaluationResult(passed=False, stage="runtime", error="NameError"),
                # Repaired candidate passes faster -> accepted
                EvaluationResult(passed=True, stage="passed", median_ms=1.8),
            ]
        )
        return lambda **_kw: next(seq)

    # Without --out: no directory created
    monkeypatch.setattr(optimizer, "evaluate_kernel", make_eval_seq())
    rc = optimizer._main(
        [
            "--task",
            str(task_file),
            "--kernel",
            str(init_file),
            "--max-rounds",
            "1",
        ]
    )
    assert rc == 0 and not out_root.exists()

    # With --out <root>: creates initial.py, round_01.py, best.py
    monkeypatch.setattr(optimizer, "evaluate_kernel", make_eval_seq())
    rc = optimizer._main(
        [
            "--task",
            str(task_file),
            "--kernel",
            str(init_file),
            "--max-rounds",
            "1",
            "--out",
            str(out_root),
        ]
    )
    assert rc == 0
    run_dirs = list(out_root.glob("task_*"))
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "initial.py").is_file()
    assert "_fixed_opt" in (run_dirs[0] / "round_01.py").read_text(encoding="utf-8")
    assert "_fixed_opt" in (run_dirs[0] / "best.py").read_text(encoding="utf-8")


def test_initial_eval_failure_and_invalid_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")
    monkeypatch.setattr(
        optimizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=False, stage="ast", error="bad code"),
    )
    res = optimize_kernel(
        task_path=task_file,
        initial_code="bad",
        llm=FakeLlm([]),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
    )
    assert not res.ok and res.stop_reason == "initial_eval_failed"

    with pytest.raises(FileNotFoundError):
        optimize_kernel(
            task_path=tmp_path / "missing.py",
            initial_code=INIT_CODE,
            llm=FakeLlm([]),  # type: ignore[arg-type]
            gpu_profile=_fake_gpu(),
        )
    with pytest.raises(ValueError, match="patience"):
        OptimizationConfig(patience=0)


def test_optimizer_passes_save_csv_flag_and_clears_stale_best_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text(SAMPLE_TASK, encoding="utf-8")
    v1_code = INIT_CODE.replace("_init_kernel", "_faster_kernel")

    prof_kwargs: list[dict[str, object]] = []

    def fake_profile(**kw: object) -> ProfileResult:
        prof_kwargs.append(dict(kw))
        return _fake_profile(kernel_count=1, memory_sol=82.0, at_roofline=False)

    monkeypatch.setattr(optimizer, "profile_kernel", fake_profile)
    monkeypatch.setattr(
        optimizer,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=True, stage="passed", median_ms=1.5),
    )

    llm = FakeLlm(
        [
            _diag_json(),
            f"HYPOTHESIS: Faster kernel\n```python\n{v1_code}\n```",
        ]
    )
    res = optimize_kernel(
        task_path=task_file,
        initial_code=INIT_CODE,
        initial_ms=2.0,
        llm=llm,  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=OptimizationConfig(max_rounds=1),
        output_dir=None,
    )
    assert prof_kwargs[0]["save_csv"] is False
    assert prof_kwargs[0]["csv_path"] is None
    assert res.rounds[0].accepted
    assert res.rounds[0].profile_result is not None
    assert res.best_profile is None

    # Non-LLM exception in evaluate_kernel must not be swallowed as stage="llm"
    monkeypatch.setattr(
        optimizer,
        "evaluate_kernel",
        lambda **_kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    llm2 = FakeLlm(
        [
            _diag_json(),
            f"HYPOTHESIS: Test\n```python\n{v1_code}\n```",
        ]
    )
    with pytest.raises(OSError, match="disk full"):
        optimize_kernel(
            task_path=task_file,
            initial_code=INIT_CODE,
            initial_ms=2.0,
            llm=llm2,  # type: ignore[arg-type]
            gpu_profile=_fake_gpu(),
            config=OptimizationConfig(max_rounds=1),
        )
