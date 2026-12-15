"""Offline unit tests for KernelHarness.agent and KernelHarness.cli."""

from __future__ import annotations

import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from rich.console import Console

from KernelHarness import agent, cli
from KernelHarness.agent import AgentConfig, run_agent
from KernelHarness.evaluation import BaselineResult, EvalConfig, EvaluationResult
from KernelHarness.gpu_specs import GpuProfile, build_gpu_profile
from KernelHarness.llm import LlmUsage
from KernelHarness.optimizer import (
    OptimizationConfig,
    OptimizationResult,
    OptRoundRecord,
)
from KernelHarness.profiling import KernelProfile, ProfileResult
from KernelHarness.prompts import BottleneckDiagnosis, Reflexion
from KernelHarness.synthesizer import (
    AttemptRecord,
    SynthesisConfig,
    SynthesisResult,
)

INIT_CODE = "# phase 1 triton kernel\nclass ModelNew:\n    pass\n"
OPT_CODE = "# phase 2 optimized kernel\nclass ModelNew:\n    pass\n"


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
    def __init__(self) -> None:
        self.total_usage = LlmUsage(500, 1200, 1700)
        self.config = type("Cfg", (), {"model": "fake-model"})()


def _fake_opt_result(best_ms: float = 2.0) -> OptimizationResult:
    kp = KernelProfile(
        kernel_name="_fused_kernel",
        grid_size="(1024, 1, 1)",
        block_size="(256, 1, 1)",
        kernel_count=1,
        compute_sol_pct=10.0,
        memory_sol_pct=93.0,
        efficiency_pct=93.0,
        bottleneck="memory",
        at_roofline=True,
        uses_tensor_cores=False,
        metrics={},
    )
    prof_res = ProfileResult(profile=kp)
    r1 = OptRoundRecord(
        round_idx=1,
        hypothesis="Use evict_first streaming loads",
        before_ms=2.5,
        after_ms=best_ms,
        accepted=True,
        code=OPT_CODE,
        eval_result=EvaluationResult(passed=True, stage="passed", median_ms=best_ms),
        profile_result=prof_res,
        diagnosis=BottleneckDiagnosis(
            category="memory",
            summary="DRAM traffic bound",
            root_cause="Extra cache evictions",
            recommended_fixes=("Use evict_first",),
        ),
        reflexion=Reflexion(
            was_effective=True,
            diagnosis_summary="Worked well",
            lessons=("Streaming hint helps",),
            avoid_patterns=(),
            try_patterns=(),
        ),
    )
    return OptimizationResult(
        initial_ms=2.5,
        best_ms=best_ms,
        best_code=OPT_CODE,
        stop_reason="at_roofline",
        rounds=(r1,),
        best_profile=prof_res,
    )


def test_run_agent_full_pipeline_writes_best_kernel_and_trace_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "add_rmsnorm.py"
    task_file.write_text("pass\n", encoding="utf-8")
    run_dir = tmp_path / "exp_run"

    monkeypatch.setattr(
        agent,
        "benchmark_baselines",
        lambda **_kw: BaselineResult(eager_ms=16.0, compile_ms=2.4),
    )

    captured_opt: dict[str, object] = {}

    def fake_synth(**kw: object) -> SynthesisResult:
        assert kw["output_dir"] == (run_dir / "synthesis").resolve()
        ev = EvaluationResult(
            passed=True,
            stage="passed",
            max_abs_diff=0.01,
            max_rel_diff=0.005,
            median_ms=2.5,
        )
        return SynthesisResult(
            passed=True,
            code=INIT_CODE,
            eval_result=ev,
            attempts=(AttemptRecord(attempt=0, code=INIT_CODE, eval_result=ev),),
        )

    def fake_opt(**kw: object) -> OptimizationResult:
        captured_opt.update(kw)
        return _fake_opt_result(best_ms=2.0)

    monkeypatch.setattr(agent, "synthesize_kernel", fake_synth)
    monkeypatch.setattr(agent, "optimize_kernel", fake_opt)

    res = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        output_dir=run_dir,
    )

    assert res.ok
    assert captured_opt["initial_ms"] == pytest.approx(2.5)
    assert captured_opt["baseline_ms"] == pytest.approx(16.0)
    assert captured_opt["output_dir"] == (run_dir / "optimization").resolve()
    assert res.best_ms == pytest.approx(2.0)
    assert res.speedup_vs_eager == pytest.approx(8.0)
    assert res.speedup_vs_compile == pytest.approx(1.2)

    assert (run_dir / "best_kernel.py").read_text(encoding="utf-8") == OPT_CODE
    trace = json.loads((run_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace["task_name"] == "add_rmsnorm"
    assert trace["summary"]["ok"] is True
    assert trace["summary"]["completed"] is True
    assert not list(run_dir.glob("*.tmp"))
    assert trace["summary"]["speedup_vs_eager"] == pytest.approx(8.0)
    assert trace["optimization"]["stop_reason"] == "at_roofline"
    assert trace["synthesis"]["passed"] is True


def test_run_agent_checkpoints_trace_after_each_phase_and_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text("pass\n", encoding="utf-8")
    run_dir = tmp_path / "ckpt_run"
    trace_path = run_dir / "trace.json"

    def read_trace() -> dict[str, dict[str, object]]:
        return json.loads(trace_path.read_text(encoding="utf-8"))

    monkeypatch.setattr(
        agent,
        "benchmark_baselines",
        lambda **_kw: BaselineResult(eager_ms=16.0, compile_ms=2.4),
    )

    def fake_synth(**_kw: object) -> SynthesisResult:
        trace = read_trace()
        assert trace["baseline"]["eager_ms"] == pytest.approx(16.0)
        assert trace["summary"]["ok"] is False
        assert trace["summary"]["completed"] is False
        ev = EvaluationResult(passed=True, stage="passed", median_ms=2.5)
        return SynthesisResult(True, INIT_CODE, ev, (AttemptRecord(0, INIT_CODE, ev),))

    def fake_opt(**kw: object) -> OptimizationResult:
        assert read_trace()["summary"]["best_ms"] == pytest.approx(2.5)
        assert (run_dir / "best_kernel.py").read_text(encoding="utf-8") == INIT_CODE
        ev = EvaluationResult(passed=True, stage="passed", median_ms=2.0)
        on_round = cast(Callable[[OptRoundRecord], None], kw["on_round"])
        on_round(OptRoundRecord(1, "faster", 2.5, 2.0, True, OPT_CODE, ev))
        on_round(OptRoundRecord(2, "slower", 2.0, 2.2, False, INIT_CODE, ev))
        trace = read_trace()
        rounds = trace["optimization"]["rounds"]
        assert trace["optimization"]["stop_reason"] == "running"
        assert isinstance(rounds, list) and len(rounds) == 2
        assert trace["summary"]["best_ms"] == pytest.approx(2.0)
        assert (run_dir / "best_kernel.py").read_text(encoding="utf-8") == OPT_CODE
        raise RuntimeError("killed mid Phase 2")

    seen_rounds: list[int] = []
    monkeypatch.setattr(agent, "synthesize_kernel", fake_synth)
    monkeypatch.setattr(agent, "optimize_kernel", fake_opt)
    with pytest.raises(RuntimeError, match="killed mid Phase 2"):
        run_agent(
            task_path=task_file,
            llm=FakeLlm(),  # type: ignore[arg-type]
            gpu_profile=_fake_gpu(),
            output_dir=run_dir,
            on_opt_round=lambda rec: seen_rounds.append(rec.round_idx),
        )
    assert seen_rounds == [1, 2]
    interrupted_trace = read_trace()
    assert interrupted_trace["summary"]["ok"] is True
    assert interrupted_trace["summary"]["completed"] is False


def test_run_agent_init_kernel_max_rounds_zero_and_phase1_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text("pass\n", encoding="utf-8")
    init_file = tmp_path / "seed.py"
    init_file.write_text(INIT_CODE, encoding="utf-8")

    monkeypatch.setattr(
        agent,
        "benchmark_baselines",
        lambda **_kw: BaselineResult(eager_ms=10.0, compile_ms=None),
    )

    # 1. --init-kernel skips Phase 1 and feeds Phase 2 directly
    def forbid_synth(**_kw: object) -> SynthesisResult:
        raise AssertionError("synthesize_kernel must not be called with init_kernel")

    monkeypatch.setattr(agent, "synthesize_kernel", forbid_synth)
    monkeypatch.setattr(
        agent, "optimize_kernel", lambda **_kw: _fake_opt_result(best_ms=2.0)
    )
    res_init = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        init_kernel_path=init_file,
    )
    assert res_init.ok and res_init.synthesis is None
    assert res_init.speedup_vs_compile is None

    # 2. --max-rounds 0 skips Phase 2
    def forbid_opt(**_kw: object) -> OptimizationResult:
        raise AssertionError("optimize_kernel must not be called when max_rounds=0")

    monkeypatch.setattr(agent, "optimize_kernel", forbid_opt)
    monkeypatch.setattr(
        agent,
        "evaluate_kernel",
        lambda **_kw: EvaluationResult(passed=True, stage="passed", median_ms=3.0),
    )
    res_no_opt = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        init_kernel_path=init_file,
        config=AgentConfig(optimization=OptimizationConfig(max_rounds=0)),
    )
    assert res_no_opt.ok and res_no_opt.optimization is None
    assert res_no_opt.best_ms == pytest.approx(3.0)

    # 3. Phase 1 failure skips Phase 2 and writes trace.json only
    fail_dir = tmp_path / "failed_run"
    fail_ev = EvaluationResult(passed=False, stage="ast", error="bad code")
    monkeypatch.setattr(
        agent,
        "synthesize_kernel",
        lambda **_kw: SynthesisResult(
            passed=False,
            code="",
            eval_result=fail_ev,
            attempts=(AttemptRecord(0, "", fail_ev),),
        ),
    )
    res_fail = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        config=AgentConfig(synthesis=SynthesisConfig(max_repair_rounds=1)),
        output_dir=fail_dir,
    )
    assert not res_fail.ok and res_fail.optimization is None
    assert (fail_dir / "trace.json").is_file()
    assert not (fail_dir / "best_kernel.py").exists()


def test_cli_main_auto_saves_respects_no_save_and_renders_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    task_file = tmp_path / "add_rmsnorm.py"
    task_file.write_text("pass\n", encoding="utf-8")
    out_root = tmp_path / "runs_root"

    monkeypatch.setattr(cli.LlmConfig, "from_env", lambda: object())
    monkeypatch.setattr(cli, "LlmClient", lambda _cfg: FakeLlm())
    monkeypatch.setattr(cli, "probe_gpu_profile", _fake_gpu)
    monkeypatch.setattr(
        agent,
        "benchmark_baselines",
        lambda **_kw: BaselineResult(eager_ms=16.0, compile_ms=None),
    )
    ev = EvaluationResult(passed=True, stage="passed", median_ms=2.5)
    seen_synth_eval: list[EvalConfig] = []
    seen_opt_eval: list[EvalConfig] = []

    def fake_synth(**kw: object) -> SynthesisResult:
        seen_synth_eval.append(cast(EvalConfig, kw["eval_config"]))
        return SynthesisResult(
            passed=True,
            code=INIT_CODE,
            eval_result=ev,
            attempts=(AttemptRecord(0, INIT_CODE, ev),),
        )

    def fake_opt(**kw: object) -> OptimizationResult:
        seen_opt_eval.append(cast(EvalConfig, kw["eval_config"]))
        return _fake_opt_result(best_ms=2.0)

    monkeypatch.setattr(agent, "synthesize_kernel", fake_synth)
    monkeypatch.setattr(agent, "optimize_kernel", fake_opt)

    # Default (with --out redirected to tmp_path): auto-saves archive + run.log
    rc = cli.main(["--task", str(task_file), "--out", str(out_root)])
    assert rc == 0
    dirs = list(out_root.glob("add_rmsnorm_*"))
    assert len(dirs) == 1
    assert (dirs[0] / "best_kernel.py").is_file()
    assert (dirs[0] / "trace.json").is_file()
    log_path = dirs[0] / "run.log"
    assert log_path.is_file()
    log_text = log_path.read_text(encoding="utf-8")
    assert "Task: add_rmsnorm.py" in log_text
    assert "[baseline] Eager=16.000 ms" in log_text
    assert "PyTorch Eager" in log_text
    assert "8.00x" in log_text
    assert "\x1b[" not in log_text
    assert "Task: add_rmsnorm.py" in capsys.readouterr().out

    # --run-dir writes directly into exact directory and forwards --atol/--rtol
    exact_dir = tmp_path / "exact_task_dir"
    rc_dir = cli.main(
        [
            "--task",
            str(task_file),
            "--run-dir",
            str(exact_dir),
            "--atol",
            "0.01",
            "--rtol",
            "0.02",
        ]
    )
    assert rc_dir == 0
    assert (exact_dir / "best_kernel.py").is_file()
    assert (exact_dir / "trace.json").is_file()
    assert (exact_dir / "run.log").is_file()
    assert seen_synth_eval[-1].atol == pytest.approx(0.01)
    assert seen_synth_eval[-1].rtol == pytest.approx(0.02)
    assert seen_opt_eval[-1] == seen_synth_eval[-1]

    # --no-save writes nothing
    nosave_root = tmp_path / "nosave_root"
    rc_ns = cli.main(["--task", str(task_file), "--out", str(nosave_root), "--no-save"])
    assert rc_ns == 0 and not nosave_root.exists()

    # Rich summary renders cleanly even when torch.compile is None
    buf = io.StringIO()
    res = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
    )
    cli.render_summary(res, console=Console(file=buf, force_terminal=False, width=100))
    rendered = buf.getvalue()
    assert "PyTorch Eager" in rendered
    assert "Triton (Phase 2 Best)" in rendered
    assert "8.00x" in rendered


def test_cli_validates_paths_before_llm_or_gpu_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text("pass\n", encoding="utf-8")

    def forbid(*_a: object, **_kw: object) -> object:
        raise AssertionError("Should not initialize LLM or GPU when paths are invalid")

    monkeypatch.setattr(cli.LlmConfig, "from_env", forbid)
    monkeypatch.setattr(cli, "probe_gpu_profile", forbid)

    assert cli.main(["--task", str(tmp_path / "missing.py")]) == 1
    assert (
        cli.main(
            [
                "--task",
                str(task_file),
                "--init-kernel",
                str(tmp_path / "missing_kernel.py"),
            ]
        )
        == 1
    )


def test_cli_run_log_records_unhandled_traceback_and_restores_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "task.py"
    task_file.write_text("pass\n", encoding="utf-8")
    run_dir = tmp_path / "crash_run"

    monkeypatch.setattr(cli.LlmConfig, "from_env", lambda: object())
    monkeypatch.setattr(cli, "LlmClient", lambda _cfg: FakeLlm())
    monkeypatch.setattr(cli, "probe_gpu_profile", _fake_gpu)

    def explode(**_kw: object) -> object:
        raise RuntimeError("boom in pipeline")

    monkeypatch.setattr(cli, "run_agent", explode)
    orig_out, orig_err = sys.stdout, sys.stderr
    with pytest.raises(RuntimeError, match="boom in pipeline"):
        cli.main(["--task", str(task_file), "--run-dir", str(run_dir)])
    assert sys.stdout is orig_out
    assert sys.stderr is orig_err
    log_text = (run_dir / "run.log").read_text(encoding="utf-8")
    assert "Task: task.py" in log_text
    assert "RuntimeError: boom in pipeline" in log_text


def test_run_kernelbench_resume_and_incomplete_trace_handling(
    tmp_path: Path,
) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_kernelbench.py"
    spec = importlib.util.spec_from_file_location("_test_run_kb", script_path)
    assert spec is not None and spec.loader is not None
    kb = importlib.util.module_from_spec(spec)
    sys.modules["_test_run_kb"] = kb
    spec.loader.exec_module(kb)

    task = kb.TaskSpec(level="level1", task_id=1, path=tmp_path / "1_Matmul.py")

    # 1. Corrupt / truncated trace -> not completed
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text('{"summary": {', encoding="utf-8")
    assert not kb.is_completed_trace(corrupt)

    # 2. Incomplete checkpoint (Phase 1 passed, timed out in Phase 2) -> NOT completed
    partial = tmp_path / "partial.json"
    partial.write_text(
        json.dumps(
            {
                "baseline": {"eager_ms": 10.0, "compile_ms": 8.0},
                "synthesis": {"passed": True, "attempts": [{"stage": "passed"}]},
                "optimization": {
                    "stop_reason": "running",
                    "rounds": [{"round_idx": 1}],
                },
                "summary": {
                    "ok": True,
                    "completed": False,
                    "best_ms": 5.0,
                    "speedup_vs_eager": 2.0,
                },
            }
        ),
        encoding="utf-8",
    )
    assert not kb.is_completed_trace(partial)
    timeout_row = kb._row_from_trace(
        task,
        partial,
        wall_s=120.0,
        fallback_status="timeout",
        fallback_error="Task timed out after 10800s",
        require_completed=True,
    )
    assert timeout_row["status"] == "timeout"
    assert timeout_row["error"] == "Task timed out after 10800s"
    assert timeout_row["best_ms"] == pytest.approx(5.0)

    # 3. Completed trace -> resumed and marked ok
    done = tmp_path / "done.json"
    done.write_text(
        json.dumps(
            {
                "baseline": {"eager_ms": 10.0, "compile_ms": 8.0},
                "synthesis": {"passed": True, "attempts": [{"stage": "passed"}]},
                "optimization": {"stop_reason": "converged", "rounds": []},
                "summary": {
                    "ok": True,
                    "completed": True,
                    "best_ms": 4.0,
                    "speedup_vs_eager": 2.5,
                },
            }
        ),
        encoding="utf-8",
    )
    assert kb.is_completed_trace(done)
    ok_row = kb._row_from_trace(task, done, require_completed=True)
    assert ok_row["status"] == "ok" and ok_row["error"] == ""

    # 4. Legacy trace without `completed` field
    legacy_running = tmp_path / "legacy_running.json"
    legacy_running.write_text(
        json.dumps(
            {
                "baseline": {"eager_ms": 10.0},
                "optimization": {"stop_reason": "running"},
                "summary": {"ok": True},
            }
        ),
        encoding="utf-8",
    )
    assert not kb.is_completed_trace(legacy_running)
    legacy_done = tmp_path / "legacy_done.json"
    legacy_done.write_text(
        json.dumps(
            {
                "baseline": {"eager_ms": 10.0},
                "synthesis": {"passed": True, "attempts": []},
                "optimization": {"stop_reason": "max_rounds", "rounds": []},
                "summary": {"ok": True},
            }
        ),
        encoding="utf-8",
    )
    assert kb.is_completed_trace(legacy_done)


def test_run_agent_uses_custom_baseline_as_reference_and_renders_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_file = tmp_path / "vllm_op.py"
    task_file.write_text("pass\n", encoding="utf-8")

    monkeypatch.setattr(
        agent,
        "benchmark_baselines",
        lambda **_kw: BaselineResult(
            eager_ms=10.0,
            compile_ms=6.0,
            custom_ms=4.0,
            custom_label="vLLM",
        ),
    )
    seen: dict[str, object] = {}

    def fake_synth(**_kw: object) -> SynthesisResult:
        ev = EvaluationResult(passed=True, stage="passed", median_ms=3.0)
        return SynthesisResult(
            passed=True,
            code=INIT_CODE,
            eval_result=ev,
            attempts=(AttemptRecord(attempt=0, code=INIT_CODE, eval_result=ev),),
        )

    def fake_opt(**kw: object) -> OptimizationResult:
        seen.update(kw)
        return _fake_opt_result(best_ms=2.0)

    monkeypatch.setattr(agent, "synthesize_kernel", fake_synth)
    monkeypatch.setattr(agent, "optimize_kernel", fake_opt)

    res = run_agent(
        task_path=task_file,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
    )
    assert seen["baseline_ms"] == pytest.approx(4.0)
    assert res.speedup_vs_custom == pytest.approx(2.0)
    assert res.to_trace_dict()["summary"]["speedup_vs_custom"] == pytest.approx(2.0)

    buf = io.StringIO()
    cli.render_summary(res, console=Console(file=buf, force_terminal=False))
    assert "vLLM" in buf.getvalue()
