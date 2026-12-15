"""Offline unit tests for selector, extractor, verifier, plugin_builder, and loop."""

from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import pytest

from KernelHarness.agent import AgentResult
from KernelHarness.evaluation import BaselineResult, EvaluationResult
from KernelHarness.gpu_specs import build_gpu_profile
from KernelHarness.llm import LlmResponse, LlmUsage
from KernelHarness.synthesizer import AttemptRecord, SynthesisResult
from KernelHarness.vllm_loop import loop
from KernelHarness.vllm_loop.extractor import (
    ExtractionResult,
    compute_stage_weights,
    read_vllm_source_snippet,
)
from KernelHarness.vllm_loop.loop import VllmLoopConfig, run_vllm_loop
from KernelHarness.vllm_loop.plugin_builder import (
    PLUGIN_ENTRY_NAME,
    PluginOpRecord,
    PluginWorkspace,
    _verify_patch_contains_triton_kernels,
)
from KernelHarness.vllm_loop.profiler import (
    DiscoveryReport,
    KernelChain,
    KernelStat,
    NsysReport,
)
from KernelHarness.vllm_loop.selector import (
    OptimizationCandidate,
    select_hotspots,
    summarize_fx_chains,
)
from KernelHarness.vllm_loop.target import (
    E2EResult,
    PromptOutput,
    StageTiming,
    TargetSpec,
)
from KernelHarness.vllm_loop.verifier import VerifyConfig, verify_e2e_result

SAMPLE_TRITON = """\
import triton
import triton.language as tl

@triton.jit
def my_fused_kernel(x_ptr):
    pass
"""


def _fake_gpu():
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


def _sample_report(src_file: Path) -> DiscoveryReport:
    nsys = NsysReport(
        total_gpu_ms=100.0,
        total_kernel_calls=500,
        category_ms={"gemm": 70.0, "vllm_cuda": 20.0, "triton": 10.0},
        kernels=(
            KernelStat(
                "nvjet_fp8_gemm",
                "nvjet_fp8_gemm",
                "gemm",
                70.0,
                70.0,
                200,
                350.0,
                100.0,
                900.0,
                "(64,1,1)",
                "(256,1,1)",
            ),
            KernelStat(
                "vllm::gemma_rms_norm_kernel",
                "gemma_rms_norm_kernel",
                "vllm_cuda",
                20.0,
                20.0,
                200,
                100.0,
                50.0,
                200.0,
                "(64,1,1)",
                "(256,1,1)",
            ),
            KernelStat(
                "triton_gdn_gating",
                "triton_gdn_gating",
                "triton",
                10.0,
                10.0,
                100,
                100.0,
                40.0,
                150.0,
                "(32,1,1)",
                "(128,1,1)",
            ),
        ),
        stage_totals_ms={"prefill": 30.0, "decode_b1": 70.0},
        stage_kernels={
            "prefill": (
                KernelStat(
                    "vllm::gemma_rms_norm_kernel",
                    "gemma_rms_norm_kernel",
                    "vllm_cuda",
                    5.0,
                    16.7,
                    40,
                    125.0,
                    100.0,
                    200.0,
                    "(64,1,1)",
                    "(256,1,1)",
                ),
            ),
            "decode_b1": (
                KernelStat(
                    "vllm::gemma_rms_norm_kernel",
                    "gemma_rms_norm_kernel",
                    "vllm_cuda",
                    15.0,
                    21.4,
                    160,
                    93.75,
                    50.0,
                    120.0,
                    "(8,1,1)",
                    "(256,1,1)",
                ),
            ),
        },
        chains=(
            KernelChain(
                ("gemma_rms_norm_kernel", "triton_gdn_gating"),
                ("vllm_cuda", "triton"),
                48,
                12.0,
                250.0,
            ),
        ),
    )
    return DiscoveryReport(
        target_name="qwen_test",
        target_path="/tmp/t.py",
        vllm_python="/tmp/py",
        nsys=nsys,
        inventory=[
            {
                "class_name": "GemmaRMSNorm",
                "registered_name": "gemma_rms_norm",
                "count": 128,
                "is_custom_op": True,
                "is_pluggable_layer": False,
                "uses_triton_hint": False,
                "source_file": str(src_file),
                "attrs": {"hidden_size": 5120, "variance_epsilon": 1e-6},
                "params": {"weight": {"shape": [5120], "dtype": "bfloat16"}},
            }
        ],
        shapes={
            "GemmaRMSNorm@model.layers.0.input_layernorm": [
                {"inputs": [{"shape": [4, 5120], "dtype": "bfloat16"}]}
            ]
        },
        fx_graphs=[
            {
                "compile_range": "[1, 4096]",
                "nodes": [
                    {
                        "name": "n1",
                        "op": "call_function",
                        "target": "vllm.gemma_rms_norm",
                        "args": ["%x"],
                    },
                    {
                        "name": "n2",
                        "op": "call_function",
                        "target": "vllm.dynamic_fp8_quant",
                        "args": ["%n1"],
                    },
                ],
            }
        ],
    )


def test_selector_llm_and_deterministic_fallback(tmp_path: Path) -> None:
    src = tmp_path / "layernorm.py"
    src.write_text("class GemmaRMSNorm:\n    pass\n", encoding="utf-8")
    rep = _sample_report(src)

    # FX adjacency extraction
    pairs = summarize_fx_chains(rep.fx_graphs)
    assert pairs == [
        {
            "from_op": "vllm.gemma_rms_norm",
            "to_op": "vllm.dynamic_fp8_quant",
            "count": 1,
        }
    ]

    # Deterministic fallback skips GEMM and maps gemma_rms_norm to GemmaRMSNorm
    fb = select_hotspots(rep, llm=None, gpu_profile=_fake_gpu(), top_k=3)
    assert len(fb) == 2
    assert fb[0].candidate_id == "gemma_rms_norm"
    assert fb[0].injection_strategy == "custom_op_oot"
    assert fb[0].stage_ms == {"prefill": 5.0, "decode_b1": 15.0}
    assert fb[1].is_existing_triton is True

    # LLM structured plan parsing
    class FakeLlm:
        def complete(self, prompt: str, *, system_prompt: str = "") -> LlmResponse:
            _ = (prompt, system_prompt)
            body = json.dumps(
                {
                    "candidates": [
                        {
                            "candidate_id": "gemma_rms_fp8_fusion",
                            "kind": "fusion",
                            "title": "Fuse GemmaRMSNorm + FP8 quant",
                            "priority": 1,
                            "target_class": "GemmaRMSNorm",
                            "target_registered_name": "gemma_rms_norm",
                            "injection_strategy": "fx_fusion_pass",
                            "kernel_names": ["gemma_rms_norm_kernel"],
                            "estimated_gpu_ms": 20.0,
                            "estimated_gpu_share_pct": 20.0,
                            "is_existing_triton": False,
                            "rationale": "Eliminate intermediate BF16 round-trip",
                            "fusion_chain": [
                                "vllm.gemma_rms_norm",
                                "vllm.dynamic_fp8_quant",
                            ],
                        }
                    ]
                }
            )
            return LlmResponse(
                text=f"```json\n{body}\n```",
                usage=LlmUsage(10, 20, 30),
            )

    planned = select_hotspots(
        rep,
        llm=FakeLlm(),  # type: ignore[arg-type]
        gpu_profile=_fake_gpu(),
        top_k=3,
    )
    assert len(planned) == 1
    assert planned[0].kind == "fusion"
    assert planned[0].vllm_source_file == str(src)


def test_extractor_helpers(tmp_path: Path) -> None:
    f = tmp_path / "op.py"
    f.write_text(
        "def other():\n    return 1\n\nclass MyOp:\n    def forward(self):\n"
        "        return 2\n",
        encoding="utf-8",
    )
    snip = read_vllm_source_snippet(str(f), "MyOp")
    assert "class MyOp:" in snip and "return 2" in snip
    assert compute_stage_weights({"decode_b1": 75.0, "prefill": 25.0}) == (0.75, 0.25)
    assert compute_stage_weights({"decode_b1": 99.0, "prefill": 1.0}) == (0.8, 0.2)
    assert compute_stage_weights({}) == (0.6, 0.4)


def test_verifier_dual_accuracy_fx_match_and_non_regression() -> None:
    base = E2EResult(
        ok=True,
        prefill=StageTiming(100.0, (100.0,), 2048, 20480.0),
        decode_b1=StageTiming(500.0, (500.0,), 96, 192.0),
        decode_b4=StageTiming(600.0, (600.0,), 384, 640.0),
        outputs=(
            PromptOutput(
                "decode_b1", 0, 32, (10, 11, 12), ({10: -0.1, 11: -2.0}, {11: -0.2})
            ),
        ),
        cudagraph_enabled=True,
    )

    # 1. Faster + accurate + plugin loaded + FX matched -> ACCEPTED
    good = E2EResult(
        ok=True,
        prefill=StageTiming(98.0, (98.0,), 2048, 20897.0),
        decode_b1=StageTiming(490.0, (490.0,), 96, 195.9),
        decode_b4=StageTiming(590.0, (590.0,), 384, 650.8),
        outputs=(
            PromptOutput(
                "decode_b1", 0, 32, (10, 11, 12), ({10: -0.11, 11: -2.02}, {11: -0.21})
            ),
        ),
        plugin_loaded=True,
        plugin_manifest={"fx_match_counts": {"fuse_rms_q": 64}},
        cudagraph_enabled=True,
    )
    ver_ok = verify_e2e_result(
        base, good, VerifyConfig(require_fx_matches=("fuse_rms_q",))
    )
    assert ver_ok.accepted, ver_ok.reasons
    assert ver_ok.e2e_speedup_pct is not None and ver_ok.e2e_speedup_pct > 1.0

    # 2. FX pass matched 0 subgraphs -> REJECTED
    zero_fx = replace(good, plugin_manifest={"fx_match_counts": {"fuse_rms_q": 0}})
    ver_fx = verify_e2e_result(
        base, zero_fx, VerifyConfig(require_fx_matches=("fuse_rms_q",))
    )
    assert not ver_fx.accepted
    assert any("matched 0" in r for r in ver_fx.reasons)

    # 3. E2E regression -> REJECTED
    slower = replace(good, decode_b4=StageTiming(640.0, (640.0,), 384, 600.0))
    ver_slow = verify_e2e_result(base, slower)
    assert not ver_slow.accepted

    # 4. Logprob drift -> REJECTED
    bad_acc = replace(
        good,
        outputs=(
            PromptOutput(
                "decode_b1",
                0,
                32,
                (10, 11, 12),
                ({10: -0.9, 11: -2.0}, {11: -0.2}),
            ),
        ),
    )
    ver_acc = verify_e2e_result(base, bad_acc)
    assert not ver_acc.accepted
    assert any("logprob" in r.lower() for r in ver_acc.reasons)


def test_plugin_workspace_stage_rollback_and_ast_check(tmp_path: Path) -> None:
    ws = PluginWorkspace(tmp_path / "plugin")
    ws.ensure_scaffold()
    ep = ws.plugin_dir / f"{PLUGIN_ENTRY_NAME}-0.1.dist-info" / "entry_points.txt"
    assert "[vllm.general_plugins]" in ep.read_text(encoding="utf-8")
    ast.parse((ws.pkg_dir / "__init__.py").read_text(encoding="utf-8"))

    rec = PluginOpRecord(
        candidate_id="rms_opt",
        kind="fusion",
        injection_strategy="fx_fusion_pass",
        target_class="GemmaRMSNorm",
        code_sha256="abc123",
    )
    patch_code = (
        SAMPLE_TRITON + "\ndef register_op(status, record_fx_match):\n    pass\n"
    )
    assert _verify_patch_contains_triton_kernels(patch_code, SAMPLE_TRITON) is None
    assert _verify_patch_contains_triton_kernels(
        "def register_op(a,b): pass", SAMPLE_TRITON
    )

    ws.stage_op(rec, patch_code)
    assert [o.candidate_id for o in ws.list_ops()] == ["rms_opt"]
    assert ws.active_fx_pass_ids() == ("rms_opt",)

    ws.rollback_op("rms_opt")
    assert ws.list_ops() == []
    assert not (ws.ops_dir / "rms_opt.py").exists()


def test_run_vllm_loop_accepts_first_and_rolls_back_second(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "op.py"
    src.write_text("class GemmaRMSNorm: pass\n", encoding="utf-8")
    spec = TargetSpec("demo", tmp_path / "t.py", tmp_path / "py")
    spec.target_path.write_text("pass\n", encoding="utf-8")
    spec.vllm_python.write_text("", encoding="utf-8")

    base_e2e = E2EResult(
        ok=True,
        prefill=StageTiming(100.0, (100.0,), 1024, 10240.0),
        decode_b1=StageTiming(400.0, (400.0,), 96, 240.0),
        decode_b4=StageTiming(500.0, (500.0,), 384, 768.0),
        outputs=(PromptOutput("decode_b1", 0, 16, (1, 2), ({1: -0.1}, {2: -0.1})),),
        cudagraph_enabled=True,
    )
    faster_e2e = replace(
        base_e2e,
        decode_b1=StageTiming(385.0, (385.0,), 96, 249.0),
        plugin_loaded=True,
    )
    regressed_e2e = replace(
        faster_e2e, decode_b1=StageTiming(430.0, (430.0,), 96, 223.0)
    )
    e2e_seq = iter([base_e2e, faster_e2e, regressed_e2e])
    monkeypatch.setattr(loop, "run_e2e", lambda *_a, **_kw: next(e2e_seq))
    monkeypatch.setattr(loop, "run_discovery", lambda *_a, **_kw: _sample_report(src))

    c1 = OptimizationCandidate(
        "op_good",
        "single_op",
        "Good op",
        1,
        "GemmaRMSNorm",
        "gemma_rms_norm",
        "custom_op_oot",
        str(src),
        "GemmaRMSNorm",
        ("k1",),
        20.0,
        20.0,
        False,
        "fast",
    )
    c2 = OptimizationCandidate(
        "op_regress",
        "single_op",
        "Regress op",
        2,
        "RMSNormGated",
        "rms_norm_gated",
        "custom_op_oot",
        str(src),
        "RMSNormGated",
        ("k2",),
        10.0,
        10.0,
        False,
        "regress",
    )
    monkeypatch.setattr(loop, "select_hotspots", lambda *_a, **_kw: [c1, c2])

    def fake_extract(cand: OptimizationCandidate, **_kw: object) -> ExtractionResult:
        tp = tmp_path / f"task_{cand.candidate_id}.py"
        tp.write_text("class Model: pass\n", encoding="utf-8")
        return ExtractionResult(ok=True, candidate_id=cand.candidate_id, task_path=tp)

    monkeypatch.setattr(loop, "extract_task", fake_extract)

    def fake_agent(**kw: object) -> AgentResult:
        ev = EvaluationResult(passed=True, stage="passed", median_ms=0.5)
        return AgentResult(
            task_name=Path(str(kw["task_path"])).stem,
            task_path=Path(str(kw["task_path"])),
            gpu_profile=_fake_gpu(),
            baseline=BaselineResult(eager_ms=2.0, compile_ms=1.2, custom_ms=1.0),
            synthesis=SynthesisResult(
                passed=True,
                code=SAMPLE_TRITON,
                eval_result=ev,
                attempts=(AttemptRecord(0, SAMPLE_TRITON, ev),),
            ),
            optimization=None,
            best_code=SAMPLE_TRITON,
            best_ms=0.5,
            llm_usage=LlmUsage(1, 2, 3),
        )

    monkeypatch.setattr(loop, "run_agent", fake_agent)

    def fake_stage(ws: PluginWorkspace, *, candidate: OptimizationCandidate, **_kw):
        rec = PluginOpRecord(
            candidate.candidate_id,
            candidate.kind,
            candidate.injection_strategy,
            candidate.target_class,
            "sha",
            2.0,
        )
        ws.stage_op(rec, SAMPLE_TRITON + "\ndef register_op(s, f): pass\n")
        return (True, rec, "")

    monkeypatch.setattr(loop, "build_and_stage_op_patch", fake_stage)

    res = run_vllm_loop(
        spec,
        llm=object(),  # type: ignore[arg-type]
        output_dir=tmp_path / "run",
        gpu_profile=_fake_gpu(),
        config=VllmLoopConfig(top_k=2),
    )
    assert res.completed
    assert res.accepted_ops == ("op_good",)
    assert [o.status for o in res.outcomes] == ["accepted", "gate2_rejected"]
    assert (tmp_path / "run" / "vllm_trace.json").is_file()
