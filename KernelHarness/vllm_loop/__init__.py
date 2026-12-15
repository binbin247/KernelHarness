"""Automated end-to-end vLLM discovery, Triton optimization, and E2E verification."""

from KernelHarness.vllm_loop.extractor import ExtractionResult, extract_task
from KernelHarness.vllm_loop.loop import (
    CandidateOutcome,
    VllmLoopConfig,
    VllmLoopResult,
    run_vllm_loop,
)
from KernelHarness.vllm_loop.plugin_builder import (
    PLUGIN_ENTRY_NAME,
    PluginOpRecord,
    PluginWorkspace,
)
from KernelHarness.vllm_loop.profiler import (
    DiscoveryReport,
    KernelChain,
    KernelStat,
    NsysReport,
    find_nsys_binary,
    parse_nsys_sqlite,
    run_discovery,
)
from KernelHarness.vllm_loop.selector import OptimizationCandidate, select_hotspots
from KernelHarness.vllm_loop.target import (
    E2EResult,
    PromptOutput,
    StageTiming,
    TargetSpec,
    load_target_spec,
    run_e2e,
)
from KernelHarness.vllm_loop.verifier import (
    AccuracyMetrics,
    VerificationReport,
    VerifyConfig,
    verify_e2e_result,
)

__all__ = [
    "PLUGIN_ENTRY_NAME",
    "AccuracyMetrics",
    "CandidateOutcome",
    "DiscoveryReport",
    "E2EResult",
    "ExtractionResult",
    "KernelChain",
    "KernelStat",
    "NsysReport",
    "OptimizationCandidate",
    "PluginOpRecord",
    "PluginWorkspace",
    "PromptOutput",
    "StageTiming",
    "TargetSpec",
    "VerificationReport",
    "VerifyConfig",
    "VllmLoopConfig",
    "VllmLoopResult",
    "extract_task",
    "find_nsys_binary",
    "load_target_spec",
    "parse_nsys_sqlite",
    "run_discovery",
    "run_e2e",
    "run_vllm_loop",
    "select_hotspots",
    "verify_e2e_result",
]
