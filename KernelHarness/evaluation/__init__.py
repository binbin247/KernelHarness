"""AST anti-cheat, correctness verification, and CUDA benchmarking subpackage."""

from KernelHarness.evaluation.ast_checker import check_triton_code
from KernelHarness.evaluation.evaluator import (
    BaselineResult,
    EvalConfig,
    EvaluationResult,
    benchmark_baselines,
    evaluate_kernel,
)

__all__ = [
    "BaselineResult",
    "EvalConfig",
    "EvaluationResult",
    "benchmark_baselines",
    "check_triton_code",
    "evaluate_kernel",
]
