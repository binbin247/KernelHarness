"""AST anti-cheat, correctness verification, and CUDA benchmarking subpackage."""

from nano_kernel_agent.evaluation.ast_checker import check_triton_code
from nano_kernel_agent.evaluation.evaluator import (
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
