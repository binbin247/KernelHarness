# Agent Instructions for nano-KernelAgent

## Design Principles

This is your project and your codebase: keep it clean, transparent, and minimal. `nano-KernelAgent` is a compact prototype distilling the core ideas of `meta-pytorch/KernelAgent` into a small, readable pure-Triton codebase (~6 core modules). When making any change, consider how maintainability and readability would be affected if many similar changes were made over time.

### New Features and Functionality

Avoid "bolting on" new functionality to the existing structure; think deeply about how it can be incorporated in the cleanest and least invasive way. For example, would it make sense to generalize something existing that is similar or analogous? Look for unification opportunities. Use abstractions sparingly, where they provide a significant benefit.

Treat core parts and paths of the code much more carefully than others. Changes for uncommon or non-default functionality must introduce no, or extremely minimal, code in core files; encapsulate the corresponding logic separately.

#### Core Files

- `nano_kernel_agent/gpu_specs.py`: Dynamic GPU property probing, lightweight static datasheet supplement table, and architecture Playbooks (`sm_89`/`sm_90`/`sm_80`/`sm_86`).
- `nano_kernel_agent/llm.py`: Minimal OpenAI-compatible chat completion client (`LlmConfig`, `LlmClient`, `LlmResponse`, `LlmUsage`).
- `nano_kernel_agent/prompts/prompt_manager.py`: Jinja2 prompt renderer and structured output parsers for `nano_kernel_agent/prompts/templates/*.j2`.
- `nano_kernel_agent/profiling/metric_schema.py`: Single source of truth for NCU metric definitions (`MetricSpec`) and Roofline thresholds.
- `nano_kernel_agent/profiling/profiler.py`: NVTX-scoped Nsight Compute (NCU) raw-CSV profiler and SOL Roofline analyzer.
- `nano_kernel_agent/profiling/profiler_worker.py`: Standalone GPU subprocess worker invoked under NCU (warmup, L2 flush, NVTX range).
- `nano_kernel_agent/evaluation/ast_checker.py`: Static AST contract and anti-reward-hacking checker for Triton `ModelNew` candidates.
- `nano_kernel_agent/evaluation/evaluator.py`: Subprocess-isolated candidate evaluator and Eager/`torch.compile` baseline benchmarker.
- `nano_kernel_agent/evaluation/evaluator_worker.py`: Standalone GPU subprocess worker for multi-seed and auto-perturbed multi-shape correctness checks, AST module loading (`load_module`), and L2-flushed CUDA timing (`flush_l2_cache`).
- `nano_kernel_agent/synthesizer.py`: Phase 1 single-stream PyTorch-to-Triton synthesis and iterative repair loop (`synthesize_kernel`, `SynthesisConfig`, `SynthesisResult`).
- `nano_kernel_agent/optimizer.py`: Phase 2 NCU-guided Roofline optimization loop with patience convergence, single-kernel Roofline safety fuse, micro-repair, and Reflexion (`optimize_kernel`, `OptimizationConfig`, `OptimizationResult`).
- `nano_kernel_agent/agent.py`: End-to-end pipeline orchestrator chaining Baseline, Phase 1 synthesis, Phase 2 optimization, and `trace.json` / `best_kernel.py` archiving (`run_agent`, `AgentConfig`, `AgentResult`).
- `nano_kernel_agent/cli.py`: Unified CLI entrypoint (`python -m nano_kernel_agent`) with UTF-8 stdio handling, live `run.log` capture, default `runs/<task>_<timestamp>/` (or `--run-dir`) archiving, and Rich summary table.

### Bug Fixes

When diagnosing and fixing bugs, it is crucial to deeply understand the underlying reason for the problem and address it, rather than just fixing the symptoms. This could be a flaw or oversight in the design. Often the best place for the fix is a different component or layer than the one in which the bug materializes.

Once the root cause is properly understood, consider whether it is a specific case of something more general that should be fixed, and check for similar or analogous occurrences of the same problem elsewhere in the codebase.

### All Changes

For features, fixes, and optimizations alike, make changes as minimal and simple as possible. This applies both to the design and approach, which should be as elegant as possible, and to the actual lines of code and syntax. Choose syntax that minimizes the number of lines of code without hurting readability, taking the formatter rules and the 88-character line limit for Python into account. Minimal means the simplest resulting codebase, not the smallest diff: a small refactor that removes a special case beats a shorter patch that adds one.

Do not hardcode GPU-specific specs (such as L40S GDDR6 bandwidth, L2 size, or SM count) inside agent logic or benchmarks; always read them dynamically from device properties and architecture profiles so the codebase stays portable from NVIDIA L40S (`sm_89`) to H800 (`sm_90`). Kernel evaluation and benchmarking must always run in isolated `spawn` subprocesses with dynamic L2 cache flushing (> 2.5x target L2 size), AST anti-reward-hacking checks, and multi-shape/multi-seed correctness verification.

For Python, annotate function parameters and return values using modern native syntax (e.g., `list[T]`, `X | None`), and avoid unnecessary `Any`.

Use code comments and docstrings sparingly and keep them minimal; in particular, avoid any historical context or decisions made while developing the change, which belong in the commit message or PR description.

Order definitions so the file reads top-down: primitives and direct implementations first, then compositions that depend on them. Avoid making the reader jump forward to understand the definition they are reading.

### Workflow

- **Before editing**, for anything beyond a trivial change, state the root cause or need, the existing mechanism you will extend, and any core files affected. If core files must change, first look for a design where they don't; when working interactively, agree on substantial core changes with the user before making them.
- **Before finishing**, reread the full diff and remove anything not needed. Every line added to a core file must be justified.

## Commands

Use `uv` and tools under `.venv/bin/` (e.g., `.venv/bin/python`, `.venv/bin/pre-commit`); never system `python3`, bare `pip`, or global tool binaries. Run `.venv/bin/pre-commit run` before committing. Environment setup, project runtime rules, tests, linting, docstring format, and commit conventions are in the agent workflow guide (`docs/agent-workflow.md`).

For Python, pre-commit runs `ruff-check` before `ruff-format`. Both use `ruff.toml`.

For Shell scripts, pre-commit runs `shellcheck`.
