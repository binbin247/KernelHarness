# Agent Instructions for KernelHarness

## Core Invariants

- Preserve numerical correctness before optimizing performance.
- Never weaken AST validation, correctness checks, or numerical
  tolerances to improve benchmark results.
- Keep GPU execution isolated in subprocesses.
- Preserve process-group cleanup on timeout.
- Keep Triton and TorchInductor caches isolated across evaluations.
- Flush L2 cache before each timed measurement.
- Keep warmup and cache flushing outside timed regions.
- Use CUDA Events and median latency for benchmarking.
- Accept candidates only when they pass correctness checks and
  exceed the configured performance improvement threshold.
- Apply Roofline early stopping only to single-kernel profiles.
- Keep device-specific knowledge centralized in gpu_specs.py.

## Shared GPU Server

On `L40s-GPU`, use only GPUs 6 and 7.

- For single-GPU runs, set `CUDA_VISIBLE_DEVICES=7`.
- For dual-GPU runs, set `CUDA_VISIBLE_DEVICES=6,7`.
- In `scripts/run_kernelbench.py`, `--gpus` overrides `CUDA_VISIBLE_DEVICES`.
  Use `--gpus 7` for one GPU or `--gpus 6,7` for two.

## Architecture

Core modules live under `KernelHarness/`.

- `gpu_specs.py` detects GPU capabilities and provides architecture-specific guidance.
- `llm.py` and `prompts/` handle model requests, prompt rendering, and response parsing.
- `evaluation/` checks candidate code and numerical correctness, then benchmarks kernels.
- `profiling/` collects Nsight Compute metrics and performs Roofline analysis.
- `synthesizer.py` generates and repairs the initial Triton kernel from a PyTorch task.
- `optimizer.py` uses profiling results to guide iterative kernel optimization.
- `agent.py` orchestrates the pipeline, and `cli.py` exposes it via `python -m KernelHarness`.

## Design Principles

This is your project and your codebase: keep it clean, transparent, and minimal. `KernelHarness` is a compact prototype distilling the core ideas of `meta-pytorch/KernelAgent` into a small, readable pure-Triton codebase. When making any change, consider how maintainability and readability would be affected if many similar changes were made over time.

### New Features and Functionality

Avoid "bolting on" new functionality to the existing structure; think deeply about how it can be incorporated in the cleanest and least invasive way. For example, would it make sense to generalize something existing that is similar or analogous? Look for unification opportunities. Use abstractions sparingly, where they provide a significant benefit.

Treat core parts and paths of the code much more carefully than others. Changes for uncommon or non-default functionality must introduce no, or extremely minimal, code in core files; encapsulate the corresponding logic separately.

### Bug Fixes

When diagnosing and fixing bugs, it is crucial to deeply understand the underlying reason for the problem and address it, rather than just fixing the symptoms. This could be a flaw or oversight in the design. Often the best place for the fix is a different component or layer than the one in which the bug materializes.

Once the root cause is properly understood, consider whether it is a specific case of something more general that should be fixed, and check for similar or analogous occurrences of the same problem elsewhere in the codebase.

### All Changes

For features, fixes, and optimizations alike, make changes as minimal and simple as possible. This applies both to the design and approach, which should be as elegant as possible, and to the actual lines of code and syntax. Choose syntax that minimizes the number of lines of code without hurting readability, taking the formatter rules and the 88-character line limit for Python into account. Minimal means the simplest resulting codebase, not the smallest diff: a small refactor that removes a special case beats a shorter patch that adds one.

Do not hardcode GPU-specific specs (such as L40S GDDR6 bandwidth, L2 size, or SM count) inside agent logic or benchmarks; always read them dynamically from device properties and architecture profiles.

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
