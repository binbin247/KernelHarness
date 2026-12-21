# KernelHarness

English | [简体中文](README_zh.md)

**KernelHarness** is an LLM-driven framework for automatic pure-Triton GPU kernel synthesis and closed-loop performance optimization. Given either a PyTorch reference implementation or an under-optimized initial kernel, KernelHarness automatically generates or validates Triton code and iteratively optimizes it using NVIDIA Nsight Compute (`ncu`) profiling and Roofline feedback to produce a high-performance Triton kernel. The resulting kernel can be seamlessly integrated into serving and inference frameworks (e.g., PyTorch, vLLM, SGLang, TEI) via custom op/plugin registration (such as `torch.library` or vLLM plugins) or Triton AOT compilation.

![KernelHarness Architecture](images/abstract/KernelHarness-Profiling-Whiteboard-en.png)

## KernelBench Results

Evaluated across all **200 tasks** of **KernelBench Level 1 & Level 2** on an **NVIDIA L40S (`sm_89`)** with `deepseek/deepseek-v4.1-flash` (`atol=1e-2`, `rtol=1e-2`, 3-seed correctness checks, AST anti-cheat validation, `3× L2` cache-flushed CUDA Event median latency over `warmup=10` / `repeat=50`, `max_repairs=5`, `max_rounds=5`, `patience=3`):

| Split | Tasks | `fast_0` (Correct) | `fast_1` vs Eager | `fast_1` vs `torch.compile` | `fast_2` vs `torch.compile` | Geomean vs Eager | Geomean vs `torch.compile` | Median vs `torch.compile` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Level 1** (single-op) | 100 | **100.0%** (100/100) | 89.0% | 75.0% | 45.0% | **2.12×** | **1.96×** | 1.66× |
| **Level 2** (fused multi-op) | 100 | **100.0%** (100/100) | 99.0% | 99.0% | 95.0% | **8.55×** | **5.96×** | 4.55× |
| **Overall (L1 + L2)** | **200** | **100.0%** (200/200) | **94.0%** | **87.0%** | **70.0%** | **4.26×** | **3.42×** | **3.18×** |

### Impact of Phase 2 NCU-Guided Optimization

Comparing the initial correct Triton kernel from Phase 1 against the final kernel after Phase 2 Roofline profiling and iterative rewrites:

| Stage | `fast_1` vs Eager | `fast_1` vs `torch.compile` | Geomean vs Eager | Geomean vs `torch.compile` |
| --- | ---: | ---: | ---: | ---: |
| Phase 1 (Synthesis & Repair) | 86.5% (173/200) | 78.0% (156/200) | 2.79× | 2.24× |
| **+ Phase 2 (NCU Roofline Loop)** | **94.0% (188/200)** | **87.0% (174/200)** | **4.26×** | **3.42×** |

- **High synthesis reliability**: 171/200 (**85.5%**) tasks pass AST and multi-seed numerical validation on the first try (1.17 attempts on average; **200/200** pass within 5 repair rounds).
- **Consistent profiling-driven gains**: Phase 2 further accelerates **145/200 (72.5%)** tasks beyond the initial Triton kernel, delivering an additional **1.53×** geomean speedup (**1.24×** on Level 1, **1.87×** on Level 2), with 17 single-kernel tasks stopping early at the Roofline ceiling.
- **Largest wins on fusion workloads**: On Level 2 multi-op chains, kernel fusion eliminates intermediate HBM round-trips, reaching **99.0%** `fast_1` and **5.96×** geomean speedup (**4.55×** median) over `torch.compile`.

> `fast_0`: fraction of tasks passing AST and numerical correctness checks. `fast_1` / `fast_2`: fraction of correct tasks achieving `> 1.0×` / `> 2.0×` speedup over the baseline.

## How It Works

- **Stage 0 — Input & Baseline**: Loads the task logic (`shape`, `dtype`) and GPU architecture profile, and benchmarks PyTorch Eager and `torch.compile` in isolated GPU subprocesses with dynamic `3× L2` cache flushing and CUDA Events. Passing `--init-kernel` skips Stage 1, verifying and timing the provided kernel directly as the optimization starting point.
- **Stage 1 — Synthesis & Repair (`synthesizer.py`)**: Prompts the LLM to generate a pure-Triton `ModelNew(nn.Module)`, enforces AST anti-cheat and multi-seed numerical checks, and runs error-feedback repair on failure.
- **Stage 2 — Iterative Optimization via Profiling Feedback (`optimizer.py`)**: Profiles the current best kernel with NVTX-scoped Nsight Compute (`ncu`) across 18 hardware metrics and dominant-kernel SOL Roofline classification, diagnoses bottlenecks, generates an optimized rewrite, and evaluates it—accepting strictly faster candidates (`>= 1%` speedup by default) and re-profiling the new best, or rejecting and logging Reflexion lessons until patience or the Roofline ceiling is reached.

Each run archives `best_kernel.py`, `trace.json`, `run.log`, and per-round profiling artifacts under `runs/<task>_<timestamp>/`.

<p align="center">
  <img src="images/detail/KH_detail_en.png" alt="KernelHarness Detailed Workflow" width="680" />
</p>

## Setup

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pre-commit install
```

Create a `.env` file in the repository root (gitignored):

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-gateway/v1
OPENAI_MODEL=deepseek/deepseek-v4.1-flash
```

## Quick Start

### Single Task

```bash
# Full end-to-end run (Baseline -> Phase 1 -> Phase 2)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py

# Phase 1 only (skip Phase 2 optimization)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --max-rounds 0

# Optimize an existing Triton kernel directly (skip Phase 1)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --init-kernel path/to/best_kernel.py

# Dry run without saving artifacts
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --no-save
```

### KernelBench Batch Evaluation

```bash
# Preview selected tasks without running
.venv/bin/python scripts/run_kernelbench.py --level 1 --ids 1-10 --dry-run

# Run all Level 1 & Level 2 tasks across multiple GPUs (resumable via trace.json)
.venv/bin/python scripts/run_kernelbench.py \
  --level all --gpus 0,1 --out runs/kernelbench
```

### Standalone Utility CLIs

```bash
# Standalone NCU profiling
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.profiling.profiler \
  --task tasks/add_rmsnorm.py --kernel path/to/best_kernel.py --csv-path runs/ncu/profile.csv

# Standalone baseline or candidate evaluation
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.evaluation.evaluator \
  --task tasks/add_rmsnorm.py
```

## Project Structure

```text
KernelHarness/
├── KernelHarness/
│   ├── agent.py          # End-to-end orchestrator (Baseline -> Phase 1 -> Phase 2 -> trace.json)
│   ├── cli.py            # Unified CLI with live run.log capture & Rich summary table
│   ├── gpu_specs.py      # Dynamic CUDA device probing + architecture playbooks (sm_89/sm_90/...)
│   ├── llm.py            # Streaming OpenAI-compatible LLM client with token accounting & retries
│   ├── synthesizer.py    # Phase 1: PyTorch -> Triton synthesis & repair loop
│   ├── optimizer.py      # Phase 2: NCU-guided Roofline optimization loop
│   ├── evaluation/       # AST anti-cheat checker + isolated GPU correctness & L2-flushed benchmarker
│   ├── profiling/        # NVTX-scoped NCU profiler + 18-metric schema + Roofline analysis
│   └── prompts/          # Jinja2 prompt templates (6 .j2 files) + structured output parsers
├── scripts/              # KernelBench multi-GPU batch evaluation runner (run_kernelbench.py)
├── tasks/                # Standalone operator tasks (add_rmsnorm, matmul_gemm, gemm_epilogue, Qwen3 QK-RMSNorm+RoPE)
├── docs/                 # Workflow and design documentation
└── tests/                # Offline unit tests + opt-in `@pytest.mark.gpu` smoke tests
```

## Testing & Linting

```bash
# Offline unit tests (~0.5s, skips `@pytest.mark.gpu` by default)
.venv/bin/pytest -v

# Opt-in live GPU / NCU smoke tests
CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m gpu -v -s

# Pre-commit checks (ruff check + ruff format + shellcheck)
.venv/bin/pre-commit run
```
