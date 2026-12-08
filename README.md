# nano-KernelAgent

A clean, readable, pure-Triton prototype distilling the core workflow of `meta-pytorch/KernelAgent`:

1. **Baseline**: Measure PyTorch Eager and `torch.compile` latency with dynamic L2 cache flushing (`3× L2`).
2. **Phase 1 (`synthesizer.py`)**: Synthesize a pure-Triton `ModelNew(nn.Module)` from a KernelBench-format PyTorch task, with AST anti-cheat checks, multi-seed correctness verification, and iterative error-driven repair.
3. **Phase 2 (`optimizer.py`)**: Profile with Nsight Compute (`ncu`) via NVTX range scoping, diagnose bottlenecks across 18 hardware metrics + SOL Roofline, propose targeted optimizations, accept strictly faster kernels, and accumulate Reflexions on rollbacks.

## Project Structure

```text
nano_kernel_agent/
├── gpu_specs.py        # Dynamic CUDA device probing + architecture Playbooks (sm_89/sm_90/...)
├── llm.py              # Streaming OpenAI-compatible LLM client with token accounting & retries
├── prompts/            # Jinja2 prompt templates (6 .j2 files) + structured output parsers
├── evaluation/         # AST anti-cheat checker + isolated GPU correctness & L2-flushed benchmarker
├── profiling/          # NVTX-scoped NCU profiler + 18-metric MetricSpec schema + Roofline analysis
├── synthesizer.py      # Phase 1: PyTorch -> Triton synthesis & repair (standalone CLI)
├── optimizer.py        # Phase 2: NCU-guided Roofline optimization loop (standalone CLI)
├── agent.py            # End-to-end orchestrator (Baseline -> Phase 1 -> Phase 2 -> trace.json)
├── cli.py              # Unified CLI with live phase logging & Rich summary table
└── __main__.py         # Enables `python -m nano_kernel_agent`
tasks/                  # KernelBench-compatible BF16 tasks (add_rmsnorm, matmul_gemm, gemm_epilogue)
tests/                  # Offline unit tests + opt-in `@pytest.mark.gpu` smoke tests
```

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

```bash
# Full end-to-end run (Baseline -> Phase 1 -> Phase 2, auto-archived to runs/<task>_<timestamp>/):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent   --task tasks/add_rmsnorm.py

# Optimize an existing Triton kernel directly (skips Phase 1):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent   --task tasks/add_rmsnorm.py   --init-kernel runs/synthesized/add_rmsnorm_xxx/best.py

# Dry run without writing any files (no trace.json, kernels, or NCU CSVs):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent   --task tasks/add_rmsnorm.py --no-save
```

### Standalone Module CLIs

```bash
# Phase 1 only (synthesize & verify; pass `--out` to archive into runs/synthesized/<task>_<ts>/):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent.synthesizer   --task tasks/add_rmsnorm.py --out

# Phase 2 only (optimize an existing verified Triton kernel):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent.optimizer   --task tasks/add_rmsnorm.py --kernel path/to/best.py --out

# Standalone NCU profiling (saves CSV to runs/ncu/<task>_round_NNN.csv):
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent.profiling.profiler   --task tasks/add_rmsnorm.py --kernel path/to/best.py

# Standalone baseline or candidate evaluation:
CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m nano_kernel_agent.evaluation.evaluator   --task tasks/add_rmsnorm.py
```

## Testing & Linting

```bash
# Offline unit tests (~0.5s, skips `@pytest.mark.gpu` by default):
.venv/bin/pytest -v

# Opt-in live GPU / NCU smoke tests:
CUDA_VISIBLE_DEVICES=7 .venv/bin/pytest -m gpu -v -s

# Pre-commit checks (ruff check + ruff format):
.venv/bin/pre-commit run
```
