# KernelHarness × vLLM

English | [简体中文](README_zh.md)

**KernelHarness × vLLM** (`KernelHarness.vllm_loop`) is a non-invasive, end-to-end automated optimization loop for **vLLM** built on **KernelHarness**. Given a vLLM deployment script, it automatically profiles and selects real runtime hotspots, synthesizes and optimizes pure-Triton kernels with KernelHarness, and packages winners into a standalone vLLM plugin validated for full-model accuracy and E2E latency. Accepted optimizations deploy directly with zero edits to vLLM source code, while regressions are rolled back automatically.

## Qwen3.8-27B-FP8 Validation Results

Evaluated on an **NVIDIA L40S (`sm_89`, 96 MiB L2)** with **vLLM `0.34.0`** (`torch 2.14.0+cu130`, `triton 3.8.0`) serving **`Qwen3.8-27B-FP8`** (`Qwen3_5ForConditionalGeneration`, 64-layer hybrid architecture: 48 Gated DeltaNet + 16 Full Attention, blockwise FP8 `128×128`, `CUDA Graph ON`, `enable_prefix_caching=False`).

Dual-track discovery (`nsys --cuda-graph-trace=node`) captured **154,213 CUDA kernel launches** totaling **11,802.07 ms** of GPU time: Marlin FP8 GEMM (`93.6%`) and FlashAttention (`1.6%`) are automatically filtered out, leaving **4.8% (568.71 ms)** of pure-Triton optimizable headroom across `triton` (`2.6%`), `vllm_cuda` (`1.3%`), `other` (`0.8%`), and `torch_op` (`0.2%`).

### Operator Optimization vs. vLLM Production Baseline (Gate 1)

Extracted multi-shape tasks evaluated with live `CUDAGraph` capture/replay and NVTX-scoped NCU Roofline profiling inside `targets/vllm/.venv`:

| Candidate | Strategy | vLLM Baseline (Weighted) | KernelHarness Triton | Speedup vs vLLM | Per-Shape & NCU Highlights |
| --- | --- | ---: | ---: | ---: | --- |
| `silu_and_mul_triton_oot` (`SiluAndMul`) | Single-op OOT | 0.1046 ms (CUDA C++) | **0.0994 ms** | **1.05× (+5.0%)** | Decode `T=4`: `0.0072 -> 0.0061 ms` (**+14.3%**); Prefill `T=1024`: `0.1751 -> 0.1669 ms` (**+4.7%**); NCU **93.8% Memory SOL** (`at_roofline` early stop) |
| `chunk_gdn_fuse_wu_h_o` (`ChunkGatedDeltaRule`) | Fusion + Warm-start | 0.4209 ms (FLA Triton) | **0.1202 ms** | **3.50× (+71.4%)** | Warm-start `0.1702 ms` → NCU + Reflexion retiles `BT=32` / `BV=32` to cut 255-reg occupancy cliff (**+29.4%** further gain in Phase 2) |

### Non-Invasive Plugin Full-Model E2E Validation (Gate 2)

Injecting the auto-generated `silu_and_mul_triton_oot` plugin (`VLLM_PLUGINS=kernelharness_vllm_opt`, zero vLLM source edits, isolated `VLLM_CACHE_ROOT`, CUDA Graph ON) into 64-layer `Qwen3.8-27B-FP8`:

| Stage / Metric | Baseline (vLLM) | + KernelHarness Plugin | Delta / Status |
| --- | ---: | ---: | ---: |
| **Prefill** (4 prompts, 8,012 tokens) | 3,112.84 ms (2,573.9 tok/s) | 3,125.52 ms (2,563.4 tok/s) | -0.41% |
| **Decode B=1** (96 tokens) | 3,847.77 ms (24.95 tok/s) | **3,836.72 ms** (25.02 tok/s) | **+0.29%** |
| **Decode B=4** (384 tokens) | 4,225.06 ms (90.89 tok/s) | **4,211.69 ms** (91.17 tok/s) | **+0.32%** |
| **Overall E2E** | 11,185.67 ms | **11,173.92 ms** | **+0.11%** (within 0.99% op share) |
| **Accuracy & Runtime Gate** | — | `484/484` greedy (100.0%), top-5 logprobs diff `0.0000` (620 entries) | **ACCEPTED** (`plugin_loaded`, CUDA Graph ON) |

## How It Works

- **Stage 0 — Input & Baseline (`e2e.py`)**: Loads the offline `vllm.LLM` target script, fixed Prefill/Decode workload, and GPU profile, measuring isolated E2E baseline latency and reference outputs (CUDA Graph ON).
- **Stage 1 — Dual-Track Discovery & Hotspot Filtering (`profiler.py`, `selector.py`)**: Expands CUDA Graphs with `nsys` for real GPU timings and kernel chains while a temporary plugin captures FX graphs, the `CustomOp` inventory, and runtime shapes; filters out GEMM, Attention, and NCCL to rank Top-K candidates and pick an OOT replace or FX fusion strategy.
- **Stage 2 — Per-Kernel Optimization, Plugin Injection & E2E Loop (`extractor.py`, `plugin_builder.py`, `loop.py`)**: For each candidate, extracts a verified multi-shape standalone task against vLLM's live baseline and runs KernelHarness Triton synthesis + NCU optimization (**Gate 1**: all-shape & `CUDAGraph` pass and faster than vLLM), then packages winners into a non-invasive vLLM plugin for full-model **Gate 2** accuracy and E2E latency validation—merging and stacking on pass, or atomically rolling back on failure.

Each run archives `plugin/`, `discovery/`, `kernel_runs/`, and `vllm_trace.json` under `runs/vllm_<target>_<timestamp>/`.

<p align="center">
  <img src="images/detail/KHxvllm_detail_en.png" alt="KernelHarness × vLLM Detailed Workflow" width="680" />
</p>

## Setup

Install the host `KernelHarness` environment:

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pre-commit install
```

Install the isolated target vLLM environment (e.g., `targets/vllm/.venv`) and place model weights under `targets/vllm/models/`:

```bash
uv venv --python 3.12 targets/vllm/.venv
UV_LINK_MODE=copy uv pip install --python targets/vllm/.venv/bin/python -r targets/vllm/requirements.txt
```

> Ensure NVIDIA Nsight Systems (`nsys`) and Nsight Compute (`ncu`) are available on `PATH` for discovery and single-kernel Roofline profiling.

Create a `.env` file in the repository root (gitignored):

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-gateway/v1
OPENAI_MODEL=deepseek/deepseek-v4.1-flash
```

## Quick Start

### Automated vLLM Optimization Loop

```bash
# Full closed-loop run (Baseline -> Dual-Track Discovery -> Select -> Extract -> KernelHarness -> Plugin -> Gate 2 E2E)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py \
  --top-k 5 --max-opt-rounds 5 --reasoning-effort medium

# Discovery & hotspot ranking only (skip per-kernel optimization and E2E injection)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py --discover-only

# Resume an existing run directory (reuses cached E2E baseline and discovery report)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py \
  --resume runs/vllm_qwen3_8_27b_fp8_<timestamp>
```

Deploy the generated non-invasive plugin directly to `vllm serve` (unset the environment variables to roll back instantly):

```bash
PYTHONPATH=runs/vllm_qwen3_8_27b_fp8_<timestamp>/plugin \
VLLM_PLUGINS=kernelharness_vllm_opt \
  bash targets/vllm/serve/server.sh
```

### Standalone Utility CLIs

```bash
# Standalone dual-track vLLM hotspot discovery (nsys + FX/inventory/shapes)
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop.profiler \
  --target targets/vllm/offline_target.py --out runs/discovery

# Core single-kernel KernelHarness synthesis & NCU optimization
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py

# Standalone NCU profiling or kernel evaluation
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.profiling.profiler \
  --task tasks/add_rmsnorm.py --kernel path/to/best_kernel.py --csv-path runs/ncu/profile.csv
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.evaluation.evaluator \
  --task tasks/add_rmsnorm.py
```

## Project Structure

```text
KernelHarness-vllm-auto/
├── KernelHarness/
│   ├── vllm_loop/              # Non-invasive vLLM automated optimization loop
│   │   ├── cli.py              # Unified CLI (python -m KernelHarness.vllm_loop) with Rich summary & --resume
│   │   ├── loop.py             # Outer closed-loop orchestrator & cumulative plugin stacking (vllm_trace.json)
│   │   ├── profiler.py         # Dual-track discovery (nsys SQLite parser + temporary FX/inventory/shape plugin)
│   │   ├── selector.py         # GEMM/Attention/NCCL filtering + LLM Top-K candidate & injection strategy planning
│   │   ├── extractor.py        # Source-slicing multi-shape task extractor, parity pre-check & Triton warm-start
│   │   ├── plugin_builder.py   # vllm.general_plugins workspace builder (OOT / FX passes, dry-run & rollback)
│   │   ├── e2e.py              # Offline vllm.LLM E2E runner & Gate 2 accuracy/latency verification
│   │   └── _target_worker.py   # Isolated subprocess worker executed inside the target vLLM venv
│   ├── agent.py                # Core single-kernel orchestrator (Baseline -> Phase 1 -> Phase 2 -> trace.json)
│   ├── cli.py                  # Core single-kernel CLI (python -m KernelHarness)
│   ├── gpu_specs.py            # Dynamic CUDA device probing + architecture playbooks (sm_89/sm_90/...)
│   ├── llm.py                  # Streaming OpenAI-compatible LLM client with token accounting & retries
│   ├── synthesizer.py          # Phase 1: PyTorch -> Triton synthesis & repair loop
│   ├── optimizer.py            # Phase 2: NCU-guided Roofline optimization loop
│   ├── evaluation/             # AST anti-cheat + cross-venv, multi-shape & CUDA Graph evaluator/benchmarker
│   ├── profiling/              # NVTX-scoped NCU profiler (with cross-venv support) + 18-metric Roofline analysis
│   └── prompts/                # Jinja2 prompt templates (6 .j2 files) + structured output parsers
├── targets/
│   └── vllm/                   # Example vLLM target (offline_target.py, serve/server.sh, requirements.txt)
├── tasks/                      # Standalone operator tasks (add_rmsnorm, matmul_gemm, gemm_epilogue, Qwen3 QK-RMSNorm+RoPE)
├── scripts/                    # KernelBench multi-GPU batch evaluation runner (run_kernelbench.py)
├── docs/                       # vLLM auto-opt implementation plan, architecture & workflow documentation
└── tests/                      # 70 offline unit tests (incl. test_vllm_discovery.py, test_vllm_loop.py) + `@pytest.mark.gpu`
```

## Testing & Linting

```bash
# Offline unit tests (~1s, skips `@pytest.mark.gpu` by default)
.venv/bin/pytest -v

# Opt-in live GPU / NCU smoke tests
CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m gpu -v -s

# Pre-commit checks (ruff check + ruff format + shellcheck)
.venv/bin/pre-commit run
```
