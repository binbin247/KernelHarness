# KernelHarness × vLLM

[English](README.md) | 简体中文

**KernelHarness × vLLM**（`KernelHarness.vllm_loop`）是基于 **KernelHarness** 构建的 **vLLM** 非侵入式端到端算子优化闭环。给定一个 vLLM 部署脚本，它能够自动发现真实推理热点，调用 KernelHarness 合成并迭代优化纯 Triton 内核，再打包为独立的 vLLM 插件进行整模型精度与端到端延迟验收。优化结果零修改 vLLM 源码即可直接部署，未达标时自动回滚。

## Qwen3.8-27B-FP8 实测结果

在 **NVIDIA L40S（`sm_89`，96 MiB L2）** 上基于 **vLLM `0.34.0`**（`torch 2.14.0+cu130`、`triton 3.8.0`）对 **`Qwen3.8-27B-FP8`**（`Qwen3_5ForConditionalGeneration`，64 层混合架构：48 层 Gated DeltaNet + 16 层 Full Attention + 块级 FP8 `128×128` 量化，`CUDA Graph ON`、`enable_prefix_caching=False`）进行了端到端验证。

双轨热点发现（`nsys --cuda-graph-trace=node`）共捕获 **154,213 次 CUDA kernel 启动**、总计 **11,802.07 ms** GPU 计算时间：其中 Marlin FP8 GEMM（`93.6%`）与 FlashAttention（`1.6%`）自动过滤，剩余 **4.8%（568.71 ms）** 为纯 Triton 可优化空间（`triton` `2.6%`、`vllm_cuda` `1.3%`、`other` `0.8%`、`torch_op` `0.2%`）。

### 单算子与融合算子优化结果（Gate 1 vs vLLM 现网基线）

在 `targets/vllm/.venv` 内对自动抽取的多 Shape 任务执行真实 `CUDAGraph` 捕获/回放校验与 NVTX 限定范围 NCU Roofline 调优：

| 候选算子 | 优化策略 | vLLM 现网基线（加权） | KernelHarness 最优 Triton | 相对 vLLM 加速比 | 分 Shape 表现与 NCU 诊断 |
| --- | --- | ---: | ---: | ---: | --- |
| `silu_and_mul_triton_oot`（`SiluAndMul`） | 单算子 OOT 替换 | 0.1046 ms（CUDA C++） | **0.0994 ms** | **1.05× (+5.0%)** | Decode `T=4`：`0.0072 -> 0.0061 ms`（**+14.3%**）；Prefill `T=1024`：`0.1751 -> 0.1669 ms`（**+4.7%**）；NCU **93.8% Memory SOL**，自动 `at_roofline` 早停 |
| `chunk_gdn_fuse_wu_h_o`（`ChunkGatedDeltaRule`） | 相邻融合 + Warm-start | 0.4209 ms（FLA Triton） | **0.1202 ms** | **3.50× (+71.4%)** | Warm-start 初版 `0.1702 ms` → NCU + Reflexion 重切 `BT=32` / `BV=32` 缓解 255 寄存器占满率断崖，Phase 2 再提速 **+29.4%** |

### 非侵入式插件整模型 E2E 验收（Gate 2）

将自动生成的 `silu_and_mul_triton_oot` 插件（`VLLM_PLUGINS=kernelharness_vllm_opt`，零改动 vLLM 源码，独立 `VLLM_CACHE_ROOT`，全开 CUDA Graph）注入 64 层 `Qwen3.8-27B-FP8`：

| 阶段 / 验收指标 | vLLM 原始基线 | + KernelHarness 插件 | 变化 / 状态 |
| --- | ---: | ---: | ---: |
| **Prefill**（4 条 prompt，8,012 tokens） | 3,112.84 ms（2,573.9 tok/s） | 3,125.52 ms（2,563.4 tok/s） | -0.41% |
| **Decode B=1**（96 tokens） | 3,847.77 ms（24.95 tok/s） | **3,836.72 ms**（25.02 tok/s） | **+0.29%** |
| **Decode B=4**（384 tokens） | 4,225.06 ms（90.89 tok/s） | **4,211.69 ms**（91.17 tok/s） | **+0.32%** |
| **综合 E2E 延迟** | 11,185.67 ms | **11,173.92 ms** | **+0.11%**（单算子占比仅 0.99%） |
| **精度与运行时门禁** | — | Greedy `484/484`（100.0%），Top-5 logprobs 误差 `0.0000`（620 项） | **ACCEPTED**（插件生效，CUDA Graph ON） |

## 工作流程

- **阶段 0 — 输入与基线（`e2e.py`）**：加载离线 `vllm.LLM` 目标脚本、固定 Prefill/Decode 负载与 GPU 画像，在隔离进程中测得原始 E2E 延迟与参考输出真值（CUDA Graph ON）。
- **阶段 1 — 双轨发现与热点筛选（`profiler.py`、`selector.py`）**：通过 `nsys` 展开 CUDA Graph 抓取真实耗时与融合链，辅以临时插件采集 FX 图、算子清单与运行时 shapes；自动过滤 GEMM、Attention 与 NCCL 后，排序选出 Top-K 候选并规划 OOT 替换或 FX 融合策略。
- **阶段 2 — 逐算子优化、插件注入与 E2E 闭环（`extractor.py`、`plugin_builder.py`、`loop.py`）**：逐个抽取带 vLLM 现网基线的多 Shape 独立任务并完成预检，复用 KernelHarness 核心闭环进行 Triton 合成与 NCU 反馈优化（过 Gate 1：全 Shape 与 CUDA Graph 通过且跑赢 vLLM）；随后打包为非侵入式 vLLM 插件并在整模型下做 Gate 2 精度与延迟验收——通过则永久合入插件并刷新叠加基线，未通过则原子回滚。

每次运行会在 `runs/vllm_<target>_<timestamp>/` 下归档 `plugin/`、`discovery/`、`kernel_runs/` 与 `vllm_trace.json`。

<p align="center">
  <img src="images/detail/KHxvllm_detail_zh.png" alt="KernelHarness × vLLM 详细工作流程" width="680" />
</p>

## 环境安装

安装宿主 `KernelHarness` 环境：

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pre-commit install
```

安装隔离的目标 vLLM 环境（以 `targets/vllm/.venv` 为例），并将模型权重放置或软链至 `targets/vllm/models/`：

```bash
uv venv --python 3.12 targets/vllm/.venv
UV_LINK_MODE=copy uv pip install --python targets/vllm/.venv/bin/python -r targets/vllm/requirements.txt
```

> 热点发现与单算子 Roofline 剖析需确保 NVIDIA Nsight Systems（`nsys`）与 Nsight Compute（`ncu`）位于 `PATH` 中。

在仓库根目录创建 `.env` 文件（已加入 `.gitignore`）：

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-gateway/v1
OPENAI_MODEL=deepseek/deepseek-v4.1-flash
```

## 快速开始

### vLLM 全自动优化闭环

```bash
# 完整端到端闭环（E2E 基线 -> 双轨发现 -> 热点筛选 -> 任务提取 -> KernelHarness 优化 -> 插件注入 -> Gate 2 验收）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py \
  --top-k 5 --max-opt-rounds 5 --reasoning-effort medium

# 仅执行热点发现与候选排序（跳过单算子优化与插件注入）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py --discover-only

# 断点续跑已有实验目录（自动复用已缓存的 E2E 基线与 Discovery 报告）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop \
  --target targets/vllm/offline_target.py \
  --resume runs/vllm_qwen3_8_27b_fp8_<timestamp>
```

将产出的非侵入式插件直接挂载到 `vllm serve`（取消环境变量即可立刻回滚）：

```bash
PYTHONPATH=runs/vllm_qwen3_8_27b_fp8_<timestamp>/plugin \
VLLM_PLUGINS=kernelharness_vllm_opt \
  bash targets/vllm/serve/server.sh
```

### 独立工具命令

```bash
# 单独运行 vLLM 双轨热点发现（nsys + FX/算子清单/shapes）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.vllm_loop.profiler \
  --target targets/vllm/offline_target.py --out runs/discovery

# 直接运行核心单算子 KernelHarness 合成与 NCU 优化
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py

# 单独执行 NCU Profiling 或算子评测
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.profiling.profiler \
  --task tasks/add_rmsnorm.py --kernel path/to/best_kernel.py --csv-path runs/ncu/profile.csv
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.evaluation.evaluator \
  --task tasks/add_rmsnorm.py
```

## 项目结构

```text
KernelHarness-vllm-auto/
├── KernelHarness/
│   ├── vllm_loop/              # 非侵入式 vLLM 全自动优化闭环子包
│   │   ├── cli.py              # 统一命令行入口（python -m KernelHarness.vllm_loop），支持 Rich 摘要与 --resume
│   │   ├── loop.py             # 外层闭环主控与累进插件叠加状态机（输出 vllm_trace.json）
│   │   ├── profiler.py         # 双轨热点发现（nsys SQLite 解析 + 临时 FX/算子清单/shapes 插件）
│   │   ├── selector.py         # GEMM/Attention/NCCL 过滤 + LLM Top-K 候选与注入策略规划
│   │   ├── extractor.py        # AST 源码切片多 Shape 任务抽取、等价性预检与 Triton Warm-start
│   │   ├── plugin_builder.py   # vllm.general_plugins 插件工作区构建（OOT / FX Pass、干跑校验与原子回滚）
│   │   ├── e2e.py              # 离线 vllm.LLM E2E 运行器与 Gate 2 精度/延迟门禁校验
│   │   └── _target_worker.py   # 运行于目标 vLLM 虚拟环境中的隔离工作子进程
│   ├── agent.py                # 核心单算子主控流程（Baseline -> Phase 1 -> Phase 2 -> trace.json）
│   ├── cli.py                  # 核心单算子命令行入口（python -m KernelHarness）
│   ├── gpu_specs.py            # 动态 CUDA 硬件探测与架构优化 Playbook（sm_89/sm_90/...）
│   ├── llm.py                  # 流式 OpenAI 兼容 LLM 客户端，含 token 统计与重试
│   ├── synthesizer.py          # Phase 1：PyTorch -> Triton 合成与报错修复循环
│   ├── optimizer.py            # Phase 2：NCU 引导的 Roofline 性能优化循环
│   ├── evaluation/             # AST 防作弊 + 跨虚拟环境、多 Shape 与 CUDA Graph 校验/测速
│   ├── profiling/              # NVTX 限定范围的 NCU 采样（支持跨虚拟环境）+ 18 项指标 Roofline 分析
│   └── prompts/                # Jinja2 提示词模板（6 个 .j2 文件）与结构化输出解析
├── targets/
│   └── vllm/                   # 示例 vLLM 靶子配置（offline_target.py、serve/server.sh、requirements.txt）
├── tasks/                      # 独立算子任务（add_rmsnorm、matmul_gemm、gemm_epilogue、Qwen3 QK-RMSNorm+RoPE）
├── scripts/                    # KernelBench 多卡批量评测脚本（run_kernelbench.py）
├── docs/                       # vLLM 自动优化实施计划、架构设计与工作流文档
└── tests/                      # 70 项离线单元测试（含 test_vllm_discovery.py、test_vllm_loop.py）+ `@pytest.mark.gpu`
```

## 测试与代码规范

```bash
# 离线单元测试（约 1s，默认跳过 `@pytest.mark.gpu`）
.venv/bin/pytest -v

# 运行 GPU / NCU 冒烟测试
CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m gpu -v -s

# Pre-commit 检查（ruff check + ruff format + shellcheck）
.venv/bin/pre-commit run
```
