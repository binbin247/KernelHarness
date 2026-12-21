# KernelHarness

[English](README.md) | 简体中文

**KernelHarness** 是一个由 LLM 驱动的纯 Triton GPU 算子自动合成与闭环优化框架。输入可以是 PyTorch 参考逻辑或者欠优化的初始算子实现，KernelHarness 能够自动生成或校验已有 Triton 内核，并结合 NVIDIA Nsight Compute（`ncu`）硬件采样与 Roofline 瓶颈诊断进行多轮迭代优化，最终输出高性能 Triton 算子。优化后的算子可通过自定义算子/插件注册（如 `torch.library`、vLLM Plugin）或 Triton AOT 编译无缝注入 PyTorch、vLLM、SGLang、TEI 等主流推理框架。

![KernelHarness 整体架构](images/abstract/KernelHarness-Profiling-Whiteboard-zh.png)

## KernelBench 评测结果

在 **NVIDIA L40S（`sm_89`）** 上使用 `deepseek/deepseek-v4.1-flash` 对 **KernelBench Level 1 & Level 2 全部 200 个任务**进行了端到端评测（KernelBench 默认容差 `atol=1e-2`、`rtol=1e-2`，3 组随机种子数值校验，AST 防作弊检查，`3× L2` 缓存冲刷下的 CUDA Event 中位数计时，`warmup=10`、`repeat=50`，`max_repairs=5`、`max_rounds=5`、`patience=3`）：

| 测试集 | 任务数 | `fast_0`（通过率） | `fast_1` vs Eager | `fast_1` vs `torch.compile` | `fast_2` vs `torch.compile` | 几何平均加速比 vs Eager | 几何平均加速比 vs `torch.compile` | 中位数加速比 vs `torch.compile` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Level 1**（单算子） | 100 | **100.0%** (100/100) | 89.0% | 75.0% | 45.0% | **2.12×** | **1.96×** | 1.66× |
| **Level 2**（融合算子） | 100 | **100.0%** (100/100) | 99.0% | 99.0% | 95.0% | **8.55×** | **5.96×** | 4.55× |
| **总计（L1 + L2）** | **200** | **100.0%** (200/200) | **94.0%** | **87.0%** | **70.0%** | **4.26×** | **3.42×** | **3.18×** |

### Phase 2（NCU 引导优化）收益对比

对比 Phase 1 首次生成的正确 Triton 内核与经过 Phase 2 Roofline 剖析迭代后的最终内核：

| 阶段 | `fast_1` vs Eager | `fast_1` vs `torch.compile` | 几何平均加速比 vs Eager | 几何平均加速比 vs `torch.compile` |
| --- | ---: | ---: | ---: | ---: |
| Phase 1（合成与修复） | 86.5% (173/200) | 78.0% (156/200) | 2.79× | 2.24× |
| **+ Phase 2（NCU Roofline 闭环优化）** | **94.0% (188/200)** | **87.0% (174/200)** | **4.26×** | **3.42×** |

- **高一次合成成功率**：171/200（**85.5%**）的任务在首次生成即通过 AST 检查与多种子数值校验（平均仅需 1.17 次尝试；5 轮修复内 **200/200** 全部通过）。
- **Profiling 反馈带来显著二次提速**：Phase 2 在初始 Triton 内核基础上进一步加速了 **145/200（72.5%）** 个任务，额外贡献 **1.53×** 几何平均加速比（Level 1 额外 **1.24×**，Level 2 额外 **1.87×**），其中 17 个单内核任务因触及 Roofline 阈值自动早停。
- **融合算子收益最为突出**：在 Level 2 多算子链路上，通过单/少内核融合消除中间张量的 HBM 往返读写，相比 `torch.compile` 达到 **99.0%** 的 `fast_1` 与 **5.96×** 几何平均加速比（中位数 **4.55×**）。

> 说明：`fast_0` 为通过 AST 检查与数值正确性校验的任务占比；`fast_1` / `fast_2` 分别为正确且相对基线提速 `> 1.0×` / `> 2.0×` 的任务占比。

## 工作流程

- **阶段 0 — 输入与基线**：加载算子任务（`shape`、`dtype`）与目标 GPU 硬件画像，并在独立 GPU 子进程中采用动态 `3× L2` 缓存冲刷与 CUDA Events 测量 PyTorch Eager 和 `torch.compile` 基线延迟；若通过 `--init-kernel` 提供已有实现，则跳过阶段 1，先校验并测得初始延迟作为优化起点。
- **阶段 1 — 合成与修复（`synthesizer.py`）**：由 LLM 生成纯 Triton 实现的 `ModelNew(nn.Module)`，执行 AST 防作弊校验与多种子数值精度验证，失败时依据错误反馈迭代修复。
- **阶段 2 — Profiling 反馈迭代优化（`optimizer.py`）**：在 NVTX 范围内调用 Nsight Compute（`ncu`）采集 18 项硬件指标，按主导核函数的 SOL 识别访存/计算/利用率瓶颈并由 LLM 提出改写方案；若结果正确且提速达标（默认 `>= 1%`），则更新最优内核并重新 Profiling，否则拒绝候选并总结 Reflexion 经验，直至连续无提升或逼近理论性能极限。

每次运行会在 `runs/<task>_<timestamp>/` 下归档 `best_kernel.py`、`trace.json`、`run.log` 及每轮 Profiling 结果。

<p align="center">
  <img src="images/detail/KH_detail_zh.png" alt="KernelHarness 详细工作流程" width="680" />
</p>

## 环境安装

```bash
uv venv --python 3.12 .venv
UV_LINK_MODE=copy uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/pre-commit install
```

在仓库根目录创建 `.env` 文件（已加入 `.gitignore`）：

```dotenv
OPENAI_API_KEY=your-api-key
OPENAI_BASE_URL=https://your-gateway/v1
OPENAI_MODEL=deepseek/deepseek-v4.1-flash
```

## 快速开始

### 单任务运行

```bash
# 完整端到端流程（基线测量 -> Phase 1 合成 -> Phase 2 优化）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py

# 仅运行 Phase 1（跳过 Phase 2 性能优化）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --max-rounds 0

# 基于已有 Triton 内核直接进入 Phase 2 优化（跳过 Phase 1）
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --init-kernel path/to/best_kernel.py

# 试运行，不写入任何产物文件
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness \
  --task tasks/add_rmsnorm.py --no-save
```

### KernelBench 批量评测

```bash
# 预览待跑任务与 GPU 分配（不实际执行）
.venv/bin/python scripts/run_kernelbench.py --level 1 --ids 1-10 --dry-run

# 多卡并行跑完 Level 1 & Level 2 全部任务（支持基于 trace.json 断点续跑）
.venv/bin/python scripts/run_kernelbench.py \
  --level all --gpus 0,1 --out runs/kernelbench
```

### 独立工具命令

```bash
# 单独执行 NCU Profiling
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.profiling.profiler \
  --task tasks/add_rmsnorm.py --kernel path/to/best_kernel.py --csv-path runs/ncu/profile.csv

# 单独评测基线或候选内核
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m KernelHarness.evaluation.evaluator \
  --task tasks/add_rmsnorm.py
```

## 项目结构

```text
KernelHarness/
├── KernelHarness/
│   ├── agent.py          # 端到端主控流程（Baseline -> Phase 1 -> Phase 2 -> trace.json）
│   ├── cli.py            # 统一命令行入口，支持 run.log 实时记录与 Rich 摘要输出
│   ├── gpu_specs.py      # 动态 CUDA 硬件探测与架构优化 Playbook（sm_89/sm_90/...）
│   ├── llm.py            # 流式 OpenAI 兼容 LLM 客户端，含 token 统计与重试
│   ├── synthesizer.py    # Phase 1：PyTorch -> Triton 合成与报错修复循环
│   ├── optimizer.py      # Phase 2：NCU 引导的 Roofline 性能优化循环
│   ├── evaluation/       # AST 防作弊检查 + 独立 GPU 数值校验与 L2 冲刷基准测试
│   ├── profiling/        # NVTX 限定范围的 NCU 采样 + 18 项硬件指标 Schema + Roofline 分析
│   └── prompts/          # Jinja2 提示词模板（6 个 .j2 文件）与结构化输出解析
├── scripts/              # KernelBench 多卡批量评测脚本（run_kernelbench.py）
├── tasks/                # 独立算子任务（add_rmsnorm、matmul_gemm、gemm_epilogue、Qwen3 QK-RMSNorm+RoPE）
├── docs/                 # 工作流与架构设计文档
└── tests/                # 离线单元测试 + 可选 `@pytest.mark.gpu` GPU 冒烟测试
```

## 测试与代码规范

```bash
# 离线单元测试（约 0.5s，默认跳过 `@pytest.mark.gpu`）
.venv/bin/pytest -v

# 运行 GPU / NCU 冒烟测试
CUDA_VISIBLE_DEVICES=0 .venv/bin/pytest -m gpu -v -s

# Pre-commit 检查（ruff check + ruff format + shellcheck）
.venv/bin/pre-commit run
```
