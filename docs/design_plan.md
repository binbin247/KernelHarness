# nano-KernelAgent 设计方案

> **定位**：参考 [meta-pytorch/KernelAgent](https://github.com/meta-pytorch/KernelAgent) 的核心设计思想搭建的**独立、极简、直观** GPU 算子优化 Agent 原型（目标控制在 6 个核心文件、~700–800 行代码，半小时内可完整通读并跑通全闭环）。

---

## 一、已对齐的设计边界

| 维度 | 决策 | 说明 |
| :--- | :--- | :--- |
| **项目定位** | 独立学习 / 验证原型 | 追求结构极简与可读性，保持 5–6 个核心文件跑通核心闭环 |
| **任务协议** | 自包含 Python 文件（`tasks/*.py`） | 单文件即可定义参考实现、输入构造与边界测试，传入 CLI 即跑 |
| **Profiling** | V0.1 直接接通精简版 `ncu` | 使用 NVTX 精准圈选目标 Kernel，采集 12 个核心硬指标做 Roofline 三分类 |
| **目标语言** | 纯 Triton | 聚焦 `@triton.jit` / `@triton.autotune`，不引入 CUDA C++ / CuTe 编译链路 |
| **硬件可移植性** | L40S (`sm_89`) 起步，兼容 H800 (`sm_90`) | 动态读取 GPU 属性与架构 Playbook，禁止写死 L2 大小或架构专属 API |

---

## 二、与 `meta-pytorch/KernelAgent` 的核心思想映射

### 1. 保留的 4 大灵魂机制
1. **两阶段解耦（Synthesis vs Optimization）**：
   - **Phase 1（0 → 1 写对）**：`K` 路并发生成 Triton 代码 + 隔离验证 + traceback 驱动修复，解决离散容错问题。
   - **Phase 2（1 → 10 写快）**：基于硬件实测证据（刷 L2 测速 + NCU SOL）驱动的定向优化循环，解决连续寻优问题。
2. **NCU SOL（Speed of Light）Roofline 三分类与早停**：
   - 以 Compute SOL % 与 Memory SOL % 划分三类瓶颈：`memory`、`compute`、`underutilized`（两者均 `< 60%`）；效率逼近峰值（≥ 92%）或连续无提升即早停。
3. **结构化 Reflexion 记忆 + 退化自动回滚**：
   - 新版本验证失败或变慢时**立即回滚至 `best_kernel`**，并要求 LLM 生成结构化复盘（`was_diagnosis_correct`、`was_fix_effective`、`lessons`、`avoid_patterns`、`try_patterns`）注入后续轮次，避免重复踩坑。
4. **强隔离验证与硬件画像注入**：
   - 独立子进程执行与超时强杀 + 静态防作弊守卫 + 按当前卡 `sm` 版本注入硬件规格与优化约束。

### 2. 极简版果断砍掉的重包袱
- 砍掉 `Fuser/`（整模型计算图切分与重组）与 `oink/`，聚焦单算子 / 预定义融合算子；
- 砍掉多平台抽象层（Intel XPU 等）与重型 Provider 矩阵，统一走 CUDA + OpenAI-compatible SDK；
- 砍掉向量库 RAG 与复杂调度数据库，改用按 `sm` 分块的精简 Playbook + `trace.jsonl` 轨迹日志；
- V0.1 Phase 2 先用「单路贪心 + 回滚 + Reflexion」，Beam Search 与 PTX 指纹去重（`ptx_fingerprint`）留作 V0.2 可选扩展。

### 3. 针对 L40S 场景的 3 项补强
1. **动态刷新 L2 Cache（`> 2.5× L2`）**：L40S 具备 **96 MB** 超大 L2，测速前自动按 `device_properties.L2_cache_size` 分配 `max(int(l2 * 2.5), 256MB)` 缓冲刷空 L2，杜绝缓存命中带来的假加速。
2. **AST 静态防作弊 + 边界 Shape 校验**：相比原版纯正则拦截，采用 Python `ast` 检查更严谨；同时强制校验非 2 次幂边界 Shape 与多组随机 Seed。
3. **L40S (`sm_89`) 专属硬件约束**：明确禁止生成 Hopper 专属的 TMA / WGMMA / Cluster 指令，引导 LLM 利用融合、向量化访存、96 MB L2 与 SMEM ≤ 96 KB 特性。

---

## 三、整体架构与数据流

```mermaid
flowchart LR
    T["自包含任务文件\ntasks/rmsnorm.py"] --> P1

    subgraph P1["Phase 1: 并行合成与修复 (synthesizer)"]
        direction TB
        G["K 路并发 LLM 生成 Triton\n(ThreadPoolExecutor)"] --> S1["GPU 隔离沙盒 (gpu_lock)\nAST防作弊 → 多Shape精度校验"]
        S1 -- "失败: 回灌精简 Traceback" --> G
    end

    P1 -- "首个/最快通过验证的种子 Kernel" --> P2

    subgraph P2["Phase 2: 硬件引导优化与 Reflexion (optimizer)"]
        direction TB
        PROF["动态刷L2测速 + 精简 NCU\n(NVTX 精准圈选 + 12 指标)"] --> DIAG["Roofline 三分类\nmemory / compute / underutilized"]
        DIAG --> OPT["LLM 定向优化变异\n(GPU画像 + 历史 + Reflexion)"]
        OPT --> S2["隔离沙盒验证 + 测速"]
        S2 -- "提速 >= 1%: 更新 best_kernel" --> PROF
        S2 -- "失败/变慢: 回滚 best + 生成 Reflexion" --> PROF
    end

    P2 -- "达 SOL >= 92% / 连续无提升 / 预算耗尽" --> OUT["runs/<task>_<ts>/\nbest_kernel.py + trace.jsonl"]
```

---

## 四、目录结构与 6 个核心模块契约

```text
nano_kernel_agent/
├── AGENTS.md
├── requirements.txt
├── ruff.toml
├── .pre-commit-config.yaml
├── .gitignore
├── docs/
│   ├── design_plan.md          # 本文档
│   └── agent-workflow.md       # 环境、命令与 lint 规范
├── nano_kernel_agent/          # 核心包（6 个文件，~700–800 行）
│   ├── __init__.py
│   ├── gpu_specs.py            # 动态 GPU 探测 + 轻量静态规格补充表（L40S/H800/H100/A100/4090/3090）+ 架构 Playbook
│   ├── evaluation/             # AST 反作弊 + 隔离评测与基准测速子包
│   │   ├── __init__.py         # 统一导出 check_triton_code / evaluate_kernel / benchmark_baselines
│   │   ├── ast_checker.py      # 静态 AST 契约与反作弊检查（放行 __init__ 权重容器，封禁 forward 偷调 PyTorch）
│   │   ├── evaluator.py        # 父进程评测与 Eager/torch.compile 基线测速调度器（超时强杀进程组）
│   │   └── evaluator_worker.py # 独立 GPU 子进程 worker（多 Seed 精度校验 + 动态刷 L2 CUDA Event 测速）
│   ├── profiling/              # NCU 性能剖析子包
│   │   ├── __init__.py         # 统一导出 profile_kernel / KernelProfile / ProfileResult
│   │   ├── metric_schema.py    # NCU 18 指标 Schema（MetricSpec）与 Roofline 阈值单源定义
│   │   ├── profiler.py         # NVTX 精准圈选 NCU 采集 + 18 指标解析 + Roofline 三分类
│   │   └── profiler_worker.py  # 独立 GPU 子进程 worker（权重对齐、warmup、刷 L2、NVTX 圈选）
│   ├── prompts/                # Prompt 模板与解析子包
│   │   ├── __init__.py         # 统一导出 render_prompt / extract_* / parse_*
│   │   ├── prompt_manager.py   # Jinja2 模板渲染与结构化输出解析（代码/假设/诊断/反思）
│   │   └── templates/          # 6 个纯 Jinja2 模板（system/synthesis/repair/diagnose/optimize/reflexion.j2）
│   ├── llm.py                  # 极简 OpenAI-compatible completion 客户端（LlmClient/LlmResponse）
│   ├── synthesizer.py          # Phase 1：从 PyTorch Model 合成 Triton ModelNew + 最多 5 轮报错自动修复
│   ├── optimizer.py            # Phase 2：NCU 硬件引导 Diagnose → Optimize → Evaluate → Reflexion 迭代优化
│   ├── agent.py                # 全流程总编排（Baseline → synthesizer → optimizer → 实验落盘与汇总）
│   ├── cli.py                  # 统一命令行入口（UTF-8 stdio、Rich 汇总表、默认 runs/<task>_<ts>/ 归档）
│   └── __main__.py             # 支持 `python -m nano_kernel_agent --task ...` 直接执行
├── tasks/                      # 标准 KernelBench 格式自包含任务
│   ├── add_rmsnorm.py          # Memory-bound: Residual Add + RMSNorm (BF16)
│   ├── matmul_gemm.py          # Compute-bound: Square GEMM (KernelBench L1 #1, BF16)
│   └── gemm_epilogue.py        # Compute+Epilogue: Linear + 4 级激活融合 (KernelBench L2 #95, BF16)
└── tests/                      # 离线单元测试（AST 防作弊、NCU CSV 解析、Mock Agent 闭环）
```

### 1. 自包含任务文件协议（`tasks/*.py`，与 KernelBench 完全一致）
每个任务文件严格遵循 `ScalingIntelligence/KernelBench` 协议（可直接零改动运行任意公开 KernelBench 题目）：
- `class Model(nn.Module)`：定义参考算子的 `__init__` 与 `forward`；
- `get_inputs() -> list[torch.Tensor]`：构造一组参考输入张量（评测器通过 `torch.manual_seed(seed)` 实现多 Seed 校验，并自动迁移到目标 CUDA 设备）；
- `get_init_inputs() -> list[object]`：返回 `Model(*get_init_inputs())` 的初始化参数列表。

LLM 生成的候选 Triton 文件对应遵循 KernelBench 的 `ModelNew` 契约（或由评测器同步 `state_dict()` 权重）：
- `class ModelNew(nn.Module)`：与 `Model` 保持相同的 `__init__` 参数、权重命名与 `forward` 语义，核心计算全部在 `@triton.jit` 内核中完成（AST 防作弊允许 `nn.Module` / `nn.Parameter` 壳子，仍禁止 `nn.Linear` / `F.*` / `torch.matmul` 等 PyTorch 计算回退）。

### 2. `evaluation/`：三道防线规范
每次评测严格按顺序过三关，执行阶段运行在独立子进程中（默认超时 120s，独立进程组超时 `SIGKILL` 强杀）：
1. **Gate 1 — AST 静态防作弊**（父进程执行，`ast_checker.py`）：
   - 必须定义并实际 launch `@triton.jit` 核，导出 `class ModelNew(nn.Module).forward`；
   - 允许 `ModelNew.__init__` 声明 `nn.Parameter` 或权重容器子模块以对齐 `state_dict()`，严禁在 `forward()` 及辅助函数中调用 `self.<submodule>(...)`、`nn.*`、`F.*`、`torch.ops.*`、PyTorch 计算算子 / `@`；
   - 禁止 `inspect`、`_getframe`、`globals`、`locals`、`__import__`、`getattr`、`eval`/`exec`、`subprocess`、`ctypes`、`tasks`；
   - 禁止在候选代码中调用 `torch.cuda.Event`、`Stream`/`stream`、`synchronize` 等计时/同步篡改原语。
2. **Gate 2 — 多 Seed + 自动扰动 Multi-Shape 精度校验**（`evaluator_worker.py`）：
   - 同步 `load_state_dict(ref.state_dict(), strict=True)`，覆盖 3 组随机种子（默认 `seeds=(0, 1, 2)`）的 `get_inputs()`；
   - 校验输出个数、类型、shape、device、dtype、无 `NaN`/`Inf` 与 `torch.allclose`（未显式指定时按 dtype 自动容差：`BF16/FP16` 为 `2e-2`，`FP32/FP64` 为 `1e-4`）；
   - 自动扫描任务顶层独立整数尺寸全局变量（`>= 16`），以 AST 重写为 `g // 4 + 3`（贪心丢弃参考模型不接受的变量）追加 1 组非 2 次幂小尺寸用例，拦截硬编码 shape 或缺失边界 mask。
3. **Gate 3 — 动态刷 L2 + CUDA Event 精准测速**：
   - 动态读取 `torch.cuda.get_device_properties(0).L2_cache_size`，分配 `max(int(l2 * 3), 32 MiB)` 缓冲；
   - Warmup（默认 10 次，走完 JIT 与 `@triton.autotune`），再测 `repeat`（默认 50 次）：每次 `_flush_l2_cache()` 后用 `torch.cuda.Event` 计时取中位数 `median_ms`；
   - 同口径由 `benchmark_baselines()` 测出 `PyTorch Eager` 与 `torch.compile` 基线（`torch.compile` 失败时优雅降级为 `None`）。

### 3. `profiling/`：NCU Profiler + 18 指标 Schema + Roofline 三分类
- **二进制探测**：优先 `shutil.which("ncu")`，自动回退 `/usr/local/cuda/bin/ncu` 及 `/usr/local/cuda*/bin/ncu`；不可用时优雅降级不阻断主流程。
- **NVTX 精准圈选**：`profiler_worker.py` 先 warmup → 刷 L2 → `nvtx.range_push("nano_target")` → 执行 1 次 `forward()` → `range_pop()`；通过 `--csv --page=raw --print-units base --nvtx --nvtx-include "nano_target/" --log-file=...` 采集；传入 `csv_path` 时持久化 CSV，否则写入临时目录自动清理。
- **单源 18 个 `MetricSpec` 指标（`metric_schema.py`）**：
  - **Core（4）**：`COMPUTE_SOL`、`MEMORY_SOL`、`TENSOR_CORE`、`SM_CYCLES`；
  - **Memory & Cache（6）**：DRAM SOL、DRAM Read (MiB)、DRAM Write (MiB)、L1 Hit、L2 Hit、Global Load Coalescing；
  - **Occupancy & Launch Limits（5）**：Active Warps、Regs/Thread、SMEM/Block、Reg Limit、SMEM Limit；
  - **Warp Stalls（3）**：Long Scoreboard (DRAM)、Short Scoreboard (SMEM/L1)、Barrier。
- **Roofline 三分类与安全保险丝**：
  - `compute_sol < 60%` 且 `memory_sol < 60%` → `underutilized`；否则 `memory_sol >= compute_sol` → `memory`，反之 → `compute`；
  - `efficiency_pct = max(compute_sol, memory_sol)`，`>= 92.0%` 标记 `at_roofline=True`。
- **架构 Playbook 自动切换（`gpu_specs.py`）**：按 `sm_arch` 自动注入 `sm_89`（L40S）/ `sm_90`（H800）/ `sm_80` / `sm_86` 架构约束与调优策略。

### 4. `synthesizer.py`、`optimizer.py`、`agent.py` & `llm.py`：双阶段闭环与落盘
- **`llm.py`**：OpenAI-compatible 流式客户端（`stream=True` + `stream_options={"include_usage": True}`，支持中途断连指数退避重试，`LlmConfig.reasoning_effort` 默认 `"high"`）。
- **Phase 1（`synthesizer.py`）**：单流「合成 → 评测 → 修复」闭环（默认 `max_repair_rounds=5`），与 Phase 2 / Baseline 共享 `EvalConfig`，统一由 `python -m nano_kernel_agent` 调度（只跑 Phase 1 可传 `--max-rounds 0`）。
- **Phase 2（`optimizer.py`）**：NCU 硬件引导迭代优化（默认 `max_rounds=5`、`patience=3`、`min_improvement_pct=1.0`、`max_repair_per_round=1`）：
  - 择优只看 `evaluator` 实测刷 L2 `median_ms`，不限制 `kernel_count`；
  - Roofline 早停保险丝必须同时满足 `at_roofline`、`kernel_count == 1` 且已完成至少 1 轮优化；
  - 缓存未变最优核的 NCU 画像与诊断，失败/回滚轮触发 `reflexion` 沉淀避坑模式，全阶段输出带时间戳 `flush=True` 实时日志。
- **端到端编排与入口（`agent.py` + `cli.py` + `__main__.py`）**：
  - 串联 Baseline → Phase 1（或 `--init-kernel`）→ Phase 2，默认自动归档到 `runs/<task>_<timestamp>/`（含 `run.log`、`synthesis/`、`optimization/`、`best_kernel.py`、`trace.json`，支持 `--out`、`--run-dir` 与 `--no-save`），结束打印 Rich 加速比对照表。

---

## 五、分步实施与验收计划

1. **Step 1 — 离线可验证核心骨架（`task.py` + `sandbox.py` + `profiler.py`）**
   - 落地任务加载、AST 防作弊、spawn 沙盒测速与 NCU CSV 解析；
   - 验收：离线单测全绿（含 3 类恶意作弊反向拦截 + 模拟 NCU CSV 解析与 Roofline 分类），在空闲 L40S 上跑通 `tasks/rmsnorm.py` 的 `Eager` vs `torch.compile` 基线测速与 `ncu` 指标采集。
2. **Step 2 — Agent 双阶段闭环（`llm.py` + `agent.py` + `cli.py`）**
   - 落地 OpenAI-compatible 客户端、4 套 Prompt、Phase 1 并发合成修复与 Phase 2 硬件引导优化/回滚/Reflexion；
   - 验收：Mock LLM 离线单测验证回滚与 Reflexion 状态机；配置 `.env` 后在空闲 L40S 上跑通 `rmsnorm.py` 与 `fused_add_rmsnorm.py` 端到端闭环，产出 `best_kernel.py` 与 `trace.jsonl`。
3. **Step 3 — 复盘与可选 V0.2 增强**
   - 复盘 `trace.jsonl` 中的失败模式与 NCU 诊断质量，视收益决定是否引入 PTX 指纹去重（`ptx_fingerprint`）或 Beam Search。
