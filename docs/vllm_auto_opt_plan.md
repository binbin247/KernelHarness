# KernelHarness vLLM 全自动优化闭环实施计划

> **开发目录**：`L40s-GPU:/data/niebinbin/Work/KernelHarness-vllm-auto`（分支 `feat/vllm-auto-opt`，基于 `main` `a1a1ee2`）  
> **首个验证靶子**：`targets/vllm`（`Qwen3.8-27B-FP8`，架构 `Qwen3_5ForConditionalGeneration`，48 层 Gated DeltaNet + 16 层 Full Attention + 块级 FP8 128×128，`vllm 0.34.0` / `torch 2.14.0+cu130` / `triton 3.8.0`）  
> **GPU 约束**：仅使用空闲的 **GPU 7**（45.4 GiB；单模型加载约占 39.7 GiB，因此 vLLM 进程与 KernelHarness 优化进程必须严格串行互斥使用显存）

---

## 一、设计目标与边界

将现有单算子纯 Triton 优化引擎 `KernelHarness` 升级为**通用、非侵入、可自动闭环的 vLLM 模型推理优化系统**：

1. **输入**：一个标准的离线 `vllm.LLM(...)` target 脚本（提供模型参数、prefill/decode 推理负载与精度校验入口）+ 目标虚拟环境 Python（如 `targets/vllm/.venv/bin/python`）。
2. **输出**：
   - 可独立分发的**非侵入式 vLLM Plugin 目录**（`dist-info` + `[vllm.general_plugins]` entry point，零修改 vLLM 源码，设置 `PYTHONPATH` + `VLLM_PLUGINS` 即可生效或回滚）；
   - 结构化闭环报告 `vllm_trace.json`（含热点排行、单算子优化轨迹、vLLM 现网算子对比基线、E2E 精度与吞吐/延迟对比）。
3. **优化边界（第一阶段）**：
   - 聚焦 **纯 Triton 单算子替换（Type A）** 与 **相邻小算子纯 Triton 融合（Type B）**；
   - 保留 `KernelHarness` 核心的 AST 防作弊、NCU 18 指标 Roofline 诊断与 Reflexion 机制；
   - CUDA C++ / CUTLASS / 手写 PTX 算子留到后续扩展（发现阶段自动过滤 cuBLAS/cuBLASLt/FlashAttention/NCCL 等内核）。

---

## 二、总体闭环架构

```mermaid
flowchart TD
    IN["输入: targets/vllm/offline_target.py\n+ target_python (targets/vllm/.venv)"] --> S1

    subgraph S1["Stage 1: E2E 基线 + 热点发现 (占用 GPU 7, 结束后释放显存)"]
        B0["离线 vllm.LLM 实测 E2E 基线\n(CUDA Graph ON: 贪婪输出/logprobs + prefill/decode 耗时)"]
        NSYS["nsys --cuda-graph-trace=node 采集\n真实 CUDA Graph 内逐 kernel GPU 耗时"]
        DISC["Discovery Plugin (vllm.general_plugins)\n采集 CustomOp 清单 + 真实 shapes + PostGrad FX 图"]
        B0 --> NSYS --> DISC
    end

    S1 --> S2["Stage 2: 热点分析与候选排序 (selector.py)\n规则过滤 GEMM/FlashAttn/NCCL + LLM 规划\n输出 Type A 单算子 / Type B 相邻融合候选列表"]

    S2 --> LOOP{"遍历 Top-K 候选\n(在预算内累计叠加)"}

    LOOP --> S3["Stage 3: Task 自动抽取与预验证 (extractor.py)\n生成 task.py: Model + vLLM BaselineModel +\n多 Shape get_test_inputs() + CHECK_CUDA_GRAPH=True\n先验校 BaselineModel == Model"]

    S3 --> S4["Stage 4: KernelHarness 算子优化 (复用核心闭环)\n在 target_python 中评估与 NCU Profiling\nGate 1: 多 Shape 正确 + CUDA Graph 捕获通过 + 快于 vLLM Baseline"]

    S4 -- "Gate 1 不通过" --> LOOP
    S4 -- "Gate 1 通过" --> S5["Stage 5: 非侵入式 Plugin 打包 + E2E 验收\n生成 dist-info general_plugins 包\n重启离线 vllm.LLM (CUDA Graph ON + 已有累计优化)"]

    S5 --> G2{"Gate 2: E2E 门禁\nCUDA Graph 无回退\n+ 贪婪/logprobs 一致\n+ E2E 提速无退化?"}
    G2 -- "通过: 合入累计 Plugin, 推进基线" --> LOOP
    G2 -- "不通过: 回滚该算子, 记录 E2E Reflexion" --> LOOP

    LOOP -- "候选遍历完毕或预算耗尽" --> OUT["产出: runs/vllm_<ts>/\nplugin/ + vllm_trace.json + 各算子 runs"]
```

---

## 三、改动范围总览

严格遵循 `AGENTS.md`：核心层只做**最小、通用、零 vLLM 依赖**的扩展，全部 vLLM 编排逻辑封装在独立子包 `KernelHarness/vllm_loop/`。

### A. 现有 `KernelHarness` 核心文件（4 处最小通用扩展，100% 向后兼容）

| 文件 | 变更内容 | 必要性与兼容性 |
| :--- | :--- | :--- |
| `KernelHarness/evaluation/evaluator.py` | 1. `EvalConfig` 新增可选字段：`python_exe: Path \| None = None`、`check_cuda_graph: bool = False`。<br>2. `_run_worker()` 使用 `python_exe`（默认 `sys.executable`）；**关键细节**：当 `python_exe` 为外部 venv 时，`PYTHONPATH` 仅注入 `KernelHarness` 仓库根目录（绝不带入宿主 `sys.path`，避免 `torch 2.15` 污染目标 venv 的 `torch 2.14`）。<br>3. `BaselineResult` 新增可选字段 `custom_ms: float \| None = None`、`custom_label: str = ""`、`custom_error: str = ""`，并提供 `reference_ms` 属性（有 `custom_ms` 时优先返回它，否则回退 `eager_ms`）。 | 所有新增参数均有默认向后兼容值；现有 56 个单测与 KernelBench 200 题零改动。 |
| `KernelHarness/evaluation/evaluator_worker.py` | 支持 3 个**完全可选**的任务文件钩子：<br>1. **多 Shape 校验**：若任务定义 `get_test_inputs() -> Sequence[Sequence[object]]`，`_verify_correctness` 在原有 `get_inputs()` 多 Seed 校验后，逐个校验所有额外 Shape（例如 decode `T=1, 4, 7`、prefill `T=128, 512, 4096`）。<br>2. **CUDA Graph 兼容性校验**：当 `--check-cuda-graph` 开启或任务定义 `CHECK_CUDA_GRAPH = True` 时，执行：<br>   - 在独立 CUDA Stream 上 warmup 3 次；<br>   - 用 `torch.cuda.CUDAGraph()` 捕获 `cand_model(*static_inputs)`；<br>   - 原地 `copy_()` 写入一组全新随机输入（防止 kernel 固化输入地址或常量）；<br>   - `graph.replay()` 后与 `ref_model` 输出比对精度；捕获/回放异常或 host-sync 报错记为 `stage="cudagraph"` 反馈给 LLM 修复。<br>3. **自定义现网 Baseline 测速**：在 `run_baseline()` 中，若任务定义 `build_baseline_model(ref_model)` 或 `BaselineModel(*init_inputs)`，同步权重后用同一套 `3× L2` 刷缓存 CUDA Event 协议测量 `custom_ms`（作为 vLLM 现网算子真实延迟）。 | 不定义这些钩子的老任务完全走原路径；`evaluator_worker` 自身不 import 任何 `vllm` 模块。 |
| `KernelHarness/profiling/profiler.py` | `profile_kernel(...)` 新增可选参数 `python_exe: Path \| None = None`；与 `evaluator.py` 一致，外部 venv 仅注入仓库根目录到 `PYTHONPATH`，让 `ncu` 直接在目标 venv 的 Triton/PyTorch 环境下采集 18 项硬件指标。 | 保证 NCU 指标与实际 vLLM 运行时的 Triton 编译产物严格一致。 |
| `KernelHarness/agent.py` & `KernelHarness/optimizer.py` | 1. `agent.py` 将 `baseline.reference_ms` 传给 `optimize_kernel`（优先对标 `custom_ms` 即 vLLM 现网延迟）；打印摘要增加 Custom/vLLM Baseline 行（若存在）。<br>2. `optimizer.py` 透传 `eval_cfg.python_exe` 给 `profile_kernel`。 | 仅数行透传，不改变既有控制流与早停语义。 |
| `.gitignore` | 新增 `targets/**/.venv/`、`targets/**/models/`、`targets/**/.runtime/` | 防止误提交权重与环境文件。 |

> [!NOTE]
> 关于 `KernelHarness/evaluation/ast_checker.py`：第一阶段**暂不放松** AST 纯 Triton 守卫规则。如在 M3 实测中发现 vLLM 某些算子（如返回 `(out, residual)` 或需要 `torch.empty` / `view` / `reshape` / `contiguous` / `stride`）触发误拦截，再按最小范围精确放行非计算类张量元数据 API。

---

### B. 新增独立子包：`KernelHarness/vllm_loop/`

#### 1. `target.py` — 离线 vLLM Target 协议与隔离进程管理
定义统一、模型无关的离线 target 协议（任何用户写一个 ~50 行脚本即可接入）：
- 规范接口（以 `targets/vllm/offline_target.py` 为首个样例）：
  - `TARGET_NAME: str`
  - `LLM_KWARGS: dict[str, object]`（模型路径、`gpu_memory_utilization`、`max_model_len`、`max_num_seqs`、`max_num_batched_tokens` 等；与 `targets/vllm/serve/server.sh` 对齐）
  - `get_prompts() -> list[dict[str, object]]`（覆盖短/中/长 prefill 与多步 decode 的固定测试集）
  - `get_sampling_params() -> dict[str, object]`（固定 `temperature=0.0`、`logprobs=5`、`max_tokens=...`，保证确定性 E2E 精度门禁）
- `TargetRunner`（通过独立子进程调用 `target_python` 执行，进程退出即保证 100% 释放 L40S 显存）：
  - `run_e2e(plugin_dir=None, plugin_name=None, extra_env=None) -> E2EResult`：测 warmup + 正式运行的 prefill/decode/总耗时、token 吞吐量、以及每条 prompt 的 token IDs + top-k logprobs。
  - `run_discovery(output_dir) -> DiscoveryArtifacts`：带 Discovery Plugin 与 `nsys` 执行采样。

#### 2. `discovery_plugin.py` — 非侵入式 Discovery Plugin（`vllm.general_plugins`）
在发现阶段动态生成一个临时 `vllm.general_plugins` 包，通过 `PYTHONPATH` + `VLLM_PLUGINS=kh_discovery` 注入 vLLM V1 进程（零修改 vLLM 文件），采集 3 类结构化事实并写入 JSON：
1. **模型模块与 `CustomOp` 清单**：遍历加载完成的模型，记录每个 `CustomOp` / `PluggableLayer` / 关键子模块的类名、注册名、出现次数（如 48 层 `RMSNormGated`、128 处 `GemmaRMSNorm`）、构造参数与权重 shape/dtype。
2. **真实运行时 Shape 采样**：在 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 离线 discovery 进程中，通过轻量化 forward pre-hook 仅对代表性层（如第 0 层 linear_attn / 第 3 层 full_attn）记录 prefill 与 decode 阶段真实输入张量 shape/dtype/stride（避免全 64 层全量 hook 开销）。
3. **PostGrad FX 图捕获**：利用 vLLM 自身的 `PostGradPassManager` / `CompilationConfig.debug_dump_path` 捕获编译器优化后的 FX 计算图节点序列（准确暴露**尚未被 vLLM 内置 pass 融合掉的相邻小算子链**，如 `gemma_rms_norm -> dynamic_fp8_quant`、`rms_norm_gated -> quant`、`silu_and_mul -> quant`、`q/k norm -> partial mrope` 等）。

#### 3. `profiler.py` — `nsys` 生产态 GPU Kernel 采集与融合关联
- 用 `/usr/local/cuda-12.9/bin/nsys profile --trace=cuda,nvtx,osrt --cuda-graph-trace=node --trace-fork-before-exec=true --stats=false` 对**开启 CUDA Graph 的真实离线 vLLM 推理**（NVTX 圈选正式测量窗口，排除模型加载与 warmup）采样；
- `nsys export --type=sqlite` 导出 SQLite，直接用标准库 `sqlite3` 解析 `CUPTI_ACTIVITY_KIND_KERNEL` + `StringIds`：
  - 按 kernel 聚合总耗时（ms）、占比（%）、调用次数、均值（µs）、网格/线程块尺寸；
  - 保留典型 decode step 与 prefill step 的**连续 kernel 执行时序窗口**（便于直观发现相邻碎 kernel 链）。
- 关联规则：将 `nsys` kernel 排名与 `discovery_plugin.py` 采出的模块清单 + FX 邻接图合并成一份结构化 `DiscoveryReport`（Markdown + JSON，持久化到 `runs/vllm_<ts>/discovery/`）。

#### 4. `selector.py` — 热点过滤与候选规划（Rule + LLM）
- **第一层：确定性规则过滤与归类**
  - 自动剔除/低优先：cuBLAS / cuBLASLt / CUTLASS FP8 GEMM（`nvjet_*`、`cutlass_*`、`cublasLt*`）、FlashAttention / FlashInfer 核心 Attention、NCCL 通信、单次占比低于阈值（默认 `< 0.5%`）的噪声 kernel。
  - 优先标记两类高潜力纯 Triton 目标：
    - **Type A（单算子替换）**：高占比的 vLLM `CustomOp` / Triton kernel / PyTorch elementwise-reduce kernel（如 `GemmaRMSNorm`、`RMSNormGated`、`SiluAndMul`、GDN 中的 Triton kernel、FP8 动态量化 kernel 等）。
    - **Type B（相邻小算子融合）**：在 PostGrad FX 图或同一模块 `forward` 中连续出现、且各自为 memory-bound 的 2–3 个小算子链（能减少 1–2 次中间张量 DRAM 读写及 launch 开销）。
- **第二层：LLM Hotspot Planner**
  - 输入 `DiscoveryReport`（前 N 个非 GEMM 热点 kernel、模块清单、代表性 FX 片段、目标 GPU 画像）与历史已尝试/失败记录，输出结构化 `list[OptimizationCandidate]`（Pydantic 校验），每条包含：`candidate_id`、`kind` (`"single_op"` | `"fusion"`)、`target_hook`（目标 `CustomOp` 类名或 FX 匹配模式/模块方法）、`estimated_gpu_share_pct`、`observed_shapes`、`rationale`、`vllm_source_refs`。

#### 5. `extractor.py` — Task 自动抽取器与预验证门禁
针对每个 `OptimizationCandidate`：
1. 读取 vLLM 对应算子/模块的真实源码片段（从 `target_python` 的 `site-packages/vllm` 只读提取），结合发现阶段采到的真实权重 shape/dtype 与多档 prefill/decode shapes，由 LLM（或标准 `CustomOp` 确定性模板 + LLM）生成自包含任务文件 `runs/vllm_<ts>/tasks/task_<candidate_id>.py`，包含：
   - 任务 docstring：明确写出动态维度（如 `num_tokens` 非 `tl.constexpr`）、in-place/alias 安全要求、CUDA Graph 兼容要求；
   - `Model(nn.Module)`：纯 PyTorch 数学参考实现；
   - `build_baseline_model(ref_model)`：实例化并加载相同权重的 **vLLM 现网实际算子或算子序列**；
   - `get_inputs()`：主导热点 shape（用于主 benchmark 与 NCU）；
   - `get_test_inputs()`：多档真实 shape 列表（如 decode `T=1, 4, 7` + prefill `T=128, 512, 2048`）；
   - `CHECK_CUDA_GRAPH = True`。
2. **提取预验证（Pre-flight Gate，不浪费优化预算）**：
   - 在 `target_python` 子进程中验证 `build_baseline_model(ref_model)` 在所有 `get_inputs()` + `get_test_inputs()` 上与 `Model` 数值一致；
   - 若抽取有误，自动带 traceback 修复最多 2 轮；仍失败则跳过该候选并记录原因。
3. **可选 Warm-start**：若被替换的 vLLM 算子本身已是 Triton 实现，支持将其规范化为 `--init-kernel`（或放入参考上下文），让 `KernelHarness` 直接在此基础上用 NCU Roofline 继续压榨性能。

#### 6. `plugin_builder.py` — 非侵入式 vLLM Plugin 自动打包器
将已通过单算子 Gate 1（多 Shape 正确 + CUDA Graph 通过 + 明显快于 vLLM `BaselineModel`）的 `best_kernel.py` 打包为标准可安装/可直接 `PYTHONPATH` 加载的 vLLM 插件目录：

```text
runs/vllm_<ts>/plugin/
├── kernelharness_vllm_opt-0.1.dist-info/
│   ├── METADATA
│   └── entry_points.txt          # [vllm.general_plugins]
│                                 # kernelharness_vllm_opt = kh_vllm_plugin:register
├── kh_vllm_plugin/
│   ├── __init__.py               # register(): 幂等注册所有已接受的 op/fusion patch
│   ├── manifest.json             # 当前生效的算子清单、单算子加速比、E2E 验收记录
│   └── ops/
│       └── <candidate_id>.py     # 优化后 @triton.jit + direct_register_custom_op + OOT/Pass 胶水
```

支持两种非侵入注入模式（全部幂等、支持多进程反复加载）：
- **Type A（单算子替换）**：
  - 使用 `vllm.utils.torch_utils.direct_register_custom_op`（提供精确 `fake_impl` 支持 Dynamo 符号形状推理）将 Triton kernel 注册为 `torch.ops.vllm.kh_<id>`；
  - 通过 `@TargetCustomOp.register_oot`（或 `@TargetPluggableLayer.register_oot`）子类化原算子并重写 `forward_cuda` 调用该 custom op，完全保留原 `__init__` 与 `weight` 加载属性，**对 Dynamo 透明、100% 兼容 Piecewise/Full CUDA Graph**。
- **Type B（相邻小算子融合）**：
  - **路径 B1（FX 图融合，优先）**：实现一个轻量 `VllmInductorPass` 子类，在 `register()` 中通过幂等包装 `PostGradPassManager.configure` 将该融合 pass 追加到 `self.passes`（并正确实现 `uuid()` 避免 Inductor 缓存污染）；在 functionalized FX 图中把相邻节点链替换为单个 `torch.ops.vllm.kh_<fused_id>`。
  - **路径 B2（模块级复合融合，兜底）**：对于落在 opaque custom op 边界内的相邻调用（如 `QwenGatedDeltaNetAttention` 内部），通过 `@PluggableLayer.register_oot` 或模块级非侵入 hook 替换对应的子流程方法，零修改磁盘上的 vLLM 源码。

#### 7. `verifier.py` — 端到端 vLLM 验收与门禁（Gate 2）
通过 `TargetRunner.run_e2e(plugin_dir=..., plugin_name="kernelharness_vllm_opt")` 重新拉起开启 CUDA Graph 的离线 `vllm.LLM` 进程，与 Stage 1 的基线记录做严格对比：
1. **启动与 CUDA Graph 门禁**：确认日志/状态表明 Plugin 成功加载且无 CUDA Graph 捕获失败/异常回退；
2. **E2E 数值等价门禁**：
   - Greedy (`temperature=0`) 生成 token 序列匹配率（默认要求 ≥ 99% 或首分歧位置 top-k logprobs 差值在 FP8/BF16 允许阈值内，可配置）；
   - Top-k logprobs 最大绝对误差 & 平均误差统计；
3. **E2E 性能门禁**：
   - 比较总体吞吐量 / prefill 耗时 / decode TPOT（多轮重复取中位数，消除单次抖动）；
   - 仅当精度通过且 E2E 指标不退化（或达到配置的最小收益阈值，默认 `>= 0.5%` 或累计非退化）才接受；否则自动从插件清单中移除该算子完成回滚。

#### 8. `loop.py` & `cli.py` — 全自动闭环编排器与断点续跑
- CLI 入口：
  ```bash
  CUDA_VISIBLE_DEVICES=7 .venv/bin/python -m KernelHarness.vllm_loop \
    --target targets/vllm/offline_target.py \
    --vllm-python targets/vllm/.venv/bin/python \
    --top-k 5 \
    --max-opt-rounds 5
  ```
- 支持关键参数：`--top-k`（最多尝试前 K 个热点）、`--min-op-speedup-pct`（Gate 1 算子级最低提速，默认 `3.0%`）、`--min-e2e-speedup-pct`（Gate 2 端到端最低收益，默认 `0.0%` 即至少不退化且单算子显著更快，或用户指定正阈值）、`--resume <run_dir>`（基于 `vllm_trace.json` 断点续跑）、`--discover-only`（只跑发现和热点规划，方便快速检视热点）。
- 每步原子写入 `vllm_trace.json`，确保任何中断都不丢进度。

---

## 四、4 个里程碑与实测验收标准

### M1 — 核心通用扩展（评估器 + Profiling + Agent）
- **改动文件**：`evaluation/evaluator.py`、`evaluation/evaluator_worker.py`、`profiling/profiler.py`、`agent.py`、`optimizer.py`、`.gitignore` + 新增对应单元测试。
- **验收标准**：
  1. 原有 `56` 个离线单测全部通过 + 新增单测覆盖 `python_exe` 隔离 `PYTHONPATH`、`get_test_inputs()` 多 shape 校验、`check_cuda_graph` 捕获/回放/篡改输入检测、`BaselineModel` 测速与 `reference_ms` 优先级；
  2. 在 GPU 7 上跑通 `@pytest.mark.gpu` 冒烟测试，验证 CUDA Graph 校验能准确通过合法 Triton kernel、准确拦截包含 `.item()` host sync 或写死输入的违规 kernel；
  3. 验证用 `python_exe=targets/vllm/.venv/bin/python` 能在目标 vLLM 环境中完成一次 `evaluate_kernel` 与 `profile_kernel`（`ncu`）。

### M2 — 离线 Target 脚本 + `Qwen3.8-27B-FP8` 真实 Discovery
- **新增文件**：`targets/vllm/offline_target.py`、`KernelHarness/vllm_loop/{__init__,target,discovery_plugin,profiler}.py` + SQLite/报告解析单元测试。
- **验收标准**：
  1. 在 GPU 7 上成功跑通 `targets/vllm/offline_target.py`（加载 `Qwen3.8-27B-FP8`，开启 CUDA Graph），测得稳定 E2E 基线（prefill / decode / token outputs / logprobs）并确认退出后 GPU 7 显存完全归零；
  2. 成功采集 `nsys --cuda-graph-trace=node` SQLite 报告 + Discovery Plugin 的 `CustomOp` 清单、真实 prefill/decode shapes 与 PostGrad FX 图，输出真实可读的 `DiscoveryReport`；
  3. 明确看到 `Qwen3.8-27B-FP8` 中非 GEMM / 非 FlashAttn 的 Top 热点 kernel 及相邻融合机会（为 M3/M4 提供真实靶标）。

### M3 — Hotspot Selector + Task Extractor + 单算子调优打通
- **新增文件**：`KernelHarness/vllm_loop/{selector,extractor}.py` + 解析/过滤单元测试。
- **验收标准**：
  1. `selector.py` 能基于 M2 真实 `DiscoveryReport` 自动过滤 GEMM/FlashAttn 并输出合理的 Type A / Type B 候选；
  2. `extractor.py` 能为 Top 候选自动生成自包含 `task_*.py`，并在 `targets/vllm/.venv` 下通过 `BaselineModel == Model` 预验证；
  3. 实际调用 `KernelHarness`（Phase 1 + Phase 2 NCU）对至少 1 个真实抽取的热点完成优化，产出多 Shape 正确且通过 CUDA Graph 校验的纯 Triton `best_kernel.py`（并与 vLLM 现网 `BaselineModel` 耗时直接对比）。

### M4 — Non-Invasive Plugin 打包 + E2E 验收 + 全自动闭环 CLI
- **新增文件**：`KernelHarness/vllm_loop/{plugin_builder,verifier,loop,cli}.py` + Plugin 加载/回滚单元测试。
- **验收标准**：
  1. `plugin_builder.py` 生成的独立插件目录通过 `PYTHONPATH` + `VLLM_PLUGINS` 成功注入 `vllm 0.34.0`（分别验证 Type A `CustomOp.register_oot` 与 Type B `PostGradPassManager` FX 融合或模块复合路径的单元测试与实机加载）；
  2. `verifier.py` 完成真实 E2E 验收（CUDA Graph 捕获通过、输出/logprobs 门禁校验、性能对比、不达标自动回滚）；
  3. 在 GPU 7 上端到端跑通一条 `python -m KernelHarness.vllm_loop --target targets/vllm/offline_target.py` 完整闭环，生成 `runs/vllm_<ts>/plugin/` 与 `vllm_trace.json`，且 `.venv/bin/pre-commit run` 与 `.venv/bin/pytest -q` 全绿。

---

## 五、关键风险与应对

| 风险 | 应对策略 |
| :--- | :--- |
| **L40S 显存紧（39.7 / 45.5 GiB）** | 严格进程级隔离：vLLM 仅在 Stage 1 与 Stage 5 独立子进程存活，退出后检测 GPU 显存释放再启动 `KernelHarness` 评估/NCU。 |
| **`Qwen3.8-27B-FP8` 加载耗时较长（~30–60s）** | Stage 1 一次收集齐 E2E 基线 + `nsys` + Discovery；单算子级 **Gate 1** 先在毫秒级隔离任务上淘汰所有没跑赢 vLLM `BaselineModel` 的候选，**只有确认单算子显著更快且 CUDA Graph 安全时，才重启 vLLM 跑 Gate 2 E2E 验收**。 |
| **外部 venv `PYTHONPATH` 冲突** | `evaluator.py` 与 `profiler.py` 在 `python_exe != sys.executable` 时仅注入仓库根路径，绝不注入宿主 `KernelHarness/.venv` 的 `site-packages`。 |
| **vLLM Inductor 编译缓存掩盖新 Plugin** | Plugin 每次更新 `manifest.json` / kernel 源码时，为 `VllmInductorPass.uuid()` 绑定代码内容 SHA-256，并为每次 E2E 验收使用独立 `VLLM_CACHE_ROOT` / `TORCHINDUCTOR_CACHE_DIR`，杜绝旧缓存误命中。 |
| **CUDA Graph 下的动态 Shape 兼容** | Task 强制附带 prefill + decode 多档 `get_test_inputs()`，并在评估器里执行真实 `CUDAGraph` 捕获 + 换数 replay 校验，确保注册为 `direct_register_custom_op` 后可在 vLLM Piecewise/Full CUDA Graph 中稳定运行。 |

---

## 六、已确认的细化决策（最终实施基线）

1. **核心层最小通用扩展**：仅在 `evaluator.py`、`evaluator_worker.py`、`profiler.py`、`agent.py`/`optimizer.py`、`cli.py` 新增通用能力（`python_exe` 隔离、`get_test_inputs()` 多 Shape 正确性、`get_benchmark_cases()` 多 Shape 加权测速、`check_cuda_graph` 捕获+换数回放校验、`BaselineModel` 现网基线），零 vLLM 侵入。
2. **双轨 Discovery**：① `CUDA Graph ON + nsys --cuda-graph-trace=node` 获取真实生产 GPU kernel 耗时；② 辅以短 step `torch.profiler` + PostGrad FX dump + Discovery Plugin 精准将 kernel 归因回 `CustomOp`/模块代码行/FX 节点与真实 shapes。
3. **Type B 融合策略**：模块/层方法级非侵入替换与确定性 FX 子图匹配骨架并行，FX pass 强制在 E2E 验收时校验 `match_count > 0`，LLM 聚焦生成纯 Triton kernel。
4. **现网 Triton Warm-start**：Extractor 自动识别目标在 vLLM 中若已为 Triton 实现，直接将其包装为 `--init-kernel` 进入 Phase 2 NCU Roofline 定向调优。
5. **E2E 双阶段计时与门禁**：`targets/vllm/offline_target.py` 分离 prefill-only（`max_tokens=1`）与 decode-heavy（短 prompt + `max_tokens=128`）计时；Gate 2 采用「top-k logprobs 数值误差 + greedy 匹配率」双指标精度门禁，满足单算子显著跑赢 vLLM Baseline、精度通过且 E2E 不退化（`>= 0.0%`）即合入累计 Plugin。
