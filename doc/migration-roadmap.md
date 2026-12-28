# WSE-Lang 前端能力迁移路线图

本文档定义将 [`nalinaly/simpler` (`wse-distensor` 分支)](https://github.com/nalinaly/simpler/tree/wse-distensor) 中的分布式张量/数据流编排能力，以及 [`nalinaly/local_memory_program`](https://github.com/nalinaly/local_memory_program/blob/main/software-analysis/docs/README.md) 中的语言语义与强校验规范，分阶段上移至 `wse-lang` 编译前端的实施步骤。

---

## 1. 设计原则与仓间边界

### 1.1 核心原则

1. **硬件真值唯一**：所有内存空间、存储层级与数据通路约束严格以 [`doc/linx-soc-architecture.html`](./linx-soc-architecture.html) 为准（4 Die × 36 Core = 144 Core，4 PE/Core，寄存器堆 `CELL` 256 KiB / `Shared` 256 KiB，片上 `L1` 100~160 MiB，可选片外 `GM`；**无 `local_dram`**）。
2. **零黑盒优化、无损确定性 Lowering**：框架侧不做任何无法保证性能无损的启发式优化（不自动重分核、不自动搜索通信算法、不静默插入 fallback 路径）；所有分核、搬运、归约与执行策略（`split` / `fused` / `stream`）均由上层显式声明，框架执行确定性、可审计的 1:1 Lowering。
3. **编译期强校验优先（LLM 友好）**：以静态验证为核心价值，在提交仿真/上板前捕获一切分片覆盖、L1 越界、地址重叠、同步死锁、归约违约与硬件通路违规问题，并输出结构化精确定位信息（张量名、阶段名、物理核 ID、字节区间与修复建议），辅助 LLM 高效编写与调试整网。

### 1.2 `wse-lang` 与 `simpler` 的职责划分

| 归属 | 负责内容 | 明确不做 / 裁剪 |
| :--- | :--- | :--- |
| **`wse-lang`（本仓）** | SoC 硬件建模、`DistTensor` / `Shard` / `Layout` / `Partial` / `OrderedPartial` 语义、确定性搬运与归约规划、`split` / `fused` / `stream` 显式 Lowering、整网级编译期强校验与 SRAM 账本、C++ Orchestration 代码生成 | 不做黑盒自动分核、自动拓扑搜索、隐式 fallback |
| **`simpler`（底层运行时）** | 薄运行时 API：HBG 构图与派发、SRAM/GM 分配与窗口绑定、DMA / `WriteWithNotify` / Group Barrier / Shard Channel 执行原语、模拟器执行与 Profiling/Trace | 逐步剥离 `distensor.py` 及高层 `ddf.h` 中的布局推理与规划逻辑 |
| **直接废弃（不迁移）** | — | `local_memory_program` 中依赖 `local_dram` 的 S0 阶段、`elastic prefetch`、`slack window` |

---

## 2. 阶段总览

```mermaid
flowchart LR
    P0["Phase 0 (已完成)<br/>wse.backend<br/>Linx SoC 硬件建模"]
    P1["Phase 1<br/>wse.dist<br/>DistTensor/Shard/Layout/Partial"]
    P2["Phase 2<br/>wse.ddf<br/>MovementPlan & CollectivePlan"]
    P3["Phase 3<br/>frontend IR & codegen<br/>Lowering 到 simpler 薄 API"]
    P4["Phase 4<br/>wse.verify<br/>整网 SRAM 账本 & LLM 诊断"]
    P5["Phase 5<br/>双模型验收 & simpler 瘦身<br/>Qwen3 → DSv4.1 L0-L39"]

    P0 --> P1 --> P2
    P2 --> P3
    P2 --> P4
    P3 --> P5
    P4 --> P5
```

| 阶段 | 状态 | 目标模块 | 关键来源 | 离线可验 |
| :--- | :---: | :--- | :--- | :---: |
| **Phase 0** | 已完成 | `src/wse/backend/` | `doc/linx-soc-architecture.html` + PyPTO `backend/common` | 是 |
| **Phase 1** | 待开展 | `src/wse/dist/` | `simpler/wse/distensor.py` + `local_memory_program` 语义 | 是 |
| **Phase 2** | 待开展 | `src/wse/ddf/` | `simpler` `ddf.h` / `distribution.h` / `reduce.h` / `ordered_reduction.h` / `shard.h` | 是 |
| **Phase 3** | 待开展 | `src/wse/frontend/` + `src/wse/codegen/` | `simpler` `launch_spec.h` / `orchestration_api.h` / `write_notify.h` | 编译离线 / E2E 需 `wsesim` |
| **Phase 4** | 待开展 | `src/wse/verify/` | `local_memory_program` Verifier + DSv4.1 L0–L39 审计逻辑 | 是 |
| **Phase 5** | 待开展 | `examples/` + `tests/` + `simpler` 瘦身 | Qwen3-1.7B 28 层 + DSv4.1 L0–L39 | 需 `wsesim` |

---

## 3. 分阶段详细步骤

### Phase 0：Linx SoC 硬件建模（`wse.backend`）— 已完成

- **已落地文件**：
  - `doc/linx-soc-architecture.html`（硬件架构权威参考）
  - `src/wse/backend/soc.py`（`MemorySpace`、`MemoryScope`、`UnitKind`、`RegFile`、`Mem`、`PE`、`Core`、`Die`、`UnitAccessRule`、`SoC`）
  - `src/wse/backend/backend.py`（抽象 `Backend`、`BackendCapability`、不可变扩展点）
  - `src/wse/backend/registry.py`（线程安全 `BackendRegistry` 与 `BackendConfig`）
  - `src/wse/backend/linx.py`（`LinxMemorySpec`、`LinxSyncSpec`、`LinxTargetSpec`、`LinxBackend`、`create_linx_soc`）
  - `tests/ut/test_backend.py`
- **已提供能力**：
  - 区分寄存器型空间（`CELL` / `Shared`，非字节寻址 `RegFile`）与字节寻址存储（`L1` / `GM`，`Mem`）；
  - 校验核 ID / PE ID、L1 保留区与对齐约束、数据通路可达性（例如 `Vec` 不可直连 `L1`/`Shared`，`Cube` 回写经 `Fixpipe → CELL`）；
  - 支持从 `simpler` 硬件配置 JSON 构造目标规格（如默认 100 MiB L1 与 DSv4.1 160 MiB L1）。

---

### Phase 1：分布式张量与纯静态契约层（`wse.dist`）

> 将 `simpler` 运行时中的 `distensor.py` 上移至本仓，并与 `wse.backend.SoC` 硬件校验深度打通。

- **来源映射**：
  - `simpler`: `python/simpler/wse/distensor.py`、`tests/ut/py/wse/test_distensor.py`
  - `local_memory_program`: `wse_operator_language_requirements.md` 中的 `owner` / `placement` / `reduction_state` 规则
- **目标模块**：`src/wse/dist/`
  - `errors.py`：结构化 `VerificationError`（包含错误码、`tensor`、`stage`、`core`、`offset`、`expected`、`actual`、`hint`）
  - `tensor.py`：`DistTensor`（逻辑身份：`name`、`shape`、`dtype`、`version`）、`Shard`（物理分片：`core`、`offset`、`bounds`、`nbytes`）
  - `layout.py`：`Layout`（完整逻辑覆盖契约、`replicas` 计数、与 `SoC` 联动的物理绑定检查）
  - `partial.py`：`Partial` 与 `OrderedPartial`（未归约中间态、归约轴、参与核有序成员列表、归约算子契约）
- **编译期强校验清单**：
  1. 核 ID 范围、L1 可用区边界（自动扣除 `reserved_bytes`）、字节对齐校验（复用 `SoC.validate_mem_span`）；
  2. 同核多 `Shard` 物理字节区间冲突检测；
  3. 逻辑坐标覆盖完整性校验：精确报出**漏覆盖坐标块**或**非预期重叠坐标**，校验 `replicas` 与逻辑覆盖倍数一致；
  4. `version` / `dtype` / `shape` 跨阶段一致性校验；
  5. 禁止把未归约的 `Partial` 当作完整 `Layout` 直接消费；禁止用无序归约替代 `OrderedPartial` 的确定性 rank 顺序。
- **验收标准**：
  - 纯 Python 离线运行（零 `simpler` 依赖），全量覆盖 `simpler/test_distensor.py` 正反用例；
  - 补充硬件越界、保留区侵占、对齐违规、坐标缺口等单元测试并全部通过。

---

### Phase 2：确定性搬运与归约规划层（`wse.ddf`）

> 将原先嵌在 `simpler` C++ 模板里的几何求交、分片路由与有序归约拓扑规划上移到编译期 Python，产出完全确定、可审计的执行计划。

- **来源映射**：
  - `simpler`: `ddf.h`、`distribution.h`、`reduce.h`、`ordered_reduction.h`、`shard.h`、`docs/zh-cn/design/wse/wse-shard-scheduling.md`、`wse-hbg-write-notify.md`
  - `local_memory_program`: `wse_ir_and_hardware_mapping.md` 中的 `MovementPlan` / `CollectiveDescriptor`
- **目标模块**：`src/wse/ddf/`
  - `movement.py`：`redistribute(src_layout, dst_layout)` —— 对源/目标 `Shard` 坐标做确定性几何求交，产出 `MovementPlan`（每条 `MoveSlice(src_core, src_offset, dst_core, dst_offset, nbytes)`、按目标核聚合的去重 `arrival` 计数、接收端 inbox 表）；
  - `collective.py`：`plan_collective(partial, dst_layout, op)` —— 确定性生成 `CollectivePlan`（`AllReduce` / `ReduceScatter` / `AllGather` / `Broadcast` 的有序 rank 链、chunk 切分、peer table、inplace/workspace 需求）；
  - `lowering.py`：显式 Lowering 模式声明与合法性验证：
    - `split`：本地计算、通信搬运、归约拆分为独立 Task；
    - `fused`：将静态搬运挂载为消费 Block 的 inbox，通信与算子核内融合；
    - `stream`：将具备按 lane/PE 独立发布能力的算子与下游归约流水拼接；
    - **硬规则**：模式必须显式指定；若算子未声明所需发布契约却选择 `fused`/`stream`，编译期直接报错拒绝，不做隐式降级。
  - `plan.py`：确定性计划序列化（导出与 `simpler` `wse_plan.jsonl` 对齐的审计视图）。
- **编译期强校验清单**：
  1. **收发守恒校验**：每个接收核的 `arrival` 期望计数与实际发送 slice 数量严格一致，杜绝 `WriteWithNotify` 死锁或悬空通知；
  2. **同步硬件资源校验**：核对 `LinxSyncSpec` 的每 Die local barrier（16）与 cross-die barrier（8）上限；
  3. **通信缓冲校验**：workspace、peer table、inbox 静态字节需求与对齐检查；
  4. **动态索引显式边界**：对运行时才能确定行号的稀疏检索（如 DSv4.1 128K Retrieval），显式声明为 `RuntimeIndexedTransfer`，只校验静态页表与外框边界，不伪造静态路由。
- **验收标准**：
  - 用 DSv4.1 四个真实边界做离线金标核对：
    - K229 Hidden（80 核 → 40 核，跨核搬运）；
    - K216 Query（64 核按 Head → 80 核按 Token，2 半组 × `replicas=5`）；
    - K18 Window KV（40 核 `OrderedPartial` → `inplace_all_reduce`）；
    - WO Projection（64 贡献核 → 80 核 `ReduceScatter`）；
  - 生成的 `MovementPlan` / `CollectivePlan` 与 `simpler` 现有计划逐核、逐字节一致。

---

### Phase 3：接入 `wse.frontend` IR 与 `wse.codegen`（编译至 `simpler` 薄 API）

> 让 `@wse.orchestration` 将 `DistTensor` 作为一等公民，并将 Phase 2 验证通过的计划确定性编译为调用 `simpler` 底层 API 的 C++ 代码。

- **来源映射**：
  - `simpler`: `launch_spec.h`、`orchestration_api.h`、`write_notify.h`
  - 本仓现有文件：`src/wse/frontend/{ir,interpreter,arguments,kernel}.py`、`src/wse/codegen/{orchestration_cpp,layout_h,kernel_cpp}.py`
- **目标改动**：
  - 扩展 `src/wse/frontend/ir.py`：新增 `DistStage`、`RedistributeOp`、`CollectiveOp`、`SyncEvent` IR 节点；
  - 扩展 `src/wse/frontend/interpreter.py`：支持在 `@wse.orchestration` 中声明与连线 `DistTensor` / `Layout` / `Partial` / `redistribute` / `reduce`；
  - 扩展 `src/wse/codegen/orchestration_cpp.py`：将 `MovementPlan` / `CollectivePlan` 确定性生成 `simpler` 底层 C++ 原语调用（HBG Task/Block、Peer Table、`WriteWithNotify`、Group Barrier、Shard Channel）；
  - 新增 `doc/simpler-runtime-abi.md`：冻结 `wse-lang` 依赖的 `simpler` 最小底层运行时 ABI 契约。
- **编译期强校验清单**：
  1. WSE Chip 参数槽数量上限检查（Tensor slot 与 Scalar slot 上限）；
  2. Kernel 参数方向（`In` / `Out` / `InOut`）与 `DistTensor` 版本写后读（RAW / WAW）一致性检查；
  3. Event / Barrier 依赖闭合性与 DAG 无环检测；
  4. InCore 存储访问路径合法性校验（联动 `SoC.validate_unit_access`）。
- **验收标准**：
  - `wse.Program.emit_sources()` 输出可编译的 C++ 源码；
  - 现有 `tests/ut/`、`tests/simpler_rewrites/` 保持全绿，并在 `wsesim` 环境下跑通新增的分布式算子 E2E 用例。

---

### Phase 4：整网级 Verifier 与每核 SRAM 生命周期账本（`wse.verify`）

> 将 `local_memory_program` 的全栈校验思想与 DSv4.1 40 层常驻的区间审计收拢为统一编译守门员，最大化提升 LLM 编写整网的排错效率。

- **来源映射**：
  - `local_memory_program`: `wse_operator_language_requirements.md`、`wse_ir_and_hardware_mapping.md`
  - `simpler`: DSv4.1 L0–L39 的 `sram_bound` / 活跃区间重建 / 跨层手递手审计逻辑
- **目标模块**：`src/wse/verify/`
  - `sram_audit.py`：按物理核重建全生命周期区间表（权重、私有 Window、激活输入输出、中间 scratch、通信 workspace、runtime 保留区），独立检测任意重叠与越界，输出每核 `peak_bytes`、`min_free_bytes`、`sram_bound`；
  - `dataflow.py`：跨阶段、跨层 `DistTensor` 边界自动对账（上游输出物理核/偏移/版本/replicas 与下游输入严格匹配）；
  - `sync_check.py`：全图通知计数、barrier 成员一致性、死锁环路静态检测；
  - `report.py`：导出机器可读 JSON 与面向 LLM 的精简诊断摘要（错误码 + 阶段 + 物理核 + 冲突地址区间 + 修复建议）。
- **验收标准**：
  - 构造至少 10 类典型整网注入错误测试集（缺 1 个分片、两层 L1 区间撞车、超 L1 可用上限、Group slot 超 16、arrival 差 1、未归约直接消费 Partial、OrderedPartial rank 顺序错位、核 ID 越界、对齐违规、跨核路径违规），Verifier 100% 在提交仿真前精准报错并定位。

---

### Phase 5：双模型迁移验收 & 反向瘦身 `simpler`

> 用两个已验证的真实大模型整网完成无损性与性能回归验收，随后收口 `simpler`。

1. **里程碑 5.1 — Qwen3-1.7B 28 层整网迁移**：
   - 在 `wse-lang` 中使用 `DistTensor` + `wse.ddf` 重写 Qwen3-1.7B 28 层解码编排；
   - 验证 `split` / `fused` / `stream` 三种 Lowering 模式的数值精度与 `device_wall_ns` 对齐 `simpler` 基线。
2. **里程碑 5.2 — DSv4.1 单层（SWA / C2 / C1）→ 40 层常驻（L0–L39）迁移**：
   - 验证 120 活跃核部署、158 MiB/核 L1 生命周期账本、128K Retrieval 动态索引手递手、40 层输出精度与 `device_wall_ns` 零回退。
3. **里程碑 5.3 — `simpler` 反向瘦身**：
   - 在双模型结果与性能完全对齐后，将 `simpler` 侧的 `distensor.py` 及高层布局/规划代码标记弃用并逐步下线，仅保留 `doc/simpler-runtime-abi.md` 约定的薄运行时执行 API。

---

## 4. `simpler` 最小底层 API 边界（草案）

供 Phase 3 冻结与 Phase 5 瘦身时对照：

| 类别 | 留在 `simpler` 的底层原语 | 上移到 `wse-lang` 的编译期能力 |
| :--- | :--- | :--- |
| **硬件与内存** | SRAM/GM 分配、物理窗口句柄、H2D/D2H 拷贝 | `SoC` 硬件建模、每核 L1 区间与峰值水位静态审计 |
| **图与任务** | HBG Task/Block 创建、依赖边连接、Chip 派发与等待 | `@wse.orchestration` 前端 IR、`split`/`fused`/`stream` 显式展开 |
| **点对点通信** | `WriteWithNotify`、Shard Channel、Inbox 绑定执行 | `Layout` 几何求交、`MovementPlan`、收发 `arrival` 计数守恒校验 |
| **集合通信与同步** | Peer Table 下发、Group Barrier、Ordered Reduction 内核执行 | `Partial`/`OrderedPartial` 语义、`CollectivePlan`、Group Slot 上限与无死锁检查 |
| **验证与观测** | 模拟器执行、Chip/PE Swimlane、Memory/Sync Trace | 编译期全链路 `wse.verify` 与 LLM 友好诊断报告 |
