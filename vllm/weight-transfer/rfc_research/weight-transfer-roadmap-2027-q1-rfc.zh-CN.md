# [RFC]：2027 年 Q1 权重更新路线图

[English](weight-transfer-roadmap-2027-q1-rfc.md) | 简体中文

> **讨论草稿。** 计划周期为 2027 年 1—3 月。资料状态核对日期为 2026 年 12 月 22 日。本文提出季度工作方向，不代表宣布支持，也不分配未经确认的负责人。
>
> 参考 [2026 年 Q4 RL 路线图 #19613](https://github.com/vllm-project/vllm-ascend/issues/19613) 的跟踪结构，本 RFC 将 Q1 权重更新工作划分为九项：Direct Reload、可复用 E2E 测试、sharded RDT、M2N、LoadPlan、多来源广播、草稿模型更新、Weight Checker 和 LoRA 更新。详细设计继续保留在各项对应的 RFC 中。
>
> 本文译自英文稿的[九项工作修订版 `3f78074`](https://github.com/Liccol/ref-doc/commit/3f78074a3eb4e532321361d1c5392d55e4d03543)，保留原文的资料快照和支持边界。

## 背景与动机

RL 训练任务会在训练过程中持续更新 rollout 引擎。一次成功的同步必须传递预期的策略版本，重建 NPU 算子实际使用的运行时状态，并使下一轮 rollout 使用该版本。仅完成传输，不能证明更新正确。

Q1 工作面向三个需求：支持更多更新流程，通过适合的传输方式和计划加载降低同步开销，以及降低模型测试覆盖的维护成本。九项工作各自具有独立的交付内容和验收标准。事务一致性、失败处理、图安全和性能测量是各项工作内部需要满足的要求。

当前已有合入基础：[HCCL 继承上游实现 #18944](https://github.com/vllm-project/vllm-ascend/pull/18944)、[BF16 Qwen Direct Reload #22493](https://github.com/vllm-project/vllm-ascend/pull/22493)，以及[草稿模型 IPC ACLGraph 测试 #24745](https://github.com/vllm-project/vllm-ascend/pull/24745)。这些 PR 已合入，不代表所有模型、打包模式、拓扑和配套版本组合都已通过验收。Q1 在现有基础上扩展和验证。

## 原则与范围

- **复用上游编排。** 通用规划、加载和生命周期行为由上游实现；Ascend 保留 NPU 格式、stream、IPC 映射和通信方面的设备适配。选择接口前，分别核对当前 main 和受支持的 release 配套。
- **明确生命周期职责。** 传输负责载荷交付和 buffer 生命周期；reload 负责 checkpoint 表示到运行时表示的转换；sleep/wake 负责内存回收。恢复时，必须先确认旧的写入操作已经停止，再开始修复性更新。
- **准确声明支持范围。** 记录模型、精度、reload 模式、传输方式、打包模式、并行配置、硬件和软件版本。减层模型或被跳过的组合不能视为全模型验收。
- **更新必须可观测。** 使用可以区分的新旧载荷和独立参考结果。如果声明支持复用原图，必须保留原图所引用的存储。
- **实测受影响的路径。** 报告更新耗时、推理暂停时间和内存开销。不能仅凭 loader 调用减少、共享 handle 或采用新传输方式，就推断存在收益。

本路线图覆盖全量权重更新，以及 RL LoRA 中的 adapter 同步部分。通用 sleep-mode 优化、路由回放、batch invariance，以及仅面向 serving 的 LoRA 算子继续由各自路线图跟踪。跨生命周期的集成测试属于本文范围。任意模型结构变更、使用部分写入权重并发推理、自动回滚，以及从失败 bucket 断点续传，不属于 Q1 承诺。

## 拟议工作：Q1 九项工作流

### 1. 支持 Direct Weight Reload

跟踪：[#22836 — 支持 Direct Weight Reload](https://github.com/vllm-project/vllm-ascend/issues/22836)。

- 复用上游 Direct Reload 的 checkpoint 布局记录、可写视图，以及 start/finish 生命周期。适配 Ascend 物理格式和加载后处理，同时保留图所引用的存储与 loader 元数据。
- 完成 BF16 target 模型路径，先验证 A3 上完整的 Qwen3 dense/MoE，再扩展至 Qwen3.5 文本骨干。逐步验证融合 MC2/MegaMoE 以及其他模型专属的派生状态。
- 覆盖声明支持的 HCCL/IPC、packed/unpacked、eager/graph 组合。对应的不使用 sleep 的路径可用后，再增加 sleep 集成。保留 Layerwise 回归覆盖；量化适配按各自的范围验收。

**Q1 交付：** 形成通过验收的 Direct Reload 配置，提供独立冷加载对照、多轮不同权重更新，以及适用时的存储保持和原图复用证据。

### 2. 重构 E2E 测试，增强复用能力

跟踪：[#27539 — 可复用的模型覆盖](https://github.com/vllm-project/vllm-ascend/issues/27539)。

- 分离模型描述、有序元数据、合成权重载荷生成、checkpoint 准备和场景选择。复用公共行为，同时保留模型专属的布局、buffer 和设备放置方式。
- 对语义一致的参考结果生成和更新验证步骤进行复用。保留不同传输方式在 sleep/wake、rank 协调、超时和资源清理方面的要求。
- 明确不同权重更新检测、旧权重恢复、重复性、draft 隔离和图检查的目的。重构过程中保持已有覆盖；更新序列变更与 CI 扩展分别审查。

继续推进现有的 [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 和 [#27263](https://github.com/vllm-project/vllm-ascend/pull/27263) 系列。

**Q1 交付：** 新增模型主要通过补充模型/权重源描述和选择场景完成。证明测试收集及载荷行为保持一致，并对重构路径开展有代表性的 NPU 回归。

### 3. 通过 HIXL 支持 sharded RDT

跟踪：[#26950 — Ascend 上的分片 Ray Direct Transport](https://github.com/vllm-project/vllm-ascend/issues/26950)。

- 通过 Ascend HIXL 接入上游 `sharded_rdt` 流程：发布训练权重，暴露已注册的源内存，由推理 worker 拉取所需切片。
- 复用上游 ownership、bucket 调度、目标规划和 reload 行为。协同推进发布、拉取/reload、验证三个部分，即 [#24879](https://github.com/vllm-project/vllm-ascend/pull/24879)、[#24880](https://github.com/vllm-project/vllm-ascend/pull/24880) 和 [#24881](https://github.com/vllm-project/vllm-ascend/pull/24881)。
- 验证内存注册生命周期、描述符边界、读取完成确认和本地接收槽位复用。只有确认远端读取完成，才能释放源内存；目标端本地拷贝的完成时序需单独保护。

**Q1 交付：** 在明确的 trainer/rollout 拓扑下，完成多轮不同权重验证，并提供与 packed HCCL 对比的可复现基准。初始化和稳态成本分别报告，包含 gather、打包、传输、reload 和内存使用。

### 4. 支持 HCCL M2N 权重传输

跟踪：[#25611 — HCCL M2N 分片感知后端](https://github.com/vllm-project/vllm-ascend/issues/25611)。

- 提供 `hccl_m2n` 路径，在分片布局不同的 M 个训练 rank 和 N 个 rollout rank 之间重分布权重。
- 复用上游 M2N 控制面和加载契约，将载荷传输适配为 HCCL。协同推进底层 P2P 绑定、引擎集成和可选的打包批处理。
- 验证源端/目标端规划一致性、rank 本地切片、collective/P2P 顺序、受支持的 dtype 和物理格式、direct/staged/fallback 目标，以及异步 buffer 生命周期。

**Q1 交付：** 完成选定 M-to-N 拓扑的正确性和性能验证，再按实际验证结果扩展布局。明确不支持的 PP/EPLB 等组合。sharded RDT 和 M2N 独立推进，互不作为合入前置条件。

### 5. 接入公共 LoadPlan

跟踪：**暂无独立 Ascend issue**。上游参考包括[公共 LoadPlan #65235](https://github.com/vllm-project/vllm/pull/65235)、[基于 pieces 的探索 #68065](https://github.com/vllm-project/vllm/pull/68065)，以及 [M2N 接入 #71384](https://github.com/vllm-project/vllm/pull/71384)。

- 复用公共 planner，将 checkpoint tensor 解析为运行时目标位置、切片、类型转换和 loader fallback，避免每个后端重复实现模型加载逻辑。
- 优先接入普通 HCCL；调研 NPU IPC 的 API 和所有权要求；M2N、sharded RDT 后端具备条件后，再接入公共计划。
- 将计划限制在对应模型/会话内，重新初始化时清理已失效的前提。验证直接写入、类型转换、fallback、元数据变化和多轮更新。IPC 和 packed 路径需保留 stream 顺序及源 buffer 所有权约束。

**Q1 交付：** 按后端列出接入矩阵、模型正确性结果，以及更新/暂停时间、峰值内存和 direct/fallback 数据量的实测结果。明确列出 IPC 对 API 的依赖。LoadPlan 的加载收益必须由实验建立，广播字节量不会因此自动减少。

### 6. 支持多来源 HCCL 广播

跟踪：**暂无独立 Ascend issue**。已有实现参考：[PR #20419](https://github.com/vllm-project/vllm-ascend/pull/20419)。

- 允许不同训练 rank 分别广播自己拥有的参数，覆盖非零来源 rank 和训练端分 stage 的场景。
- 复用上游 ownership 规划和来源 rank 映射。未指定 ownership 时，保留默认由 rank 0 发送的行为。
- 验证非连续/非零来源 rank、多个 owner、非发送 rank 的 gather 参与、collective 顺序一致性，以及 packed/unpacked 执行。

**Q1 交付：** 多 trainer 模型测试使用可区分的载荷，验证更新后推理正确，同时保留单来源回归。本项扩展普通广播，M2N 分片重分布仍由第 4 项负责。

### 7. 支持草稿模型权重更新

跟踪：[#25794 — 草稿模型权重更新支持](https://github.com/vllm-project/vllm-ascend/issues/25794)。

- 面向选定的 MTP/EAGLE3/DFlash/DSpark 配置，补齐 HCCL/IPC 的 target/draft 会话选择、更新生命周期和清理。
- 处理共享 embedding/LM head、多批次更新完整性、draft 派生状态，以及 level-2 sleep 前后仅更新 target 的行为。在支持时，单独验证 target/draft 配套的磁盘 reload。
- 覆盖仅更新 target、仅更新 draft 和交替更新。固定 target 时执行 `D0 -> D1 -> D0`，检查 draft tensor/提议结果、各 rank 状态，以及原图引用存储的保持情况。

**Q1 交付：** 明确草稿模型/传输/打包组合矩阵，并提供真实推理证据。仅检查最终 target token，不能证明 draft 已更新。Weight Checker 接入由第 8 项独立跟踪。

### 8. 扩展 Weight Checker 覆盖

基础：[Ascend NPU 支持 #18500](https://github.com/vllm-project/vllm-ascend/pull/18500) 已合入。后续参考：上游 [target/draft/both 选择 #68642](https://github.com/vllm-project/vllm/pull/68642) 和[多 worker 重置协调 #69514](https://github.com/vllm-project/vllm/pull/69514)。

- 复用上游 checker API 和 checksum 工具；受支持的配套具备能力后，适配 target/draft/both 校验范围选择。
- 验证 worker/rank 身份、每轮状态重置、多 worker 协调，以及 checksum 基线与预期载荷版本的对应关系。
- 在真实 NPU 路径执行 checksum/reset/update/compare。确认选定模型范围内的错误、遗漏或陈旧权重可被发现，上一轮结果不能代替下一轮校验。

**Q1 交付：** 针对声明的 worker/传输配置，提供明确的 target 和 draft checker 用例。说明破坏性 reset 操作及恢复要求。参数 checksum 是对派生状态、图和推理检查的补充，不能证明这些属性，也不代表覆盖 LoRA。

### 9. 支持 LoRA 权重更新

跟踪：[#25798 — RL 后训练的 LoRA 支持](https://github.com/vllm-project/vllm-ascend/issues/25798)；上游 [#70525](https://github.com/vllm-project/vllm/issues/70525)。

- 适配上游内存 adapter 更新流程，先选定一条 HTTP 或 IPC 路径，再通过独立验证扩展至其他受支持的传输方式。
- 明确同名 adapter 连续替换、adapter 版本/身份、prefix cache 行为和失败处理，确保后续推理使用新 adapter。
- 将启用 LoRA 时的 base 权重 reload 作为独立场景验证。复用已有 adapter 加载和模型映射；仅服务于 serving 的算子/模型扩展由各自范围跟踪。

**Q1 交付：** 可运行的 RL 示例流程和模型 E2E 覆盖，使用可区分的 adapter 版本，并验证缓存行为正确。明确记录已支持的更新入口和剩余缺口。

## 工作汇总

| 编号 | Q1 工作项 | 跟踪 | 主要交付 |
| --- | --- | --- | --- |
| 1 | Direct Reload | [#22836](https://github.com/vllm-project/vllm-ascend/issues/22836) | 通过验收的模型/运行时/传输配置 |
| 2 | E2E 重构与复用 | [#27539](https://github.com/vllm-project/vllm-ascend/issues/27539) | 可复用的模型元数据、载荷准备和验证 |
| 3 | sharded RDT / HIXL | [#26950](https://github.com/vllm-project/vllm-ascend/issues/26950) | 接收端驱动的分片更新及实测对比 |
| 4 | HCCL M2N | [#25611](https://github.com/vllm-project/vllm-ascend/issues/25611) | 分片感知的 M-to-N 重分布 |
| 5 | LoadPlan | 暂无独立 Ascend issue | 适用后端的公共计划加载 |
| 6 | 多来源广播 | 暂无独立 Ascend issue；[PR #20419](https://github.com/vllm-project/vllm-ascend/pull/20419) 为实现参考 | 基于 ownership 的多训练 rank 广播 |
| 7 | 草稿模型更新 | [#25794](https://github.com/vllm-project/vllm-ascend/issues/25794) | target/draft 独立同步及模型验证 |
| 8 | Weight Checker | 已合入基础 [#18500](https://github.com/vllm-project/vllm-ascend/pull/18500)；后续上游工作见前文 | 范围选择、每轮重置和分布式校验 |
| 9 | LoRA 更新 | [#25798](https://github.com/vllm-project/vllm-ascend/issues/25798) | 内存 adapter 更新及缓存正确的推理 |

## 依赖与 Q1 规划

- Direct Reload 和 E2E 复用提供公共基础。增量测试重构必须保留已有断言和受支持的组合。
- sharded RDT 与 M2N 可以独立推进。各自的公共 LoadPlan 接入依赖对应后端和配套上游接口；普通 HCCL LoadPlan 无需等待这两个后端。
- 多来源广播是普通 HCCL 的独立能力，其 ownership 路由可以独立于 M2N 验证。
- 草稿同步和 Weight Checker 分别交付；两者的联合测试依赖 target/draft 校验范围选择能力。LoRA 更新接入依赖选定的上游 adapter API。
- 在 RFC 讨论中确定负责人、具体模型/拓扑和月度里程碑。Q1 结束时公布通过验收的配置、尚未解决的依赖，以及明确转入 Q2 的事项。上文编号不代表优先级，也不代表串行实施顺序。

## 验证与验收

每项能力变更都应公布实际测试的 Ascend commit、配套 vLLM commit/tag、硬件、模型/checkpoint 来源、精度、拓扑、reload/graph 设置、命令和结果。区分本地 NPU 实测、CPU/mock 测试、作者报告和 CI。

- **正确性：** 为不同载荷准备独立冷启动参考，检查相关运行时 tensor 和后续推理，包括更新后的缓存失效/版本行为。使用 `A -> B` 检测陈旧更新，使用 `A -> B -> A` 验证恢复；验证重复性时保留重复 A 的场景。为选定算子明确数值容差。
- **图与 sleep：** 声明支持原图复用时，提供对应证据并检查保留的运行时地址；sleep 各级别分别报告。磁盘 reload 用于定位模型转换问题，不能代替传输验收。
- **失败与时序：** 按适用范围覆盖部分传输、finalize 失败、rank 退出、响应丢失和 buffer 复用。确认旧写入操作不会与修复性更新竞争。说明有界清理方式或必须重启的边界。
- **性能与资源：** 使用相同硬件、软件、模型、拓扑和负载进行比较。初始化/首次更新成本与稳态成本分别报告，同时记录端到端更新和暂停时间、设备/主机或已注册内存的峰值，以及 direct/staged/fallback 数据量。记录重复次数和波动；默认行为变更前，根据测量结果确定阈值。
- **CI 成本：** 保留规模较小、便于诊断的 PR 门禁测试子集，以及更广的定期模型覆盖。只有载荷、模型、执行设置和软件一致时，才复用已验证的 fixture。被禁用的组合需关联负责人和 issue；恢复覆盖应以证据为依据，并单独决定。

涉及 Weight Transfer 行为变更的 PR，合入前必须在简介或评论中提供：使用最新分支代码，在本地对该能力支持的 IPC/HCCL 及 packed/unpacked 组合完成模型测试的记录。明确真正的能力限制及原因，未测组合仍属于缺口。相关生产代码变化后，补跑受影响的验证。M2N/RDT 还需要各自后端的独立验收。

事务与恢复要求落实在受影响的各项工作中：不完整权重不能用于服务请求；所有必需 worker 必须完成预期版本；恢复时必须先停止或重启旧写入方，再进行完整修复性更新。遵循已有的[事务契约 #16322](https://github.com/vllm-project/vllm-ascend/issues/16322) 和[失败跟踪 #22140](https://github.com/vllm-project/vllm-ascend/issues/22140)。自动回滚和 bucket 级断点续传不在本文拟议保证范围内。

## 需要讨论确认的事项

1. 确认首批 BF16 模型/拓扑矩阵，以及 Q1 哪些配置需要完成全模型验收。
2. 为 LoadPlan 和多来源广播建立独立跟踪 issue，并确认上游接口依赖。
3. 确定首个 M2N 拓扑和 HIXL 部署，分别落实负责人和验收记录。
4. 确定各工作流负责人、硬件资源、PR 门禁与定期测试预算，以及性能标准。

九项工作的职责归属和验收分别维护。代码复用应基于相同职责和行为，传输特有的时序和模型专属状态保持明确。

## 反馈与跟踪

建议反馈期为 issue 发布后的两周，不从本草稿准备日期起算。第一周确认范围和依赖；第二周确认负责人、验证资源和里程碑。

每月检查进展。只有同时关联实现和验收证据，才能将工作标记为完成。更新已有子 RFC，避免重复维护详细设计或过时的 PR 清单。未完成事项转入 Q2 时，需写明原因和下一步行动。

CC：Weight Transfer、RL、模型加载、NPU 运行时、ACLGraph、量化、投机解码、LoRA 和 CI 的维护者及贡献者。具体负责人在讨论中确认。

## 资料状态与修订记录

- 资料检索确认，Liccol 在 `vllm-project/vllm-ascend` 中撰写的两篇直接相关 Weight Transfer RFC 为 #22836 和 #27539。文中其他关联 RFC 保留各自原作者和工作范围。
- 在资料快照日期，#26932 为 open、已就绪待评审；#27263 为 open draft。#27539 中“两者均为 draft”的描述早于该状态变化。#20419、#23467 和上游 #68065 仍为 open draft；上游 #65235、#71384 已合入。这些是资料状态核对，不代表重新完成了模型验证。
- HIXL 工作以 #26950 及其 #24879 -> #24880 -> #24881 系列为推进依据，不再将较早的 #21013 draft 作为唯一实施计划。

| 修订 | 日期 | 变更 |
| --- | --- | --- |
| 英文初稿 | 2026-12-22 | 将 #22836、#27539 整合为 Q1 路线图，映射早期 T1–T9，核对关键资料状态，并增加建议里程碑和验收要求。本任务未发布上游 issue。 |
| 范围修订 | 2026-12-22 | 按用户明确的九项工作及顺序重新组织。拆开 sharded RDT/M2N、草稿更新/Weight Checker；LoadPlan 和多来源广播独立成项，未编造 issue 编号。恢复要求归入公共验收，移除未确认的优先级和月度排期。 |
| 中文翻译 | 2026-12-22 | 基于英文稿 `3f78074` 增加完整中文译稿，保留九项工作、交付、依赖、验收和资料状态；建立中英文互链。 |
