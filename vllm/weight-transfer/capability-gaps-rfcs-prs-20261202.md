# vLLM Ascend 权重更新能力差距与 RFC 及 PR 清单

截至 2026 年 12 月 2 日，后续工作主要分为三类：**Ascend 设备与模型适配、上游配套升级后的继承、尚未合入方案的调研**。已有 Direct、HCCL/NPU IPC、草稿更新、Weight Checker 和 Sleep 基础，不应把这些整项重新列为缺失能力。

近期优先完成 BF16 模型的 Direct 后处理与 `HCCL/IPC × unpacked/packed` 验收，再推进 LoadPlan 和分片传输。草稿/投机推理保持第二优先级，低精和在线量化保持第三优先级。下文不纳入明确废弃的 RFC，也不把旧 PR 的未合入重复实现单列为新任务。

## 1 核对基线与状态口径

| 对象 | 本次核对版本 |
| --- | --- |
| 官方 vLLM main | [`1da077fd14`](https://github.com/vllm-project/vllm/commit/1da077fd14d47ca4e82d2329d22891b9c8a24ffc) |
| 官方 vLLM Ascend main | [`fa3e6b7021`](https://github.com/vllm-project/vllm-ascend/commit/fa3e6b70219b2bda7c2da01e4ad3e0484129f467) |
| Ascend 官方验证的 vLLM 提交 | [`c410543d9f`](https://github.com/vllm-project/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15)，取自 [配套文件](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/.github/vllm-main-verified.commit) |

“Merged”以 GitHub PR 的 `merged_at` 为准；“Open 非 Draft”只表示 PR 尚未合入且未设为草稿，不表示审查或验收通过。“需要调研”包含上游 Draft、非 Draft 但未合入、仅有 RFC，以及尚未确认 NPU 可复用性的后端。

配套差距通过 PR merge commit 是否为 `c410543d9f` 的祖先核对。它说明当前官方验证基线是否包含该变更，不等于升级后必须在 Ascend 再实现一份。当前 vLLM main 与当前 Ascend main 也不能直接视为已经验证的可运行组合。

本次结论来自固定提交的代码、文档、测试定义和 PR 元数据；作者测试记录与本次实测分开理解。本次未运行 NPU 模型实验。

## 2 Ascend 当前仍需适配或完成验收的能力

| ID | 能力与具体缺口 | vLLM 来源及当前状态 | Ascend RFC 与已有 PR | 建议动作 |
| --- | --- | --- | --- | --- |
| A1 | **Direct 下 fused MC2/MegaMoE 的 BF16 专家权重**。main 明确要求关闭 fused MC2；强制 NZ、expert tensor list 的生命周期尚未随基础 Direct 一并交付。 | [#54477](https://github.com/vllm-project/vllm/issues/54477)；Direct 核心 [#64336](https://github.com/vllm-project/vllm/pull/64336)、参数保留 [#62407](https://github.com/vllm-project/vllm/pull/62407)、派生值 refill [#64692](https://github.com/vllm-project/vllm/pull/64692) 已合入。CUDA Muse MegaMoE 的专门修复 [#69037](https://github.com/vllm-project/vllm/pull/69037) 仍 Open，不能当成完整可继承实现。 | RFC [#22836](https://github.com/vllm-project/vllm-ascend/issues/22836)；基础 [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493) 已合入；扩展 [#23430](https://github.com/vllm-project/vllm-ascend/pull/23430) Draft；我们的 [#22615](https://github.com/vllm-project/vllm-ascend/pull/22615) Draft。 | 继续收敛到独立专家后端 PR，保留实际强制 NZ 的必要存储处理；补齐最新 head 的四条传输验收。 |
| A2 | **BF16 模型专用后处理扩散**。已有具体待合入点：DeepSeek V4 的 `wo_a` 2D→3D storage、Step5 融合 shard 每轮清理/完整性、Kimi KDA 重打包；若训练侧更新 Engram 表，还需修复 host-offload 对新 payload 的加载。不能以 Qwen 基础通过推导这些路径都已覆盖。 | 依托 [#64336](https://github.com/vllm-project/vllm/pull/64336)、[#64692](https://github.com/vllm-project/vllm/pull/64692)、完整性 [#65799](https://github.com/vllm-project/vllm/pull/65799)。**NPU 专有后处理没有一一对应的 vLLM PR**，不可给每个本地修复虚构来源。 | RFC #22836、事务 RFC [#16322](https://github.com/vllm-project/vllm-ascend/issues/16322)；[#23650](https://github.com/vllm-project/vllm-ascend/pull/23650) Open、[#23828](https://github.com/vllm-project/vllm-ascend/pull/23828) Draft、[#22064](https://github.com/vllm-project/vllm-ascend/pull/22064) Open、[#22162](https://github.com/vllm-project/vllm-ascend/pull/22162) Open。 | 按模型拆交付，分别核对实际读取的 runtime tensor、原图 replay、A→B→A 和冷启动对照；不重复已有 PR。已有模型修复中包含 layerwise 回归，不能据此认定每个 PR 都已完成 Direct 验收。 |
| A3 | **Direct 四条传输路径的持续验收**。两种 transport 和 packed helper 已存在，但 Qwen 回归目前仅对 unpacked 枚举 Direct；packed 仍共享 skip。这里首先是验收与回归缺口，不能表述为“没有 packed 实现”。 | Direct [#64336](https://github.com/vllm-project/vllm/pull/64336)；新 packed 协议 [#68043](https://github.com/vllm-project/vllm/pull/68043) 已合入，但后者晚于 Ascend 配套。 | RFC #22836、RL 测试 RFC [#12073](https://github.com/vllm-project/vllm-ascend/issues/12073)；公共 packed 复用 [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676) 已合入；#22615 Draft；IPC 进一步复用 [#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) Draft。 | 明确配套和每轮加载 stream；分别启用 Direct packed 测试并消除真实失败后解除 skip。旧 skip 关联的 [#18763](https://github.com/vllm-project/vllm-ascend/pull/18763) 针对 v0.30.0，不能直接算 main 修复已完成。 |
| A4 | **HCCL 数据面接入 LoadPlan**。当前 HCCL receive 直接调用 `model.load_weights`，没有消费计划；仅继承 NCCL 类不代表 HCCL 已使用计划加载。 | RFC [#64418](https://github.com/vllm-project/vllm/issues/64418)；核心 [#65235](https://github.com/vllm-project/vllm/pull/65235) 已在配套中；计划写入优化 [#67836](https://github.com/vllm-project/vllm/pull/67836) 已合入、晚于配套。计划式 packed [#68065](https://github.com/vllm-project/vllm/pull/68065) 仍 Draft。 | #22836 将 `use_load_plan` 排除在初期支持范围；本次未检索到独立 HCCL LoadPlan 实现 PR。 | BF16 Qwen dense→MoE 小原型，复用 TraceTensor/plan，不手写 loader 分片；测 direct/fallback 字节量、更新耗时和峰值。**已合入核心可适配，计划式 packed 另标需要调研。** |
| A5 | **普通 HCCL broadcast 的多训练来源 rank**。当前只允许通信组 rank 0 发送；训练侧各 PP stage/owner 分别作为来源尚未支持。此限制不等于所有推理 PP 都不支持。 | 每轮来源 rank [#62557](https://github.com/vllm-project/vllm/pull/62557)、ParamMeta ownership/layout [#63256](https://github.com/vllm-project/vllm/pull/63256) 已合入且在配套内；来源 RFC [#63215](https://github.com/vllm-project/vllm/issues/63215)。 | 基础后端 RFC [#9406](https://github.com/vllm-project/vllm-ascend/issues/9406)、#22836；未检索到独立实现该扩展的 main PR。 | 与 M2N 分开立项；按真实 trainer PP 需求决定是否先补普通 broadcast 多来源。使用 owners 合约，验证非发送 rank 的 gather 参与。 |
| A6 | **HCCL M2N：训练/推理不同布局的 shard 直传**。main 只有普通 HCCL 和 sparse HCCL，没有注册 `hccl_m2n`。 | RFC [#46439](https://github.com/vllm-project/vllm/issues/46439)；核心 [#51520](https://github.com/vllm-project/vllm/pull/51520)、逐参数源布局 [#60934](https://github.com/vllm-project/vllm/pull/60934) 已合入且在配套内。分区 source group [#62853](https://github.com/vllm-project/vllm/pull/62853)、rank-local 目标 [#60949](https://github.com/vllm-project/vllm/pull/60949)、逐参数目标布局 [#63216](https://github.com/vllm-project/vllm/pull/63216) 均未合入，**这些扩展需要调研**。 | 未检索到专门的 Ascend M2N RFC；[#23466](https://github.com/vllm-project/vllm-ascend/pull/23466) 底层 binding/planner、[#23467](https://github.com/vllm-project/vllm-ascend/pull/23467) engine 均 Draft；另有较早 [#22732](https://github.com/vllm-project/vllm-ascend/pull/22732) Draft。 | 已有开发，应协同收敛；先适配上游已合入合约，再评估未合入扩展。#23467 声明为三部分中的第二部分，本次未确认第三部分 PR，不能推定三部分均已提交。 |
| A7 | **NPU 上的 RDT/HIXL pull 数据面**。main 尚无相应 HIXL WT 后端交付。 | P2P RDT [#43375](https://github.com/vllm-project/vllm/pull/43375) 已合入且在配套内；LoadPlan sharded RDT [#68038](https://github.com/vllm-project/vllm/pull/68038) Open 未合入。 | [#21013](https://github.com/vllm-project/vllm-ascend/pull/21013) Draft 已实现 HIXL `sharded_rdt` 方案；未检索到专门的该 weight-transfer RFC。异步 EPLB 的 HIXL RFC 属于不同数据面，不能充当本项交付。 | **已有实现但需要调研/验收**，先核对其依赖的上游 PR 版本、HIXL 资源与持久 buffer 约束；不能直接替换 NCCL→HCCL 即宣称完成。 |
| A8 | **草稿模型更新的 Direct 与传输验收边界**。HCCL draft 基础已具备；IPC 文档标为未验证，packed 测试跳过，DeepSeek MTP/DSpark 测试整个模块暂跳过。 | runtime draft 更新 [#46725](https://github.com/vllm-project/vllm/pull/46725) 已合入且在配套内。Direct split-load/PWAL 后续 [aoshen02#166](https://github.com/aoshen02/vllm/pull/166) 仍为个人仓 Draft；不是官方 vLLM 已合入实现。 | RFC #22836 的第二优先级；HCCL draft [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205) 已合入；[#23930](https://github.com/vllm-project/vllm-ascend/pull/23930) Open，调整测试目录并以驱动版本条件替代 DeepSeek 无条件 skip，仍保留 packed skip。 | 先恢复现有 HCCL 回归，再验证 IPC、packed、target/draft 交替更新和共享参数。文档限定 PP=1/NZ 关闭；PP>1 应单独调研，不能仅凭 Ascend 限制就认定上游已有完整支持。 |
| A9 | **在线量化与低精 Direct 的统一加载契约**。已有低精推理或局部在线量化不代表 BF16 输入→量化 runtime→多轮 Direct 已完整对齐。 | Direct 在线量化 [#65802](https://github.com/vllm-project/vllm/pull/65802)、重定量化峰值优化 [#68171](https://github.com/vllm-project/vllm/pull/68171) 已合入但晚于配套；OOT quant config [#64056](https://github.com/vllm-project/vllm/pull/64056) 已合入且在配套内。 | 在线量化 RFC [#22067](https://github.com/vllm-project/vllm-ascend/issues/22067)；[#21987](https://github.com/vllm-project/vllm-ascend/pull/21987) Open；MXFP8 reload [#22941](https://github.com/vllm-project/vllm-ascend/pull/22941) Open、SFA [#24100](https://github.com/vllm-project/vllm-ascend/pull/24100) Draft、MLA [#24111](https://github.com/vllm-project/vllm-ascend/pull/24111) Open。[#22712](https://github.com/vllm-project/vllm-ascend/pull/22712) 已关闭未合入，不能算交付。 | 保持第三优先级。分别验证预量化更新和 BF16 在线量化，不恢复已撤下的 BF16 可选 NZ/PD 扩展；按实际量化 kernel 的 storage/scale 消费路径适配。 |

### 2.1 关键代码证据

| 结论 | 当前 main 的固定代码位置 |
| --- | --- |
| Direct 拒绝 fused MC2/MegaMoE | [`platform.py:1350`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/vllm_ascend/platform.py#L1350-L1361) |
| HCCL 接收仍走普通 loader | [`hccl_engine.py:143`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/vllm_ascend/distributed/weight_transfer/hccl_engine.py#L143-L173) |
| HCCL sender 仅 rank 0 | [`hccl_engine.py:293`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/vllm_ascend/distributed/weight_transfer/hccl_engine.py#L293-L314) |
| BF16 `wo_a` 后处理重新赋值 | [`linear.py:118`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/vllm_ascend/ops/linear.py#L118-L121) |
| Engram loader 未消费 `loaded_weight`，转而读取绑定 checkpoint | [`embedding.py:406`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/vllm_ascend/models/deepseek_v41/engram/embedding.py#L406-L411) |
| Direct Qwen 回归仅枚举 unpacked | [`case.py:480`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/tests/e2e/common/rlhf/weight_transfer/case.py#L480-L489) |
| packed skip 的共享原因 | [`case.py:311`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/tests/e2e/common/rlhf/weight_transfer/case.py#L311-L321) |
| DeepSeek draft 整体 skip | [`test_deepseek_hccl.py:15`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/test_deepseek_hccl.py#L15-L23) |
| HCCL draft/IPC 未验证及 PP/NZ 边界 | [`rl.md:241`](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/docs/source/user_guide/feature_guide/rl.md#L241-L252) |

## 3 配套升级后优先继承的增量

下列 PR 已进入官方 vLLM main，但均不在当前 Ascend 官方验证提交 `c410543d9f` 中。公共逻辑优先由上游提供；任务应写成“配套后对齐并验证”，而不是全部列为新建 NPU 功能。

| 能力 | vLLM PR | Ascend 工作边界 |
| --- | --- | --- |
| `VLLM_RELOAD_MODE=auto` 默认选 Direct | [#68041](https://github.com/vllm-project/vllm/pull/68041) Merged | 继承模式选择；检查 NPU 兼容性拒绝条件与实际选中模式一致。当前平台 guard 仅匹配字面量 `direct`，升级后要核对 auto 的行为。 |
| 参数级完整性与 padding 初始化 | [#65799](https://github.com/vllm-project/vllm/pull/65799)、[#67563](https://github.com/vllm-project/vllm/pull/67563) Merged | 继承通用计数和 `fill_on_reload`；只补融合 shard/expert 等真实未覆盖语义。参数级覆盖不代表每个 shard 都覆盖。 |
| NCCL/IPC 统一 packed chunk 协议与大 tensor 分段 | [#68043](https://github.com/vllm-project/vllm/pull/68043) Merged | 对齐 NPU metadata、分段、对齐与 stream 契约；已有 packed 实现不等于已经采用新 wire format。 |
| 单 rank unpacked IPC 发送前同步 | [#68578](https://github.com/vllm-project/vllm/pull/68578) Merged | 检查升级后的公共发送方法与 NPU override 的同步分工。当前 NPU gather 的单 rank 早退是需要核对的位置；本次未实测证明 NPU 竞态。 |
| finish 时显式 baseline 校验 | [#59371](https://github.com/vllm-project/vllm/pull/59371) Merged | 继承前端和公共 finish 校验，验证 NPU 参数 checksum 与失败保持暂停。基本 Weight Checker 已存在。 |
| loader sleep/wake/reload hooks | [#57011](https://github.com/vllm-project/vllm/pull/57011) Merged | 检查 NPU worker/runner override 是否经过必要 hook。Sleep1/2 已有实现，不应因此重新立项整个 Sleep。 |
| sparse_disk 与 sparse 通信扩展点 | [#69112](https://github.com/vllm-project/vllm/pull/69112)、[#70341](https://github.com/vllm-project/vllm/pull/70341) Merged | `sparse_hccl` 已存在；先判断 disk delta 的设备通用性，验证后复用。通信 hook 可用于精简已有 sparse HCCL，不预设需要新造 backend。 |
| Rust gRPC token 版本区间 | [#70674](https://github.com/vllm-project/vllm/pull/70674) Merged | 前端配套后验证。基础版本标签、Python/OpenAI 输出区间 [#49040](https://github.com/vllm-project/vllm/pull/49040)、[#59582](https://github.com/vllm-project/vllm/pull/59582)、[#61347](https://github.com/vllm-project/vllm/pull/61347) 已在配套中，不列为整体缺失。 |

## 4 上游未合入及需要调研的工作

以下各项均为**需要调研**。其中 Open 非 Draft 也仍未合入；RFC-only 项没有可据以承诺完整继承的实现 PR。

| 方向 | 当前上游 PR 或规划 | Ascend 对应工作与边界 |
| --- | --- | --- |
| 不完整更新后阻止恢复服务 | [#70364](https://github.com/vllm-project/vllm/pull/70364) Open；[#68094](https://github.com/vllm-project/vllm/pull/68094) Draft；更新失败 RPC 的 [#57854](https://github.com/vllm-project/vllm/pull/57854) Open | 对应 #16322、#22836、RL roadmap [#19613](https://github.com/vllm-project/vllm-ascend/issues/19613)。区分已有 incomplete 状态与尚未全面落地的调度拒绝，不能把存在状态字段当作所有恢复入口已经封住。 |
| 有界等待、abort、可重试的完整重传 | RFC [#64374](https://github.com/vllm-project/vllm/issues/64374)，前置 [#64335](https://github.com/vllm-project/vllm/pull/64335) 已合入，但未找到完整协议的实现 PR | HCCL main 已在 init 开头 shutdown 旧组，不能再把 communicator 重建清理整项列为缺失；缺的是有界初始化/等待、中断、错误语义与安全重试的完整链路。 |
| IPC 设备扩展点与公共实现复用 | [#70773](https://github.com/vllm-project/vllm/pull/70773) → [#70027](https://github.com/vllm-project/vllm/pull/70027)，均 Draft；公共 stream 相关 [#70504](https://github.com/vllm-project/vllm/pull/70504) Open | 已有 Ascend companion [#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) Draft。优先跟这条依赖链；较早 [#68608](https://github.com/vllm-project/vllm/pull/68608) 是重叠扩展点提案，不再另建一套任务。 |
| IPC typed handle，降低不安全序列化依赖 | [#70856](https://github.com/vllm-project/vllm/pull/70856) Open；packed buffer expandable-segment 修复 [#70441](https://github.com/vllm-project/vllm/pull/70441) Draft | CUDA handle schema 不能直接当 NPU handle schema；研究复用验证/编码框架、NPU rebuild 和旧协议兼容。不能提前宣称 NPU HTTP IPC 已可关闭不安全序列化开关。 |
| LoadPlan 的覆盖与修复 | refit CI [#69071](https://github.com/vllm-project/vllm/pull/69071)、fused-storage 写入归属 [#69074](https://github.com/vllm-project/vllm/pull/69074)、detach tracing [#69075](https://github.com/vllm-project/vllm/pull/69075)、dtype re-view fallback [#70887](https://github.com/vllm-project/vllm/pull/70887)，均 Draft | A4 接入时同步跟进。尤其 #70887 涉及复用 plan 后的正确性，不能把所有 loader 都假定为 direct。 |
| packed/PP 传输性能 | planned packed [#68065](https://github.com/vllm-project/vllm/pull/68065)、PP-stage broadcast [#67841](https://github.com/vllm-project/vllm/pull/67841)、逐专家预处理批量化 [#67837](https://github.com/vllm-project/vllm/pull/67837)，均 Draft | 先分离协议/计划层与 CUDA kernel 优化。HCCL stage 并行和 NPU kernel 值得做原型，但不等于可直接移植全部实现。旧 #67839/#67840 与 #68065 重叠，不独立排期。 |
| 草稿模型进一步更新与校验 | 同 checkpoint disk draft reload [#69111](https://github.com/vllm-project/vllm/pull/69111) Open；draft checker [#68642](https://github.com/vllm-project/vllm/pull/68642) Open；多 worker reset 协调 [#69514](https://github.com/vllm-project/vllm/pull/69514) Draft；个人仓 [aoshen02#166](https://github.com/aoshen02/vllm/pull/166) Draft | 在已有 #20205 上补增量；disk reload 和 online draft session 分开。tracker 将个人仓 #167 的工作归入 #166，但 #167 的 GitHub 状态仍为 Open；不独立重复排期。 |
| Direct + LoRA 与在线 adapter 更新 | [#69036](https://github.com/vllm-project/vllm/pull/69036) Draft、[#68978](https://github.com/vllm-project/vllm/pull/68978) Open；HTTP [#70513](https://github.com/vllm-project/vllm/pull/70513)/[#70514](https://github.com/vllm-project/vllm/pull/70514) Draft；IPC 事务更新 [#70813](https://github.com/vllm-project/vllm/pull/70813) Draft | Ascend LoRA RFC [#23427](https://github.com/vllm-project/vllm-ascend/issues/23427) 讨论推理正确性/结构支持；文档 PR [#18592](https://github.com/vllm-project/vllm-ascend/pull/18592) Open。两者不能充当统一在线 adapter 协议已交付的证明。内部 tensor adapter 前置 #69229 已合入，也不代表公开更新协议完成。 |
| 离线 LLM reload 与旧缓存失效 | [#70725](https://github.com/vllm-project/vllm/pull/70725) Draft | 复用 Worker reload 之上新增调用与缓存语义。Ascend disk reload 的当前 config context 修复 [#24079](https://github.com/vllm-project/vllm-ascend/pull/24079) Open，是不同层次的现有工作。 |
| 校验/权重版本的后续完善 | Ray finish baseline [#70702](https://github.com/vllm-project/vllm/pull/70702)、启动时版本传播 [#70593](https://github.com/vllm-project/vllm/pull/70593)，均 Open | 公共控制面优先继承，不在 NPU backend 重写。 |
| 后台 staging，缩短 apply 暂停 | RFC [#68341](https://github.com/vllm-project/vllm/issues/68341)，未找到统一 API 的实现 PR | 未检索到专门对应的 Ascend RFC/PR。它是服务期间的后台下载/解码，不等于 Direct 的 NZ checkpoint staging，也不等于 preload。仅在有对象存储/增量分发需求时立项。 |
| ModelExpress / Connex 的 NPU 可用性 | [#58399](https://github.com/vllm-project/vllm/pull/58399)、[#63805](https://github.com/vllm-project/vllm/pull/63805) 已合入；容错 RFC [#69590](https://github.com/vllm-project/vllm/issues/69590) 将其用于重启后独立追赶 | 未看到 Ascend 专有交付证据；先核对通用 CPU/存储路径和设备 pull 依赖。**这里是可用性待确认，不是已证实整套后端不能工作。** |
| 重启时复用常驻权重 cache | preload [#54921](https://github.com/vllm-project/vllm/pull/54921)、CLI [#56680](https://github.com/vllm-project/vllm/pull/56680) 已合入且在配套中 | Ascend RFC [#19497](https://github.com/vllm-project/vllm-ascend/issues/19497)、实现 [#19805](https://github.com/vllm-project/vllm-ascend/pull/19805) Open。它是快速重启的相邻能力，不是每轮 live update 的直接替代。 |

## 5 Ascend 已有 RFC 的对应关系

| Ascend RFC | 与上游对应的主题 | 对后续排期的用法 |
| --- | --- | --- |
| [#22836 Support Direct Weight Reload](https://github.com/vllm-project/vllm-ascend/issues/22836) | #54477 Direct、#48312 正确性、#64418 LoadPlan 的边界 | **Direct 主跟踪入口**。已列 #22493/#22615/#23430/#23650/#23828 等拆分，优先更新这个入口。 |
| [#16322 Transactional and graph-safe updates](https://github.com/vllm-project/vllm-ascend/issues/16322) | #48312、#57895、#69590 | 图地址、派生值与事务不变量的参考。正文较早，所述基础 IPC/HCCL 缺陷不能直接照抄成当前缺陷。 |
| [#9406 Weight Transfer Backends and APIs](https://github.com/vllm-project/vllm-ascend/issues/9406) | #31848 Native Weight Sync | 基础 HCCL/NPU IPC 已交付的来源，不应重新提整套后端 RFC。 |
| [#19613 RL Roadmap Q4](https://github.com/vllm-project/vllm-ascend/issues/19613) | #58906/#58990 的 Ascend 侧组织方式 | 组织 Sleep、Weight Update、测试与薄适配；不能将未勾选项都当作今天尚无实现。 |
| [#12073 RL Test Case Upgrade](https://github.com/vllm-project/vllm-ascend/issues/12073) | #55421 RL 测试组织 | 复用测试基础，扩充 Direct 覆盖、恢复 skip 和跨生命周期验证。 |
| [#16558 Sleep ownership/recovery](https://github.com/vllm-project/vllm-ascend/issues/16558) | #53343 Sleep 张量所有权 | Direct 更新前后恢复顺序、非参数 runtime 状态和原图验证的协同入口。 |
| [#18442 Weight-state enumeration and snapshot](https://github.com/vllm-project/vllm-ascend/issues/18442) | 与 #57895 runtime 生命周期相关，但不等价 | snapshot/netloader/rfork 的最终态权重枚举，不能替代 checkpoint 格式的 Direct begin/load/finish。 |
| [#19497 Preload and weight cache](https://github.com/vllm-project/vllm-ascend/issues/19497) | preload #54921/#56680 | 快速重启/重新加入的独立方向，与 #68341 后台 staging 分开。 |
| [#22067 Online Quantization](https://github.com/vllm-project/vllm-ascend/issues/22067) | #64056、#65802、#68171 | 第三优先级，跟踪 BF16 输入到低精 runtime 的方案与公共接口对齐。 |
| [#23427 LoRA correctness and structures](https://github.com/vllm-project/vllm-ascend/issues/23427) | 与 Direct+LoRA/#70513 等相关，但范围不同 | 推理结构正确性基础；不能将其视作在线 adapter 更新协议 RFC 已覆盖。 |

本次尚未检索到专门覆盖 **HCCL LoadPlan、多来源 broadcast、HCCL M2N、weight-transfer HIXL/RDT、有界重试、统一后台 staging、Connex** 的 Ascend RFC。M2N 和 HIXL 已有在途 PR，应先与作者统一任务和依赖；无需为了补表格机械新增 RFC。该结论限于本次 GitHub issue 标题/相关内容检索与已读 RFC 引用。

## 6 本次发现的上游 PR 状态更新

| 项目 | RFC tracker 的写法 | GitHub 实际状态 |
| --- | --- | --- |
| IPC 单 rank 发送同步 #68578 | Review | **Merged，2026-12-01** |
| finish baseline #59371 | Review | **Merged，2026-11-24** |
| sharded RDT 异常时线程池等待 #69589 | Review | **Merged，2026-11-24** |
| dummy KV-scale 默认值 #65562 | Draft | **Open 非 Draft，未合入** |
| MLA FP8 KV-scale 加载 #66666 | Draft | **Open 非 Draft，未合入** |
| Muse MegaMoE storage #69037 | Draft | **Open 非 Draft，未合入** |
| 个人仓 aoshen02#167 | Closed，折入 #166 | **GitHub 仍 Open 非 Draft；按 tracker 的工作归并关系去重** |

近期还应补进原 PR 清单的内容：**#70887 LoadPlan dtype fallback、#70773/#70027 IPC 复用拆分、#70856 typed IPC handle、#69111 disk draft reload、#68642/#69514 draft checker/reset、#70725 离线 reload、#70702 Ray baseline、#70593 启动版本、#70813 LoRA IPC**。实际状态见附录。

上游 PR #67838/#67839/#67840 仍存在，但 Direct tracker 已将对应工作归入已合入 #68043 和在途 #68065；不因旧 PR 仍 Open 就重复排期。个人仓 #167 的工作由 tracker 归入 #166，#178 归入 #177；这种归并不等于 PR 已合入，个人仓 PR 也不得标成官方 vLLM 已合入。

## 7 建议进入我们任务表的顺序

1. **BF16 当前交付收尾**：与 #23430、#23650、#22064、#22162、#23828 等既有 PR 协同，按 Qwen3 dense/MoE → 四条传输 → Qwen3.5 → DeepSeek/GLM/Kimi/MiniMax/Step5 递进。每个模型分别保留 eager、FULL_DECODE_ONLY、no-sleep 与 sleep1/2 的支持边界。
2. **并行做 BF16 性能与分布式原型**：LoadPlan 接入、已有 M2N PR、IPC 上游复用可以由不同开发承担；各自复用同一套正确性验收。多来源 broadcast 是否独立排期由 trainer PP 需求决定。
3. **配套升级增量清单交给配套工作衔接**：auto、完整性、packed 协议、finish checker、loader hooks；我们只承担与权重更新有关的 NPU 接口和回归，不承担无关 main API 重构。
4. **第二优先级**：恢复 HCCL draft 回归，再扩 IPC/packed、Direct split-load、共享参数、disk draft reload 和校验。
5. **第三优先级**：预量化与在线量化 Direct、MXFP8 MLA/SFA 等具体 kernel 状态。LoRA、后台 staging、复杂容错按实际需求调研，不阻塞 BF16 主线。

每个 WeightTransfer 支持 PR 合入前，简介或评论须明确记录**当前最新分支代码的本地模型 `IPC/HCCL × unpacked/packed` 测试**，附两仓 SHA、模型规模、硬件、执行模式和结果。UT、作者早期 head 的实验、被 skip 的测试，以及只设置 Direct 环境变量，都不能替代这个验收记录。

## 附录 当前重点 PR 清单

以下清单按本次读取的 GitHub PR 元数据生成，包含对上述能力有直接影响的已合入与在途 PR；它不是全仓所有带 weight 关键词的 PR 汇总。日期为 GitHub `updated_at` 的 UTC 日期；“在配套中”只对已合入的 vLLM PR 做祖先检查。

### 上游 vLLM

| PR | 内容 | 状态 | c410 配套 | 更新日期 |
| --- | --- | --- | --- | --- |
| [#64336](https://github.com/vllm-project/vllm/pull/64336) | [RL][Model Loader] Direct weight reload: write checkpoint tensors into the live model | Merged | 在配套中 | 2026-11-01 |
| [#64357](https://github.com/vllm-project/vllm/pull/64357) | [Model Loader] Run the model-level post-load hook once at the end of every load and reload | Merged | 在配套中 | 2026-11-02 |
| [#62407](https://github.com/vllm-project/vllm/pull/62407) | [Quantization] Keep deleted and renamed params registered after process_weights_after_loading | Merged | 在配套中 | 2026-10-28 |
| [#64352](https://github.com/vllm-project/vllm/pull/64352) | [Model Loader] Direct reload: reset MoE expert padding at begin | Merged | 在配套中 | 2026-11-06 |
| [#64692](https://github.com/vllm-project/vllm/pull/64692) | [Model Loader] Refill weight-derived tensors in place on every post-load rerun | Merged | 在配套中 | 2026-11-02 |
| [#65914](https://github.com/vllm-project/vllm/pull/65914) | [Model Loader] One finish for every update path; drop refresh_derived_weights | Merged | 在配套中 | 2026-11-06 |
| [#65235](https://github.com/vllm-project/vllm/pull/65235) | [RL][Model Loader] Load plan: plan_loads and TraceTensor | Merged | 在配套中 | 2026-11-06 |
| [#62557](https://github.com/vllm-project/vllm/pull/62557) | [RL] Support per-update source ranks for NCCL weight transfer | Merged | 在配套中 | 2026-10-28 |
| [#63256](https://github.com/vllm-project/vllm/pull/63256) | [RL] Declare weight ownership and layout on ParamMeta | Merged | 在配套中 | 2026-10-26 |
| [#51520](https://github.com/vllm-project/vllm/pull/51520) | [RL] Add sharding-aware NCCL M2N weight transfer | Merged | 在配套中 | 2026-09-26 |
| [#60934](https://github.com/vllm-project/vllm/pull/60934) | [RL] Support per-parameter source layouts for NCCL M2N | Merged | 在配套中 | 2026-10-17 |
| [#43375](https://github.com/vllm-project/vllm/pull/43375) | [RL] P2P RDT weight sync | Merged | 在配套中 | 2026-08-23 |
| [#46725](https://github.com/vllm-project/vllm/pull/46725) | Runtime Draft Weight Update for Speculative Decoding | Merged | 在配套中 | 2026-07-12 |
| [#49040](https://github.com/vllm-project/vllm/pull/49040) | [Core][Frontend] Add weight version tagging for RL rollouts | Merged | 在配套中 | 2026-07-28 |
| [#59582](https://github.com/vllm-project/vllm/pull/59582) | [RL][Frontend] Return token-level weight-version spans on final outputs | Merged | 在配套中 | 2026-10-11 |
| [#61347](https://github.com/vllm-project/vllm/pull/61347) | [RL][Frontend] Return weight-version spans on OpenAI completions and chat | Merged | 在配套中 | 2026-10-17 |
| [#64218](https://github.com/vllm-project/vllm/pull/64218) | [Rust Frontend] Support return_weight_versions | Merged | 在配套中 | 2026-10-30 |
| [#65799](https://github.com/vllm-project/vllm/pull/65799) | [RL][Model Loader] Direct reload: check that an update loaded every parameter | Merged | 晚于配套 | 2026-11-18 |
| [#67563](https://github.com/vllm-project/vllm/pull/67563) | [Direct reload] Flag padded params with fill_on_reload at construction | Merged | 晚于配套 | 2026-11-18 |
| [#67836](https://github.com/vllm-project/vllm/pull/67836) | [Model Loader] Load plan: plan copy-time casts and setitem writes as direct; faster overlap check | Merged | 晚于配套 | 2026-11-19 |
| [#65256](https://github.com/vllm-project/vllm/pull/65256) | [Quantization] Keep E8M0 scale bytes when loading into uint8 params | Merged | 晚于配套 | 2026-11-20 |
| [#68041](https://github.com/vllm-project/vllm/pull/68041) | [RL][Model Loader] Reload directly by default with weight updates (VLLM_RELOAD_MODE=auto) | Merged | 晚于配套 | 2026-11-20 |
| [#68043](https://github.com/vllm-project/vllm/pull/68043) | [RL][Weight Transfer] Packed transfer: one buffer-sized chunk layout for NCCL and IPC | Merged | 晚于配套 | 2026-11-19 |
| [#68578](https://github.com/vllm-project/vllm/pull/68578) | [RL][Weight Transfer] IPC: sync the trainer before an unpacked send on one rank | Merged | 晚于配套 | 2026-12-01 |
| [#59371](https://github.com/vllm-project/vllm/pull/59371) | [Frontend][RL] Verify weights against a baseline in finish_weight_update | Merged | 晚于配套 | 2026-11-24 |
| [#57011](https://github.com/vllm-project/vllm/pull/57011) | [Core][Model Loader] Add sleep/wake/reload lifecycle hooks to model loader | Merged | 晚于配套 | 2026-11-23 |
| [#69112](https://github.com/vllm-project/vllm/pull/69112) | [RL][Weight Transfer] Add sparse_disk backend for sparse deltas through storage | Merged | 晚于配套 | 2026-11-27 |
| [#70341](https://github.com/vllm-project/vllm/pull/70341) | [Refactor][Weight Transfer] Expose transport hooks on sparse NCCL engines | Merged | 晚于配套 | 2026-11-28 |
| [#70674](https://github.com/vllm-project/vllm/pull/70674) | [Rust Frontend] Return weight-version spans over gRPC | Merged | 晚于配套 | 2026-12-01 |
| [#64056](https://github.com/vllm-project/vllm/pull/64056) | [Quantization][OOT] Fix OnlineQuantizationConfig overriding the registered OOT online quantization config | Merged | 在配套中 | 2026-11-12 |
| [#65802](https://github.com/vllm-project/vllm/pull/65802) | [Model Loader] Direct reload of online-quantized modules | Merged | 晚于配套 | 2026-11-16 |
| [#68171](https://github.com/vllm-project/vllm/pull/68171) | [Quantization] Lower peak memory of online requantization, support block-FP8 to MXFP4 | Merged | 晚于配套 | 2026-11-19 |
| [#69589](https://github.com/vllm-project/vllm/pull/69589) | [Bugfix][Weight Transfer] Avoid ThreadPoolExecutor(wait=True) deadlock on exception in ShardedRDTTrainerWeightTransferEngine | Merged | 晚于配套 | 2026-11-24 |
| [#54921](https://github.com/vllm-project/vllm/pull/54921) | Fast Start | Merged | 在配套中 | 2026-09-04 |
| [#56680](https://github.com/vllm-project/vllm/pull/56680) | [UX][Frontend] Introduce `vllm preload` cli for fast restart | Merged | 在配套中 | 2026-10-08 |
| [#58399](https://github.com/vllm-project/vllm/pull/58399) | [Feature] Add native ModelExpress weight transfer backend | Merged | 在配套中 | 2026-10-02 |
| [#63805](https://github.com/vllm-project/vllm/pull/63805) | [RL] Add Connex weight transfer backend | Merged | 晚于配套 | 2026-11-24 |
| [#69229](https://github.com/vllm-project/vllm/pull/69229) | [LoRA] Add private worker-local tensor adapter loading | Merged | 晚于配套 | 2026-11-23 |
| [#70364](https://github.com/vllm-project/vllm/pull/70364) | [Bugfix][RL] Block resume_scheduler when weight update is incomplete | Open 非 Draft 未合入 | — | 2026-11-29 |
| [#68094](https://github.com/vllm-project/vllm/pull/68094) | [Bugfix][RL] Reject inference during incomplete weight updates | Draft 需要调研 | — | 2026-11-24 |
| [#57854](https://github.com/vllm-project/vllm/pull/57854) | [Bugfix][RL] Fail a weight update without taking the engine down | Open 非 Draft 未合入 | — | 2026-11-23 |
| [#60949](https://github.com/vllm-project/vllm/pull/60949) | [RL] Support model-native rank-local destinations for NCCL M2N | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#62853](https://github.com/vllm-project/vllm/pull/62853) | [RL] Support partitioned trainer source groups for NCCL M2N | Open 非 Draft 未合入 | — | 2026-11-17 |
| [#63216](https://github.com/vllm-project/vllm/pull/63216) | [RL] Support per-parameter destination layouts for NCCL M2N | Open 非 Draft 未合入 | — | 2026-10-22 |
| [#68038](https://github.com/vllm-project/vllm/pull/68038) | [RL] Sharded RDT on the load plan | Open 非 Draft 未合入 | — | 2026-12-01 |
| [#69071](https://github.com/vllm-project/vllm/pull/69071) | [RL][Model Loader] Load plan: planned refit cases per RL family on checkpoints cut at test time | Draft 需要调研 | — | 2026-11-30 |
| [#69074](https://github.com/vllm-project/vllm/pull/69074) | [RL][Model Loader] Load plan: label each write by the tensor that contains it | Draft 需要调研 | — | 2026-11-30 |
| [#69075](https://github.com/vllm-project/vllm/pull/69075) | [RL][Model Loader] Load plan: trace detach as a view | Draft 需要调研 | — | 2026-11-21 |
| [#70887](https://github.com/vllm-project/vllm/pull/70887) | [RL][Model Loader] Load plan: fall back when a loader re-views its destination dtype | Draft 需要调研 | — | 2026-11-30 |
| [#68065](https://github.com/vllm-project/vllm/pull/68065) | [RL][Weight Transfer] Packed NCCL: planned producer and planned receive into the model | Draft 需要调研 | — | 2026-11-20 |
| [#67841](https://github.com/vllm-project/vllm/pull/67841) | [RL][Weight Transfer] PP-stage broadcast groups: each stage receives only its weights, in parallel | Draft 需要调研 | — | 2026-11-18 |
| [#67837](https://github.com/vllm-project/vllm/pull/67837) | [Kernel][MoE] Batch every per-expert MoE weight prep loop (TRT-LLM FP4/MXINT4/FP8/BF16, CUTLASS MXFP4) | Draft 需要调研 | — | 2026-11-16 |
| [#70773](https://github.com/vllm-project/vllm/pull/70773) | [Refactor][Weight Transfer] Support native dependencies in shared packed IPC | Draft 需要调研 | — | 2026-11-30 |
| [#70027](https://github.com/vllm-project/vllm/pull/70027) | [Refactor][Weight Transfer] Reuse IPC engines through minimal device operations | Draft 需要调研 | — | 2026-11-30 |
| [#70504](https://github.com/vllm-project/vllm/pull/70504) | [Bugfix][Distributed] Support generic PyTorch streams in PyNccl | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#70856](https://github.com/vllm-project/vllm/pull/70856) | [RL][Weight Transfer] Encode CUDA IPC handles as typed metadata (ORLHF-2) | Open 非 Draft 未合入 | — | 2026-12-01 |
| [#70441](https://github.com/vllm-project/vllm/pull/70441) | [Bugfix][RL] Allocate the packed IPC weight buffer outside expandable segments | Draft 需要调研 | — | 2026-11-28 |
| [#69111](https://github.com/vllm-project/vllm/pull/69111) | [Spec Decode] Reload in-checkpoint draft weights on reload_weights | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#68642](https://github.com/vllm-project/vllm/pull/68642) | [Feature][RL] Extend the weight checker to draft models | Open 非 Draft 未合入 | — | 2026-11-26 |
| [#69514](https://github.com/vllm-project/vllm/pull/69514) | [Bugfix][RL] Coordinate weight checker resets across workers | Draft 需要调研 | — | 2026-11-24 |
| [#69036](https://github.com/vllm-project/vllm/pull/69036) | [Bugfix] Direct reload: resolve LoRA base_layer names in the update completeness check | Draft 需要调研 | — | 2026-11-22 |
| [#68978](https://github.com/vllm-project/vllm/pull/68978) | [LoRA][MoE] Match plain checkpoint names on LoRA-wrapped experts | Open 非 Draft 未合入 | — | 2026-11-22 |
| [#70513](https://github.com/vllm-project/vllm/pull/70513) | [RL][LoRA] Support unified HTTP LoRA weight updates via WeightTransferEngine | Draft 需要调研 | — | 2026-12-01 |
| [#70514](https://github.com/vllm-project/vllm/pull/70514) | [RL][LoRA] Support pure-HTTP in-memory safetensors LoRA weight updates | Draft 需要调研 | — | 2026-11-28 |
| [#70813](https://github.com/vllm-project/vllm/pull/70813) | [Feature][RL][LoRA] Transactional LoRA-only weight updates over IPC | Draft 需要调研 | — | 2026-11-30 |
| [#70725](https://github.com/vllm-project/vllm/pull/70725) | [Core] Add LLM.reload_weights that resets caches of the old weights | Draft 需要调研 | — | 2026-12-01 |
| [#70702](https://github.com/vllm-project/vllm/pull/70702) | [RL] Verify Ray weight sync against a checksum baseline | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#70593](https://github.com/vllm-project/vllm/pull/70593) | [Feature][RL] Propagate boot-time loaded weight_version from ModelLoader to EngineCore | Open 非 Draft 未合入 | — | 2026-11-29 |
| [#65562](https://github.com/vllm-project/vllm/pull/65562) | [Bugfix] Keep KV-cache scale defaults under dummy loading | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#66666](https://github.com/vllm-project/vllm/pull/66666) | [Bugfix][Attention] MLA loads checkpoint FP8 KV-cache scales | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#69037](https://github.com/vllm-project/vllm/pull/69037) | [Bugfix][Muse] Keep MegaMoE expert storage across direct weight reloads | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#68172](https://github.com/vllm-project/vllm/pull/68172) | [Model Loader] Direct reload: undo parameter renames before rerunning post-load processing | Open 非 Draft 未合入 | — | 2026-11-18 |
| [#53509](https://github.com/vllm-project/vllm/pull/53509) | [Weight Reload] Add module-owned runtime buffers and staged reload lifecycle | Draft 需要调研 | — | 2026-10-21 |
| [#64335](https://github.com/vllm-project/vllm/pull/64335) | [Bugfix][RL] Destroy the previous NCCL communicator when the weight-transfer engine is re-initialized | Merged | 晚于配套 | 2026-11-28 |

### vLLM Ascend

| PR | 内容 | 状态 | 更新日期 |
| --- | --- | --- | --- |
| [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493) | [Feature] support direct reload for BF16 Qwen on Ascend | Merged | 2026-11-30 |
| [#22615](https://github.com/vllm-project/vllm-ascend/pull/22615) | [Feature] Support BF16 Direct Weight Reload on Ascend | Draft 需要调研 | 2026-11-25 |
| [#23430](https://github.com/vllm-project/vllm-ascend/pull/23430) | [Feature] Support direct reload for fused MC2 and MegaMoE experts | Draft 需要调研 | 2026-11-30 |
| [#23650](https://github.com/vllm-project/vllm-ascend/pull/23650) | [Feature] Support direct reload for BF16 DeepSeek-V4-Flash on Ascend | Open 非 Draft 未合入 | 2026-12-01 |
| [#23828](https://github.com/vllm-project/vllm-ascend/pull/23828) | [Feature] Adapt Step5 direct reload lifecycle | Draft 需要调研 | 2026-11-30 |
| [#23809](https://github.com/vllm-project/vllm-ascend/pull/23809) | [BugFix][Qwen4Exp] Preserve TextGatedResidual buffer addresses across weight reload | Open 非 Draft 未合入 | 2026-11-30 |
| [#22064](https://github.com/vllm-project/vllm-ascend/pull/22064) | [BugFix][RLHF] Add Kimi-K3 TP2 weight-transfer coverage and fix KDA reload | Open 非 Draft 未合入 | 2026-12-02 |
| [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162) | [BugFix] Fix Engram weight updates being ignored with cpu_offload | Open 非 Draft 未合入 | 2026-12-01 |
| [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676) | [Refactor][WeightTransfer] Reuse vLLM packed loops and shared unpacking | Merged | 2026-11-25 |
| [#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) | [Refactor][WeightTransfer] Inherit upstream IPC device hooks | Draft 需要调研 | 2026-11-30 |
| [#23466](https://github.com/vllm-project/vllm-ascend/pull/23466) | [Feature][1/3] Add HcclBatchSendRecv binding and HCCL M2N transport planner | Draft 需要调研 | 2026-11-27 |
| [#23467](https://github.com/vllm-project/vllm-ascend/pull/23467) | [Feature][2/3] Add HCCL M2N weight transfer backend | Draft 需要调研 | 2026-11-27 |
| [#22732](https://github.com/vllm-project/vllm-ascend/pull/22732) | [Draft] Weight transfer HCCL m2n backend adapted from upstream NCCL m2n backend | Draft 需要调研 | 2026-11-25 |
| [#21013](https://github.com/vllm-project/vllm-ascend/pull/21013) | [Feature] Support HIXL for sharded_rdt weight transfer on Ascend | Draft 需要调研 | 2026-11-30 |
| [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205) | [Feature] Support draft model weight updates over HCCL | Merged | 2026-11-30 |
| [#23831](https://github.com/vllm-project/vllm-ascend/pull/23831) | [Test] Temporarily skip DeepSeek draft HCCL weight-transfer tests | Merged | 2026-11-30 |
| [#23930](https://github.com/vllm-project/vllm-ascend/pull/23930) | [BugFix] Separate target and draft HCCL weight-transfer tests | Open 非 Draft 未合入 | 2026-12-01 |
| [#24079](https://github.com/vllm-project/vllm-ascend/pull/24079) | [BugFix] Set current vLLM config during NPUWorker.reload_weights | Open 非 Draft 未合入 | 2026-12-01 |
| [#21987](https://github.com/vllm-project/vllm-ascend/pull/21987) | [WIP] [Feature] Support online MXFP8 weight quantization | Open 非 Draft 未合入 | 2026-11-16 |
| [#22941](https://github.com/vllm-project/vllm-ascend/pull/22941) | [BugFix] Fix MXFP8 weight reload and add HCCL e2e coverage | Open 非 Draft 未合入 | 2026-11-30 |
| [#24100](https://github.com/vllm-project/vllm-ascend/pull/24100) | [BugFix][Attention] Preserve MXFP8 SFA graph inputs during weight reload | Draft 需要调研 | 2026-12-02 |
| [#24111](https://github.com/vllm-project/vllm-ascend/pull/24111) | [BugFix][Attention] Preserve MXFP8 MLA graph inputs during weight reload | Open 非 Draft 未合入 | 2026-12-01 |
| [#18592](https://github.com/vllm-project/vllm-ascend/pull/18592) | [Doc][Misc] Document LoRA weight synchronization for RL | Open 非 Draft 未合入 | 2026-11-27 |
| [#19805](https://github.com/vllm-project/vllm-ascend/pull/19805) | [Feature][1/N] Support upstream preload on Ascend Model Runner V2 (ND) | Open 非 Draft 未合入 | 2026-12-01 |
| [#22629](https://github.com/vllm-project/vllm-ascend/pull/22629) | [Feature][Sleep Mode] Discard parameter-only weights at level 2 | Merged | 2026-11-30 |
| [#22865](https://github.com/vllm-project/vllm-ascend/pull/22865) | [Feature][Sleep Mode] Support discard and release_kv_cache_memory on Ascend | Merged | 2026-11-28 |
| [#18763](https://github.com/vllm-project/vllm-ascend/pull/18763) | [BugFix][Worker] Order packed HCCL weight loading on one stream (v0.30.0) | Draft 需要调研 | 2026-10-14 |
| [#18947](https://github.com/vllm-project/vllm-ascend/pull/18947) | [CI][Test] Skip the packed weight-update lanes on main | Merged | 2026-11-21 |
| [#22712](https://github.com/vllm-project/vllm-ascend/pull/22712) | [Feature] Add receiver-side online MX quantization and weight transfer tests | Closed 未合入 | 2026-11-23 |

### Direct tracker 中的个人仓草案

| PR | 内容 | 状态 | 更新日期 |
| --- | --- | --- | --- |
| [#166](https://github.com/aoshen02/vllm/pull/166) | [Model Loader] Move post-load work from load_weights into the hook | Open 非 Draft 未合入 | 2026-10-23 |
| [#167](https://github.com/aoshen02/vllm/pull/167) | [Model Loader] Check one call loaded set only on complete loads | Open 非 Draft 未合入 | 2026-10-22 |
| [#177](https://github.com/aoshen02/vllm/pull/177) | [RL][Model Loader] Direct reload: raise if post-load processing moved a tensor or a host scalar | Open 非 Draft 未合入 | 2026-10-27 |
| [#349](https://github.com/aoshen02/vllm/pull/349) | [Refactor][Weight Transfer] Simplify GPUWorker weight-update lifecycle and Ray client finish RPC | Open 非 Draft 未合入 | 2026-11-24 |
| [#350](https://github.com/aoshen02/vllm/pull/350) | [Bugfix][Model Loader] Fix reload lifecycle active-state leak and reload_mode env-cache freeze | Open 非 Draft 未合入 | 2026-11-24 |
| [#351](https://github.com/aoshen02/vllm/pull/351) | [Bugfix][Weight Transfer] Encode CUDA IPC handles as msgpack-native primitives and hoist _local_gpu() | Open 非 Draft 未合入 | 2026-11-24 |
