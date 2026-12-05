# vLLM Ascend 权重更新能力差距与 RFC 及 PR 清单

原版截至 2026 年 12 月 2 日；本版为 **2026 年 12 月 3 日增补版**，在原结构上核对并补充基线之后的新增 PR/issue/RFC。新增与修正的内容均以 **【12-03 增补】** 标出，便于与原稿比对。

**2026 年 12 月 5 日**再次核对了本文引用的全部 PR/issue 状态，并补充 12-03 之后的新增项。变化以 **【12-05 更新】** 标出；12-03 版写错的地方标为 **【12-05 更正】**。逐项状态以 12-05 的标注为准。

后续工作主要分为三类：**Ascend 设备与模型适配、上游配套升级后的继承、尚未合入方案的调研**。已有 Direct、HCCL/NPU IPC、草稿更新、Weight Checker 和 Sleep 基础，不应把这些整项重新列为缺失能力。近期优先完成 BF16 模型的 Direct 后处理与 `HCCL/IPC × unpacked/packed` 验收，再推进 LoadPlan 和分片传输。草稿/投机推理保持第二优先级，低精和在线量化保持第三优先级。下文不纳入明确废弃的 RFC，也不把旧 PR 的未合入重复实现单列为新任务。

## 0 本次增补摘要（2026-12-03）

| 类型 | 增补内容 | 影响 |
| --- | --- | --- |
| 上游新合入 | vLLM [#71384](https://github.com/vllm-project/vllm/pull/71384) *Use shared load plans for NCCL M2N*，2026-12-03 合入 | **A4 与 A6 收敛为同一条技术路线**：M2N 不再持有私有目标解析器，改为消费 LoadPlan。Ascend 三条 M2N 草案均改编自更早的 NCCL M2N backend，需要按共享 load plan 合约重新对齐，不能按旧合约直接合入 |
| 上游新 Draft | [#71474](https://github.com/vllm-project/vllm/pull/71474) EPLB 重平衡后权重更新写入初始槽位（tracker F15），输出静默损坏 | 新增 **A10**：Ascend EPLB（roadmap #20602）与 Direct/传输更新的联合验收此前未列入 |
| 上游新 Open | [#71171](https://github.com/vllm-project/vllm/pull/71171) ROCm Direct 更新丢失 MoE 行 padding，图回放静默读错 | 新增 **A12**：与 A1 的 NZ/expert-list 地址保持属同一类契约，其"data_ptr + stride + 原图回放"测试模式值得直接借用 |
| 上游新 Draft | [#71471](https://github.com/vllm-project/vllm/pull/71471) `auto` 模式下在线量化默认 Direct；引入 `reloads_online_quant_layerwise` 模型标记 | **A9**：NPU 侧模型需审计"绕过 loader 写权重"的模式；A2 的 Engram loader 正属此类 |
| 上游新 Open | [#69034](https://github.com/vllm-project/vllm/pull/69034) `stage_weights` 与 trainer 托管 pause API | 第 4 节"后台 staging"由"未找到实现 PR"改为"已有 API PR，无后端迁移"；init 期间的 pause 对 HCCL 这类 worker 侧 init 含集合通信的后端直接相关 |
| Ascend 新 RFC | [#22572](https://github.com/vllm-project/vllm-ascend/issues/22572) *Sleep/Wakeup Upstream Alignment*（13 个 workstream） | 新增 **A11**：W8 loader 生命周期钩子未接入 `NPUWorker.sleep`、W7 KV connector sleep 契约缺失会在权重更新后服务陈旧 KV |
| Ascend 新 PR | #24325 / #24307 / #24320（草稿与 HCCL 域）、#24224（Step5 IPC 覆盖）、#24446（已关闭未合入）、#24129 / #23870 / #24380 / #24420（Engram 相邻改动） | 补入 A2 / A3 / A8 |
| 状态修正 | #23330 带 `merge-conflicts` | 第 6 节与附录。#23430 的写法有误，见下方 【12-05 更正】 |

本次增补的检索范围：GitHub search API（两仓 PR/issue，按更新时间）、RFC tracker #54477 当前正文、以及上述每个新增项的 PR/issue 正文。**检索结果受未登录 API 的分页与截断限制，未能枚举全部 PR**；"未检索到"只表示本次未见，不表示不存在。

### 【12-05 更新】摘要（2026-12-05）

| 类型 | 内容 | 影响 |
| --- | --- | --- |
| 更正 | 【12-05 更正】#23430 仍是 Draft，带 `merge-conflicts`。12-03 版写成的"已转 Open 非 Draft"有误：时间线里没有 Draft 切换事件，该 PR 自创建起一直是 Draft | A1、第 6 节、附录 |
| 更正 | 【12-05 更正】#22629、#22865、#23137 早在 11-25 至 11-28 已合入，12-03 版误列入"进行中" | A11 |
| 上游新合入 | #68038 *Sharded RDT on the load plan*（12-03）、#68978（12-03） | A7：#21013 所依据的上游已合入 |
| Ascend 新合入 | #21697（12-03）、#23870（12-04）、#24393（12-04） | A3、A2、A10 |
| 新缺口 | #22572 评论确认：Ascend 的 MXFP8/MXFP4 方法在 `process_weights_after_loading()` 里按私有标志提前返回，原生 reload 不清这个标志，level-2 wake 后的原生 reload 对这些量化模型不生效 | 新增 **A13** |
| Sleep 新问题 | A2 上 sleep level-1 请求确定性挂起（#24423） | A11 |
| 配套 PR 推进 | #22176 → #24529（Main2Main 1204）→ #24565 / #24641，均未合入 | 第 3 节 |
| 上游新 PR（未合入） | #71858 Mooncake 后端、#71809 进程内 `local` 后端、#71907 / #71917 更新状态上报、#71815 weight checker、#71627 per-GPU IPC、#71670、#71567 / #71542 / #71885 草稿、#71565、#71541 | 第 4 节 |
| 关闭 | #70513 / #70514（由 #71668 / #71669 接替）、#70593、#67837 | 第 4 节 |
| 冲突标签 | 解除：#22064、#22162、#22941、#24224、#24129；仍在：#22615、#23430、#23330、#23650、#19805、#24100、#21013、#24025、#24122、#22421 | 附录 |

## 1 核对基线与状态口径

| 对象 | 核对版本 |
| --- | --- |
| 官方 vLLM main（原版） | [`1da077fd14`](https://github.com/vllm-project/vllm/commit/1da077fd14d47ca4e82d2329d22891b9c8a24ffc) |
| 官方 vLLM Ascend main（原版） | [`fa3e6b7021`](https://github.com/vllm-project/vllm-ascend/commit/fa3e6b70219b2bda7c2da01e4ad3e0484129f467) |
| Ascend 官方验证的 vLLM 提交 | [`c410543d9f`](https://github.com/vllm-project/vllm/commit/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15)，取自 [配套文件](https://github.com/vllm-project/vllm-ascend/blob/fa3e6b70219b2bda7c2da01e4ad3e0484129f467/.github/vllm-main-verified.commit) |
| 【12-03 增补】新增项核对时点 | 2026-12-03 16:00（GMT+8）前后的 GitHub 元数据；代码基线未重新 pin，新增 PR 的祖先关系未逐个核对 |
| 【12-05 更新】状态核对时点 | 2026-12-05 10:40（GMT+8）前后。经 GitHub API 逐项读取 `state`、`merged_at`、`draft` 与标签，并读取 12-03 12:00 之后的时间线事件；代码基线未重新 pin |

"Merged"以 GitHub PR 的 `merged_at` 为准；"Open 非 Draft"只表示 PR 尚未合入且未设为草稿，不表示审查或验收通过。"需要调研"包含上游 Draft、非 Draft 但未合入、仅有 RFC，以及尚未确认 NPU 可复用性的后端。

配套差距通过 PR merge commit 是否为 `c410543d9f` 的祖先核对。它说明当前官方验证基线是否包含该变更，不等于升级后必须在 Ascend 再实现一份。当前 vLLM main 与当前 Ascend main 也不能直接视为已经验证的可运行组合。

本次结论来自固定提交的代码、文档、测试定义和 PR 元数据；作者测试记录与本次实测分开理解。本次未运行 NPU 模型实验。增补项的结论来自 PR/issue 正文，正文中的性能与正确性数字为作者自述，未经本次复现。

## 2 Ascend 当前仍需适配或完成验收的能力

| ID | 能力与具体缺口 | vLLM 来源及当前状态 | Ascend RFC 与已有 PR | 建议动作 |
| --- | --- | --- | --- | --- |
| A1 | **Direct 下 fused MC2/MegaMoE 的 BF16 专家权重**。main 明确要求关闭 fused MC2；强制 NZ、expert tensor list 的生命周期尚未随基础 Direct 一并交付。 | [#54477](https://github.com/vllm-project/vllm/issues/54477)；Direct 核心 [#64336](https://github.com/vllm-project/vllm/pull/64336)、参数保留 [#62407](https://github.com/vllm-project/vllm/pull/62407)、派生值 refill [#64692](https://github.com/vllm-project/vllm/pull/64692) 已合入。CUDA Muse MegaMoE 的专门修复 [#69037](https://github.com/vllm-project/vllm/pull/69037) 仍 Open，不能当成完整可继承实现。【12-03 增补】EPLB 场景下 MegaMoE 的 `weight_loader` 仍假定初始放置（[#71474](https://github.com/vllm-project/vllm/pull/71474) 明确未修），见 A10。 | RFC [#22836](https://github.com/vllm-project/vllm-ascend/issues/22836)；基础 [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493) 已合入；扩展 [#23430](https://github.com/vllm-project/vllm-ascend/pull/23430) **仍为 Draft，带 `merge-conflicts`**（**【12-05 更正】**12-03 版此处写"已转 Open 非 Draft"，有误：该 PR 自创建起一直是 Draft；`merge-conflicts` 标签 12-03 08:02 重新出现，截至 12-05 未解除）；我们的 [#22615](https://github.com/vllm-project/vllm-ascend/pull/22615) Draft（基于 `c410543d9f`，拒绝 `use_load_plan=True`，HCCL 仅 rank 0）。**【12-05 更新】#22615 带 `merge-conflicts`（标签自 11-20 起），最近推送 11-25，23 个 commit。** | 继续收敛到独立专家后端 PR，保留实际强制 NZ 的必要存储处理；补齐最新 head 的四条传输验收。#23430 需先解冲突，并把 EPLB 放置变更纳入其验收矩阵（A10）。 |
| A2 | **BF16 模型专用后处理扩散**。已有具体待合入点：DeepSeek V4 的 `wo_a` 2D→3D storage、Step5 融合 shard 每轮清理/完整性、Kimi KDA 重打包；若训练侧更新 Engram 表，还需修复 host-offload 对新 payload 的加载。不能以 Qwen 基础通过推导这些路径都已覆盖。 | 依托 [#64336](https://github.com/vllm-project/vllm/pull/64336)、[#64692](https://github.com/vllm-project/vllm/pull/64692)、完整性 [#65799](https://github.com/vllm-project/vllm/pull/65799)。**NPU 专有后处理没有一一对应的 vLLM PR**，不可给每个本地修复虚构来源。【12-03 增补】tracker #54477 第 23 项（Draft）列出 ROCm 的 reload 修复，其中含"DeepSeek V4/V4.1 cached bf16 `wo_a`"——同一模型家族的同类问题已在上游出现，具体 PR 需核对，避免与本地修复重复。**【12-05 更新】已定位为个人仓 [aoshen02/vllm#235]](https://github.com/aoshen02/vllm/pull/235)（Draft，11-03 起无更新）。** | RFC #22836、事务 RFC [#16322](https://github.com/vllm-project/vllm-ascend/issues/16322)；[#23650](https://github.com/vllm-project/vllm-ascend/pull/23650) Open、[#23828](https://github.com/vllm-project/vllm-ascend/pull/23828) Draft（Step5 begin/reset 与 finish/validate 钩子，仍为 Draft，未做 NPU 验证）、[#22064](https://github.com/vllm-project/vllm-ascend/pull/22064) Open、[#22162](https://github.com/vllm-project/vllm-ascend/pull/22162) Open。【12-03 增补】Engram 表值更新的测试覆盖 [#24446](https://github.com/vllm-project/vllm-ascend/pull/24446) 已关闭未合入，依赖 #22162；Engram 相邻改动 [#24129](https://github.com/vllm-project/vllm-ascend/pull/24129)（MRV2 表共享）、[#23870](https://github.com/vllm-project/vllm-ascend/pull/23870)（dummy 加载 + offload，**【12-05 更新】12-04 已合入**）、[#24380](https://github.com/vllm-project/vllm-ascend/pull/24380) / [#24420](https://github.com/vllm-project/vllm-ascend/pull/24420)（共享 UVA 释放）其余仍 Open，合并顺序需协调。**【12-05 更新】新增 [#24647](https://github.com/vllm-project/vllm-ascend/pull/24647)（Open，12-04 新建）：layerwise reload 会把 CPU-offload 的 Engram 表重新物化到设备，每 rank 多占 22.89 GiB；做法是在参数上设置 `_skip_layerwise_reload` 并 patch `get_layer_params_buffers` / `get_layer_tensors` 两个公共入口。它与本项的 host-offload 加载、A11 的 W8 loader 钩子是同一类问题。**DeepSeek V4 压缩器 reserved-block 修复 [#23637](https://github.com/vllm-project/vllm-ascend/pull/23637) Open。 | 按模型拆交付，分别核对实际读取的 runtime tensor、原图 replay、A→B→A 和冷启动对照；不重复已有 PR。已有模型修复中包含 layerwise 回归，不能据此认定每个 PR 都已完成 Direct 验收。**Engram 表值更新目前没有在途的测试 PR**，需重新补一个不依赖 #22162 合入顺序的覆盖方案，或把覆盖并入 #22162。 |
| A3 | **Direct 四条传输路径的持续验收**。两种 transport 和 packed helper 已存在，但 Qwen 回归目前仅对 unpacked 枚举 Direct；packed 仍共享 skip。这里首先是验收与回归缺口，不能表述为"没有 packed 实现"。 | Direct [#64336](https://github.com/vllm-project/vllm/pull/64336)；新 packed 协议 [#68043](https://github.com/vllm-project/vllm/pull/68043) 已合入，但后者晚于 Ascend 配套。 | RFC #22836、RL 测试 RFC [#12073](https://github.com/vllm-project/vllm-ascend/issues/12073)；公共 packed 复用 [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676) 已合入；#22615 Draft；IPC 进一步复用 [#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) Draft（带 `merge-conflicts`）。【12-03 增补】IPC 覆盖新增 [#24224](https://github.com/vllm-project/vllm-ascend/pull/24224)（Step5 text/VL TP2 **unpacked** IPC，A5，**`reload_mode="layerwise"`，不是 Direct 验收**）、[#21697](https://github.com/vllm-project/vllm-ascend/pull/21697)（Qwen3.8-Flash-Next TP2 unpacked IPC，**【12-05 更新】2026-12-03 已合入**）。测试目录重构 RFC [#24085](https://github.com/vllm-project/vllm-ascend/issues/24085)、[#24025](https://github.com/vllm-project/vllm-ascend/pull/24025) Draft 会移动 weight-transfer 测试路径。**【12-05 更新】#24025 12-03 重新带上 `merge-conflicts`；#23930 于 12-03 改名为 *Separate target and draft HCCL weight-transfer tests*，12-04 有推送。** | 明确配套和每轮加载 stream；分别启用 Direct packed 测试并消除真实失败后解除 skip。旧 skip 关联的 [#18763](https://github.com/vllm-project/vllm-ascend/pull/18763) 针对 v0.30.0，不能直接算 main 修复已完成。新增 IPC 覆盖只算 IPC 可用性证据，Direct 维度仍需单独立项。 |
| A4 | **HCCL 数据面接入 LoadPlan**。当前 HCCL receive 直接调用 `model.load_weights`，没有消费计划；仅继承 NCCL 类不代表 HCCL 已使用计划加载。 | RFC [#64418](https://github.com/vllm-project/vllm/issues/64418)；核心 [#65235](https://github.com/vllm-project/vllm/pull/65235) 已在配套中；计划写入优化 [#67836](https://github.com/vllm-project/vllm/pull/67836) 已合入、晚于配套。计划式 packed [#68065](https://github.com/vllm-project/vllm/pull/68065) 仍 Draft。【12-03 增补】[#71384](https://github.com/vllm-project/vllm/pull/71384) 2026-12-03 合入：M2N 改为消费共享 load plan（direct receive / staging 复制或 cast / 现有 loader 流式加载三条路径），每次完整更新走 `start_reload`/`finish_reload`。 | #22836 将 `use_load_plan` 排除在初期支持范围；本次未检索到独立 HCCL LoadPlan 实现 PR。 | BF16 Qwen dense→MoE 小原型，复用 TraceTensor/plan，不手写 loader 分片；测 direct/fallback 字节量、更新耗时和峰值。**已合入核心可适配，计划式 packed 另标需要调研。** #71384 之后，LoadPlan 已是上游 M2N 的唯一加载入口，A4 原型应直接以 #71384 的接收路径为参照。 |
| A5 | **普通 HCCL broadcast 的多训练来源 rank**。当前只允许通信组 rank 0 发送；训练侧各 PP stage/owner 分别作为来源尚未支持。此限制不等于所有推理 PP 都不支持。 | 每轮来源 rank [#62557](https://github.com/vllm-project/vllm/pull/62557)、ParamMeta ownership/layout [#63256](https://github.com/vllm-project/vllm/pull/63256) 已合入且在配套内；来源 RFC [#63215](https://github.com/vllm-project/vllm/issues/63215)。 | 基础后端 RFC [#9406](https://github.com/vllm-project/vllm-ascend/issues/9406)、#22836；未检索到独立实现该扩展的 main PR。 | 与 M2N 分开立项；按真实 trainer PP 需求决定是否先补普通 broadcast 多来源。使用 owners 合约，验证非发送 rank 的 gather 参与。 |
| A6 | **HCCL M2N：训练/推理不同布局的 shard 直传**。main 只有普通 HCCL 和 sparse HCCL，没有注册 `hccl_m2n`。 | RFC [#46439](https://github.com/vllm-project/vllm/issues/46439)；核心 [#51520](https://github.com/vllm-project/vllm/pull/51520)、逐参数源布局 [#60934](https://github.com/vllm-project/vllm/pull/60934) 已合入且在配套内。分区 source group [#62853](https://github.com/vllm-project/vllm/pull/62853)、rank-local 目标 [#60949](https://github.com/vllm-project/vllm/pull/60949)、逐参数目标布局 [#63216](https://github.com/vllm-project/vllm/pull/63216) 均未合入，**这些扩展需要调研**。【12-03 增补】#71384 已合入：M2N 消费共享 load plan，两端要求 **M2N protocol version 3**，每次 update 重发全部声明权重，loader/finalizer 失败后必须发起新的完整 update；明确拒绝 layerwise reload、在线量化、EPLB、draft 更新与 PP 推理 worker。init 时每个 trainer rank 先完成一次完整 update 才返回，init 失败计入 incomplete-update 记账。 | 未检索到专门的 Ascend M2N RFC；[#23466](https://github.com/vllm-project/vllm-ascend/pull/23466) 底层 binding/planner、[#23467](https://github.com/vllm-project/vllm-ascend/pull/23467) engine 均 Draft；另有较早 [#22732](https://github.com/vllm-project/vllm-ascend/pull/22732) Draft（标题自述"adapted from upstream NCCL m2n backend"）。 | 已有开发，应协同收敛；先适配上游已合入合约，再评估未合入扩展。#23467 声明为三部分中的第二部分，本次未确认第三部分 PR，不能推定三部分均已提交。**#71384 改变了上游 M2N 的加载合约**：三条草案均基于旧 backend，需确认是否仍含私有目标解析逻辑；若含，应改为复用共享 load plan，并与 A4 共用同一套验收。 |
| A7 | **NPU 上的 RDT/HIXL pull 数据面**。main 尚无相应 HIXL WT 后端交付。 | P2P RDT [#43375](https://github.com/vllm-project/vllm/pull/43375) 已合入且在配套内；LoadPlan sharded RDT [#68038](https://github.com/vllm-project/vllm/pull/68038) **【12-05 更新】2026-12-03 已合入**（12-03 版记为 Open）。 | [#21013](https://github.com/vllm-project/vllm-ascend/pull/21013) Draft 已实现 HIXL `sharded_rdt` 方案；未检索到专门的该 weight-transfer RFC。异步 EPLB 的 HIXL RFC 属于不同数据面，不能充当本项交付。 | **已有实现但需要调研/验收**，先核对其依赖的上游 PR 版本、HIXL 资源与持久 buffer 约束；不能直接替换 NCCL→HCCL 即宣称完成。 |
| A8 | **草稿模型更新的 Direct 与传输验收边界**。HCCL draft 基础已具备；IPC 文档标为未验证，packed 测试跳过，DeepSeek MTP/DSpark 测试整个模块暂跳过。 | runtime draft 更新 [#46725](https://github.com/vllm-project/vllm/pull/46725) 已合入且在配套内。Direct split-load/PWAL 后续 [aoshen02#166](https://github.com/aoshen02/vllm/pull/166) 仍为个人仓 Draft；不是官方 vLLM 已合入实现。**【12-05 更新】12-03 起上游新增三条：[#71567](https://github.com/vllm-project/vllm/pull/71567) `reload_draft_weights` worker RPC（Open），供 Sleep L2 wake、`checkpoint_engine` 等经 `collective_rpc` 独立重载草稿；[#71542](https://github.com/vllm-project/vllm/pull/71542)（Open）draft-only reload 不再要求重发与 target 共享的权重；[#71885](https://github.com/vllm-project/vllm/pull/71885)（Draft）sparse_disk 更新草稿。Ascend 的 #24307、#24325 于 12-03 14:56 由 Draft 转 Ready，仍 Open。** | RFC #22836 的第二优先级；HCCL draft [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205) 已合入；[#23930](https://github.com/vllm-project/vllm-ascend/pull/23930) Open，调整测试目录并以驱动版本条件替代 DeepSeek 无条件 skip，仍保留 packed skip。【12-03 增补】[#24325](https://github.com/vllm-project/vllm-ascend/pull/24325) Open：Ascend MRV2 disk reload 只更新 target，GLM-5.3-Flash MTP 在 direct 与 layerwise 下都保留旧 draft 权重；新增 `draft_weights_path` 一并加载。[#24307](https://github.com/vllm-project/vllm-ascend/pull/24307) Open：GLM-5.3-Flash MTP loader 每次 `load_weights` 后即校验，会把 HCCL/NPU IPC 分批流式更新误判为不完整，改为 reload 完成后校验。[#24320](https://github.com/vllm-project/vllm-ascend/pull/24320) Open：每个 draft ACL graph descriptor 独立 HCCL 域（32 MiB），图释放与 ACL sleep 时销毁，实测额外 HBM 约 2.8 GiB/卡。 | 先恢复现有 HCCL 回归，再验证 IPC、packed、target/draft 交替更新和共享参数。文档限定 PP=1/NZ 关闭；PP>1 应单独调研，不能仅凭 Ascend 限制就认定上游已有完整支持。**#24325 证实 Ascend main 上 disk draft reload 存在实际缺口**，与上游 #69111 同题，应对照其契约而非各自定义 RPC 字段。#24320 引入的 per-graph HCCL 域需纳入 sleep/wake 与权重更新的通信域清理核对（A11）。 |
| A9 | **在线量化与低精 Direct 的统一加载契约**。已有低精推理或局部在线量化不代表 BF16 输入→量化 runtime→多轮 Direct 已完整对齐。 | Direct 在线量化 [#65802](https://github.com/vllm-project/vllm/pull/65802)、重定量化峰值优化 [#68171](https://github.com/vllm-project/vllm/pull/68171) 已合入但晚于配套；OOT quant config [#64056](https://github.com/vllm-project/vllm/pull/64056) 已合入且在配套内。【12-03 增补】[#71471](https://github.com/vllm-project/vllm/pull/71471) Draft（2026-12-03）：`auto` 模式下，在线量化层若有预量化 checkpoint 对应方法则默认走 Direct（`build_quantized_on_load`），不满足条件者整模型回退 layerwise；引入模型类标记 `reloads_online_quant_layerwise`（gpt-oss、Step3 text、K2 Horizon、Nemotron-Parse、Muse Spark、Inkling、MiMo-V2 MTP draft、Transformers backend）；compile cache 因子加入 reload mode、transfer backend 与 load format；仅支持完整更新。[#70901](https://github.com/vllm-project/vllm/pull/70901) gpt-oss 在线量化 Direct，Draft。 | 在线量化 RFC [#22067](https://github.com/vllm-project/vllm-ascend/issues/22067)；[#21987](https://github.com/vllm-project/vllm-ascend/pull/21987) Open；MXFP8 reload [#22941](https://github.com/vllm-project/vllm-ascend/pull/22941) Open、SFA [#24100](https://github.com/vllm-project/vllm-ascend/pull/24100) Draft、MLA [#24111](https://github.com/vllm-project/vllm-ascend/pull/24111) Open。[#22712](https://github.com/vllm-project/vllm-ascend/pull/22712) 已关闭未合入，不能算交付。**【12-05 更新】新增 [#24572](https://github.com/vllm-project/vllm-ascend/pull/24572)（Open，12-04）：统一 official FP8 与 ModelSlim W8A8_MXFP8 的 DeepSeek `wo_a`/`wo_b` 运行时布局，改的是低精权重加载路径，需纳入本项的 kernel storage 核对；#22941 的冲突 12-04 已解除，#24100 带 `merge-conflicts`。level-2 wake 后量化模型的原生 reload 不生效，见 A13。** | 保持第三优先级。分别验证预量化更新和 BF16 在线量化，不恢复已撤下的 BF16 可选 NZ/PD 扩展；按实际量化 kernel 的 storage/scale 消费路径适配。**配套 #71471 时需审计 NPU 模型类是否"绕过 loader 写权重"并决定是否打 `reloads_online_quant_layerwise` 标记**；未标记而实际绕过者，dummy start 检测不到，首次更新才在 finish 失败。 |
| A10 【12-03 增补】 | **EPLB 重平衡后的权重更新**。EPLB 在原位移动专家后，checkpoint 专家仍按初始放置写入，被移动的槽位持有错误专家，输出静默损坏；与传输方式、reload 模式无关，也影响 `reload_weights`。 | [#71474](https://github.com/vllm-project/vllm/pull/71474) Draft（tracker #54477 **F15**）：`RoutedExperts.weight_loader` 按当前 `logical_to_physical_map` 写入所有持有该专家的物理槽位；更新前 `EplbState.drain_async()`；`_check_update_complete` 只检查 parameters/buffers。明确 **MegaMoE 未修**（`deep_gemm_mega_moe.py` 仍假定初始放置）。相关 [#59063](https://github.com/vllm-project/vllm/pull/59063) Open（reload 期间门控 EPLB 重平衡）、[#55228](https://github.com/vllm-project/vllm/pull/55228) Open（EPLB 托管模型直接拒绝 reload/传输）。#71384 的 M2N 与 #68038 的 load plan 也拒绝 EPLB。 | EPLB roadmap [#20602](https://github.com/vllm-project/vllm-ascend/issues/20602)；本次未检索到 Ascend 上 EPLB × 权重更新的联合 PR 或测试。#23430 的验证限定"static expert placement"，未覆盖重平衡。**【12-05 更新】[#24393](https://github.com/vllm-project/vllm-ascend/pull/24393)（MegaMoe 容错缩容）已于 12-04 合入，它改变专家放置/归属，A10 的放置映射核对现在有了一个已落地的触发点；#20602 下 12-03 的新认领只涉及 A3 上在线专家重排的收益测量，仍不涉及"重平衡后更新"。** | **需要调研 + 验收**。先确认 Ascend EPLB 当前实现与上游 `EplbState` 的接口一致性，再决定：在 #23430 验收中加入"重平衡 → 更新 → 对照"用例；fused MC2/MegaMoE 的 expert 路径需有等价于 #71474 的放置映射，且上游自己尚未修 MegaMoE。tracker 另记 F4：online MoE + EPLB 因临时 scale 被拒绝。 |
| A11 【12-03 增补】 | **Sleep/Wake 生命周期与权重更新的交叉**。Ascend sleep 后端已集成，但 loader 生命周期钩子未接入、KV connector sleep 契约缺失，二者都直接影响更新前后的状态恢复。 | Ascend RFC [#22572](https://github.com/vllm-project/vllm-ascend/issues/22572) 对齐的上游：sleep/wake 正确性分类 [#48310](https://github.com/vllm-project/vllm/issues/48310)、生命周期 [#48311](https://github.com/vllm-project/vllm/issues/48311)、loader hooks [#57011](https://github.com/vllm-project/vllm/pull/57011)、所有权 [#53343](https://github.com/vllm-project/vllm/issues/53343)、pinned 备份策略 [#55206](https://github.com/vllm-project/vllm/pull/55206)、NCCL 通信器释放 [#51485](https://github.com/vllm-project/vllm/pull/51485)。#22572 评论另引用 vllm [#69828](https://github.com/vllm-project/vllm/pull/69828)（allocator data copy 子类钩子），本次未核对其状态。 | #22572 的 13 个 workstream 中与权重更新直接相关的：**W8 loader 生命周期钩子（Todo）**——`NPUWorker.sleep` 从不调用钩子，rfork/netloader/bigtensorloader 持有的 NPU 状态从不暂停；**W7 KV connector sleep 契约（Todo，无负责人）**——RFC 称其为唯一会静默损坏数据的缺口，Mooncake 变体在权重更新后可能服务陈旧 KV；W9 主机备份策略（进行中）。已合入 [#22822](https://github.com/vllm-project/vllm-ascend/pull/22822)（2026-11-24）；**【12-05 更正】#22629（11-27）、#22865（11-28）、#23137（11-25）均已合入，12-03 版误列入"进行中"。**仍进行中：[#23785](https://github.com/vllm-project/vllm-ascend/pull/23785)、[#24073](https://github.com/vllm-project/vllm-ascend/pull/24073)、[#24233](https://github.com/vllm-project/vllm-ascend/pull/24233)、[#22421](https://github.com/vllm-project/vllm-ascend/pull/22421)（HCCL 通信器内存释放；`HcclCommSuspend` 不支持释放内存）、[#20427](https://github.com/vllm-project/vllm-ascend/pull/20427)。**【12-05 更新】新增两项：① #22572 评论（12-03）确认 MXFP8/MXFP4 模型在 level-2 wake 后原生 reload 不生效，见 A13；② A2 上 `test_sleep_wake.py` 的 sleep level-1 请求确定性挂起（12-03 daily 两批共 4 次，v0.34.0 与 main 快照都有），跟踪 issue [#24423](https://github.com/vllm-project/vllm-ascend/issues/24423)，#22822 下有分析指向 `CaMemBackend.suspend` 的 NPU→host offload 阻塞。** | 第 3 节"loader sleep/wake/reload hooks"一行原本写"检查是否经过必要 hook"，**#22572 W8 已给出否定答案**，应从"检查"升级为"实现"。权重更新侧应与 W8/W7 负责人对齐：更新前 drain 通信域（含 #24320 的 per-graph 域）、更新后 KV 失效策略。RFC 另指出 `--enable-nccl-comm-suspend` 等 flag 在 Ascend 上"接受但无效"，RL 默认配置中若引用需核对。 |
| A12 【12-03 增补】 | **Direct 更新后运行时布局（padding/NZ/stride）保持契约**。上游 ROCm 出现 Direct 更新后 MoE 行 padding 丢失、图回放按旧 stride 读密集字节的静默错误；Ascend 的 NZ 与 expert-list 地址保持属同一类不变量，需要一条可复用的回归契约。 | [#71171](https://github.com/vllm-project/vllm/pull/71171) Open（2026-12-02）：begin 时把参数 view 回 checkpoint 布局，finish 重跑 `process_weights_after_loading`，但 `_maybe_pad_weight` 对 weight update 提前返回，导致 `data_ptr` 不变而 stride 变密；修法为在原 storage 内原地重 padding。作者报告 Qwen3-30B-A3B 的平均 logprob 偏差由 6.35 降至 0.081 nats/token。**【12-05 更新】同类新增两条：[#71541](https://github.com/vllm-project/vllm/pull/71541)（Open）MXFP8 后处理替换 scale 张量，已捕获的图回放读到旧地址；[#71670](https://github.com/vllm-project/vllm/pull/71670)（Draft）Direct 重跑后处理前必须还原 `move_parameter` 登记的 runtime 改名。Ascend 的 [#24678](https://github.com/vllm-project/vllm-ascend/pull/24678)（Open，12-04）把 Kimi KDA 的 BF16 gate 改为 KN/NZ storage，自述 reload 时恢复 checkpoint 布局并原地刷新持久 buffer、保持 ACLGraph 地址，可并入第 3 项探针的核对对象。** | #22615 与 #23430 自述保留 NZ 分配、expert-list 与运行时地址，并带 NZ tensor/list 的 GMM 图回归探针；本次未逐条核对探针是否同时断言 **stride/物理布局** 与地址。 | 不作为新功能立项，作为 **A1 验收契约的补充**：把"cold 与 reload 后 `data_ptr`、stride、物理 NZ 布局一致 + 原图回放对照"固化为每条 MoE Direct 路径的必过检查，可直接借用 #71171 的最小复现结构。 |
| A13 【12-05 更新】 | **量化模型在 level-2 wake 后的原生 reload 不生效**。Sleep level 2 释放权重后，wake 走原生 reload；Ascend 的 MXFP8/MXFP4 量化方法不会在这次 reload 里重新变换权重。 | 上游原生 reload 会还原 checkpoint 布局并重跑 `process_weights_after_loading()`；对应的 loader hooks 见 [#57011](https://github.com/vllm-project/vllm/pull/57011)。 | #22572 评论（12-03，sleep 后端作者确认）：Ascend 的 MXFP8/MXFP4 方法按私有 `_mxfp8_transformed` / `_mxfp4_transformed` 标志提前返回，原生 reload 不清这个标志；自定义 `restore_weights_for_rl_loading()` 没有原生调用方。评论明确这是既有的 Ascend 集成缺口（不是 #23785 引入），阻塞 level-2 + native reload，要求单独跟踪，并 cc 了 #22615 的作者。目前只有这一条评论，没有对应 PR 或 RFC。 | 作为 A11（W8 loader 钩子）与 A9 的交叉项单独立任务。修法二选一：在 `start_reload()` 前调用 restore，或让 `process_weights_after_loading()` 检测到 checkpoint 布局时重置标志并重新变换。验收覆盖 MXFP8/MXFP4 模型的 sleep level 2 → wake → 原生 reload。 |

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

【12-03 增补】A10/A11/A12 的代码证据来自 PR/issue 正文引用的文件（如 `routed_experts.py`、`NPUWorker.sleep`），未在 Ascend `fa3e6b7021` 上重新定位行号，故不列入上表；A13 同理。

## 3 配套升级后优先继承的增量

下列 PR 已进入官方 vLLM main，但均不在当前 Ascend 官方验证提交 `c410543d9f` 中。公共逻辑优先由上游提供；任务应写成"配套后对齐并验证"，而不是全部列为新建 NPU 功能。

| 能力 | vLLM PR | Ascend 工作边界 |
| --- | --- | --- |
| `VLLM_RELOAD_MODE=auto` 默认选 Direct | [#68041](https://github.com/vllm-project/vllm/pull/68041) Merged | 继承模式选择；检查 NPU 兼容性拒绝条件与实际选中模式一致。当前平台 guard 仅匹配字面量 `direct`，升级后要核对 auto 的行为。**【12-05 更新】新增 [#71565](https://github.com/vllm-project/vllm/pull/71565)（Open，12-03）：`auto` 下即使没有 `weight_transfer_config`（Sleep L2 wake 后的 `reload_weights`、`checkpoint_engine`、自定义 loader）也默认 Direct。若 NPU 的拒绝条件仍只匹配字面量 `direct`，这条路径会绕过平台 guard。** |
| 参数级完整性与 padding 初始化 | [#65799](https://github.com/vllm-project/vllm/pull/65799)、[#67563](https://github.com/vllm-project/vllm/pull/67563) Merged | 继承通用计数和 `fill_on_reload`；只补融合 shard/expert 等真实未覆盖语义。参数级覆盖不代表每个 shard 都覆盖。 |
| NCCL/IPC 统一 packed chunk 协议与大 tensor 分段 | [#68043](https://github.com/vllm-project/vllm/pull/68043) Merged | 对齐 NPU metadata、分段、对齐与 stream 契约；已有 packed 实现不等于已经采用新 wire format。 |
| 单 rank unpacked IPC 发送前同步 | [#68578](https://github.com/vllm-project/vllm/pull/68578) Merged | 检查升级后的公共发送方法与 NPU override 的同步分工。当前 NPU gather 的单 rank 早退是需要核对的位置；本次未实测证明 NPU 竞态。 |
| finish 时显式 baseline 校验 | [#59371](https://github.com/vllm-project/vllm/pull/59371) Merged | 继承前端和公共 finish 校验，验证 NPU 参数 checksum 与失败保持暂停。基本 Weight Checker 已存在。 |
| loader sleep/wake/reload hooks | [#57011](https://github.com/vllm-project/vllm/pull/57011) Merged | 检查 NPU worker/runner override 是否经过必要 hook。Sleep1/2 已有实现，不应因此重新立项整个 Sleep。**【12-03 增补】#22572 W8 已确认 `NPUWorker.sleep` 未调用这些钩子，此项为待实现而非待检查。** |
| sparse_disk 与 sparse 通信扩展点 | [#69112](https://github.com/vllm-project/vllm/pull/69112)、[#70341](https://github.com/vllm-project/vllm/pull/70341) Merged | `sparse_hccl` 已存在；先判断 disk delta 的设备通用性，验证后复用。通信 hook 可用于精简已有 sparse HCCL，不预设需要新造 backend。 |
| Rust gRPC token 版本区间 | [#70674](https://github.com/vllm-project/vllm/pull/70674) Merged | 前端配套后验证。基础版本标签、Python/OpenAI 输出区间 [#49040](https://github.com/vllm-project/vllm/pull/49040)、[#59582](https://github.com/vllm-project/vllm/pull/59582)、[#61347](https://github.com/vllm-project/vllm/pull/61347) 已在配套中，不列为整体缺失。 |
| 【12-03 增补】M2N 消费共享 load plan | [#71384](https://github.com/vllm-project/vllm/pull/71384) Merged 2026-12-03，晚于配套 | 上游 M2N backend 已重写接收路径并升到 protocol version 3。Ascend 三条 M2N 草案若改编自旧 backend，配套后需对齐新协议；init 阶段"每 rank 完整 update 后返回"的语义也会改变 init 耗时，HCCL 版本需据此设计 init 的 pause（见第 4 节 #69034）。 |
| 【12-05 更新】配套 PR 的进展 | 配套 PR 序列为 [#22176](https://github.com/vllm-project/vllm-ascend/pull/22176)（main2main 1202）→ [#24529](https://github.com/vllm-project/vllm-ascend/pull/24529)（Main2Main 1204）→ [#24565](https://github.com/vllm-project/vllm-ascend/pull/24565)（每日续作）→ [#24641](https://github.com/vllm-project/vllm-ascend/pull/24641)（release tag 升级到 v0.35.0rc0） | 截至 12-05 均未合入：#22176、#24529 为 Open 且带 `merge-conflicts`，#24565、#24641 为 Draft。#24565 自述 main 车道的 vLLM 已从 `bb3c77db` 推进到 `4d9af80a`（跨 98 个上游提交），release 车道为 v0.34.0。与 #22615 固定的 `c410543d9f` 之间的差距继续拉大，上表各项都还谈不上继承。 |

## 4 上游未合入及需要调研的工作

以下各项均为**需要调研**。其中 Open 非 Draft 也仍未合入；RFC-only 项没有可据以承诺完整继承的实现 PR。

| 方向 | 当前上游 PR 或规划 | Ascend 对应工作与边界 |
| --- | --- | --- |
| 不完整更新后阻止恢复服务 | [#70364](https://github.com/vllm-project/vllm/pull/70364) Open；[#68094](https://github.com/vllm-project/vllm/pull/68094) Draft；更新失败 RPC 的 [#57854](https://github.com/vllm-project/vllm/pull/57854) Open | 对应 #16322、#22836、RL roadmap [#19613](https://github.com/vllm-project/vllm-ascend/issues/19613)。区分已有 incomplete 状态与尚未全面落地的调度拒绝，不能把存在状态字段当作所有恢复入口已经封住。**【12-05 更新】容错 RFC #69590 §2.4 开始落地：[#71907](https://github.com/vllm-project/vllm/pull/71907)（Open，12-04）让 start/finish 按版本幂等并在 `/weight_info` 暴露三态（`committed` / `incomplete` / `poisoned`）；[#71917](https://github.com/vllm-project/vllm/pull/71917)（Open）做同样的状态上报，#71902 已作为它的重复关闭。三态一旦合入，#16322 所述的状态字段会变，Ascend 侧的恢复入口要按新语义重新核对。** |
| 有界等待、abort、可重试的完整重传 | RFC [#64374](https://github.com/vllm-project/vllm/issues/64374)，前置 [#64335](https://github.com/vllm-project/vllm/pull/64335) 已合入，但未找到完整协议的实现 PR | HCCL main 已在 init 开头 shutdown 旧组，不能再把 communicator 重建清理整项列为缺失；缺的是有界初始化/等待、中断、错误语义与安全重试的完整链路。 |
| IPC 设备扩展点与公共实现复用 | [#70773](https://github.com/vllm-project/vllm/pull/70773) → [#70027](https://github.com/vllm-project/vllm/pull/70027)，均 Draft；公共 stream 相关 [#70504](https://github.com/vllm-project/vllm/pull/70504) Open | 已有 Ascend companion [#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) Draft（带 `merge-conflicts`）。优先跟这条依赖链；较早 [#68608](https://github.com/vllm-project/vllm/pull/68608) 是重叠扩展点提案，不再另建一套任务。**【12-05 更新】新增 [#71627](https://github.com/vllm-project/vllm/pull/71627)（Open，12-03）：per-GPU CUDA IPC 接收路径加静态 metadata 缓存，EP-local shard 免跨 rank all-gather。#23330 对齐时要一并判断 NPU IPC 是否有同样的按 rank 直连需求。** |
| IPC typed handle，降低不安全序列化依赖 | [#70856](https://github.com/vllm-project/vllm/pull/70856) Open；packed buffer expandable-segment 修复 [#70441](https://github.com/vllm-project/vllm/pull/70441) Draft | CUDA handle schema 不能直接当 NPU handle schema；研究复用验证/编码框架、NPU rebuild 和旧协议兼容。不能提前宣称 NPU HTTP IPC 已可关闭不安全序列化开关。 |
| LoadPlan 的覆盖与修复 | refit CI [#69071](https://github.com/vllm-project/vllm/pull/69071)、fused-storage 写入归属 [#69074](https://github.com/vllm-project/vllm/pull/69074)、detach tracing [#69075](https://github.com/vllm-project/vllm/pull/69075)、dtype re-view fallback [#70887](https://github.com/vllm-project/vllm/pull/70887)，均 Draft | A4 接入时同步跟进。尤其 #70887 涉及复用 plan 后的正确性，不能把所有 loader 都假定为 direct。 |
| packed/PP 传输性能 | planned packed [#68065](https://github.com/vllm-project/vllm/pull/68065)、PP-stage broadcast [#67841](https://github.com/vllm-project/vllm/pull/67841)、逐专家预处理批量化 [#67837](https://github.com/vllm-project/vllm/pull/67837)；**【12-05 更新】#67837 已关闭未合入**，#68065、#67841 仍 Draft | 先分离协议/计划层与 CUDA kernel 优化。HCCL stage 并行和 NPU kernel 值得做原型，但不等于可直接移植全部实现。旧 #67839/#67840 与 #68065 重叠，不独立排期。 |
| 草稿模型进一步更新与校验 | 同 checkpoint disk draft reload [#69111](https://github.com/vllm-project/vllm/pull/69111) Open；draft checker [#68642](https://github.com/vllm-project/vllm/pull/68642) Open；多 worker reset 协调 [#69514](https://github.com/vllm-project/vllm/pull/69514) Draft；个人仓 [aoshen02#166](https://github.com/aoshen02/vllm/pull/166) Draft | 在已有 #20205 上补增量；disk reload 和 online draft session 分开。tracker 将个人仓 #167 的工作归入 #166，但 #167 的 GitHub 状态仍为 Open；不独立重复排期。**【12-03 增补】Ascend 侧已有同题 PR #24325（disk draft reload）与 #24307（流式 draft 更新的校验时机），见 A8；上游 tracker F7 另记 `draft_lm_head_quantization` 在 direct 冷启动被拒。** **【12-05 更新】新增 #71567（`reload_draft_weights` RPC）、#71542（draft-only reload 免重发共享权重）、#71885（sparse_disk 更新草稿），见 A8。** |
| Direct + LoRA 与在线 adapter 更新 | [#69036](https://github.com/vllm-project/vllm/pull/69036) Draft、[#68978](https://github.com/vllm-project/vllm/pull/68978) **【12-05 更新】2026-12-03 已合入**；HTTP [#70513](https://github.com/vllm-project/vllm/pull/70513)/[#70514](https://github.com/vllm-project/vllm/pull/70514) **【12-05 更新】12-03 关闭未合入，由 [#71668](https://github.com/vllm-project/vllm/pull/71668)（Draft）/ [#71669](https://github.com/vllm-project/vllm/pull/71669)（Open，叠在 #71668 上）接替**；IPC 事务更新 [#70813](https://github.com/vllm-project/vllm/pull/70813) Draft；**【12-03 增补】adapter 版本进入 prefix-cache key [#70830](https://github.com/vllm-project/vllm/pull/70830) Open** | Ascend LoRA RFC [#23427](https://github.com/vllm-project/vllm-ascend/issues/23427) 讨论推理正确性/结构支持；文档 PR [#18592](https://github.com/vllm-project/vllm-ascend/pull/18592) Open。两者不能充当统一在线 adapter 更新协议已交付的证明。内部 tensor adapter 前置 #69229 已合入，也不代表公开更新协议完成。#70830 提示在线 adapter 更新必须同时处理 prefix cache 失效。 |
| 离线 LLM reload 与旧缓存失效 | [#70725](https://github.com/vllm-project/vllm/pull/70725) Draft | 复用 Worker reload 之上新增调用与缓存语义。Ascend disk reload 的当前 config context 修复 [#24079](https://github.com/vllm-project/vllm-ascend/pull/24079) Open，是不同层次的现有工作。**【12-05 更新】#70725 作者 12-04 同意 [#71809](https://github.com/vllm-project/vllm/pull/71809)（进程内 trainer 的 `local` weight-transfer backend，Open）作为同场景更合适的归属，#70725 去留待定。** |
| 校验/权重版本的后续完善 | Ray finish baseline [#70702](https://github.com/vllm-project/vllm/pull/70702)、启动时版本传播 [#70593](https://github.com/vllm-project/vllm/pull/70593)（**【12-05 更新】12-03 关闭未合入：改用启动前的 `POST /update_weight_version` 设定初始版本**）；#70702 仍 Open | 公共控制面优先继承，不在 NPU backend 重写。**【12-05 更新】weight checker 有两个新缺口：issue [#71806](https://github.com/vllm-project/vllm/issues/71806) 与修复 [#71815](https://github.com/vllm-project/vllm/pull/71815)（Open）：全零参数在 reset 后仍为零，漏掉该参数的更新照样通过 baseline 比对；issue [#71443](https://github.com/vllm-project/vllm/issues/71443)：verdict 不带 candidate/update 身份，可能复用陈旧结论。** |
| 后台 staging，缩短 apply 暂停 | RFC [#68341](https://github.com/vllm-project/vllm/issues/68341)。**【12-03 增补】已找到 API PR [#69034](https://github.com/vllm-project/vllm/pull/69034)（Open 未合入，尚无后端迁移）**：`stage_weights` 引擎钩子 + `staging_status` 轮询；`VLLMWeightSyncClient` 要求 `pause_generation`/`resume_generation`，`send_weights` 内部自行 pause/resume；**worker 侧 init 含集合通信的后端（NCCL/sparse NCCL/M2N）在 `init_weight_transfer_engine` 前后也 pause** | 未检索到专门对应的 Ascend RFC/PR。它是服务期间的后台下载/解码，不等于 Direct 的 NZ checkpoint staging，也不等于 preload。仅在有对象存储/增量分发需求时立项。但 **trainer 托管 pause 一旦合入，HCCL backend 的 init 也需要 pause**，这是继承项而非新功能。 |
| ModelExpress / Connex 的 NPU 可用性 | [#58399](https://github.com/vllm-project/vllm/pull/58399)、[#63805](https://github.com/vllm-project/vllm/pull/63805) 已合入；容错 RFC [#69590](https://github.com/vllm-project/vllm/issues/69590) 将其用于重启后独立追赶 | 未看到 Ascend 专有交付证据；先核对通用 CPU/存储路径和设备 pull 依赖。**这里是可用性待确认，不是已证实整套后端不能工作。** **【12-05 更新】出现两种不绑定 CUDA/NIXL 的新后端提案：[#71858](https://github.com/vllm-project/vllm/pull/71858)（Open，12-04）内置 Mooncake 单边 RDMA/TCP 后端，动机里明确点名 Ascend NPU；[#71809](https://github.com/vllm-project/vllm/pull/71809)（Open）进程内 trainer 的 `local` 后端。对 NPU 而言，它们比 ModelExpress/Connex 更值得先做可用性探测。** |
| 重启时复用常驻权重 cache | preload [#54921](https://github.com/vllm-project/vllm/pull/54921)、CLI [#56680](https://github.com/vllm-project/vllm/pull/56680) 已合入且在配套中 | Ascend RFC [#19497](https://github.com/vllm-project/vllm-ascend/issues/19497)、实现 [#19805](https://github.com/vllm-project/vllm-ascend/pull/19805) Open。它是快速重启的相邻能力，不是每轮 live update 的直接替代。 |
| 【12-03 增补】EPLB 重平衡后的更新 | [#71474](https://github.com/vllm-project/vllm/pull/71474) Draft；[#59063](https://github.com/vllm-project/vllm/pull/59063)、[#55228](https://github.com/vllm-project/vllm/pull/55228) Open。三者取向不同：修放置、门控重平衡、直接拒绝 | 见 A10。先定 Ascend EPLB 的接口对齐，再决定跟随哪一种；上游 MegaMoE 自身未修，Ascend fused MC2/MegaMoE 路径不能指望直接继承。 |
| 【12-03 增补】Direct 后 MoE padding/布局保持 | [#71171](https://github.com/vllm-project/vllm/pull/71171) Open（ROCm 专用修复，公共契约不变） | 见 A12。不立功能项，把"地址 + stride/物理布局 + 原图回放"纳入 A1 验收。 |
| 【12-03 增补】`auto` 下在线量化默认 Direct | [#71471](https://github.com/vllm-project/vllm/pull/71471) Draft；[#70901](https://github.com/vllm-project/vllm/pull/70901) Draft | 见 A9。配套时审计 NPU 模型类的 loader 绕过与 `reloads_online_quant_layerwise` 标记；compile cache 因子新增 reload mode/transfer backend/load format，Ascend 自有量化 config 需相应加入。 |
| 【12-03 增补】Sleep/Wake 对齐 | 见 A11；上游分类 [#48310](https://github.com/vllm-project/vllm/issues/48310)、生命周期 [#48311](https://github.com/vllm-project/vllm/issues/48311)；#22572 另列 [#65769](https://github.com/vllm-project/vllm/issues/65769)、[#52479](https://github.com/vllm-project/vllm/issues/52479)（L2 wake 不重载投机 draft 权重，静默） | W7/W8 为 Todo 且 W7 无负责人；W13（收敛到 `super()`）建议最后做。#52479 的现象提示 Ascend L2 wake 与 draft 更新需联合验收（A8）。 |
| 【12-05 更新】量化模型在 level-2 wake 后的原生 reload | 见 A13（#22572 评论） | A13 单独立任务，挂在 #22572 W8 下；与 A9 的 kernel storage 核对共用验收 |
| 【12-05 更新】Direct 的参数改名与 scale 地址 | [#71670](https://github.com/vllm-project/vllm/pull/71670)（Draft）重跑后处理前还原参数改名；[#71541](https://github.com/vllm-project/vllm/pull/71541)（Open）refit 后保持 MXFP8 scale 地址 | 配套后核对 NPU 上是否同样存在 `move_parameter` 的 runtime 改名、以及后处理替换 scale 张量两类问题；后者并入 A12 的地址断言 |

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
| 【12-03 增补】[#22572 Sleep/Wakeup Upstream Alignment](https://github.com/vllm-project/vllm-ascend/issues/22572) | #48310、#48311、#57011、#53343、#55206、#51485、#62150 | **Sleep 侧的主跟踪入口**。W8（loader 钩子）与 W7（connector sleep 契约）应作为权重更新任务的显式依赖写入，而不是在两个 RFC 里各写一句"待检查"。 |
| 【12-03 增补】[#20602 EPLB Roadmap Q4 2026](https://github.com/vllm-project/vllm-ascend/issues/20602) | #71474、#59063、#55228；tracker F15/F4 | A10 的归属入口。**【12-05 更新】12-03 该 roadmap 下的新认领只涉及在线重排的收益测量，未见"重平衡后权重更新"条目。**需确认该 roadmap 是否已包含"重平衡后权重更新"；若未包含，应在 #22836 与 #20602 之间指定一方跟踪。 |
| 【12-03 增补】[#24085 Test directory layout](https://github.com/vllm-project/vllm-ascend/issues/24085) | #55421 | 测试目录镜像源码树。#23930、#24224、#24025 都在移动 weight-transfer 测试，需按同一布局落位，避免两次搬迁。 |

本次尚未检索到专门覆盖 **HCCL LoadPlan、多来源 broadcast、HCCL M2N、weight-transfer HIXL/RDT、有界重试、统一后台 staging、Connex、EPLB × 权重更新** 的 Ascend RFC。M2N 和 HIXL 已有在途 PR，应先与作者统一任务和依赖；无需为了补表格机械新增 RFC。**【12-05 更新】12-05 复查结论不变；A13 的缺口目前只有 #22572 的一条评论，没有对应 RFC。**该结论限于本次 GitHub issue 标题/相关内容检索与已读 RFC 引用。

## 6 上游 PR 状态更新

| 项目 | RFC tracker 的写法 | GitHub 实际状态 |
| --- | --- | --- |
| IPC 单 rank 发送同步 #68578 | Review | **Merged，2026-12-01** |
| finish baseline #59371 | Review | **Merged，2026-11-24** |
| sharded RDT 异常时线程池等待 #69589 | Review | **Merged，2026-11-24** |
| dummy KV-scale 默认值 #65562 | Draft | **Open 非 Draft，未合入** |
| MLA FP8 KV-scale 加载 #66666 | Draft | **Open 非 Draft，未合入** |
| Muse MegaMoE storage #69037 | Draft | **Open 非 Draft，未合入** |
| 个人仓 aoshen02#167 | Closed，折入 #166 | **GitHub 仍 Open 非 Draft；按 tracker 的工作归并关系去重** |
| 【12-03 增补】M2N 共享 load plan #71384 | tracker 正文（2026-11-20 更新）未收录 | **Merged，2026-12-03** |
| 【12-03 增补】EPLB 更新放置 #71474 | 正文标注 F15 | **Open Draft，2026-12-03 新建** |
| 【12-03 增补】ROCm MoE padding #71171 | tracker 第 23 项（ROCm reload fixes） | **Open 非 Draft，2026-12-02 新建** |
| 【12-03 增补】在线量化默认 Direct #71471 | 正文未收录（引用 hao-aaron/vllm#27 第 1.4 项） | **Open Draft，2026-12-03 新建** |
| 【12-03 增补】Ascend #23430 | 原版记为 Draft | **仍为 Draft，带 `merge-conflicts`**（**【12-05 更正】**12-03 版此处误写为"Open 非 Draft"） |
| 【12-03 增补】Ascend #23330 | Draft | **仍 Draft，带 `merge-conflicts`** |
| 【12-03 增补】Ascend #24446 | — | **2026-12-03 关闭，未合入** |
| 【12-03 增补】Ascend #22822 | — | **Merged，2026-11-24**（sleep mode backend 集成） |
| 【12-05 更新】Ascend #21697 | 12-03 版记 Open | **Merged，2026-12-03** |
| 【12-05 更新】Ascend #23870 | 12-03 版记 Open | **Merged，2026-12-04** |
| 【12-05 更新】Ascend #24393 | 12-03 版记 Draft | **Merged，2026-12-04** |
| 【12-05 更新】Sharded RDT #68038 | 12-03 版记 Open | **Merged，2026-12-03** |
| 【12-05 更新】LoRA #68978 | 12-03 版记 Open | **Merged，2026-12-03** |
| 【12-05 更新】LoRA #70513 / #70514 | 12-03 版记 Draft | **12-03 关闭未合入，由 #71668（Draft）/ #71669（Open）接替** |
| 【12-05 更新】Ascend 冲突标签 | — | **已解除：#22064（12-03）、#22162（12-03）、#22941 / #24224 / #24129（12-04）。仍带 `merge-conflicts`：#22615、#23430、#23330、#23650、#19805、#24100、#21013、#24025、#24122、#22421** |

近期还应补进原 PR 清单的内容：**#70887 LoadPlan dtype fallback、#70773/#70027 IPC 复用拆分、#70856 typed IPC handle、#69111 disk draft reload、#68642/#69514 draft checker/reset、#70725 离线 reload、#70702 Ray baseline、#70593 启动版本、#70813 LoRA IPC**。实际状态见附录。

【12-03 增补】基线后新增的上游项：**#71384（已合入）、#71474、#71471、#71171、#69034、#70830**。 **【12-05 更新】12-03 之后新增且未合入的上游项：#71858、#71809、#71907、#71917、#71815、#71627、#71670、#71567、#71542、#71885、#71565、#71541、#71668、#71669。**

上游 PR #67838/#67839/#67840 仍存在，但 Direct tracker 已将对应工作归入已合入 #68043 和在途 #68065；不因旧 PR 仍 Open 就重复排期。个人仓 #167 的工作由 tracker 归入 #166，#178 归入 #177；这种归并不等于 PR 已合入，个人仓 PR 也不得标成官方 vLLM 已合入。

## 7 建议进入我们任务表的顺序

1. **BF16 当前交付收尾**：与 #23430、#23650、#22064、#22162、#23828 等既有 PR 协同，按 Qwen3 dense/MoE → 四条传输 → Qwen3.5 → DeepSeek/GLM/Kimi/MiniMax/Step5 递进。每个模型分别保留 eager、FULL_DECODE_ONLY、no-sleep 与 sleep1/2 的支持边界。**【12-03 增补】#23430 解冲突后，按 A12 补"地址 + stride/物理布局 + 原图回放"断言；Engram 表值更新覆盖需重新补 PR（#24446 已关闭）。**
2. **并行做 BF16 性能与分布式原型**：LoadPlan 接入、已有 M2N PR、IPC 上游复用可以由不同开发承担；各自复用同一套正确性验收。多来源 broadcast 是否独立排期由 trainer PP 需求决定。**【12-03 增补】#71384 之后建议把 A4 与 A6 合并为一条"LoadPlan 数据面"任务线：先做 HCCL 共享 load plan 接入，M2N 在其上对齐 protocol v3；三条 M2N 草案先做一次去重。**
3. **配套升级增量清单交给配套工作衔接**：auto、完整性、packed 协议、finish checker、loader hooks；我们只承担与权重更新有关的 NPU 接口和回归，不承担无关 main API 重构。**【12-03 增补】新增 #71384（M2N 协议 v3）与 #69034 合入后的 trainer 托管 pause（HCCL init 前后需 pause）。**
4. **第二优先级**：恢复 HCCL draft 回归，再扩 IPC/packed、Direct split-load、共享参数、disk draft reload 和校验。**【12-03 增补】disk draft reload 以 #24325 为起点对照上游 #69111；#24320 的 per-graph HCCL 域纳入 sleep/wake 清理核对。**
5. **第三优先级**：预量化与在线量化 Direct、MXFP8 MLA/SFA 等具体 kernel 状态。LoRA、后台 staging、复杂容错按实际需求调研，不阻塞 BF16 主线。**【12-03 增补】配套 #71471 时同步审计 `reloads_online_quant_layerwise`。**
6. **【12-03 增补】横切项**：EPLB × 权重更新（A10）与 Sleep/Wake W7/W8（A11）不单独排优先级，但必须写进 A1/A8 的验收前置；两项目前在 Ascend 都没有在途 PR。
7. **【12-05 更新】**新增三点：A13（量化模型 level-2 wake 后原生 reload 不生效）单独立任务并挂到 #22572 W8；#24393 已合入，对 A10 做一次专家放置映射的核对；#71565 若合入，`auto` 下的 `reload_weights` 会绕过只匹配字面量 `direct` 的 NPU guard。

每个 WeightTransfer 支持 PR 合入前，简介或评论须明确记录**当前最新分支代码的本地模型 `IPC/HCCL × unpacked/packed` 测试**，附两仓 SHA、模型规模、硬件、执行模式和结果。UT、作者早期 head 的实验、被 skip 的测试，以及只设置 Direct 环境变量，都不能替代这个验收记录。

## 附录

### 上游 vLLM

| PR | 内容 | 状态 | c410 配套 | 更新日期 |
| --- | --- | --- | --- | --- |
| [#69037](https://github.com/vllm-project/vllm/pull/69037) | [Bugfix][Muse] Keep MegaMoE expert storage across direct weight reloads | Open 非 Draft 未合入 | — | 2026-11-30 |
| [#68038](https://github.com/vllm-project/vllm/pull/68038) | [RL] Sharded RDT on the load plan | **Merged 2026-12-03**（【12-05 更新】） | 否（晚于配套） | 2026-12-03 |
| [#68065](https://github.com/vllm-project/vllm/pull/68065) | [RL][Weight Transfer] Packed NCCL: planned producer and planned receive into the model | Draft 需要调研 | — | 2026-11-20 |
| 【12-03】[#71384](https://github.com/vllm-project/vllm/pull/71384) | [RL] Use shared load plans for NCCL M2N | **Merged 2026-12-03** | 否（晚于配套） | 2026-12-03 |
| 【12-03】[#71474](https://github.com/vllm-project/vllm/pull/71474) | [Bugfix][EPLB] Load weight updates into the experts' current EPLB slots | Open Draft 需要调研 | — | 2026-12-03 |
| 【12-03】[#71471](https://github.com/vllm-project/vllm/pull/71471) | [RL][Model Loader] Direct reload of online quantization by default | Open Draft 需要调研 | — | 2026-12-03 |
| 【12-03】[#71171](https://github.com/vllm-project/vllm/pull/71171) | [Bugfix][ROCm] Keep MoE weight padding across a direct weight reload | Open 非 Draft 未合入（ROCm 专用） | — | 2026-12-02 |
| 【12-03】[#70901](https://github.com/vllm-project/vllm/pull/70901) | [Bugfix][gpt-oss] Online quantization with direct weight reload | Open Draft | — | 2026-11-30 |
| 【12-03】[#69034](https://github.com/vllm-project/vllm/pull/69034) | [RL] Add stage_weights and trainer-managed pause APIs | Open 未合入（无后端迁移） | — | 本次未取更新日期 |
| 【12-03】[#59063](https://github.com/vllm-project/vllm/pull/59063) | [EPLB] Gate expert balancing during weight reload | Open 未合入 | — | 本次未取更新日期 |
| 【12-03】[#55228](https://github.com/vllm-project/vllm/pull/55228) | [Bugfix][EPLB] Reject weight reloads and transfers for managed models | Open 未合入 | — | 本次未取更新日期 |
| 【12-03】[#70830](https://github.com/vllm-project/vllm/pull/70830) | [Feat][LoRA] Version adapter weights in prefix-cache keys with lora_cache_key | Open 未合入 | — | 2026-11-30 |
| 【12-05】[#68978](https://github.com/vllm-project/vllm/pull/68978) | [LoRA][MoE] Match plain checkpoint names on LoRA-wrapped experts | **Merged 2026-12-03** | — | 2026-12-03 |
| 【12-05】[#70513](https://github.com/vllm-project/vllm/pull/70513) / [#70514](https://github.com/vllm-project/vllm/pull/70514) | LoRA 经 WeightTransferEngine / 纯 HTTP 更新 | **已关闭未合入**，由 #71668 / #71669 接替 | — | 2026-12-03 |
| 【12-05】[#71668](https://github.com/vllm-project/vllm/pull/71668) / [#71669](https://github.com/vllm-project/vllm/pull/71669) | 上面两条的新载体 | Open Draft / Open 未合入（#71669 叠在 #71668 上） | — | 2026-12-03 |
| 【12-05】[#70593](https://github.com/vllm-project/vllm/pull/70593) | [Feature][RL] Propagate boot-time loaded weight_version | **已关闭未合入** | — | 2026-12-03 |
| 【12-05】[#71858](https://github.com/vllm-project/vllm/pull/71858) | [Weight Transfer] Add built-in Mooncake one-sided RDMA/TCP weight transfer backend | Open 未合入 | — | 2026-12-04 |
| 【12-05】[#71809](https://github.com/vllm-project/vllm/pull/71809) | [RL] Add an inproc weight transfer backend for in-process trainers | Open 未合入 | — | 2026-12-04 |
| 【12-05】[#71907](https://github.com/vllm-project/vllm/pull/71907) / [#71917](https://github.com/vllm-project/vllm/pull/71917) | start/finish 按版本幂等；`/weight_info` 上报更新状态（#71902 已作为 #71907 的重复关闭） | Open 未合入 | — | 2026-12-04 |
| 【12-05】[#71815](https://github.com/vllm-project/vllm/pull/71815) | [Bugfix][RL] Add opt-in randomized reset to the weight checker | Open 未合入 | — | 2026-12-04 |
| 【12-05】[#71627](https://github.com/vllm-project/vllm/pull/71627) | [RL][Weight Transfer] Support per-GPU CUDA IPC receive with static metadata caching | Open 未合入 | — | 2026-12-03 |
| 【12-05】[#71670](https://github.com/vllm-project/vllm/pull/71670) | [Model Loader] Direct reload: undo parameter renames before rerunning post-load processing | Open Draft | — | 2026-12-03 |
| 【12-05】[#71567](https://github.com/vllm-project/vllm/pull/71567) / [#71542](https://github.com/vllm-project/vllm/pull/71542) / [#71885](https://github.com/vllm-project/vllm/pull/71885) | `reload_draft_weights` RPC / draft-only reload / sparse_disk 更新草稿 | Open 未合入 / Open 未合入 / Open Draft | — | 2026-12-03 至 12-04 |
| 【12-05】[#71565](https://github.com/vllm-project/vllm/pull/71565) | [Perf][Model Loader] Enable direct weight reload by default in VLLM_RELOAD_MODE=auto | Open 未合入 | — | 2026-12-03 |
| 【12-05】[#71541](https://github.com/vllm-project/vllm/pull/71541) | [Bugfix][Model] Preserve Nemotron Shortcut MXFP8 scale addresses | Open 未合入 | — | 2026-12-03 |
| 【12-05】[#67837](https://github.com/vllm-project/vllm/pull/67837) | [Kernel][MoE] Batch every per-expert MoE weight prep loop | **已关闭未合入**（原记 Draft） | — | 2026-12-03 |

### vLLM Ascend

| PR | 内容 | 状态 | 更新日期 |
| --- | --- | --- | --- |
| [#22615](https://github.com/vllm-project/vllm-ascend/pull/22615) | [Feature] Support BF16 Direct Weight Reload on Ascend | Draft 需要调研（基于 `c410543d9f`，`merge-conflicts`） | 2026-11-25 |
| [#23430](https://github.com/vllm-project/vllm-ascend/pull/23430) | [Feature] Support direct reload for fused MC2 and MegaMoE experts | **Draft，`merge-conflicts`**（**【12-05 更正】**12-03 版误记为 Open 非 Draft） | 2026-12-03 |
| [#23650](https://github.com/vllm-project/vllm-ascend/pull/23650) | [Feature] Support direct reload for BF16 DeepSeek-V4-Flash on Ascend | Open 非 Draft 未合入，`merge-conflicts` | 2026-12-01 |
| [#23828](https://github.com/vllm-project/vllm-ascend/pull/23828) | [Feature] Adapt Step5 direct reload lifecycle | Draft 需要调研 | 2026-11-30 |
| [#22064](https://github.com/vllm-project/vllm-ascend/pull/22064) | [BugFix][RLHF] Add Kimi-K3 TP2 weight-transfer coverage and fix KDA reload | Open 非 Draft 未合入 | 2026-12-02 |
| [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162) | [BugFix] Fix Engram weight updates being ignored with cpu_offload | Open 非 Draft 未合入 | 2026-12-01 |
| [#23466](https://github.com/vllm-project/vllm-ascend/pull/23466) | [Feature][1/3] Add HcclBatchSendRecv binding and HCCL M2N transport planner | Draft 需要调研 | 2026-11-27 |
| [#23467](https://github.com/vllm-project/vllm-ascend/pull/23467) | [Feature][2/3] Add HCCL M2N weight transfer backend | Draft 需要调研 | 2026-11-27 |
| [#22732](https://github.com/vllm-project/vllm-ascend/pull/22732) | [Draft] Weight transfer HCCL m2n backend adapted from upstream NCCL m2n backend | Draft 需要调研 | 2026-11-25 |
| [#21013](https://github.com/vllm-project/vllm-ascend/pull/21013) | [Feature] Support HIXL for sharded_rdt weight transfer on Ascend | Draft 需要调研，`merge-conflicts` | 2026-11-30 |
| [#24079](https://github.com/vllm-project/vllm-ascend/pull/24079) | [BugFix] Set current vLLM config during NPUWorker.reload_weights | Open 非 Draft 未合入 | 2026-12-01 |
| [#21987](https://github.com/vllm-project/vllm-ascend/pull/21987) | [WIP] [Feature] Support online MXFP8 weight quantization | Open 非 Draft 未合入 | 2026-11-16 |
| [#22941](https://github.com/vllm-project/vllm-ascend/pull/22941) | [BugFix] Fix MXFP8 weight reload and add HCCL e2e coverage | Open 非 Draft 未合入 | 2026-11-30 |
| [#24100](https://github.com/vllm-project/vllm-ascend/pull/24100) | [BugFix][Attention] Preserve MXFP8 SFA graph inputs during weight reload | Draft 需要调研，`merge-conflicts` | 2026-12-02 |
| [#24111](https://github.com/vllm-project/vllm-ascend/pull/24111) | [BugFix][Attention] Preserve MXFP8 MLA graph inputs during weight reload | Open 非 Draft 未合入 | 2026-12-01 |
| [#19805](https://github.com/vllm-project/vllm-ascend/pull/19805) | [Feature][1/N] Support upstream preload on Ascend Model Runner V2 (ND) | Open 非 Draft 未合入，`merge-conflicts` | 2026-12-01 |
| 【12-03】[#24325](https://github.com/vllm-project/vllm-ascend/pull/24325) | [BugFix] Reload target and draft checkpoints together on Ascend MRV2 | Open 非 Draft 未合入 | 2026-12-02 |
| 【12-03】[#24307](https://github.com/vllm-project/vllm-ascend/pull/24307) | [BugFix][RL] Defer GLM-5.3-Flash MTP weight validation until reload completes | Open 非 Draft 未合入 | 2026-12-02 |
| 【12-03】[#24320](https://github.com/vllm-project/vllm-ascend/pull/24320) | [BugFix][Communicator] Isolate draft ACL graph HCCL domains | Open 非 Draft 未合入 | 2026-12-02 |
| 【12-03】[#24224](https://github.com/vllm-project/vllm-ascend/pull/24224) | [Test] Add Step5 TP2 unpacked IPC coverage（layerwise 模式） | Open 非 Draft 未合入 | 2026-12-02 |
| 【12-03】[#24446](https://github.com/vllm-project/vllm-ascend/pull/24446) | [Test] Cover the reduced Engram table in the V4.1 weight-transfer lane | **已关闭未合入** | 2026-12-03 |
| 【12-03】[#24129](https://github.com/vllm-project/vllm-ascend/pull/24129) | [BugFix][Model] Honor explicit Engram table sharing on Model Runner V2 | Open 非 Draft 未合入 | 2026-12-01 |
| 【12-03】[#23870](https://github.com/vllm-project/vllm-ascend/pull/23870) | [BugFix][Model] Fix DeepSeek-V4.1 dummy weight loading with Engram offload | **Merged 2026-12-04**（【12-05 更新】） | 2026-12-04 |
| 【12-03】[#24380](https://github.com/vllm-project/vllm-ascend/pull/24380) / [#24420](https://github.com/vllm-project/vllm-ascend/pull/24420) | [BugFix][Engram] Release shared UVA on collective failure | Open 非 Draft 未合入（两条同题） | 2026-12-03 |
| 【12-03】[#22822](https://github.com/vllm-project/vllm-ascend/pull/22822) | [Feature] Integrate Ascend sleep mode backend | **Merged 2026-11-24** | — |
| 【12-03】[#23330](https://github.com/vllm-project/vllm-ascend/pull/23330) | [Refactor][WeightTransfer] Inherit upstream IPC device hooks | Draft，`merge-conflicts` | 2026-11-26 |
| 【12-05】[#21697](https://github.com/vllm-project/vllm-ascend/pull/21697) | [BugFix][CI] Add Qwen3.8-Flash-Next TP2 unpacked IPC coverage | **Merged 2026-12-03** | 2026-12-03 |
| 【12-05】[#24393](https://github.com/vllm-project/vllm-ascend/pull/24393) | [Feature][FT] Support MegaMoe fault-tolerant scale-down | **Merged 2026-12-04** | 2026-12-04 |
| 【12-05】[#24647](https://github.com/vllm-project/vllm-ascend/pull/24647) | [BugFix] Keep CPU-offloaded Engram tables out of the layerwise reload | Open 未合入 | 2026-12-04 |
| 【12-05】[#24572](https://github.com/vllm-project/vllm-ascend/pull/24572) | [Bugfix] Normalize weight loading for FP8 and MXFP8 | Open 未合入 | 2026-12-04 |
| 【12-05】[#24678](https://github.com/vllm-project/vllm-ascend/pull/24678) | [Performance][Kimi] Use KN NZ weights for KDA QKV and KDA/DSA gates | Open 未合入 | 2026-12-04 |
| 【12-05】[#22176](https://github.com/vllm-project/vllm-ascend/pull/22176) / [#24529](https://github.com/vllm-project/vllm-ascend/pull/24529) | 配套 PR：main2main 1202 / Main2Main 1204 | Open 未合入，均带 `merge-conflicts` | 2026-12-04 |
| 【12-05】[#24565](https://github.com/vllm-project/vllm-ascend/pull/24565) / [#24641](https://github.com/vllm-project/vllm-ascend/pull/24641) | 配套每日续作 / release tag 升级到 v0.35.0rc0 | Open Draft | 2026-12-04 |

### Direct tracker 中的个人仓草案

| PR | 内容 | 状态 | 更新日期 |
| --- | --- | --- | --- |
| [#166](https://github.com/aoshen02/vllm/pull/166) | [Model Loader] Move post-load work from load_weights into the hook | Open 非 Draft 未合入 | 2026-10-23 |
| [#167](https://github.com/aoshen02/vllm/pull/167) | [Model Loader] Check one call loaded set only on complete loads | Open 非 Draft 未合入 | 2026-10-22 |
| [#177](https://github.com/aoshen02/vllm/pull/177) | [RL][Model Loader] Direct reload: raise if post-load processing moved a tensor or a host scalar | Open 非 Draft 未合入 | 2026-10-27 |
| [#349](https://github.com/aoshen02/vllm/pull/349) | [Refactor][Weight Transfer] Simplify GPUWorker weight-update lifecycle and Ray client finish RPC | Open 非 Draft 未合入 | 2026-11-24 |
| [#350](https://github.com/aoshen02/vllm/pull/350) | [Bugfix][Model Loader] Fix reload lifecycle active-state leak and reload_mode env-cache freeze | Open 非 Draft 未合入 | 2026-11-24 |
| [#351](https://github.com/aoshen02/vllm/pull/351) | [Bugfix][Weight Transfer] Encode CUDA IPC handles as msgpack-native primitives and hoist _local_gpu() | Open 非 Draft 未合入 | 2026-11-24 |

### 【12-03 增补】已核对但不纳入的相邻改动

以下项在检索中出现，经核对与权重更新无直接数据面关系，记录在此以免重复核对：

- vllm-ascend [#23361](https://github.com/vllm-project/vllm-ascend/pull/23361) fused-MC2 HCCL 窗口守卫（prefill 容量与 `HCCL_BUFFSIZE`，不涉及更新）。
- vllm-ascend [#24393](https://github.com/vllm-project/vllm-ascend/pull/24393) MegaMoe 容错缩容（FT 路径）、[#24122](https://github.com/vllm-project/vllm-ascend/pull/24122) DSpark 全局专家池（Draft）。二者改变专家放置/归属。**【12-05 更新】#24393 已于 12-04 合入，A10 的放置映射核对已被触发；#24122 带 `merge-conflicts`。**
- vllm [#71072](https://github.com/vllm-project/vllm/pull/71072)、[#71076](https://github.com/vllm-project/vllm/pull/71076)、[#71133](https://github.com/vllm-project/vllm/pull/71133) EPLB 性能/profile 修复；[#63729](https://github.com/vllm-project/vllm/pull/63729) ROCm Muse Spark EPLB。**【12-05 更新】#71076、#63729 已于 12-03 合入，#71133 仍 Open。**
- vllm-ascend [#23637](https://github.com/vllm-project/vllm-ascend/pull/23637) DeepSeek V4 压缩器 reserved-block 写入跳过：模型修复，未含 Direct 验收。
- **【12-05】**新增但不纳入：vllm-ascend [#24590](https://github.com/vllm-project/vllm-ascend/pull/24590)（ECCPU 的 HIXL 传输，属 KV 传输）、[#24507](https://github.com/vllm-project/vllm-ascend/pull/24507)（worker 关闭时关 Mooncake store client，属 W7 相邻）、[#24500](https://github.com/vllm-project/vllm-ascend/pull/24500) / [#24511](https://github.com/vllm-project/vllm-ascend/pull/24511) / [#24627](https://github.com/vllm-project/vllm-ascend/issues/24627)（EPLB 重排与阈值）；vllm [#71656](https://github.com/vllm-project/vllm/pull/71656) / [#71712](https://github.com/vllm-project/vllm/pull/71712)（Engram 的 CPU offload 加载，属冷启动）。

### 本次检索的局限

- 未登录 GitHub API 单次响应会因 PR 正文过长被截断，按更新时间排序只能看到每个查询的前若干条；draft PR 列表（vllm-ascend 共 691 条）未能完整枚举。#22615、#23828、#23330、#23430 的 Draft/冲突状态已逐页核对，其余 Ascend PR 的 Draft 状态沿用原版。
- #69034、#59063、#55228、#70901、#70830 的 Draft 标志与精确更新日期未逐一核对，附录标为"本次未取"。
- #71384、#71474 等新增 PR 与 `c410543d9f` 的祖先关系按创建日期推断（均晚于配套），未做 merge commit 级核对。
- #69828、tracker 第 23 项对应的具体 PR 未核对。**【12-05 更新】**第 23 项已定位为个人仓 aoshen02/vllm#235（Draft）；#69828 已于 11-25 合入。
- **【12-05 更新】**12-05 的核对方式：经 GitHub API 逐项读取三份文档引用的 181 个编号中落在两仓的 174 个（另 7 个是个人仓 aoshen02/vllm 的 PR，一并复查，均无变化）的 `state`、`merged_at`、`draft` 与标签，并读取 12-03 12:00 之后的时间线事件；新建项按两仓 12-03 以来全部新建 PR/issue 的标题做关键词过滤，正文只读了与本清单相关的约 30 条。
- **【12-05 更新】**未做的部分：tracker #54477、#64418、#20602、#19497、#24085 的正文在 12-03 后有编辑，只核对了与权重更新相关的条目，未逐行比对；评审意见里的技术结论未复核；配套 PR 序列与 #22176 的替代关系按分支名和正文推断，未见明确的关闭说明；新增项与配套的祖先关系未核对。
