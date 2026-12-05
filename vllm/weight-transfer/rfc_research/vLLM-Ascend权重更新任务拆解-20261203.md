# vLLM Ascend 权重更新任务拆解（2026-12-03）

本文把《工作拆分表》的 24 项逐项展开：每项说明**做什么、现状、具体子任务、验收标准、依赖与风险**。事实性描述来自两仓 PR/issue 正文与固定提交的代码位置（见《能力差距与 RFC 及 PR 清单》12-03 增补版），子任务中的"待确认"表示本次没有证据、需要在开工时核实。

**【12-05 更新】**12-05 复查了全部 24 项涉及的 PR 状态和 12-03 之后的新增项，变化写在各节的现状和子任务里。新增子任务 17 条（1.8、3.6、8.8、12.8、14.14 至 14.16、15.10、15.11、16.9、17.9、19.8、20.6、22.5、23.4、24.5、24.6）。差距清单一侧同步到 A13。

**分层。**（12-05 新增）任务按“领域 → 领域内工作项（1–24）→ 子任务（N.M）”三层组织。领域是分发单元：一个领域对应一个小组，有独立的目标、关键路径和出口标准；工作项编号与子任务编号全部保持不变，本文与其他文档里的“第 N 项”“N.M”引用继续有效。

**优先级口径**（沿用 #22836 与 #19613 的排序）：P1 = BF16 主线；P2 = 草稿/投机；P3 = 低精/在线量化；横切 = 不单独排期，但必须作为其他项的验收前置（**【12-05 更新】**按领域分发后横切项有了归属：第 3、24 项由 D2 承担，第 16 项由 D4 承担，第 15 项由 D6 承担，不再是无人认领的前置）；继承 = 随配套升级带入，只需验证。

## 0.1 领域划分（12-05 新增）

按技术栈与交付边界划分 8 个领域。领域内再细分到工作项与子任务；子任务总数 167 条（表格型 125 条、文字型 42 条）。

| 领域 | 名称 | 包含项 | 子任务数 | 建议规模 | 启动建议 |
| --- | --- | --- | --- | --- | --- |
| D1 | BF16 Direct 主线与模型适配 | 1、2、4、5、6、7 | 39 | 2–3 人 | 立即启动，主线 |
| D2 | 校验、测试与配套继承 | 3、8、13、24 | 23 | 1–2 人 | 立即启动，探针先行 |
| D3 | 数据面与传输协议 | 9、10、11、12、22 | 32 | 2 人 | 立即启动，节奏受配套影响 |
| D4 | 专家放置与重平衡（EPLB） | 16 | 9 | 1 人 | 可延后，与 D1 协同 |
| D5 | 草稿模型与投机解码 | 14 | 16 | 1–2 人 | P2，依赖 D1/D2 |
| D6 | Sleep/Wake 与资源生命周期 | 15、21 | 16 | 1–2 人 | 15.10 立即，其余按 W 排期 |
| D7 | 低精量化与 adapter | 17、18 | 14 | 1 人 | P3，17 优先、18 按需 |
| D8 | 控制面与分发后端 | 19、20、23 | 18 | 1 人 | 按需，先做 23.4 |
| — | 合计 | 24 项 | 167 | — | — |

**领域间依赖。**

```
D2（探针 / 用例 / 回归）──→ D1、D3、D4、D5、D7 的每条 Direct 路径都要带布局断言
D1（BF16 主线）──────────→ D4（MoE 放置）、D5（draft 用 target 基线）、D7（7.5 绕过 loader 清单）
D7（低精）──────────────→ D6（15.10 需要 MXFP8 / MXFP4 验证模型）
D5 ←→ D6（14.11 与 15.6 的通信域清理是同一件事）
配套升级（#24529 起）────→ D2 的 13.1、D3 的 9.5、D8 的 19.1
```

分发时先启动 D2（探针先行）与 D1（主线），D3 随配套节奏推进；D4、D5、D6、D7 依上表依赖排队，D8 按需立项。

## 0.2 领域内执行顺序与分发（12-05 新增）

### D1 · BF16 Direct 主线与模型适配（项 1、2、4、5、6、7｜39 条子任务｜2–3 人）

**目标。**把 Direct Weight Reload 在 Ascend 上从“只在各 task commit 上验证”推进到最新 head 可评审、可回归，并在已定位模型（Qwen / DeepSeek / Step5 / Kimi / GLM）上完成四条传输路径验收与性能基准。

**技能画像。**vllm-ascend 模型层权重加载、MoE 后处理（fused MC2 / MegaMoE）、NPU 图回放与 checkpoint view。

**关键路径（串行）。**1.8 解冲突 → 1.2 配套策略 → 1.3 最新 head 四路径验收 → 1.4 性能基准；2.1 解冲突 → 2.2 与 #22615 去重 → 2.3 补 packed → 2.4 契约断言。

**可并行。**4.x（DeepSeek / Engram）、5.x（Step5）、6.x（Kimi / GLM）在 1.3 之后可并行；7.x 扩散按 7.4 的业务顺序排。

**跨领域依赖。**前置 D2 的 8.1 / 8.2（packed 解除 skip）与 3.x 探针；1.2 的配套策略决定 D3 的 9.2 能否按 LoadPlan 接入；4.6 的上游同类修复已定位到个人仓 aoshen02/vllm#235。

**出口标准。**1.3 与 1.4 齐备（两仓 SHA、模型规模、硬件、执行模式、结果、耗时 / 峰值内存 / 传输字节数）；#22615 与 #23430 均无冲突且状态可评审。

### D2 · 校验、测试与配套继承（项 3、8、13、24｜23 条子任务｜1–2 人）

**目标。**把“更新是否正确”变成可重复执行的机器判定：布局不变量探针、packed 用例解除 skip、finish baseline 校验，以及配套落地后的全量回归与继承清单标注。

**技能画像。**测试框架与 CI 调度、探针与断言设计、参数级完整性校验。

**关键路径（串行）。**3.1 盘点布局改写点 → 3.2 通用探针 → 3.5 写入 #22836 合入门槛；8.1 逐条消除 packed skip → 8.2 启用 Direct packed 用例 → 8.4 目录一次到位。

**可并行。**24.x（Weight Checker）与 13.x（配套继承）的节奏由配套决定，可与 3.x / 8.x 并行；8.6 runner 标签、8.7 验收记录格式相对独立。

**跨领域依赖。**向 D1 / D3 / D4 / D5 / D7 提供探针与用例，是其他领域的验收前置；13.2 的继承清单要由各领域各自认领对应行。

**出口标准。**3.5 已写入 #22836；packed 无 skip 且 Direct 枚举生效；13.1 在配套 commit 上跑通完整 weight-transfer 回归。

### D3 · 数据面与传输协议（项 9、10、11、12、22｜32 条子任务｜2 人）

**目标。**把 HCCL / IPC 两条现有数据面对齐上游复用结构，并接入 LoadPlan、M2N protocol v3、RDT pull、sparse 等新数据面。

**技能画像。**HCCL / NPU IPC 通信、LoadPlan 计划层与 staging 分类、M2N 协议与 trainer 布局。

**关键路径（串行）。**9.1 三条 M2N 草案去重 → 9.5 对齐 protocol v3 → 9.2 HCCL receive 接入 plan_loads → 9.4 Qwen dense→MoE 原型；12.1 解冲突 → 12.4 packed chunk 协议 → 12.5 typed handle。

**可并行。**9.x（LoadPlan + M2N）与 12.x（IPC 复用）可由两人分头推进；11.x（HIXL / RDT）、22.x（sparse）、10.x（多来源 broadcast）按需立项。

**跨领域依赖。**前置 D2 的 3.x 探针；9.2 需要 D1 先定 #22615 拒绝 `use_load_plan=True` 的处理；9.5 依赖配套（#71384 晚于 `c410543d9f`）。

**出口标准。**HCCL 在 LoadPlan 下 BF16 dense / MoE 通过冷参考对照，给出 direct / fallback 字节比例与性能分解；M2N 在 v3 下与 LoadPlan 共用一套验收。

### D4 · 专家放置与重平衡（EPLB）（项 16｜9 条子任务｜1 人）

**目标。**保证 EPLB 重平衡或容错缩容之后，Direct 更新写入的是当前物理放置，避免被移动的槽位静默持有错误专家。

**技能画像。**EPLB 调度与专家放置、MoE `weight_loader` 映射、异步 drain 语义。

**关键路径（串行）。**16.1 接口对齐（以 #24393 合入后的 main 为准）→ 16.2 复现 → 16.3 放置映射移植 → 16.4 fused MC2 / MegaMoE 路径。

**可并行。**16.7 跟踪上游三条取向、16.8 RFC 归属可先行；16.6 的完整性检查口径依赖 D2。

**跨领域依赖。**依赖 D1 的 2.x（MegaMoE 专家路径）与 D2 的 3.x 探针；16.5 的 drain 要求所有 EP rank 同时进入更新，需与 D3 的通信路径一起验证。

**出口标准。**重平衡后在四条传输路径上更新，每个槽位持有正确专家，输出与冷启动一致。

### D5 · 草稿模型与投机解码（项 14｜16 条子任务｜1–2 人）

**目标。**让 draft（MTP / EAGLE / DSpark）与 target 同步更新，覆盖 HCCL / IPC / packed / disk 四类入口，并定下独立重载草稿的 RPC 契约。

**技能画像。**投机解码与 draft 图、per-graph 通信域、disk reload 与 draft checker。

**关键路径（串行）。**14.14 / 14.15 先定契约入口（上游 #71567 / #71542）→ 14.5 #24325 合入 → 14.6 #24307 合入 → 14.1 / 14.2 / 14.3 回归解除 skip。

**可并行。**14.7 draft checker、14.8 多 worker reset、14.9 split-load 调研可并行，均属调研性质；14.11 通信域清理与 D6 的 15.6 是同一件事，建议同一人。

**跨领域依赖。**前置 D2 的 8.1（packed）；14.16 与 D3 的 sparse 路径一起看；14.12 的 L2 wake 与 D6 的 sleep 语义相关。

**出口标准。**draft 在 HCCL / IPC × unpacked / packed 上通过；disk reload 后 draft 与 target 同步；A→B→A 与冷启动一致。

### D6 · Sleep/Wake 与资源生命周期（项 15、21｜16 条子任务｜1–2 人）

**目标。**补齐 sleep / wake 与权重更新的交叉面（W7 connector 契约、W8 loader 钩子、W9 主机备份），并修掉已确认的量化模型 level-2 wake 后原生 reload 失效（差距清单 A13）。

**技能画像。**sleep-mode 与内存 offload、loader 与 KV connector 生命周期、HCCL 通信器释放。

**关键路径（串行）。**15.10（A13，已被 #22572 评论点名，最高优先）→ 15.1 / 15.2（W8 loader 钩子）→ 15.3（W7 connector 契约）；15.11 先确认是否仍复现。

**可并行。**15.4（W9）、15.5（HCCL 通信器释放）、15.7（tag 覆盖）、15.8（inert flags）可并行；21.x（Preload）同属资源生命周期，但排期独立。

**跨领域依赖。**15.10 需要 D7 提供 MXFP8 / MXFP4 验证模型；15.6 与 D5 的 14.11 是同一件事；W7 目前无负责人，需先指派。

**出口标准。**更新前后的 sleep / wake 流程中 loader 与 connector 状态被正确暂停和恢复；权重更新后不服务陈旧 KV；A13 有独立 issue 与验收记录。

### D7 · 低精量化与 adapter（项 17、18｜14 条子任务｜1 人）

**目标。**让在线量化（MXFP8 / SFA / MLA）与 LoRA / adapter 在 Direct 下被正确刷新，量化 scale 与图输入不失效。

**技能画像。**量化 kernel 的 storage / scale 消费路径、graph 输入绑定、LoRA 与 adapter 版本语义。

**关键路径（串行）。**17.1 四条在途 PR 按依赖顺序合入 → 17.3 模型类标记审计 → 17.5 kernel 消费路径适配 → 17.6 两条路径分别验收。

**可并行。**17.2 #22712 去向、17.4 compile cache 因子、17.7 不恢复已撤下扩展可并行；18.x（LoRA）整体按需，不阻塞 17.x。

**跨领域依赖。**17.3 的审计依赖 D1 的 7.5（loader 绕过清单）；17.9 为 D6 的 15.10 提供验证模型；scale 张量替换类问题（上游 #71541）要纳入 D2 的 3.6。

**出口标准。**预量化 checkpoint 更新与 BF16 在线量化更新各自通过冷参考对照；未标记而实际绕过 loader 的模型类清单为空。

### D8 · 控制面与分发后端（项 19、20、23｜18 条子任务｜1 人）

**目标。**补齐更新事务语义（有界等待 / abort / 重试 / 版本）、离线与 staging 场景，以及 NPU 可用的权重分发后端探测。

**技能画像。**控制面与 RPC、存储与分发后端、容错与版本语义。

**关键路径（串行）。**23.4（#71858 / #71809 可用性三选一，成本低、结论价值高）→ 19.1 状态字段梳理（等 #71907 / #71917 去向）→ 20.2 缓存语义适用性。

**可并行。**19.x、20.x、23.x 互不阻塞；19.2 的有界等待与 D3 的 HCCL init 相关。

**跨领域依赖。**19.7 与 D2 的 24.x 联动；20.4 的 trainer 托管 pause 影响 D3 的 HCCL init；13 的继承清单里 #70674 / #69034 两行需与本领域对齐。

**出口标准。**每个子项给出“立项 / 不立项”的明确结论，不阻塞 D1–D3 主线。

## 0.3 总览（按领域分组）

| 领域 | # | 工作项 | 优先级 | 类型 | 主跟踪 RFC |
| --- | --- | --- | --- | --- | --- |
| **D1** | | | | | |
| D1 | 1 | BF16 Direct 基础收尾 | P1 | Ascend 适配 | #22836 |
| D1 | 2 | fused MC2 / MegaMoE 专家 Direct | P1 | Ascend 适配 | #22836 |
| D1 | 4 | DeepSeek V4/V4.1 后处理 | P1 | Ascend 适配 | #22836 |
| D1 | 5 | Step5 生命周期与 IPC 覆盖 | P1 | Ascend 适配 | #22836 |
| D1 | 6 | Kimi / GLM 后处理 | P1 | Ascend 适配 | #22836 |
| D1 | 7 | 其余 BF16 模型扩散 | P1 | Ascend 适配 | #22836 |
| **D2** | | | | | |
| D2 | 3 | Direct 后运行时布局保持契约 | 横切 | 验收契约 | #22836 |
| D2 | 8 | 测试：packed 解除 skip、目录迁移 | P1 | 测试 | #12073 / #24085 |
| D2 | 13 | 配套升级继承清单 | 继承 | 继承 | 配套工作 |
| D2 | 24 | Weight Checker / finish baseline | 继承 | 继承 | #16322 |
| **D3** | | | | | |
| D3 | 9 | LoadPlan 数据面（含 M2N） | P1 | 性能/分布式 | #22836（M2N 无专门 RFC） |
| D3 | 10 | 多来源 broadcast | 按需 | 性能/分布式 | #9406 |
| D3 | 11 | HIXL / RDT pull 数据面 | 按需 | 新数据面 | 无 |
| D3 | 12 | NPU IPC 上游复用与 typed handle | P1 | 继承+适配 | #22836 |
| D3 | 22 | Sparse HCCL / sparse_disk | 按需 | 继承 | #9406 |
| **D4** | | | | | |
| D4 | 16 | EPLB 重平衡后的权重更新 | 横切 | 调研+适配 | #20602 |
| **D5** | | | | | |
| D5 | 14 | 草稿模型更新 | P2 | Ascend 适配 | #22836 |
| **D6** | | | | | |
| D6 | 15 | Sleep/Wake 与权重更新交叉 | 横切 | Sleep 适配 | #22572 |
| D6 | 21 | Preload / 权重 cache | 按需 | 相邻能力 | #19497 |
| **D7** | | | | | |
| D7 | 17 | 在线量化 / 低精 Direct | P3 | Ascend 适配 | #22067 |
| D7 | 18 | Direct + LoRA / 在线 adapter | 按需 | 调研 | #23427 |
| **D8** | | | | | |
| D8 | 19 | 事务性更新：有界等待 / abort / 重试 | 按需 | 调研 | #16322 |
| D8 | 20 | 离线 reload / staging / 版本校验 | 按需 | 调研 | 无 |
| D8 | 23 | ModelExpress / Connex NPU 可用性 | 按需 | 调研 | 无 |

---

## 1 BF16 Direct 基础收尾（P1 · D1）

**做什么。** Direct Weight Reload（vLLM #54477）的核心是：更新时不重新分配参数 storage，而是把每个参数 view 回 checkpoint 布局，让 loader 直接写入原地址，finish 时重跑 `process_weights_after_loading` 恢复运行时布局；派生值留在原地址，已捕获的图可以继续回放。相比 layerwise reload，省掉整层重建和图重捕获。Ascend 侧需要在 NPU 上把这条生命周期跑通：transport 绑定 worker 设备、HCCL 初始化与 metadata 复用、IPC 有界导出/导入、强制 NZ 权重的 staging adapter、checkpoint sources 保留、profiling embedding 输入对齐。

**现状。** 基础 PR #22493 已合入；我们的 #22615 为 Draft，固定在 vLLM `c410543d9f`，自述完成 48 个 full-model sleep 矩阵用例（Qwen3-0.6B / Qwen3-30B-A3B / Qwen3.5-35B-A3B，HCCL/IPC × unpacked/packed × eager/FULL_DECODE_ONLY × sleep1/2），但只在各 task commit 上验证，最新 head 只有 UT 和少量 E2E；性能基准未提供。**【12-05 更新】#22615 带 `merge-conflicts`（标签自 11-20 起），最近推送 11-25。在途配套已指向 vLLM `4d9af80a`（#24565，Draft，自述跨 98 个上游提交），配套序列均未合入。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 1.1 | #22615 收敛到可评审 | 补 release-note fragment；刷新用户指南中仍写"仅 no-sleep"的段落（PR 自述两项待办）；清理 23 个 commit 的提交说明 |
| 1.2 | 决定配套策略 | 上游已前进（#71384、#68041 等），#22615 固定在 `c410543d9f`；**【12-05 更新】在途配套已指向 `4d9af80a`**，差距比 12-03 评估时更大二选一：现在合入、配套升级后另开兼容 PR；或等配套升级后 rebase。建议前者，避免 Draft 长期漂移 |
| 1.3 | 最新 head 四条路径验收 | HCCL/IPC × unpacked/packed，Qwen3 dense + MoE，每条附两仓 SHA、模型规模、硬件、执行模式、结果；这是 #22836 对所有 WeightTransfer PR 的合入门槛 |
| 1.4 | 性能基准 | 每轮更新耗时、峰值临时内存、传输字节数、相对 layerwise 的加速比；目前只有正确性证据 |
| 1.5 | 平台 guard 与 `auto` | 当前 guard 只匹配字面量 `direct`；配套 #68041 后 `auto` 会默认选 Direct，需核对 NPU 拒绝条件与实际选中模式一致。**【12-05 更新】上游 #71565（Open）会让 `auto` 下没有 `weight_transfer_config` 的 `reload_weights`（Sleep L2 wake、`checkpoint_engine`）也走 Direct，需一并核对** |
| 1.6 | SFA / PROLOG_V3 边界 | BF16 SFA/PROLOG_V3 在 PD KV-consumer 路径上的 Direct 被推迟，对应测试已从 #22615 移除；需决定是否作为独立任务（可并入第 17 项） |
| 1.7 | RL 默认配置 | `rl_config.enabled` 默认 `weight_nz_mode=0`；确认这一默认对 MoE 性能的影响是否可接受，以及是否应随 #22836 更新文档 |
| 1.8 | #22615 解冲突 | **【12-05 更新】**当前 `mergeable_state=dirty`，需先 rebase 到 Ascend main，再谈 1.2 的配套策略 |

**验收标准。** 四条路径在最新 head 上有完整记录；worker 探针确认 Direct 实际启用、参数与运行时地址不变、原图回放零重捕获；A→B→A 生成结果与独立冷启动一致；性能数据齐全。

**依赖与风险。** 依赖第 8 项（packed 测试）、第 13 项（配套）；#22615 当前拒绝 `use_load_plan=True`、HCCL 仅 rank 0，这两点是第 9、10 项的起点，不应在基础 PR 中顺手解决。

---

## 2 fused MC2 / MegaMoE 专家 Direct（P1 · D1）

**做什么。** fused MC2（`enable_fused_mc2=1`）要求专家权重保持 NZ 分配且地址不变；MegaMoE（`=2`）要求图引用的 expert-list tensor 被原位 refill。两者都不能走通用 ND checkpoint view，需要 Ascend 提供 checkpoint view 或 staging：当 local gate/up shard 到齐就 refill `w13_weight`，down shard 到齐就 refill `w2_weight`，refill 后释放 staging；同一轮里参数已 refill 后再到的 shard 视为错误。

**现状。** #23430 **【12-05 更正】仍为 Draft**，带 `merge-conflicts`（12-03 版所记"已转 Open 非 Draft"有误：该 PR 自创建起一直是 Draft；12-05 复查 `mergeable_state=dirty`）；验证覆盖 Qwen3.5-35B-A3B BF16 TP2/EP2，HCCL/IPC 各 fused MC2/MegaMoE，**仅 unpacked**；另做了 fused MC2 的 disk reload 对比（Direct 比 layerwise 临时分配少 2,528 MiB/四卡，重载时间 2.54 s vs 4.65 s）。限定条件：非量化 BF16、static expert placement、独立 shared expert、`weight_nz_mode=0`、关闭投机。#22615 也包含 expert-list refill 逻辑，两者重叠。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 2.1 | #23430 解冲突 | 解 `merge-conflicts`，与当前 main 对齐。**【12-05 更新】12-05 仍未解除，且 PR 仍是 Draft，合入前还要转 Ready** |
| 2.2 | 与 #22615 去重 | 专家 NZ/expert-list 部分只保留一份；建议专家逻辑归 #23430，#22615 只保留基础路径，或反之，二选一后在 #22836 记录 |
| 2.3 | 补 packed 路径 | 目前只有 unpacked；packed 需要等第 8 项解除 skip |
| 2.4 | 补 A12 契约断言 | 现有探针验证地址不变和图回放，需确认是否同时断言 stride 与物理 NZ 布局（见第 3 项） |
| 2.5 | 强制 staging 的代价 | 全部 40 层走 staging 时临时分配比 layerwise 多 128 MiB/rank；需要给出何时会退化为 staging 的判定条件 |
| 2.6 | 冷启动路径改动 | 冷启动把新分配的转置 `w13_weight` 直接传给 NZ 转换；需确认冷启动数值与原路径逐位一致（PR 称 3/3 通过） |
| 2.7 | EPLB 放置 | 验证限定 static placement；重平衡后行为见第 16 项 |

**验收标准。** 两种 MoE 后端 × 四条传输路径 × Direct，冷参考对照通过；地址/布局/图对象不变；给出 staging 退化条件与内存代价。

**依赖与风险。** 依赖第 1、3、8 项。量化 MoE（W4A8 等）明确不在本项范围。

---

## 3 Direct 后运行时布局保持契约（横切 · D2）

**做什么。** 这不是功能，而是一条不变量：Direct 更新前后，每个 runtime tensor 的 `data_ptr`、stride、物理布局（NZ/padding/转置）都必须一致，且原图回放结果正确。上游 ROCm 的 #71171 给出了反例：begin 把参数 view 回密集布局，finish 重跑后处理却跳过了重 padding，结果是 `data_ptr` 不变而 stride 变密，图按旧 stride 读密集字节，输出静默错误（Qwen3-30B-A3B 上 logprob 偏差 6.35 nats/token）。eager 模式下结果正确，所以只跑 eager 的测试发现不了。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 3.1 | 盘点布局改写点 | 列出 Ascend 所有在 `process_weights_after_loading` 中改变 stride/物理布局的位置：强制 NZ 转换、可选 NZ cast、`wo_a` 转置、MoE pad 等 |
| 3.2 | 写通用探针 | cold 后与 reload 后分别记录 `(data_ptr, stride, nbytes, storage_offset, torch_npu 格式)`，要求逐项相等；结构可直接借用 #71171 的最小复现 |
| 3.3 | 图回放对照 | 每个被改写布局的层，reload 后用原图回放输出与 eager 参考比对 |
| 3.4 | 审查现有探针 | #22615 的 NZ tensor/list GMM 回归和 #23430 的地址探针是否覆盖 stride/物理布局；若只比地址，补上 |
| 3.5 | 纳入合入门槛 | 写进 #22836 的验收要求：所有 MoE Direct PR 必附此断言 |
| 3.6 | 核对两类新出现的同类问题 | **【12-05 更新】**上游 #71541（后处理替换 scale 张量，图读到旧地址，Open）、#71670（Direct 重跑后处理前要还原参数改名，Draft）。做 3.1 的盘点时一并看 NPU 上有没有 `move_parameter` 式的 runtime 改名和 scale 张量替换；Ascend #24678（Open）自述 reload 保持 ACLGraph 地址，可作探针对象 |

**验收标准。** 第 1、2、4、17 项的每条 Direct 路径都有该断言并通过。

---

## 4 DeepSeek V4 / V4.1 后处理（P1 · D1）

**做什么。** 两个已定位的问题：① BF16 `wo_a` 在后处理中被重新赋值为 2D→3D storage（`linear.py:118`），Direct 后实际读取的 runtime tensor 与参数脱钩；② Engram loader 不消费传入的 `loaded_weight`，而是读取绑定 checkpoint（`embedding.py:406`），导致 host-offload 下的权重更新被忽略。另外 DeepSeek V4.1 验证至今固定 Engram 表值，表值更新没有被验证过。

**现状。** #23650（BF16 DeepSeek-V4-Flash Direct）Open；#22162（Engram 更新被忽略）Open；表值覆盖 PR #24446 12-03 已关闭未合入，且依赖 #22162。Engram 相关还有多条相邻 PR 在途。**【12-05 更新】#23870 已于 12-04 合入；#22162 的冲突 12-03 已解除。新增 #24647（Open，12-04）：layerwise reload 会把 CPU-offload 的 Engram 表重新物化到设备，每 rank 多占 22.89 GiB，做法是设 `_skip_layerwise_reload` 并 patch 两个公共入口。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 4.1 | #23650 推进合入 | 含 `wo_a` 后处理修复；按 A2 要求核对实际读取的 runtime tensor、原图 replay、A→B→A、冷启动对照 |
| 4.2 | #22162 推进合入 | loader 消费 `loaded_weight`；host-offload 新 payload 加载 |
| 4.3 | 重新补 Engram 表值覆盖 | #24446 的方案可复用：`engram_vocab_size: 40960` 把表缩到约 241 MiB/rank，表留在设备上（A3 host register 会失败）；每轮重生成 payload，用现有 lane oracle 判定。需决定并入 #22162 还是另开 PR |
| 4.4 | 协调 Engram 相邻 PR 合并顺序 | #24129（MRV2 表共享，12-05 仍在密集推送）、#24380/#24420（共享 UVA 释放，两条同题）都改 Engram 加载路径，需指定合并顺序避免反复冲突；**【12-05 更新】#23870 已合入，从清单里去掉，新增 #24647** |
| 4.5 | 多轮更新的 Engram 状态 | 每轮更新后旧表行、派生索引是否清理、完整性如何检查——**待确认**，A2 原文把它列为待合入点之一 |
| 4.6 | 核对上游同类修复 | tracker #54477 第 23 项含 ROCm 的 DeepSeek V4/V4.1 cached bf16 `wo_a` 修复，比对后决定是否复用，避免重复实现；**【12-05 更新】已定位为个人仓 aoshen02/vllm#235（Draft）** |
| 4.7 | 压缩器与 reserved block | #23637（压缩器跳过 reserved-block 写入）是模型修复，与 Direct 的关系**待确认** |
| 4.8 | MTP / DSpark draft | #22615 的 DeepSeek-V4.1 验证禁用了 MTP；draft 更新归第 14 项 |

**验收标准。** DeepSeek V4 Flash 与 V4.1 在四条传输路径上通过冷参考对照；Engram 表值变化在更新后可观测且与参考一致；`wo_a` 的 runtime tensor 在更新后被实际刷新。

---

## 5 Step5 生命周期与 IPC 覆盖（P1 · D1）

**做什么。** Step5 的融合 QKV/indexer 投影由 7 类 checkpoint shard 跨多个传输 chunk 组成。Direct 要求每轮更新开始时清一次上一轮的 shard bookkeeping，并在后处理转换前拒绝不完整的 shard 组，否则上一轮残留会掩盖本轮缺 shard。#23828 在模型侧暴露 begin/reset 与 finish/validate 钩子，在 Ascend worker 侧围绕继承的 vLLM reload 生命周期调用它们。

**现状。** #23828 Draft，单 commit，只有 Windows CPU 上的隔离 harness 验证（22 个用例），**未做 NPU 验证、CI 未跑绿**。#24224 新增 Step5 text/VL TP2 unpacked IPC 覆盖，Open，CI 两条 lane 通过，但使用 `reload_mode="layerwise"`，不是 Direct 证据。**【12-05 更新】#24224 的冲突 12-04 已解除，12-03 至 12-04 多次触发 Step5 IPC 的 E2E。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 5.1 | #23828 NPU 验证 | 在仓库 CI 上跑 `tests/ut/models/test_step5_weight_reload.py`、`tests/ut/worker/test_worker_v1.py`，`format.sh ci`；A3/A5 实机一次完整 Direct 更新 |
| 5.2 | #23828 去 Draft | 上述通过后转正式 PR |
| 5.3 | #24224 增加 Direct 模式 | 现有 case 改 `reload_mode="direct"` 作为第二条用例；复用其合成 BF16 fixture |
| 5.4 | 补 HCCL 与 packed | #24224 明确排除二者；需各补一条 |
| 5.5 | 多模态 payload | #24224 含 VL 图像用例；#22615 把多模态 payload 列为需单独验证，可在此一并覆盖 |
| 5.6 | hook 失败语义 | hook 失败结束会话并保留 incomplete 标记，允许新完整更新修复；需在 E2E 中注入一次缺 shard 验证 |

**验收标准。** Step5 text/VL 在 HCCL/IPC × unpacked/packed × Direct 上通过；缺任一类 shard 时更新被拒绝且下一轮可恢复。

**依赖与风险。** 依赖 #16959 的生命周期约定和第 8 项的测试框架。

---

## 6 Kimi / GLM 后处理（P1 · D1）

**做什么。** Kimi KDA 注意力权重在 NPU 上需要重打包（repack），Direct 后要保证重打包结果被刷新；GLM-5.3-Flash MTP loader 在每次 `load_weights()` 后就校验 draft 层完整性，流式更新分批到达时第一批会被误判为不完整。

**现状。** #22064（Kimi-K3 TP2 weight-transfer 覆盖 + KDA reload 修复）Open；#24307（GLM MTP 校验推迟到 reload 完成）Open，改后 GLM-5.3-Flash 可通过现有 HCCL/NPU IPC API 分批更新 MTP。**【12-05 更新】#22064、#24307 的冲突均已解除。新增 #24678（Open，12-04）：Kimi KDA 的 BF16 gate 改用 KN/NZ storage，自述 reload 时恢复 checkpoint 布局并原地刷新持久 buffer、保持 ACLGraph 地址，与 6.4 直接相关。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 6.1 | #22064 合入 | 含 layerwise 回归；需另附 Direct 验收记录（A2 提醒：含 layerwise 回归不等于完成 Direct 验收） |
| 6.2 | GLM stock case 的 Direct 化 | 现有 GLM-5.1/5.3 入口保留 layerwise skip，需逐条解除 |
| 6.3 | #24307 合入 | 并确认它与 #24325（draft 一并 disk reload）不冲突 |
| 6.4 | KDA 重打包的 A12 断言 | 确认重打包后的 runtime tensor 被图直接引用，并纳入第 3 项探针；**【12-05 更新】#24678 合入后重打包方式会变，探针要按合入后的布局写** |
| 6.5 | MiniMax-M3.1 DSpark 的 NZ 问题 | issue #24434 报 `weight_nz_mode=2` 在 CANN 9.2.1 上模型加载失败（TransData 不支持），是 sleep/NZ 侧问题，但若 RL 默认改用 NZ 会影响 MiniMax 的更新路径——**待确认**关联 |

---

## 7 其余 BF16 模型扩散（P1，按需排序 · D1）

**做什么。** 把 Direct 从已验证的 Qwen/DeepSeek/GLM/Kimi/Step5 推广到 vllm-ascend 支持的其他 BF16 模型。上游 tracker 的做法是 F14"大模型扫描"：用同一 harness 跑 layerwise→direct，比较每个 tensor 与冷启动差异，再逐个修复。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 7.1 | 模型清单与分类 | 列出 vllm-ascend 当前支持的 BF16 模型，按结构分类：融合投影、MLA/稀疏注意力索引、MoE 后端（fused MC2/MegaMoE/普通）、多模态 projector、Engram 类表 |
| 7.2 | 基线扫描 | 对每类至少一个代表模型跑 Direct 更新，记录失败点，形成"模型 × 失败类型"矩阵 |
| 7.3 | 通用修复优先 | 若多个模型在同一类后处理上失败，优先在 Ascend 通用层修，而不是每个模型一个 PR |
| 7.4 | 按需求排序 | 由 RL 业务方给出训练侧实际使用的模型顺序 |
| 7.5 | loader 绕过审计 | 第 17 项的 `reloads_online_quant_layerwise` 审计依赖"模型是否绕过 loader 写权重"的清单，可在此一并产出 |

**验收标准。** 每个纳入范围的模型有四条传输路径的 Direct 记录，或明确标注不支持的原因。

---

## 8 测试：packed 解除 skip、目录迁移（P1 · D2）

**做什么。** 当前 Qwen 回归只对 unpacked 枚举 Direct（`case.py:480`），packed 共享一个 skip（`case.py:311`），DeepSeek draft 测试整个模块跳过。测试目录正在按 RFC #24085 重排为镜像源码树。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 8.1 | 逐条消除 packed skip 原因 | 列出 `case.py:311` 共享 skip 的具体原因，逐个在实机上复现、修复、解除 |
| 8.2 | 启用 Direct packed 用例 | 让 Qwen 回归对 packed 也枚举 Direct |
| 8.3 | #23930 合入 | 拆分 target/draft HCCL 测试，以驱动版本条件替代 DeepSeek 无条件 skip；仍保留 packed skip，需与 8.1 衔接。**【12-05 更新】12-03 改名为 *Separate target and draft HCCL weight-transfer tests*，12-04 有推送，仍 Open** |
| 8.4 | 目录一次到位 | #23930、#24224、#24025 都在移动 weight-transfer 测试；按 RFC #24085 的最终布局落位，避免两次搬迁；**【12-05 更新】#24025 为 Draft，12-03 重新带上 `merge-conflicts`** |
| 8.5 | 旧 skip 的版本归属 | #18763 针对 v0.30.0，不能算 main 已修复；确认 v0.34.0 lane 是否需要同步 |
| 8.6 | runner 标签与调度 | Step5 region-score 需要 950（`a5-4`）；为新增用例配置路由和调度估时 |
| 8.7 | 统一验收记录格式 | 两仓 SHA、模型规模、硬件、执行模式、结果、是否 skip；写入 #22836 |
| 8.8 | 已合入的 IPC 覆盖 | **【12-05 更新】**#21697（Qwen3.8-Flash-Next TP2 unpacked IPC）已于 12-03 合入，main 上的用例清单以《用例清单与 CI 实测耗时》为准 |

---

## 9 LoadPlan 数据面（含 M2N）（P1 · D3）

**做什么。** LoadPlan（vLLM RFC #64418）让 loader 先推导出"每个权重写到哪个运行时目标"的计划，接收端按计划把权重分三类处理：可直接写入模型内存的 direct receive、需要本地复制或 cast 的 staging、必须走原 loader 的流式加载。好处是避免每个 backend 手写分片逻辑，并能统计 direct/fallback 比例。M2N（RFC #46439）解决训练侧与推理侧 EP/TP 布局不同时的 shard 直传。上游 #71384（12-03 合入）把 NCCL M2N 改为消费共享 load plan，协议升到 v3，每次 update 必须重发全部权重，拒绝 layerwise/在线量化/EPLB/draft/PP。

**现状。** Ascend HCCL receive 仍直接调用 `model.load_weights`（`hccl_engine.py:143`），没有消费计划；#22615 明确拒绝 `use_load_plan=True`。M2N 有三条 Draft：#23466（[1/3] HcclBatchSendRecv binding + planner）、#23467（[2/3] backend）、#22732（改编自上游旧 NCCL M2N backend）；[3/3] 未确认。**【12-05 更新】三条 M2N 草案 11-27 起无更新；上游 #62853（分区 source group）12-04、12-05 有推送和讨论，仍 Open。**Fused 场景下 #71384 的传输微基准比原来快 2.58×（作者数据）。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 9.1 | 三条 M2N 草案去重 | 与作者确认 #23466/#23467/#22732 的关系、是否含私有目标解析逻辑、[3/3] 是否存在 |
| 9.2 | HCCL receive 接入 plan_loads | 替换 `model.load_weights` 直调；每次完整更新走 `start_reload` / `finish_reload` |
| 9.3 | NZ 与 plan 的关系 | #22615 保留最小 NZ staging adapter，因为物理 NZ storage 不能作为逻辑 ND loader 分配；需定义 plan 对 NZ 参数如何分类（direct 还是 fallback） |
| 9.4 | Qwen dense→MoE 原型 | 测 direct/fallback 字节数、更新耗时、峰值内存；这是 A4 的既定动作 |
| 9.5 | M2N 对齐 protocol v3 | 三条草案按 #71384 的新合约重写接收路径；init 阶段每个 trainer rank 完成一次完整 update 才返回 |
| 9.6 | 跟进上游 LoadPlan 修复 | #69071（refit CI）、#69074（fused-storage 写入归属）、#69075（detach tracing）、#70887（dtype re-view fallback，涉及复用 plan 的正确性）均 Draft |
| 9.7 | planned packed 调研 | #68065（Draft）与 #71384 的关系；旧 #67839/#67840 已归并不独立排期 |
| 9.8 | 性能分解 | 区分协议/计划层收益与 CUDA kernel 收益，后者不可直接移植到 NPU |
| 9.9 | RFC 归属 | M2N 与 HCCL LoadPlan 均无专门 Ascend RFC；挂在 #22836 下或新开，需决定 |

**验收标准。** HCCL 在 LoadPlan 下 BF16 Qwen dense/MoE 通过冷参考对照；有 direct/fallback 字节比例与性能数据；M2N 在 protocol v3 下通过且与 LoadPlan 共用一套验收。

**依赖与风险。** 依赖第 13 项（#71384 晚于配套）、第 1 项。建议 A4 与 A6 由同一人牵头。

---

## 10 多来源 broadcast（按需 · D3）

**做什么。** 普通 HCCL broadcast 当前只允许通信组 rank 0 发送（`hccl_engine.py:293`）。当 trainer 使用流水线并行时，各 PP stage 由不同 rank 持有不同层的权重，需要每轮由不同来源 rank 发送。上游已合入每轮来源 rank（#62557）与 ParamMeta ownership/layout（#63256），均在配套内。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 10.1 | 需求确认 | 先确认实际 trainer 是否 PP；不是则不排期 |
| 10.2 | 对齐 owners 合约 | 读 #62557/#63256 的 ownership 语义，确定 Ascend 侧要消费的字段 |
| 10.3 | 修改 sender/receiver | 允许每轮指定来源 rank；非发送 rank 也要参与 gather |
| 10.4 | 测试 | 用 2 个 PP stage 的模拟 trainer 验证各 stage 分别发送 |
| 10.5 | 与 PP-stage 广播性能分开 | #67841（Draft）是性能优化（各 stage 并行接收），不是本项前置 |

**注意。** 本项与 M2N 是两件事，不应合并。

---

## 11 HIXL / RDT pull 数据面（按需 · D3）

**做什么。** RDT 是 pull 式数据面：推理侧从 trainer 共享内存按需拉取，与 HCCL/IPC 的 push 式相对。上游 P2P RDT #43375 已合入，LoadPlan sharded RDT #68038 **【12-05 更新】已于 12-03 合入**。Ascend 侧 #21013（Draft）实现了 HIXL `sharded_rdt`。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 11.1 | 核对 #21013 依赖 | 基于哪个上游版本。**【12-05 更新】#68038 已合入，"是否依赖未合入项"这一问已消解，改为核对 #21013 是否按合入后的接口实现；#21013 当前带 `merge-conflicts`** |
| 11.2 | 资源约束 | HIXL 资源与持久 buffer 的限制；不能简单把 NCCL 换成 HCCL 就宣称完成 |
| 11.3 | 与异步 EPLB 的 HIXL 区分 | 两者是不同数据面，验收不能混用 |
| 11.4 | 验收矩阵 | 四条传输路径的等价用例 + 冷参考对照 |
| 11.5 | RFC 归属 | 无专门 RFC，需挂到 #22836 或 #9406 |

---

## 12 NPU IPC 上游复用与 typed handle（P1 + 继承 · D3）

**做什么。** 上游正在把 IPC 实现拆成"设备无关的公共部分 + 设备扩展点"，让 NPU IPC 复用公共逻辑而不是维护一份拷贝；同时引入 typed handle 替代不安全的序列化。Ascend companion 是 #23330（Inherit upstream IPC device hooks），Draft，带 `merge-conflicts`。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 12.1 | #23330 解冲突 | 与上游 #70773 → #70027 依赖链对齐后再 rebase；#68608 是重叠提案，不另建 |
| 12.2 | 公共 stream 对齐 | #70504（Open）公共 stream 相关改动 |
| 12.3 | 单 rank 发送同步 | #68578 已合入：核对公共发送方法与 NPU override 的同步分工，NPU gather 的单 rank 早退是重点；本次未实测证明有竞态 |
| 12.4 | 新 packed chunk 协议 | #68043 已合入：对齐 NPU metadata、分段、对齐与 stream 契约；现有 packed 实现不等于已用新 wire format |
| 12.5 | typed handle 设计 | #70856（Open）：CUDA handle schema 不能直接当 NPU schema；研究复用验证/编码框架、NPU rebuild、旧协议兼容 |
| 12.6 | expandable segment | #70441（Draft）packed buffer 修复在 NPU 上的适用性 |
| 12.7 | 与 #22615 的 IPC 改动整合 | #22615 自己实现了有界、自有的导出/导入（trainer buffer 每批确认后释放，unpacked 批目标 256 MiB），需并入上游复用后的结构 |
| 12.8 | 评估 per-GPU 直连需求 | **【12-05 更新】**上游 #71627（Open，12-03）给 CUDA IPC 加了 per-GPU 接收路径和静态 metadata 缓存，EP-local shard 不再跨 rank all-gather；#23330 对齐时判断 NPU IPC 是否需要等价能力 |

---

## 13 配套升级继承清单（继承 · D2）

**做什么。** 以下上游 PR 已进 vLLM main 但不在 `c410543d9f` 中。配套升级后大部分由上游提供，我们只做与权重更新有关的 NPU 接口和回归。由配套 PR 承接，需与其作者协调。**【12-05 更新】配套序列已变为 #22176（main2main 1202）→ #24529（Main2Main 1204）→ #24565（每日续作）→ #24641（release tag 升级到 v0.35.0rc0）。截至 12-05 均未合入：#22176、#24529 带 `merge-conflicts`，后两条为 Draft。#24565 自述 main 车道的 vLLM 已到 `4d9af80a`（跨 98 个上游提交）。下表只补了 #71565，这批增量里其余与权重更新有关的部分要等配套落地后再逐项核对。**

| 上游项 | 升级后要做的核对 |
| --- | --- |
| #68041 `auto` 默认 Direct | 平台 guard 只匹配字面量 `direct`，核对 auto 下拒绝条件与实际模式一致 |
| #71565 `auto` 下无 transfer 配置也默认 Direct（Open） | 合入后 Sleep L2 wake 的 `reload_weights`、`checkpoint_engine` 也会走 Direct；平台 guard 若只匹配字面量 `direct` 会被绕过 |
| #65799 / #67563 参数级完整性、`fill_on_reload` | 只补融合 shard/expert 等真实未覆盖语义 |
| #68043 统一 packed 协议与大 tensor 分段 | 见 12.4 |
| #59371 finish baseline 校验 | 验证 NPU 参数 checksum 与失败保持暂停（见第 24 项） |
| #57011 loader sleep/wake/reload hooks | 不是检查而是实现，见第 15 项 |
| #69112 / #70341 sparse_disk 与通信 hook | 见第 22 项 |
| #70674 Rust gRPC token 版本区间 | 前端配套后验证 |
| #71384 M2N protocol v3 | 见第 9 项 |
| #69034 trainer 托管 pause（未合入） | 合入后 HCCL 的 `init_weight_transfer_engine` 前后也需 pause |

**子任务。** 13.1 在配套 commit 更新后跑完整 weight-transfer 回归；13.2 把上表逐项标注"继承即可 / 需 NPU 适配 / 需新实现"；13.3 不承担与权重更新无关的 main API 重构。

---

## 14 草稿模型更新（P2 · D5）

**做什么。** RL 训练中投机解码的 draft 模型（MTP/EAGLE 等）与 target 一起更新。基础 HCCL draft 更新 #20205 已合入；但 IPC 标为未验证、packed 测试跳过、DeepSeek MTP/DSpark 测试整个模块跳过；文档限定 PP=1、NZ 关闭。Ascend MRV2 的 disk reload 只更新 target，draft 会保留旧权重（#24325 在 GLM-5.3-Flash MTP 上证实，direct 与 layerwise 都有）。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 14.1 | 恢复 HCCL draft 回归 | #23930 合入后解除 DeepSeek 无条件 skip |
| 14.2 | IPC draft 验证 | 文档标"未验证"，需补实机记录 |
| 14.3 | packed draft | 与 8.1 衔接 |
| 14.4 | target/draft 交替与共享参数 | 交替更新、共享 embedding/lm_head 的更新顺序 |
| 14.5 | #24325 合入并对照上游契约 | 上游 #69111（disk draft reload，Open）同题；以它的 RPC/字段设计为准，避免各写一套；**【12-05 更新】#24325、#24307 于 12-03 转 Ready，仍 Open** |
| 14.6 | #24307 合入 | 流式 draft 更新的校验时机 |
| 14.7 | draft checker | #68642（Open）调研 |
| 14.8 | 多 worker reset | #69514（Draft）调研 |
| 14.9 | Direct split-load / PWAL | 个人仓 aoshen02#166（Draft）不是官方实现，只做调研不排期 |
| 14.10 | PP>1 与 NZ | 文档限定 PP=1/NZ 关闭；PP>1 单独调研 |
| 14.11 | 通信域清理 | #24320 为每个 draft graph 建独立 HCCL 域（32 MiB，实测多占约 2.8 GiB HBM/卡），sleep 清理与更新前 drain 需覆盖这些域 |
| 14.12 | L2 wake 与 draft | 上游 #52479：L2 wake 不重载投机 draft 权重，静默；在 Ascend 上验证是否存在 |
| 14.13 | DeepSeek-V4.1 MTP | #22615 验证禁用了 MTP，需补 |
| 14.14 | 独立重载草稿的 RPC | **【12-05 更新】**上游 #71567（Open）新增 `Worker.reload_draft_weights`，供 Sleep L2 wake 与 `checkpoint_engine` 经 `collective_rpc` 独立重载草稿；它与 14.5 的 #24325、14.12 的 L2 wake 是同一问题的三种入口，需要定一个 |
| 14.15 | draft-only reload 与共享权重 | **【12-05 更新】**上游 #71542（Open）：draft 只发自己拥有的权重即可，共享的 embedding/lm_head 不再要求重发；14.4 的 target/draft 交替更新应按同一契约 |
| 14.16 | sparse_disk 更新草稿 | **【12-05 更新】**上游 #71885（Draft）：sparse_disk 此前拒绝草稿更新；合入后与第 22 项一起看 |

**验收标准。** draft 在 HCCL/IPC × unpacked/packed 上通过；disk reload 后 draft 与 target 同步；A→B→A 与冷启动一致。

---

## 15 Sleep/Wake 与权重更新交叉（横切 · D6）

**做什么。** Ascend RFC #22572 把上游 sleep-mode 能力面拆成 13 个 workstream。与权重更新直接相关的三个：W8 loader 生命周期钩子（上游 #57011 要求 loader 在 sleep/wake/reload 时被通知，但 `NPUWorker.sleep` 从不调用，rfork/netloader/bigtensorloader 持有的 NPU 状态从不暂停）；W7 KV connector sleep 契约（上游 #59625/#59934/#59635 引入 `supports_sleep_mode` / `unregister_kv_caches` / `restore_kv_caches`，Ascend 没有任何 connector 实现，基类默认通过，Mooncake 变体在权重更新后可能服务陈旧 KV——RFC 称这是唯一会静默损坏数据的缺口）；W9 主机 pinned 备份释放策略。

**现状。** Sleep 后端 #22822 已合入（11-24）；W3/W5/W6/W9 进行中；**W7、W8 为 Todo，W7 无负责人**。**【12-05 更新】两条新情况。① #22572 评论（12-03，sleep 后端作者确认）：Ascend 的 MXFP8/MXFP4 方法在 `process_weights_after_loading()` 里按私有 `_mxfp8_transformed` / `_mxfp4_transformed` 标志提前返回，原生 reload 不清这个标志，自定义的 `restore_weights_for_rl_loading()` 又没有原生调用方，结果是 level-2 wake 后的原生 reload 对这些量化模型不生效；评论明确要求单独跟踪，并 cc 了 #22615 的作者。② A2 上 `test_sleep_wake.py` 的 sleep level-1 请求确定性挂起（12-03 daily 两批共 4 次，v0.34.0 与 main 快照都有），跟踪 issue #24423，#22822 下的分析指向 `CaMemBackend.suspend` 的 NPU→host offload 阻塞。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 15.1 | W8：接入 loader 钩子 | `NPUWorker.sleep`/`wake_up` 调用 `on_sleep`/`on_wake_up`/reload 钩子，用 `hasattr` 判断（#57011 不在 v0.34.0） |
| 15.2 | W8：loader 持有的 NPU 状态 | rfork 的 transfer buffer 与 IPC 路径是首要目标；netloader、bigtensorloader 同样持有状态 |
| 15.3 | W7：connector sleep 契约 | 实现 `unregister_kv_caches`/`restore_kv_caches`/`reset_cache`；删除 `global_te` 特例路径；明确权重更新后 KV 的失效策略 |
| 15.4 | W9：主机备份 | #24073、#24233（共享 pinned slab）进行中，配合；**【12-05 更新】#24233 在等 `ready-precise` 标签触发 NPU 流水线** |
| 15.5 | HCCL 通信器释放 | #22421 进行中；`HcclCommSuspend` 不支持内存释放，需明确能力边界 |
| 15.6 | 更新前的通信域 drain | 含 #24320 的 per-graph 域 |
| 15.7 | tag 覆盖 | `runtime`/`workspace`/`cudagraph` tag 在 Ascend 不存在，对应内存不释放；W4 被 torch_npu 版本阻塞 |
| 15.8 | inert flags | `--enable-nccl-comm-suspend`、`--sleep-mode-offload-cudagraph`、`checkpoint_prepare_on_startup` 接受但无效；RL 默认配置若引用需核对 |
| 15.9 | W13 收敛 | 最后做：删除复制的 sleep/wake_up/discard，收敛到 `super()` |
| 15.10 | 量化模型在 level-2 wake 后的原生 reload | **【12-05 更新】**修法二选一：在 `start_reload()` 前调用 restore，或让 `process_weights_after_loading()` 检测到 checkpoint 布局时重置标志并重新变换。验收覆盖 MXFP8/MXFP4 模型的 sleep level 2 → wake → 原生 reload，与第 17 项共用模型；对应差距清单 A13 |
| 15.11 | A2 sleep level-1 挂起 | **【12-05 更新】**先确认是否仍复现（#24423 跟踪的 daily）。它影响的是 level-1 路径；权重更新的 IPC 用例用的是 level-2，是否受同一问题影响未确认 |

**验收标准。** 更新前后的 sleep/wake 流程中，loader 与 connector 状态被正确暂停和恢复；权重更新后不服务陈旧 KV。

---

## 16 EPLB 重平衡后的权重更新（横切 · D4）

**做什么。** EPLB 在原位移动专家后只更新自己的 `logical_to_physical_map`，而 checkpoint 专家通过 `RoutedExperts.weight_loader` 按初始放置写入，被移动的槽位就持有错误专家，输出静默损坏。上游 #71474（Draft，tracker F15）的修法：loader 按当前 map 写入所有持有该专家的物理槽位；更新前 `EplbState.drain_async()` 丢弃在途异步重平衡；完整性检查只看 parameters/buffers。它明确**没有修 MegaMoE**（仍有自己的 `weight_loader`，假定初始放置）。相关 PR 取向不同：#59063 门控重平衡，#55228 直接拒绝 EPLB 托管模型的 reload。

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 16.1 | 接口对齐 | 确认 Ascend EPLB（#20602 roadmap）与上游 `EplbState` 接口一致，`MoERunner.set_eplb_state` 等是否存在 |
| 16.2 | 复现 | 按 #71474 的方法：移动专家 → 更新 B → 更新 A，检查每个槽位持有哪个专家 |
| 16.3 | 移植放置映射 | `RoutedExperts.weight_loader` 按当前 map 写入；处理冗余槽位与融合 shared expert id |
| 16.4 | fused MC2 / MegaMoE 路径 | 上游自己未修 MegaMoE，Ascend 专家路径需自行设计映射，不能指望继承 |
| 16.5 | 更新前 drain | 异步 EPLB 在途时的处理；注意 drain 含 EP CPU all-reduce，所有 EP rank 必须同时进入更新 |
| 16.6 | 完整性检查 | #65799 的参数级计数在重平衡后会误判（本 rank 不持有的专家名字变化） |
| 16.7 | 跟踪上游走向 | #71474 / #59063 / #55228 三者可能只合一个，决定跟随哪个 |
| 16.8 | RFC 归属 | 确认 #20602 是否已含"重平衡后更新"；否则在 #22836 与 #20602 之间指定一方。**【12-05 更新】#20602 在 12-03 的新认领只涉及在线重排的收益测量，未见"重平衡后更新"条目** |
| 16.9 | #24393 合入后的核对 | **【12-05 更新】**#24393（MegaMoe 容错缩容）12-04 已合入，改变专家放置/归属；16.1 的接口对齐要以合入后的 main 为准 |

**验收标准。** 重平衡后在四条传输路径上更新，每个槽位持有正确专家，输出与冷启动一致。

---

## 17 在线量化 / 低精 Direct（P3 · D7）

**做什么。** 在线量化指从 BF16 checkpoint 加载时在推理侧做量化。Direct 更新时要保证量化后的 storage 与 scale 被刷新，且图引用的 scale 输入不失效。上游 #65802 让在线量化可 Direct，#68171 降低重定量化峰值（均晚于配套）；#71471（Draft）让 `auto` 模式下这类模型默认 Direct，并用 `reloads_online_quant_layerwise` 标记那些绕过 loader 写权重的模型类。

**现状。** #21987（在线 MXFP8 量化）Open；#22941（MXFP8 weight reload + HCCL e2e）Open；#24100（SFA graph 输入）Draft（`merge-conflicts`）；#24111（MLA graph 输入）Open；#22712 已关闭未合入。**【12-05 更新】#22941 的冲突 12-04 已解除。新增 #24572（Open，12-04）：统一 official FP8 与 ModelSlim W8A8_MXFP8 的 DeepSeek `wo_a`/`wo_b` 运行时布局，属于低精加载路径变更。**

**子任务。**

| 编号 | 任务 | 说明 |
| --- | --- | --- |
| 17.1 | 四条在途 PR 合入 | #21987 → #22941 → #24100 / #24111，注意依赖顺序 |
| 17.2 | #22712 的去向 | 已关闭未合入，确认其内容是否已被其他 PR 覆盖 |
| 17.3 | 模型类标记审计 | 配套 #71471 时逐个判断 NPU 模型类是否绕过 loader，决定是否标 `reloads_online_quant_layerwise`；未标记而实际绕过者在 dummy start 检测不到，首次更新才在 finish 失败 |
| 17.4 | compile cache 因子 | #71471 把 reload mode、transfer backend、load format 加入 compile 因子；Ascend 自有量化 config 需相应加入 |
| 17.5 | kernel 消费路径 | 按实际量化 kernel 的 storage/scale 消费路径适配（MXFP8 scale、SFA/MLA graph 输入） |
| 17.6 | 分别验证 | 预量化 checkpoint 更新与 BF16 在线量化更新是两条路径，各自验收 |
| 17.7 | 不恢复已撤下扩展 | BF16 可选 NZ/PD 扩展已从 #22615 撤下，不重启 |
| 17.8 | SFA / PROLOG_V3 PD 路径 | 从 1.6 并入；BF16 的该路径 Direct 被推迟 |
| 17.9 | level-2 wake 后的原生 reload | **【12-05 更新】**MXFP8/MXFP4 模型的这个缺口已确认（见 15.10）；本项提供验证模型，修复归第 15 项 |

---

## 18 Direct + LoRA / 在线 adapter（按需 · D7）

**做什么。** 上游在做 Direct 模式下的 LoRA 完整性检查、统一 HTTP LoRA 更新、IPC 事务更新。Ascend RFC #23427 只讨论 LoRA 推理正确性与结构支持，范围不同。

**子任务。** 18.1 #23427 推进（推理正确性是前置）；18.2 跟踪 #69036 / #71668 / #71669 / #70813（**【12-05 更新】**#68978 已于 12-03 合入；#70513/#70514 12-03 关闭，由 #71668（Draft）/ #71669（Open）接替；#69036 12-04 又转回 Draft）；18.3 NPU LoRA 路径在 Direct 下的 storage 与图地址；18.4 adapter 版本进入 prefix cache key（#70830，Open，12-03 冲突已解除）；18.5 是否立项由业务需求决定，不阻塞 BF16 主线。

---

## 19 事务性更新：有界等待 / abort / 重试（按需 · D8）

**做什么。** 一次更新是 start → load → finish 的事务。需要：init/等待有超时、可中断、错误语义明确、失败后安全重试（完整重传）、不完整更新期间拒绝服务。Ascend 事务 RFC #16322 与上游 RFC #64374 对应；前置 #64335 已合入，但完整协议没有实现 PR。

**子任务。** 19.1 梳理现有 incomplete 状态字段与所有恢复入口（存在字段不等于入口已封）；19.2 HCCL init 已在开头 shutdown 旧组，剩余的是有界等待；19.3 abort 与错误传播；19.4 重试 = 新的完整 update；19.5 跟踪 #70364 / #68094 / #57854；19.8 **【12-05 更新】**`/weight_info` 三态（`committed` / `incomplete` / `poisoned`）与 start/finish 按版本幂等：上游 #71907、#71917 均 Open（#71902 已作为 #71907 的重复关闭）；19.1 的状态字段梳理要等这两条的去向定了再做；19.6 图地址与派生值不变量（#16322 正文较早，所述缺陷不等于当前缺陷）；19.7 与第 24 项 finish 校验联动。

---

## 20 离线 reload / staging / 版本校验（按需 · D8）

**做什么。** 三件事：离线 LLM reload 与旧缓存失效（#70725 Draft）；后台 staging 缩短 apply 暂停（RFC #68341，API PR #69034 Open，尚无后端迁移）；权重版本校验（#70702 Ray baseline Open；#70593 **【12-05 更新】12-03 关闭未合入**，改用启动前的 `POST /update_weight_version` 设定初始版本）。**【12-05 更新】**#70725 的作者 12-04 同意上游 #71809（进程内 trainer 的 `local` 后端，Open）作为同场景更合适的归属，20.2 的前提可能变化。

**子任务。** 20.1 #24079（NPUWorker.reload_weights 设置当前 config）合入；20.2 #70725 的缓存语义在 NPU 上的适用性；20.3 staging 与 Direct 的 NZ checkpoint staging、preload 都不是一回事，仅在有对象存储/增量分发需求时立项；20.4 #69034 的 trainer 托管 pause 对 HCCL init 的影响（并入第 13 项）；20.5 版本校验优先继承公共控制面。20.6 **【12-05 更新】**确认 #71809 合入后，Sleep L2 wake 与 `checkpoint_engine` 场景走 `local` 后端还是 #70725，再决定 20.2 是否保留。

---

## 21 Preload / 权重 cache（按需 · D6）

**做什么。** 重启时复用常驻权重 cache 缩短启动。上游 #54921 / #56680 已合入且在配套内；Ascend RFC #19497，实现 #19805（[1/N]，仅 ND）Open，**【12-05 更新】带 `merge-conflicts`**。

**子任务。** 21.1 #19805 推进；21.2 明确 [1/N] 后续部分；21.3 NZ 权重的限制；21.4 weight cache 两侧布局一致（#71471 把 weight cache 排除在默认 Direct 之外）；21.5 它是快速重启能力，不是 live update 的替代。

---

## 22 Sparse HCCL / sparse_disk（按需 · D3）

**做什么。** 稀疏更新只传输变化的权重。`sparse_hccl` 已存在；上游 #69112（sparse_disk）、#70341（sparse 通信扩展点）已合入、晚于配套。

**子任务。** 22.1 `sparse_hccl` 现状回归；22.2 sparse_disk delta 的设备通用性验证；22.3 用上游通信 hook 精简现有 sparse HCCL，不预设新 backend；22.4 sparse checkpoint 与 Direct 的事务验证（#22615 的 sparse 测试只验证配置，不做完整 begin/finish）。22.5 **【12-05 更新】**上游 #71885（Draft）让 sparse_disk 支持更新草稿，合入后 sparse 路径的草稿验证并入本项。

---

## 23 ModelExpress / Connex NPU 可用性（按需 · D8）

**做什么。** 上游新合入的两种权重分发后端（#58399、#63805），容错 RFC #69590 用它们做重启后追赶。Ascend 没有看到专有交付证据，但也没有证据说整套不能工作。**【12-05 更新】上游 12-04 出现两种不绑定 CUDA/NIXL 的后端提案：#71858（内置 Mooncake 单边 RDMA/TCP，Open，动机里明确点名 Ascend NPU）和 #71809（进程内 trainer 的 `local` 后端，Open）。对 NPU 的可用性探测应先做这两个。**

**子任务。** 23.1 可用性探测：先跑通用 CPU/存储路径，再看是否有设备 pull 依赖；23.2 结论写成"可用 / 需适配 / 不可用"三种之一；23.3 与 #69590 容错需求一起决定是否立项。23.4 **【12-05 更新】**对 #71858、#71809 做同样的三选一结论，优先级排在 ModelExpress/Connex 之前。

---

## 24 Weight Checker / finish baseline（继承 · D2）

**做什么。** 更新结束时校验权重确实落地。基础 Weight Checker 已存在；上游 #59371（已合入、晚于配套）在 finish 时做显式 baseline 校验。

**子任务。** 24.1 现状梳理（现有 checker 覆盖哪些参数、在哪个阶段）；24.2 继承 #59371 后验证 NPU 参数 checksum；24.3 失败时保持暂停的行为；24.4 与 draft checker（#68642）联动。24.5 **【12-05 更新】**全零参数检不出：issue #71806，reset 把参数置零后，本来就是全零的参数不变，漏掉它的更新仍能通过 baseline 比对；修复 #71815（Open）给 reset 加可选的随机扰动。24.6 **【12-05 更新】**verdict 身份：issue #71443，checker 的结论不带 candidate/update 标识，可能被复用。

---

## 附：领域分发清单（12-05）

| 领域 | 包含项 | 建议人数 | 入口子任务（先做） | 出口标准 |
| --- | --- | --- | --- | --- |
| D1 · BF16 Direct 主线与模型适配 | 1、2、4、5、6、7 | 2–3 人 | 1.8、2.1（解冲突） | 四条路径最新 head 记录 + 性能数据 |
| D2 · 校验、测试与配套继承 | 3、8、13、24 | 1–2 人 | 3.1、3.2（探针） | 3.5 写入 #22836；packed 无 skip |
| D3 · 数据面与传输协议 | 9、10、11、12、22 | 2 人 | 9.1、12.1 | LoadPlan 下冷参考对照通过 + 字节比例 |
| D4 · 专家放置与重平衡 | 16 | 1 人 | 16.1、16.2 | 重平衡后每槽位持有正确专家 |
| D5 · 草稿模型与投机解码 | 14 | 1–2 人 | 14.14、14.15 | draft 四类入口同步更新 |
| D6 · Sleep/Wake 与资源生命周期 | 15、21 | 1–2 人 | 15.10、15.1 | 不服务陈旧 KV；A13 有独立验收 |
| D7 · 低精量化与 adapter | 17、18 | 1 人 | 17.1、17.3 | 两条量化路径各自通过 |
| D8 · 控制面与分发后端 | 19、20、23 | 1 人 | 23.4、19.1 | 每项给出立项 / 不立项结论 |

原 12-03 的 A–F 工作包映射：A → D1 + D2（3、8）；B → D3（9、10、11）；C → D3（12、22）+ D2（13）；D → D5 + D6；E → D2（3、24）+ D4（16）；F → D7 + D8（21 归 D6）。与原工作包相比的实质变化：横切项 3、24 不再“不单独排期”，改由 D2 承担并向其他领域提供断言；EPLB（原 E 里的 16）独立为 D4。
