# vLLM 权重更新上游 RFC 总结

截至 2026 年 12 月 1 日，建议围绕四类工作持续投入：**BF16 更新正确性、传输与加载效率、故障恢复、训练侧分片与新场景接入**。Direct Reload 是加载方式，不等于整个 WeightTransfer 系统；把所有后续需求都归为 Direct 适配，会遗漏训练侧数据源、通信协议、版本归属和服务生命周期。

本次对照的官方 vLLM main 为 [`203b1554d0`](https://github.com/vllm-project/vllm/commit/203b1554d011d6cc8c7ea07c8a413340f149b70a)。查询时，Ascend main 的 [官方验证提交](https://github.com/vllm-project/vllm-ascend/blob/main/.github/vllm-main-verified.commit) 仍为 `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`。因此，下列“已合入 main”不代表已经包含在当前 Ascend 配套中。后续任务应先确认配套 API，再决定复用或适配，不承担无关的 vLLM main 升级工作。

RFC 的 Open/Closed 状态与实现进度分开记录：Open RFC 可以已有大量代码；Closed 可以表示替代、过期或自动关闭。实现进度以具体 PR 的 `merged_at` 和上述 main 源码为准，不能只看 RFC tracker 的勾选状态。

## 总入口

| 入口 | 内容 | 用法 |
| --- | --- | --- |
| [#58906 RL Weight Update Roadmap](https://github.com/vllm-project/vllm/issues/58906) | 将权重更新正确性 #48312 与 Direct Reload #54477 组织成主线；验收是所声称模型、传输和 reload 路径的重复更新与冷启动一致 | 权重更新工作的主目录，避免自行另建一套与上游不同的功能分层 |
| [#58990 Q4 2026 vLLM × RL Roadmap](https://github.com/vllm-project/vllm/issues/58990) | 更大范围的 RL 路线图，覆盖训练到推理的权重更新、推理到训练的辅助输出、训练推理一致性、生命周期和容错 | 确定与调度、Sleep、Router Replay 等团队的责任边界；它是 Roadmap，不是单一实现 RFC |

## 核心 RFC 清单

| RFC | 主题 | 当前状态 | 对我们工作的意义 |
| --- | --- | --- | --- |
| [#31848](https://github.com/vllm-project/vllm/issues/31848) | Native Weight Syncing APIs | RFC Open；NCCL、IPC 基础实现已合入 | 统一 trainer/worker engine、控制接口与后端注册 |
| [#54477](https://github.com/vllm-project/vllm/issues/54477) | Direct Weight Reload for RL Training | RFC Open；核心已合入，模型与安全后续项继续推进 | 当前工作主线，以及配套升级时的增量清单 |
| [#48312](https://github.com/vllm-project/vllm/issues/48312) | Weight Reload Correctness for RL | Open，作为故障分类与验收标准 | 定义更新成功的含义，不能用 HTTP 200 代替正确性 |
| [#63215](https://github.com/vllm-project/vllm/issues/63215) | WeightSource ownership 与 layout | Open；基础 ParamMeta 合约已合入 | 支撑 PP/EP/FSDP/Megatron 来源，避免后端各写一套来源描述 |
| [#46439](https://github.com/vllm-project/vllm/issues/46439) | NCCL M2N 分片感知传输 | Open；NCCL M2N 后端已合入 | 参考 HCCL 多源多目标重分片路线 |
| [#64418](https://github.com/vllm-project/vllm/issues/64418) | 后端无关的 LoadPlan | Open；核心已合入，RDT/M2N 统一接入仍有后续 | 优先研究的 BF16 加速方向，直接关联我们暂时拒绝的 `use_load_plan` |
| [#64374](https://github.com/vllm-project/vllm/issues/64374) | 有界、可重试的 NCCL 更新 | Open；完整超时与重试协议尚未落地 | HCCL 的超时、abort、清理与完整重传参考 |
| [#69590](https://github.com/vllm-project/vllm/issues/69590) | RL Fault Tolerance | Open，统筹多项在途与已合入工作 | 明确失败后能否服务、何时重启、如何重新加入 |
| [#68341](https://github.com/vllm-project/vllm/issues/68341) | 后台 staging 与 trainer 管理暂停 | Open；统一 staging API 尚未落地 | 后续存储/增量分发方向；不应强加给现有 HCCL/IPC |
| [#52689](https://github.com/vllm-project/vllm/issues/52689) | Weight Checker | Open；校验能力已落地，实际 API 与正文有差异 | 排查漏传和错误分片，并纳入更新验收 |
| [#54443](https://github.com/vllm-project/vllm/issues/54443) | 输出 token 的权重版本归属 | Open；Python/OpenAI/Rust 已有实现 | 帮助训练侧识别跨更新请求和异步 rollout 的版本 |
| [#53343](https://github.com/vllm-project/vllm/issues/53343) | Sleep 张量所有权与恢复 | Open；属于持续演进的正确性设计 | 补齐 sleep2、派生权重、通信工作区和内存池边界 |
| [#57895](https://github.com/vllm-project/vllm/issues/57895) | 稳定 runtime tensor 生命周期 | Open；核心统一框架 PR 仍为 Draft | 提取模型适配不变量，不提前依赖尚未合入的大框架 |
| [#55421](https://github.com/vllm-project/vllm/issues/55421) | RL 测试组织与 CI | Open，继承 #45585 的覆盖思路 | 组织低成本 UT 与真实模型 E2E，避免重复测试与只验接口 |

## 需要特别区分的进度和接口

- **RFC tracker 不等于实时合入状态。** Packed NCCL/IPC 统一 chunk layout [#68043](https://github.com/vllm-project/vllm/pull/68043)、finish 时校验 baseline [#59371](https://github.com/vllm-project/vllm/pull/59371)、单 rank unpacked IPC 发送前同步 [#68578](https://github.com/vllm-project/vllm/pull/68578) 均已进入本次 main，其中 #68578 于 12 月 1 日合入，tracker 仍标为 Review。
- **失败恢复不等于恢复旧权重。** 重初始化清理 [#64335](https://github.com/vllm-project/vllm/pull/64335) 已合入；阻止不完整更新后 resume 的 [#70364](https://github.com/vllm-project/vllm/pull/70364) 仍在 Review。安全重试是清理后完整重传，不能仅释放 session 就恢复服务。
- **Weight Checker 的现行接口与原 RFC 有差异。** 当前 baseline 由调用方保存并传入，服务端无 baseline 状态，reset 置零；它不覆盖 buffer、draft、LoRA 或普通 Python 属性中的 runtime tensor，仍需生成、派生值和原图验证。[当前文档](https://github.com/vllm-project/vllm/blob/203b1554d011d6cc8c7ea07c8a413340f149b70a/docs/training/weight_updates/weight_checker.md)
- **两种 staging 不同。** #68341 指与 rollout 重叠的后台拉取/解码；NPU Direct 中的 ND staging 指暂停更新时供 checkpoint loader 使用的存储。不能直接复用后者实现后台写权重。
- **MTP 与 LoRA 要分别跟踪。** MTP 结合 #54477 的 draft/PWAL 后续；LoRA 参考 [#70525](https://github.com/vllm-project/vllm/issues/70525)，私有 tensor adapter 加载已落地，公共更新接口和 prefix-cache 版本隔离仍有在途工作。

## 后续工作的建议顺序

继续以模型与传输场景递进交付；RFC 用来限定任务内容和依赖，不要求一个 RFC 对应一个大 PR。以下是排期建议，不是上游承诺。

| 顺序 | 交付内容 | 首个验收场景 | 前置与边界 |
| --- | --- | --- | --- |
| 1 | 收口当前 BF16 Direct 更新正确性：模型覆盖、失败后完整修复、sleep、checker 与原图 probe；核对新配套的 auto/完整性/packed 差异 | Qwen3 dense/MoE，HCCL/IPC × unpack/pack，eager/图模式，再扩散 Qwen3.5 和存量模型 | 现有配套继续固定；新协议跟随官方配套变更，不自行升级全部 vLLM |
| 2 | BF16 LoadPlan 原型与性能评估 | Qwen3 dense 的 HCCL unpacked，再 packed、MoE 强制 NZ；与非计划路径冷启动对照 | #64418 的公共 API 与 NPU ND staging 可组合；记录 fallback 而非要求所有 tensor 一次性直接规划 |
| 3 | HCCL/IPC 有界失败、重新初始化、完整重传与版本语义 | 同一小模型在 trainer 中断、worker 退出、部分 PWAL 失败后重试 | 与 #64374/#69590 协同；核心服务门禁 PR 未合入前，不宣称已自动拦截所有推理 |
| 4 | 训练侧分片与 HCCL 多来源，再评估 HCCL M2N | Qwen3 dense/MoE，训练/推理 TP 不同及 PP owner 分组 | 接口研究可与 2/3 并行；先明确 owner/rank 合约，稳定后扩模型，不复制每个模型的 sharding 规则 |
| 5 | MTP/draft 更新 | 从已有 Qwen 基线扩展完整 MTP，分桶/缺参、共享 head、target/draft 分别更新、sleep/原图 | 保持原先第二优先级；依据现行生命周期，不采用已关闭的 session 方案 |
| 6 | 按业务需求扩展量化、LoRA、对象存储 staging、PD 和弹性恢复 | 每次选一个真实需求与代表模型，独立定义四种传输的适用范围 | 量化保持第三优先级；LoRA 缓存版本、PD 静默语义和设备外存储路径不能由普通 BF16 Direct 测试代替 |

同一阶段内可以并行推进：HCCL 与 IPC 适配、公共接口/LoadPlan 研究、模型冷启动与图验证分别有人负责；以同一个版本的端到端结果汇合。接口原型未稳定前，不让所有模型同时接入尚在变化的协议。

### 推荐跟踪的最小集合

日常主跟踪：**#58906、#54477、#48312、#64418、#63215、#64374、#69590**。

验收与生命周期：**#52689、#54443、#53343、#55421**。

需求驱动观察：**#68341、#70525、#66231、#68777**。

每个任务交付时应注明：对应 RFC/PR、使用的上游接口和配套 SHA、实际模型与传输矩阵、失败/重试语义、内存和耗时口径，以及未覆盖的模型/布局。尤其不能把“RFC 已关闭”“Direct 开关已开启”或“某个旧提交跑过”写成最新分支的合入证据。

## 历史方案的使用边界

- [#59502 Weight Reload Refactor](https://github.com/vllm-project/vllm/issues/59502) 已明确转向 #54477，modulewise 不再采用。
- [#48941 Recursive Tensor Collector](https://github.com/vllm-project/vllm/issues/48941) 已被作者标记过期，不能当作当前上游的通用恢复方案。
- [#49090 MTP 事务边界完整性校验](https://github.com/vllm-project/vllm/issues/49090) 因不活跃关闭，其依赖的 WeightLoadSession PR 未合入；保留分桶失败场景作为参考，不重建旧 session 框架。
- [#57895](https://github.com/vllm-project/vllm/issues/57895) 的统一 runtime-buffer 框架仍是 Draft。优先复用已落地的 `replace_parameter`、`refill_derived` 和 PWAL；BF16 SFA/PROLOG_V3 PD 扩展仍留作后续，不因调研重新扩大当前范围。
