# vLLM-Ascend 权重更新短期任务清单

范围确认日期：2026-12-05。以下 9 项为本轮确认的短期工作范围，用于认领和拆分开发；负责人、具体模型和排期在认领时补齐。

相关 PR / Issue 用于对齐上游方案和复用已有开发。实施前复核对应 PR head、vLLM 配套 SHA 及接口依赖，避免重复建设；链接不代表相关能力已经在 Ascend 交付。

## 任务清单

| 工作内容与短期交付 | 相关 PR / Issue |
| --- | --- |
| **T1 HCCL LoadPlan**：LoadPlan 提前规划权重的目标位置与切片，减少接收完整 tensor 后重复执行 loader 的开销。参考上游 NCCL broadcast，在 HCCL 接收路径中接入公共 LoadPlan；验证直接写入、类型转换及 loader fallback，完成正确性验证和性能对比。 | vLLM：[Issue #64418](https://github.com/vllm-project/vllm/issues/64418)（方案）；[PR #65235](https://github.com/vllm-project/vllm/pull/65235)（公共 LoadPlan）；[PR #67836](https://github.com/vllm-project/vllm/pull/67836)（计划写入优化）。 |
| **T2 IPC LoadPlan**：IPC backend 尚未正式接入，已有方案和测试探索。跟进 pieces-based API 与 IPC 计划加载测试，调研 NPU IPC 接入点、buffer/stream 生命周期与计划复用条件；近期形成接入方案、最小原型及收益评估，随上游接口收敛推进正式适配。 | vLLM：[PR #68065](https://github.com/vllm-project/vllm/pull/68065)（IPC/RDT/packed NCCL 共用 pieces API）；[PR #69071](https://github.com/vllm-project/vllm/pull/69071)（包含 IPC engine 计划加载测试探索）。 |
| **T3 M2N LoadPlan**：NCCL M2N 已通过 #71384 接入公共 LoadPlan。在 HCCL M2N 基础上补齐共享规划与加载流程，对齐上游协议及生命周期；验证选定训练/推理分片布局下的正确性和性能收益。先协同已有 HCCL M2N 实现，再补齐 LoadPlan。 | vLLM：[Issue #46439](https://github.com/vllm-project/vllm/issues/46439)（M2N 方案）；[PR #71384](https://github.com/vllm-project/vllm/pull/71384)（M2N 公共 LoadPlan）。<br>vllm-ascend：[PR #23466](https://github.com/vllm-project/vllm-ascend/pull/23466)、[PR #23467](https://github.com/vllm-project/vllm-ascend/pull/23467)（HCCL M2N 基础）；[PR #22732](https://github.com/vllm-project/vllm-ascend/pull/22732)（另一份已有草案，需协同收敛）。 |
| **T4 sharded RDT LoadPlan**：上游 sharded RDT 已通过 #68038 接入公共 LoadPlan。在 HIXL 后端基础上，将公共计划对接到分片 pull 和目标写入流程，验证读取完成、buffer 生命周期及 fallback；完成正确性验证和性能对比。 | vLLM：[PR #68038](https://github.com/vllm-project/vllm/pull/68038)（sharded RDT 公共 LoadPlan）。<br>vllm-ascend：[PR #21013](https://github.com/vllm-project/vllm-ascend/pull/21013)（HIXL sharded RDT 基础）。 |
| **T5 多训练来源 broadcast**：让不同训练 rank 分别发送自己拥有的权重，例如 trainer PP 各 stage。为普通 HCCL backend 补齐非零来源 rank 与参数 ownership 路由，保留未声明 owner 时默认 rank 0 的行为；验证多个 owner、非零来源、默认来源和非发送 rank 的 gather 参与。 | vLLM：[PR #62557](https://github.com/vllm-project/vllm/pull/62557)（NCCL 多来源广播）；[PR #63256](https://github.com/vllm-project/vllm/pull/63256)（统一参数 ownership）。 |
| **T6 草稿模型权重更新与热点模型验证**：在已有 HCCL 草稿更新基础上补齐 IPC 适配。按实际使用的热点模型建立 HCCL/IPC、packed/unpacked 验证矩阵，修复分桶完整性、共享参数及更新后运行时状态问题；覆盖 target/draft 独立或交替更新、多轮更新和生成结果对照。 | vllm-ascend：[PR #20205](https://github.com/vllm-project/vllm-ascend/pull/20205)（HCCL 草稿更新基础）；[PR #20130](https://github.com/vllm-project/vllm-ascend/pull/20130)（IPC 草稿适配）；[PR #24307](https://github.com/vllm-project/vllm-ascend/pull/24307)（GLM MTP 分桶校验）；[PR #23930](https://github.com/vllm-project/vllm-ascend/pull/23930)（草稿更新测试）。 |
| **T7 草稿模型 Weight Checker**：跟进上游 target/draft/both 三种校验范围，合入后同步适配 Ascend。验证校验对象选择、每轮状态重置，以及漏传/错误权重能够被对应对象的校验发现，避免沿用上一轮结果。 | vLLM：[PR #68642](https://github.com/vllm-project/vllm/pull/68642)（target/draft/both 校验）；[PR #69514](https://github.com/vllm-project/vllm/pull/69514)（相关多 worker 校验状态重置与更新协调）。 |
| **T8 LoRA 权重更新**：对齐上游在线 adapter 更新方案，先选定 HTTP 或 IPC 入口完成 NPU 最小验证，再推进正式适配。明确 adapter 替换、版本及缓存失效语义，验证同名 adapter 连续更新、更新后结果和失败处理。 | vLLM：[PR #71668](https://github.com/vllm-project/vllm/pull/71668)、[PR #71669](https://github.com/vllm-project/vllm/pull/71669)（统一在线更新及 HTTP 路径）；[PR #70813](https://github.com/vllm-project/vllm/pull/70813)（另一条 IPC 更新方案）；[PR #70830](https://github.com/vllm-project/vllm/pull/70830)（adapter 版本与 prefix cache）。 |
| **T9 更新失败重试**：补齐“部分更新失败 → 阻止恢复推理 → 有界清理，必要时重启 → 重新初始化 → 完整重传 → 完成确认及校验 → 恢复推理”的流程。跟进上游门禁、通信退出、幂等和状态查询，在 Ascend 上适配，并与选定 RL 框架联合验证中途失败、rank 退出和响应丢失。 | vLLM：[Issue #64374](https://github.com/vllm-project/vllm/issues/64374)、[Issue #69590](https://github.com/vllm-project/vllm/issues/69590)（恢复方案与状态契约）；[PR #70364](https://github.com/vllm-project/vllm/pull/70364)（恢复门禁）；[PR #71412](https://github.com/vllm-project/vllm/pull/71412)（有界退出）；[PR #71907](https://github.com/vllm-project/vllm/pull/71907)（版本化 start/finish 幂等）；[PR #71917](https://github.com/vllm-project/vllm/pull/71917)（更新状态查询）。 |

## 推进顺序与依赖

1. **可先开展**：T1 HCCL LoadPlan、T5 多来源 broadcast、T6 草稿 IPC 与热点模型验证。T9 的失败恢复门禁和故障复现同步推进。
2. **跟进方案并做原型**：T2 IPC LoadPlan、T7 草稿 Weight Checker、T8 LoRA。分别对齐公共 API、校验接口和选定更新入口，再提交设备适配。
3. **依赖后端推进**：T3 依赖 HCCL M2N，T4 依赖 HIXL sharded RDT。先核对已有分支并协同开发，再完成 LoadPlan 接入；T1 不等待这两项完成。

四种 LoadPlan 接入共用目标切片、写入与 fallback 语义，各自验证数据面。普通 HCCL broadcast 接入 LoadPlan 不自动减少通信字节量；IPC 也不能仅凭共享 handle 推定性能提升，均需测量。

T9 分开验收“更新失败后的完整重传”和“响应丢失后的幂等处理”。重试前必须确认旧传输不再写权重；无法确认时重启相关进程。恢复推理前确认相关 worker 完成同一版本；不承诺从失败 bucket 断点续传或自动回滚旧权重。

## 共同交付要求

- **功能**：按任务声明的支持范围完成真实更新；适用时覆盖 A→B→A、多轮更新及新权重冷启动对照。热点模型、并行配置与不支持组合写入验证记录，未测和跳过不能算通过。
- **性能**：LoadPlan 四项均与现有路径比较更新总耗时、推理暂停时间及峰值 NPU 内存，并记录 direct/fallback 路径；测量实际收益后再决定默认启用范围。
- **故障**：对涉及的失败路径进行最小故障注入，验证不完整权重不恢复服务、清理/重建在约定时间内结束，以及重新完整更新后可恢复。
- **合入门槛**：权重更新 PR 的简介或评论中，必须明确已在本地用最新分支代码测试过模型的 **IPC/HCCL 和 packed/unpacked**，附两仓 SHA、配套、模型、命令与日志；未完成不得标记验收通过。代码检查、作者报告、CI 和本地实测分别记录。

背景范围见 [领域工作拆分表](vLLM-Ascend权重更新工作拆分表-20261203.md) 和 [领域任务拆解](vLLM-Ascend权重更新任务拆解-20261203.md)；近期认领以本清单为准。
