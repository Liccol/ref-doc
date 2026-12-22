# Weight transfer 文档

- [Weight Transfer E2E 重构设计](weight-transfer-e2e-unification.md)（Target 和 Draft 流程、模型差异、公共方法、实施顺序与验证记录）
- [RFC 调研](rfc_research/README.md)：vllm 与 vllm-ascend 权重更新的差距分析、任务拆分与 E2E 测试分析。
  - Weight Transfer Roadmap Q1 2027 RFC 草稿（[英文](rfc_research/weight-transfer-roadmap-2027-q1-rfc.md) | [中文](rfc_research/weight-transfer-roadmap-2027-q1-rfc.zh-CN.md)）：按 Direct Reload、草稿更新、sharded RDT、M2N、LoadPlan、多来源广播、E2E 复用、Weight Checker、LoRA 更新九项工作拆分。
  - [短期任务清单（2026-12-05）](rfc_research/vLLM-Ascend权重更新短期任务清单-20261205.md)：本轮确认的 9 项工作、短期交付、相关 PR / Issue、推进依赖与验收要求。
  - [vLLM-Ascend 权重更新能力差距与 RFC 及 PR 清单](rfc_research/vLLM-Ascend权重更新能力差距与RFC及PR清单-20261203.md)：Ascend 能力缺口（A1–A12）、对应 RFC 及已有 PR 状态；新增与修正内容以【12-03 增补】标注。
  - [vLLM-Ascend 权重更新工作拆分表](rfc_research/vLLM-Ascend权重更新工作拆分表-20261203.md)：8 个领域的工作内容、相关 RFC 与现有开发。
  - [vLLM-Ascend 权重更新任务拆解](rfc_research/vLLM-Ascend权重更新任务拆解-20261203.md)：8 个领域的子任务、验收标准与依赖。
  - [vllm-ascend 权重更新 E2E 流程精简方案](rfc_research/vllm-ascend权重更新E2E流程精简方案-20261203.md)：权重更新 E2E 用例的执行流程、重复耗时点与精简做法。
  - [vllm-ascend 权重更新用例清单与 CI 实测耗时](rfc_research/vllm-ascend权重更新用例清单与CI实测耗时-20261203.md)：main 分支上按低精/草稿/减层、IPC/HCCL、packed/unpacked 区分的用例清单，以及两个已合入 PR 的 CI 耗时。
- [DeepSeek V4.1 v0.30 权重更新测试与修复报告](reports/deepseek-v41-v030-validation-2026-11-26.md)：独立修复分支、配套 commit、四套 E2E、UT 结果及验证边界；报告版本 **v1.0.0**。
- [Direct Reload](direct_reload/README.md)：RFC #54477、Ascend 适配计划、BF16 验证调研，以及 Layerwise/Direct 方法级对比。
- [Packed 继承设计归档](packed_inheritance/README.md)：原有 Packed tensor 上游复用与 NPU 适配设计、验证说明及完整版本快照。

```text
weight-transfer/
├── README.md
├── rfc_research/         # RFC 调研：能力差距、任务拆分与 E2E 测试分析（20261203）
├── packed_inheritance/   # 原 packed 设计与版本记录
├── reports/              # 模型配套专项测试与修复报告
└── direct_reload/        # Direct Reload 调研与适配文档
```
