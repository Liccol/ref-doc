# Weight transfer 文档

- [vLLM-Ascend 权重更新能力差距与 RFC 及 PR 清单](vLLM-Ascend权重更新能力差距与RFC及PR清单-20261203.md)：截至 2026-12-03 的 Ascend 能力缺口（A1–A12）、对应 RFC 及已有 PR 状态；在 12-02 基线上补充基线之后的新增 PR/issue/RFC，新增与修正内容以【12-03 增补】标注。
- [vLLM-Ascend 权重更新工作拆分表](vLLM-Ascend权重更新工作拆分表-20261203.md)：24 项工作的三列拆分表（工作内容 / 相关 RFC / vllm-ascend 是否有在做）。
- [vLLM-Ascend 权重更新任务拆解](vLLM-Ascend权重更新任务拆解-20261203.md)：24 项逐项展开的功能说明、子任务、验收标准与依赖。
- [vllm-ascend 权重更新 E2E 流程精简方案](vllm-ascend权重更新E2E流程精简方案-20261203.md)：权重更新 E2E 用例的执行流程、重复耗时点与精简做法。
- [vllm-ascend 权重更新用例清单与 CI 实测耗时](vllm-ascend权重更新用例清单与CI实测耗时-20261203.md)：main 分支上按低精/草稿/减层、IPC/HCCL、packed/unpacked 区分的用例清单，以及两个已合入 PR 的 CI 耗时。
- [DeepSeek V4.1 v0.30 权重更新测试与修复报告](reports/deepseek-v41-v030-validation-2026-11-26.md)：独立修复分支、配套 commit、四套 E2E、UT 结果及验证边界；报告版本 **v1.0.0**。
- [Direct Reload](direct_reload/README.md)：RFC #54477、Ascend 适配计划、BF16 验证调研，以及 Layerwise/Direct 方法级对比。
- [Packed 继承设计归档](packed_inheritance/README.md)：原有 Packed tensor 上游复用与 NPU 适配设计、验证说明及完整版本快照。

```text
weight-transfer/
├── README.md
├── vLLM-Ascend权重更新能力差距与RFC及PR清单-20261203.md  # 能力差距及 RFC、PR 清单（12-03 增补版）
├── vLLM-Ascend权重更新工作拆分表-20261203.md            # 三列工作拆分表
├── vLLM-Ascend权重更新任务拆解-20261203.md              # 逐项任务拆解
├── vllm-ascend权重更新E2E流程精简方案-20261203.md        # E2E 流程分析与精简
├── vllm-ascend权重更新用例清单与CI实测耗时-20261203.md   # 用例清单与 CI 耗时
├── packed_inheritance/   # 原 packed 设计与版本记录
├── reports/              # 模型配套专项测试与修复报告
└── direct_reload/        # Direct Reload 调研与适配文档
```
