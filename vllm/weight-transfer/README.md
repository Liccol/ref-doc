# Weight transfer 文档

- [权重更新能力差距与 RFC、PR 清单](capability-gaps-rfcs-prs-20261202.md)：截至 2026-12-02 的 Ascend 能力缺口、配套升级增量、对应 RFC 及已有 PR 状态；未合入规划单列为需要调研。
- [上游权重更新 RFC 总结](upstream-rfcs-20261201.md)：截至 2026-12-01 的核心 RFC、实现进度与 Ascend 后续工作建议。
- [DeepSeek V4.1 v0.30 权重更新测试与修复报告](reports/deepseek-v41-v030-validation-2026-11-26.md)：独立修复分支、配套 commit、四套 E2E、UT 结果及验证边界；报告版本 **v1.0.0**。
- [Direct Reload](direct_reload/README.md)：RFC #54477、Ascend 适配计划、BF16 验证调研，以及 Layerwise/Direct 方法级对比。
- [Packed 继承设计归档](packed_inheritance/README.md)：原有 Packed tensor 上游复用与 NPU 适配设计、验证说明及完整版本快照。

```text
weight-transfer/
├── README.md
├── upstream-rfcs-20261201.md  # 上游 RFC 总结与后续工作建议
├── capability-gaps-rfcs-prs-20261202.md  # 能力差距及 RFC、PR 清单
├── packed_inheritance/   # 原 packed 设计与版本记录
├── reports/              # 模型配套专项测试与修复报告
└── direct_reload/        # Direct Reload 调研与适配文档
```
