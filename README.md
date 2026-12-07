# ref-doc

- [LoRA 代码链路](vllm/lora/)：基于 Ascend 配套的固定 vLLM commit，梳理使能、初始化、adapter 加载、槽位映射与推理执行。

- [Tool Calling 变更记录](vllm/toolcall/)：vLLM 与 vLLM Ascend 中与工具调用相关的新特性、变更和问题修复。
- [Router 变更记录](vllm/router/)：vLLM Router 与 SGLang Model Gateway 服务路由器的新特性、变更和问题修复。具体范围见 [Router 调研说明](vllm/router/README.md)。
- [MiniMax Agent 调研](minimax/agent/)：五个相关仓库的内容总览与变更记录，重点关注 minimax-code。

各主题记录按时间区间分别存放、独立维护。每周四北京时间 20:00 生成过去一周的本地周报，人工审核后再提交。

- [MiniMax-M3.1-Flash 模型结构与 A5 开箱验证](minimax/minimax-m31-flash/)：全层精度、RL 测试命令与结果、减层待补验范围。

- [MiniMax-M4 推理侧优化](minimax/minimax-m4/)：模型结构（MoE 与 Indexer 的位置、M3.1 → M4 代际差异）与 11 项推理优化梳理，优化按「问题 → 方案 → 关键思路」组织，覆盖算子、调度、存储、硬件系统与投机解码五层，附 7 张矢量图集与报告未披露项清单。

- [Weight transfer 文档](vllm/weight-transfer/)：Ascend 权重更新能力差距与 RFC、PR 清单，工作拆分与任务拆解，vllm-ascend E2E 流程分析与用例清单，以及 Direct Reload 调研、Packed 继承设计归档和版本记录。

## 环境信息维护约定

文档、历史 Markdown、命令样例、结果 JSON 和压缩附件均不得包含实际验收地址、账号口令、容器名或内部路径。公开软件版本、通用硬件类型和测试结论可以保留。网络示例使用文档专用地址，路径和容器使用占位示例，执行前须自行配置。

当前文件及可达 Git 历史均做环境脱敏，保留逐次提交记录和顺序；脱敏导致提交 SHA 变化。独立历史 Markdown 同样保留脱敏后的版本。
