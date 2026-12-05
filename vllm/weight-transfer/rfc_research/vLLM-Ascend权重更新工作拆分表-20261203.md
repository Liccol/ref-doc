# vLLM Ascend 权重更新工作拆分表（2026-12-03）

表头按约定只有三列。RFC 列只放 RFC/roadmap 入口，实现 PR 放在第三列。"是否有在做"取值：**有**（存在在途或已合入 PR，附编号与状态）/ **部分**（只有相邻能力，本项本体未做）/ **未见**（本次检索未发现，需团队确认）。

**【12-05 更新】**第三列的状态核对到 2026-12-05 10:40（GMT+8）。带【12-05 更新】的行在 12-03 之后有变化，其余行复查无变化。

| 工作内容 | 相关RFC | vllm-ascend是否有在做 |
| --- | --- | --- |
| 1. BF16 Direct 基础收尾：Qwen dense/MoE，`HCCL/IPC × unpacked/packed` 四条路径验收，sleep1/2 | vllm #54477；vllm-ascend #22836 | **有**。#22493 已合入；#22615 Draft（我方，基于 `c410543d9f`，带 `merge-conflicts`）。**【12-05 更新】在途配套已指向 vLLM `4d9af80a`（#24565，Draft），`c410543d9f` 的落后幅度继续拉大；上游 #71565（Open）会让 `auto` 下没有 transfer 配置的 `reload_weights` 也走 Direct** |
| 2. fused MC2 / MegaMoE 专家权重 Direct（NZ、expert-list 生命周期） | vllm #54477；#22836 | **有**。#23430 Draft，带 `merge-conflicts`（**【12-05 更正】**12-03 版误记为 Open 非 Draft，该 PR 一直是 Draft） |
| 3. MoE Direct 后运行时布局保持契约（地址 + stride/物理 NZ 布局 + 原图回放） | vllm #54477（参考 #71171） | **部分**。#22615/#23430 自述保留地址，stride/物理布局断言未逐条核对。**【12-05 更新】上游新增同类问题：#71541（MXFP8 scale 地址，Open）、#71670（Direct 重跑前还原参数改名，Draft）；Ascend #24678 自述 reload 保持 ACLGraph 地址，可纳入探针** |
| 4. DeepSeek V4/V4.1 Direct 后处理（`wo_a`、Engram 表值更新） | #22836 | **有**。#23650 Open（`merge-conflicts`）；#22162 Open，12-03 冲突已解除；表值覆盖 #24446 已关闭未合入。**【12-05 更新】#23870 已于 12-04 合入；新增 #24647（CPU-offload 的 Engram 表不进 layerwise reload，Open）；tracker 第 23 项定位到 aoshen02/vllm#235（Draft）** |
| 5. Step5 Direct 生命周期 + IPC 覆盖 | #22836 | **有**。#23828 Draft；#24224 Open（layerwise 模式 IPC，12-04 冲突已解除，E2E 在重跑） |
| 6. Kimi KDA / GLM 等 BF16 模型后处理扩散 | #22836 | **有**。#22064 Open（12-03 冲突已解除）；GLM MTP 校验 #24307 Open。**【12-05 更新】新增 #24678（Kimi KDA 改用 KN/NZ storage，Open）** |
| 7. MiniMax 等其余 BF16 模型 Direct 扩散 | #22836 | **未见** |
| 8. packed 测试解除 skip、测试目录迁移 | vllm-ascend #12073、#24085 | **有**。#23930 Open；#24025 Draft（`merge-conflicts`）。**【12-05 更新】#21697 已于 12-03 合入** |
| 9. HCCL 数据面接入 LoadPlan（含 M2N 对齐 protocol v3） | vllm #64418、#46439 | **部分**。LoadPlan 本体未见独立 PR；M2N 有 #23466/#23467/#22732 三条 Draft，需对齐 #71384 |
| 10. 普通 HCCL broadcast 多训练来源 rank（trainer PP） | vllm #63215；vllm-ascend #9406 | **未见** |
| 11. HIXL/RDT pull 数据面 | vllm #43375 / #68038 | **有**。#21013 Draft（`merge-conflicts`）。**【12-05 更新】其上游依据 #68038 已于 12-03 合入** |
| 12. NPU IPC 上游扩展点复用、typed handle | vllm #70027 / #70773 / #70856 | **有**。#23330 Draft，带 `merge-conflicts`。**【12-05 更新】上游新增 #71627（per-GPU IPC 接收，Open）** |
| 13. 配套升级继承：`auto`、完整性、packed 协议、loader hooks、gRPC 版本、M2N v3、trainer 托管 pause | vllm #68041 / #65799 / #68043 / #57011 / #70674 / #71384 / #69034 | **部分**。由配套 PR 承接；权重侧无专门 NPU 适配 PR。**【12-05 更新】配套序列为 #22176 → #24529（Main2Main 1204，Open，`merge-conflicts`）→ #24565 / #24641（Draft），均未合入** |
| 14. 草稿模型更新：HCCL/IPC/packed 验收、disk draft reload、draft checker | #22836；vllm #46725 / #69111 / #68642 | **有**。#20205 已合入；#23930、#24325、#24307、#24320 Open。**【12-05 更新】上游新增 #71567（`reload_draft_weights` RPC）、#71542（draft-only reload）、#71885（sparse_disk 更新草稿，Draft）** |
| 15. Sleep/Wake 与权重更新交叉：W8 loader 钩子、W7 connector sleep 契约、W9 主机备份 | vllm-ascend #22572、#16558；vllm #48310 / #57011 | **部分**。#22822 已合入；#24073、#24233、#22421 进行中；**W7/W8 为 Todo，W7 无负责人**。**【12-05 更新】新确认一个缺口：MXFP8/MXFP4 模型在 level-2 wake 后原生 reload 不生效（#22572 评论，要求单独立项，差距清单 A13）；另有 A2 上 sleep level-1 请求挂起（#24423）** |
| 16. EPLB 重平衡后的权重更新 | vllm #54477 F15；vllm-ascend #20602 | **未见**。#23430 验证限定 static placement。**【12-05 更新】#24393（MegaMoe 容错缩容）12-04 已合入，改变专家放置，需要做一次放置映射核对** |
| 17. 在线量化 / 低精 Direct（MXFP8、SFA、MLA、`auto` 默认 Direct 审计） | vllm-ascend #22067；vllm #65802 / #71471 | **有**。#21987、#22941、#24111 Open；#24100 Draft（`merge-conflicts`）。**【12-05 更新】#22941 冲突 12-04 已解除；新增 #24572（FP8/MXFP8 加载路径统一，Open）；level-2 wake 后原生 reload 不生效的缺口与本项相关（差距清单 A13）** |
| 18. Direct + LoRA / 在线 adapter 更新 | vllm-ascend #23427；vllm #69036 / #70513 | **部分**。#23427 仅推理正确性；#18592 文档 Open。**【12-05 更新】上游 #68978 已合入；#70513/#70514 关闭，由 #71668（Draft）/ #71669（Open）接替** |
| 19. 事务性更新：有界等待 / abort / 重试，不完整更新阻止恢复 | vllm-ascend #16322；vllm #64374 / #70364 | **部分**。HCCL init 已有 shutdown 旧组；完整链路未见 PR。**【12-05 更新】上游新增 #71907 / #71917（`/weight_info` 三态、start/finish 按版本幂等，Open）** |
| 20. 离线 reload / 旧缓存失效 / 后台 staging / 权重版本校验 | vllm #70725 / #68341 / #69034 / #70702 | **部分**。#24079 disk reload config context Open。**【12-05 更新】#70593 已关闭；#70725 作者倾向改由 #71809（`local` 后端）承接** |
| 21. Preload / 权重 cache 重启复用 | vllm-ascend #19497 | **有**。#19805 Open（`merge-conflicts`） |
| 22. Sparse HCCL / sparse_disk 增量 | vllm #69112 / #70341 | **部分**。`sparse_hccl` 已有；`sparse_disk` 未见验证 PR。**【12-05 更新】上游新增 #71885（sparse_disk 更新草稿，Draft）** |
| 23. ModelExpress / Connex NPU 可用性 | vllm #69590 | **未见**。**【12-05 更新】上游新增两种不绑定 CUDA/NIXL 的后端提案：#71858（Mooncake，Open）、#71809（进程内 `local`，Open），对 NPU 应排在 ModelExpress/Connex 之前做可用性探测** |
| 24. Weight Checker / finish baseline | vllm #59371；#16322 | **部分**。基础已存在，升级后验证为继承项。**【12-05 更新】上游新增 issue #71806 / #71443 与修复 #71815（Open）：全零参数被漏掉检不出、verdict 可能复用陈旧结论** |

说明：

- 第 3、13、15、16 行是本次增补的横切项，建议不单独设负责人，而是写进第 1、2、14 行的验收前置。
- 第 9 行建议把 LoadPlan 接入与 M2N 三条草案去重合并为一个工作项，由同一人牵头。
- **【12-05 更新】**#23430 仍为 Draft 且带冲突，第 1、2 项的第一步是它和 #22615 解冲突；配套序列已到 #24529 之后，第 13 项的继承清单要等它落地才能逐项标注。
- 第 7、10、16、23 行为"未见"，需在团队内确认是否有人在做、或是否有意不立项。
