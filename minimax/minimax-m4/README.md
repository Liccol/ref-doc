# MiniMax-M4 推理侧优化

整理日期：2026-12-07。依据 MiniMax-M4 技术报告（MiniMax, 2026，78 页）。

## 入口

- [模型结构：MoE 与 Indexer 的位置](architecture.md)：主干总览、单层放大、注意力块内部 Index/Main Branch 分工、M4 前瞻索引器 m=2 跨层时序；附 M3.1-Flash → M4 完整代际差异对照表与两条架构因果链。
- [推理侧优化总览](inference-optimizations.md)：11 项优化，按「针对什么问题 → 提出什么方案 → 方案关键思路」组织，分算子 / 调度 / 存储 / 硬件系统 / 投机解码五层；附模型参数速查、优化依赖关系链、收益汇总与报告未披露项清单。

## 图集

| 图 | 文件 | 内容 |
| --- | --- | --- |
| 图 1 | [fig1-mainline.svg](diagrams/fig1-mainline.svg) | 主干总览：Dense 与 MoE 的分层 |
| 图 2 | [fig2-layer-zoom.svg](diagrams/fig2-layer-zoom.svg) | 单层放大：MoE 与 Indexer 的确切位置 |
| 图 3 | [fig3-attention-block.svg](diagrams/fig3-attention-block.svg) | 注意力块内部：Index Branch 与 Main Branch 的分工 |
| 图 4 | [fig4-lookahead-timeline.svg](diagrams/fig4-lookahead-timeline.svg) | 前瞻索引器 m=2 跨层时序（含 MFlashKV 预取） |
| 图 5 | [fig5-intra-layer.svg](diagrams/fig5-intra-layer.svg) | 层内 6 项优化的确切落点 |
| 图 6 | [fig6-inter-layer.svg](diagrams/fig6-inter-layer.svg) | 跨层优化全景：5 项机制 |
| 图 7 | [fig7-dependency-chain.svg](diagrams/fig7-dependency-chain.svg) | 总钥匙：优化之间的依赖关系链 |

图为独立矢量 SVG（内联样式、白底、含箭头 marker），GitHub 深浅色模式均可正常显示。

## 与 M3.1-Flash 的关系

M4 是 [M3.1-Flash](../minimax-m31-flash/) 的后继架构。两者骨架同源（同一 MSA + MoE + 原生多模态范式，Pre-Norm 残差、Attention + FFN 交替、浅层 Dense 深层 MoE、视觉与文本合并进同一条序列共享 backbone），但注意力机制存在代际差异：

| 项 | M3.1-Flash | M4 |
| --- | --- | --- |
| 注意力类型 | MSA | MSA2 |
| query 头 / KV 头 | 4 个查询组（GQA） | 128 / 1（共享 KV MQA） |
| 选择集数量 | 4 组各自独立选 | 全 128 头共享唯一 A_i |
| 块大小 | 128 | 16 |
| 强制包含 | local = 1 块 | 序列首块（sink）+ local 块 |
| 前瞻 | 无 | m = 2（第 n 层选择在第 n−2 层算） |
| hidden size | 6,144 | 7,168 |
| 层数 | 60（前 3 层 Dense） | 68（前 4 层 Dense） |
| 路由专家 | 128 | 384 |
| 总参数 | — | 2.7T |

M4 新增的**前瞻索引器**是全部跨层推理优化的共同前提，详见 [推理侧优化总览](inference-optimizations.md) 的依赖关系链一节。
