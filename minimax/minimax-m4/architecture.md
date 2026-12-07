# MiniMax-M4 模型结构：MoE 与 Indexer 的位置

整理日期：2026-12-07。依据 MiniMax-M4 技术报告（MiniMax, 2026）第 2.1、2.2、2.4、4.2 节，对照 MiniMax-M3.1-Flash 架构图。

本文回答两个结构问题：**MoE 在哪里**、**Indexer 在哪里**，并说明 M4 相对 M3.1-Flash 的代际差异。

> **读图前必读**：M3.1-Flash 架构图是 M4 的**前代**架构。两者骨架同源（同一 MSA + MoE + 原生多模态范式），但注意力机制存在代际差异，且 M4 新增了参考图中不存在的**前瞻索引器**。图 1–3 按参考图讲骨架与位置，图 4 起为 M4 的实际设计。

---

## 主干总览

![主干总览](diagrams/fig1-mainline.svg)

Pre-Norm 残差结构；Attention + FFN 交替；浅层 Dense、深层 MoE；视觉与文本合并进同一条序列共享同一个 backbone。

| 要点 | 说明 |
| --- | --- |
| Pre-Norm 残差 | 每个子层（Attention / FFN）前各有一个 GemmaRMSNorm，子层输出与残差相加 |
| Dense 与 MoE 分层 | 浅层用 Dense FFN，其后全部用 MoE。浅层特征分布均匀，路由收益低 |
| 原生多模态 | 视觉与文本向量**合并进同一条序列**，共享同一个 backbone，不是外挂式拼接 |

---

## MoE 的位置

**MoE 位于每一层内部、Attention 子层之后，替代 Dense FFN 的位置。**

![单层放大](diagrams/fig2-layer-zoom.svg)

M4 共 68 层：**前 4 层 Dense，后 64 层 MoE**。（M3.1-Flash 为 60 层：前 3 层 Dense，后 57 层 MoE。）

### MoE 内部

```
                    输入 Z
                     │            │
                     ▼            │
              ┌──────────────┐    │
              │    Router    │    │
              │ sigmoid+bias │    │
              │   → Top-4    │    │
              └──────┬───────┘    │
                     ▼            ▼
        ┌─────────────────┐  ┌──────────────────┐
        │ Routed MLP ×384 │  │  Shared MLP ×1   │
        │ 每 token 选 Top-4│  │ 每 token 无条件参与│
        └────────┬────────┘  └────────┬─────────┘
                 │                    │
                 └────────► ⊕ ◄───────┘
                            │
                            ▼
              路由加权 Σ g·e  +  Shared
```

**门控的关键细节**（报告式 9）：

```
E_i     = TopK_e ( s_{i,e} + b_e ),  k
g_{i,e} = γ · s_{i,e} / Σ_{e'∈E_i} s_{i,e'},   e ∈ E_i
```

其中 `s_{i,e} = σ(ℓ_{i,e})` 是**无 bias 的亲和度**。`b_e` 是每专家路由偏置，**只影响「选」，不影响「加权」**——门控权重用未加 bias 的原始 sigmoid 分数在选中的 4 个专家内重新归一化。

共享专家**绕过 Router**，不占 Top-4，不乘路由缩放。

### M4 独有的两项路由设计

1. **有状态负载均衡**：用「有界带符号失衡计数器」调节 `b_e` 的更新幅度——同方向失衡持续则步长递增至预设上限，方向反转则施加纠正更新并重置计数器。
2. **视觉 token 用块级 expert-choice 路由**（式 10）：视觉 token 相似度高，容易挤向少数专家造成热点（长上下文训练时尤其明显）。M4 让每个专家在每个视觉块 `B` 内独立挑选 `c_B = min(k|B|/E, |B|)` 个无 bias 亲和度最高的 token；未选中对的门控置零。**只有文本 token 计入驱动 `b_e` 更新的负载统计与辅助负载均衡损失**，以避免视觉分布污染文本路由状态，同时避免因果泄漏。

---

## Indexer 的位置

**Indexer 在每个 Attention 块内部，作为与 Main Branch 平级的旁路。它只产出块索引，不产出数值。**

![注意力块内部](diagrams/fig3-attention-block.svg)

关键结构特征：

- **两个分支共享同一个输入**（Hidden States），各自有独立的 Linear Projection 与 Norm & RoPE。
- **Index Branch 的唯一输出是一组 block indices**，箭头指向 Main Branch 的 Top-K KV Blocks。
- **Index Q/K 与主 attention Q/K 使用独立投影**；Index K Cache 与主 K/V Cache **分开存储**。
- 索引器输入需经 RoPE 与 Norm（参考图标注：Q_idx、K_idx 各自经过 RoPE 与 Norm 后再点积）。

### Index Branch 流程（自下而上，参考图原序）

| 步骤 | 内容 |
| --- | --- |
| 1 | 输入 X + 位置 positions |
| 2 | Index Q / K 线性投影 → GemmaRMSNorm → partial RoPE。`Q_idx [N, H_I, 128]`；`K_idx [N, 1, 128]`；**共享 1 路 index K** |
| 3 | 逐组累加评分 `s_q(h) = Q_idx[t,q] · K_idx[t]`，shape `[N, H_I, T]`；屏蔽未来位置；采用可融合计算，无需物化完整分数矩阵 |
| 4 | **Block Max Pooling**：把 token 分数切成块分数 `S_q(h) = max(块 b 内各 token 的 s_q)` |
| 5 | 选 Top-K blocks + 强制 local block（local 占用 Top-K 预算） |
| 6 | 输出块索引，供主分支选取 K/V |

M3.1-Flash 的真实配置：**block = 128，4 路，Top-16／路**。选块示例（每组 2 个位置，query 1 查 2 块）：`B0 0.3  B1 0.9  B2 0.2  B3 0.4  B4 0.5  B5 local` → 保留 **B1 + 当前 local B5**；其他索引组独立评分，可选出不同块。

参考图对 MSA 的定位：「普通 GQA：读取全部可见历史 K/V。MSA：增加 Index Branch，**先选块**。主分支只在选中块上计算注意力。」

---

## M4 的关键位移：前瞻索引器 m = 2

这是 M4 相对参考图最重要的架构新增，也是全部跨层推理优化的共同前提。

![前瞻索引器时序](diagrams/fig4-lookahead-timeline.svg)

报告式 (6)：

```
x^I_n = RMSNorm_n( x′_{n−m} )    若 n ≥ m      ← 输入来自第 n−2 层
x^I_n = RMSNorm_n( x_n )         若 n < m      ← 前 2 层无前瞻
```

其中 `m = 2`，`x′` 是「**注意力块之后、MoE 块之前**」的残差状态。

**为什么取 pre-MoE 而非 post-MoE 状态**：`x′_{n−2}` 在第 n−2 层注意力完成后就已确定，**不依赖该层 MoE 结果**，因此索引器可以在该层 MoE **开始之前**启动，与 MoE 完全并行。若取 post-MoE 状态，就必须等 MoE 算完，窗口被吃掉一半。

**调度窗口 = 2 个 MoE 块 + 1 个注意力块**，被三处复用：

| 用途 | 报告位置 |
| --- | --- |
| 索引器计算与专家并行通信重叠 | 2.1 节 |
| MFlashKV 异步预取 KV 块 | 3.3.2 节 |
| Fast MegaEngine 中 Rank0 在第 n 层 kernel 内算第 n+1 层的索引 | 3.3.5 节 |

**例外**：前 2 层（n < 2）无前瞻，其块选择从自身输入在**关键路径**上计算。报告在 Fast MegaEngine 一节确认「前两层在关键路径上从自身输入选择块」。

---

## M3.1-Flash → M4 的代际差异

| 项 | M3.1-Flash | M4 |
| --- | --- | --- |
| 注意力类型 | MSA | **MSA2** |
| query 头 / KV 头 | 64 / **4**（GQA，16:1） | 128 / **1**（共享 KV MQA，128:1） |
| KV 头 | 每组各自 K/V | **1 个共享**（MQA，128:1） |
| head 维 | **128** | 256 |
| **选择集数量** | **4 组各自独立选**（每组 Top-16） | **全 128 头共享唯一 A_i** |
| 块大小 | 128 | **16**（8× 更细） |
| 每 query 检索量 | 16 块 × 128 = 2,048 token（每组） | 128 块 × 16 = 2,048 token（总量） |
| 强制包含 | local = 1 块 | **序列首块（sink）+ local 块** |
| 索引 query 头 | 4 | **16** |
| 索引 key 头 | 1（共享） | 1（共享） |
| 索引 head 维 | 128 | 128 |
| 索引压缩 | 4× | 4× |
| 索引 RoPE | `rotary_dim = 64`（`partial_rotary_factor = 0.5`） | `d_R = 64` 维 |
| **前瞻** | **无** | **m = 2** |
| K/V 关系 | 分离 | **共享同一底层张量** `c_j ∈ R²⁵⁶` |
| 值向量 | 参考图未标 | **仅取 192 个非旋转维**（rotary-free values） |
| hidden size | 6,144 | 7,168 |
| 总层数 | 60 | 68 |
| Dense 层 | 前 3 层 | 前 4 层 |
| MoE 层 | 57 | 64 |
| 路由专家 | 128 | 384 |
| 共享专家 | 1 | 1 |
| top-k | 4 | 4 |
| 专家中间维 | **3,072**（routed 与 shared 同） | 5,120 |
| 路由打分 | sigmoid + bias → Top-4 | sigmoid + bias → Top-4（式 9） |
| 门控归一化 | 选中专家内用原始 sigmoid 分数归一化 | `g = γ·s / Σs`（选中专家内，无 bias） |
| MoE 输出缩放 | **`routed_scaling_factor = 2.0`** | **报告未提及**，无法确认是否沿用 |
| Dense FFN 中间维 | **12,288**（= 2×6144） | **报告未给** |
| 激活 | SwiGLU-OAI：`g′·sigmoid(1.702g′)·(u′+1)`（`swiglu_alpha = 1.702`，`swiglu_limit = 7.0`） | SwiGLU |
| 归一化 | GemmaRMSNorm：`y = x/√(mean(x²)+ε)·(1+w)`，ε=1e-6，不减均值 | RMSNorm |
| 归一化粒度 | 层内沿最后 6144 维；主 Q/K 与 index Q/K 每 head 沿 128 维 | 每 head 沿 head 维 |
| 视觉塔 | ViT ×32，Conv3d 2×14×14，LN→MiniViT→RoPE，Projector 6144→6144，2×2 Patch Merger | ViT-H 骨干，≈631M，32 层，3D RoPE，28 像素倍数，2×14×14 时空 patch，2×2 merge |
| 词表 / LM Head | 6144 → **200,064** | **报告未给** |
| 总参数 | **≈428B（每 token 激活 23B）** | 2.7T |
| 上下文 | **1M**（`max_position_embeddings = 1048576`） | 1M |
| 优化器 | 参考图未标 | Muon（2D 矩阵）+ AdamW（其余） |
| 量化 | **MXFP8**（权重 + 动态激活，`weight_block_size = [1,32]`）+ MoE **NVFP4** | 路由专家 FP4；注意力投影与共享专家 FP8；索引 Q/K FP4 |

---

## 关键架构因果链

M4 的「全 128 头共享唯一选择集」不是随意简化，它是共享 KV MQA 的直接推论：

```
共享 KV MQA（128 头共用 1 个 KV 向量）
        ↓
所有 query 头看的是同一批 K/V → 选块只需一次，不能各选各的
        ↓
选择集从「4 组各选」收敛为「全局唯一 A_i」
        ↓
索引器只需 16 个头（每头代理 8 个 query 头）→ 索引计算量骤降
        ↓
索引器便宜到可以提前 2 层跑、可以独立部署到单独设备
        ↓
前瞻窗口打开 → MFlashKV 预取、索引器独立部署、Fast MegaEngine 全部成为可能
```

报告对索引器的训练方式：

> 在训练中，Index Branch 从主干**分离（detached）**，用一个 KL 损失优化，使每个索引头对齐**其对应的那组 H_q/H_I = 8 个 query 头**在选中 token 上的平均注意力分布。

**这条链是理解 M4 全部推理优化的总钥匙。** 反过来说：任何没有共享 KV MQA 的模型，都拿不到「单一选择集」这个前提，也就无法低成本地做前瞻索引——因为各头各选意味着索引器必须覆盖所有头的检索模式，计算量无法压缩到可以提前两层跑、可以独立部署的程度。详见 [推理侧优化总览](inference-optimizations.md) 的依赖关系链一节。

### 另一处 M4 独有的设计：rotary-free values

报告式 (1)：

```
c_j = [ c^R_j ; c^N_j ]        （256 维 = 64 旋转维 + 192 非旋转维）
k_j = [ R_j c^R_j ; c^N_j ]    （key 用完整 256 维，旋转部分施加 RoPE）
v_j = c^N_j ∈ R^192            （value 只用 192 个非旋转维）
```

报告解释了原因：如果 value 复用完整旋转后的 key，注意力输出会继承绝对位置信息；DeepSeek-V4 用 VO-RoPE 做逆旋转来抵消，但**该抵消只在精确算术下成立**——中间表示以 BF16/FP8 存储时，旋转对内的离群通道会造成不可逆的舍入误差，在自注意力位置（j = i）上尤其严重，尾部 token 的 value 梯度相对误差很大。M4 的做法是**直接把 value 限制在 192 个非旋转维**，完全不做逆旋转，同时保留完整 256 维 key，**不增加共享 KV 占用**。

---

## 另一条被存储粒度反向约束的链

块大小从 128 降到 16 也不是随意选择：

```
共享 KV MQA → 计算密度在 query 头维度上独立于块大小
        ↓
块大小从「计算效率约束」中解放出来
        ↓
可以纯粹为存储 / I/O 优化而选定 16
        ↓
16 token × 256 维 × 1 byte = 4,096 B = 4 KiB = 一个 SSD 页
        ↓
零读放大 → MFlashKV 成立
```

报告原文：

> 采用块大小 16 与 head 维 256 时，8-bit KV 缓存的每一块**恰好对齐单个 4 KiB SSD 页，消除了读放大**。

> 相比 token 级选择（B_k = 1），保留 16-token 块避免了严重的索引与 **I/O 碎片化**：它大幅缩小了长上下文 top-k 选择的候选池与索引位宽，同时确保了与 HBM 和**下沉 SSD 存储**的硬件传输粒度对齐的连续内存段。

---

## 图集清单

| 图 | 文件 | 内容 |
| --- | --- | --- |
| 图 1 | [fig1-mainline.svg](diagrams/fig1-mainline.svg) | 主干总览：Dense 与 MoE 的分层 |
| 图 2 | [fig2-layer-zoom.svg](diagrams/fig2-layer-zoom.svg) | 单层放大：MoE 与 Indexer 的确切位置 |
| 图 3 | [fig3-attention-block.svg](diagrams/fig3-attention-block.svg) | 注意力块内部：Index Branch 与 Main Branch 的分工 |
| 图 4 | [fig4-lookahead-timeline.svg](diagrams/fig4-lookahead-timeline.svg) | M4 前瞻索引器 m = 2 跨层时序 |
| 图 5 | [fig5-intra-layer.svg](diagrams/fig5-intra-layer.svg) | 层内 6 项优化的确切落点 |
| 图 6 | [fig6-inter-layer.svg](diagrams/fig6-inter-layer.svg) | 跨层优化全景：5 项机制 |
| 图 7 | [fig7-dependency-chain.svg](diagrams/fig7-dependency-chain.svg) | 总钥匙：优化之间的依赖关系链 |

图 5–7 用于 [推理侧优化总览](inference-optimizations.md)。

---

## 报告未披露项

M3.1-Flash 一列已由官方 `config.json` 与模型卡核实；仍缺失的是 M4 侧与个别实现细节。

- M4 的 Dense FFN 中间维、词表大小 / LM Head 维度。
- M3.1 的 MoE 输出缩放 `routed_scaling_factor = 2.0` 是否被 M4 沿用——M4 报告未提及该参数。
- M3.1 的索引键 4× 压缩：`config.json` 未暴露对应字段，该值来自架构图。
- M3.1 官方未发布技术报告，其推理侧优化（是否有索引器独立部署、投机 softmax 等）无权威来源可核对。

## M3.1-Flash 参数来源

`MiniMaxAI/MiniMax-M3.1-Flash` 的 `config.json`（`model_type = minimax_m3_vl`）与模型卡。本文档中 M3.1 一列凡标注具体数值者，均来自这两个文件而非架构图推断。
