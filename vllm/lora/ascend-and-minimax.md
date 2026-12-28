# Ascend 接入与 MiniMax-M3.1-Flash 的边界

本文承接 [LoRA 主链路](README.md)。当前适配范围和提交建议见[第 6 节](#m31-plan)。前五节保留早期基线，vLLM 固定为 `c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15`，Ascend 固定为 `7a7ed073c481d5e3a2fc2194c5b879efb2d373c0`。

## 1. Ascend 复用上游哪些部分

[`NPUModelRunner`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/worker/v2/model_runner.py) 继承上游 `GPUModelRunner`。类名中的 GPU 不意味着 LoRA manager 只能在 CUDA 上运行。

主链中的 EngineArgs、LoRAConfig、worker/model manager、PEFT adapter 解析、槽位缓存与请求映射均来自配套 vLLM；平台差异主要接在 Punica、层 wrapper 与设备算子。

```mermaid
flowchart TD
    A[上游 LoRAModelManager] --> B[get_punica_wrapper]
    B --> C[current_platform.get_punica_wrapper]
    C --> D[AscendPlatform 返回 PunicaWrapperNPU 路径]
    D --> E[PunicaWrapperNPU 初始化]
    E --> F[refresh_all_lora_classes 注册 Ascend wrapper]
    F --> G[manager 创建目标层包装与槽位]
    G --> H[请求映射更新]
    H --> I[NPU LoRA custom op / Triton / torch 路径]
```

## 2. Punica 如何切换成 NPU

上游 [`punica_selector.py`](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/lora/punica_wrapper/punica_selector.py) 读取 `current_platform.get_punica_wrapper()`，再动态解析类并实例化。

[`AscendPlatform.get_punica_wrapper()`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/platform.py) 返回：

```text
vllm_ascend.lora.punica_npu.PunicaWrapperNPU
```

[`PunicaWrapperNPU.__init__()`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/lora/punica_npu.py) 初始化的关键内容：

- 父类 token/prompt 映射与 prefill 元数据缓冲区。
- `refresh_all_lora_classes()`，在 manager 开始包装层之前准备 Ascend wrapper 注册顺序。
- shrink buffer cache、Triton workspace cache、全局 custom-op wrapper ID。
- 根据硬件能力及 rank，选择 Ascend custom ops 或上游 torch LoRA ops；不支持相关 custom ops，或 `max_lora_rank >= 128` 时进入 torch ops 导入分支。
- A2/A3 且 `max_loras == 1`、非 fully-sharded 时启用 `_single_lora_slot`；创建 BF16/FP16 等已解析 dtype 的 token mask。这里不是所有硬件都启用的统一快路径。

metadata 更新将逻辑 token adapter ID 转换为槽位相关信息，并更新单槽位 mask。`no_lora` 由本轮 mapping 中是否存在正 adapter ID 决定，不能把“manager 缓存不为空”当作本轮带 LoRA。

## 3. Ascend 层 wrapper 如何注册

[`vllm_ascend/lora/utils.py`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/lora/utils.py) 的 `refresh_all_lora_classes()` 在上游 `_all_lora_classes` 前插入：

- Ascend RowParallel / ColumnParallel wrapper。
- Ascend MergedColumn / MergedQKV wrapper。
- Ascend FusedMoE / FusedMoE3D wrapper。

上游 `from_layer()` 按顺序选择第一个 `can_replace_layer()` 成功的类。因此注册顺序、精确类型检查、packed 成员数量和配置检查共同决定实际选到哪个 wrapper。

已有 Ascend wrapper 维护 packed A/B 或转置后的 B，适配 NPU 的单 adapter 快路径和 expand 数据布局。部分 wrapper 会保留原层自定义 forward；不能假设替换后每条路径都保留原有通信语义。

## 4. NPU 计算如何分派

`PunicaWrapperNPU.add_lora_linear()` 在 `no_lora` 时直接返回；否则调用 [`lora_ops.py`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/lora/lora_ops.py) 的 `lora_linear` custom op。

该 op 检查：

1. 是否处于单 adapter slot 快路径。
2. 是否是单 slice，或者提供了 packed A/B。
3. 是否满足 Triton 快路径条件。

不满足单槽位/packed 条件时使用 `_lora_linear_kernel()`，通过 shrink/expand 执行；满足条件时先尝试 Triton，再回退到 `_lora_linear_matmul()`。所以“没有 packed A/B”不等于一定无法计算，但可能走不同路径；性能和图兼容性需按实际分支验证。

本次文档未执行 NPU 测试，不能据此给出硬件性能结论。

## 5. MiniMax：模型支持声明与层支持必须分别看

### 配套 vLLM 主仓

[`vllm/models/minimax_m3/nvidia/model.py`](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/models/minimax_m3/nvidia/model.py) 中：

- `MiniMaxM3SparseForCausalLM` 没有声明 `SupportsLoRA` / `supports_lora=True`。
- `MiniMaxM3SparseForConditionalGeneration` 也没有该声明。
- 虽然有 `packed_modules_mapping`，但它不等于完整 LoRA 支持。
- 稀疏注意力使用自定义 `MinimaxM3QKVParallelLinearWithIndexer`，不能凭通用 QKV wrapper 推断兼容。

因此该固定提交不能直接认定为上游已经支持 MiniMax-M3.1-Flash 的 LoRA；使能时的模型能力检查就是一处门槛。

### 配套 Ascend 实现

Ascend 的 [`minimax_m3.py`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/models/minimax_m3/minimax_m3.py) 与 [`minimax_m3_vl.py`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/models/minimax_m3/minimax_m3_vl.py) 已有 `SupportsLoRA` 声明，但这只能说明模型级接入，不保证特殊投影已适配。

[`msa_m3.py`](https://github.com/vllm-project/vllm-ascend/blob/7a7ed073c481d5e3a2fc2194c5b879efb2d373c0/vllm_ascend/models/minimax_m3/msa_m3.py) 中的 `AscendMiniMaxM3QKVParallelLinearWithIndexer` 在 BF16 无量化路径仍使用五段输出：

```text
[Q, K, V, index_Q, index_K]
```

已有 Ascend MergedQKV wrapper 精确匹配普通 `AscendQKVParallelLinear`，不能直接覆盖这个自定义类。上游普通 MergedQKV wrapper 的 slice 数与 Q/K/V 三段语义也不能直接套到五段输出上。

这解释了为什么当前 BF16 适配重点是：

- 增加自定义五段层的精确 wrapper 匹配。
- 只对 Q/K/V 施加 adapter，保持后两段 indexer 输出布局。
- 正确处理 Q head 分片与 KV head 复制。
- 增量在 QK Norm / RoPE 前生效。
- 核查 O 投影与 SP/MMRS 自定义通信是否兼容。
- 用真实 manager 验证 adapter 名称映射、权重加载与请求路由，再做 NPU 数值测试。

这些是从固定提交得出的适配要求，不是已经通过端到端验收的功能声明。

<a id="m31-plan"></a>

## 6. MiniMax-M3.1-Flash BF16 开发规划（2026-12-28）

优先推进 [Ascend #23153](https://github.com/vllm-project/vllm-ascend/pull/23153) 的模型适配。只在 `m31-lora` 开发，保留通用 manager 和通信实现。已关闭的 [#24135](https://github.com/vllm-project/vllm-ascend/pull/24135) 用于追溯历史问题。目标是 BF16 语言模型推理，先验证 eager，再单列并行与混批能力。本文记录开发决策，未宣称新版 NPU 验收通过。

### 配套与公共能力

以 [Ascend 516655d68](https://github.com/vllm-project/vllm-ascend/commit/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f) 的 [main 配套](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/.github/vllm-main-verified.commit) 和 [release 配套](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/.github/vllm-release-tag.commit) 为准，分别为 vLLM `a2bf3a188a`、`v0.36.0`（`770a0d5eab`）。[公共问题清单 #23427](https://github.com/vllm-project/vllm-ascend/issues/23427) 描述的是更早的基线。

| 历史问题 | 当前代码和开发决策 |
| --- | --- |
| 空闲 DP 的 dummy forward 覆盖真实权重 | 两套配套都包含 [vLLM #66486](https://github.com/vllm-project/vllm/pull/66486)。[Ascend 空闲调用](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/worker/worker.py#L1465-L1481) 已传入零个活跃 adapter。复测连续空闲后的输出和槽位。 |
| 跨 DP 槽位和驻留 | 两套配套都包含 [vLLM #73030](https://github.com/vllm-project/vllm/pull/73030)。[静态管理器](https://github.com/vllm-project/vllm/blob/a2bf3a188a584643c9e5ef558afa33badbae3959/vllm/lora/dp_manager.py#L16-L126) 要求内部均衡、关闭动态更新、CPU 与设备槽位数相同。采用固定 ID 和路径，不恢复每步 CPU 同步。 |
| 远端 token 与专家行对应 | [AllToAll 交换槽位](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/lora/fused_moe.py#L137-L161) 需单测空闲接收方。[AllGather 的 DP>1 检查](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/lora/fused_moe.py#L203-L216) 仍要求聚合的逐 token 槽位和协调信息。跟踪 [#28007](https://github.com/vllm-project/vllm-ascend/pull/28007) 与 [#27588](https://github.com/vllm-project/vllm-ascend/pull/27588)，区分 FULL 与 FlashComm1。 |
| MLA 引用、投影选择、非连续输入和窄输出 | [#24520](https://github.com/vllm-project/vllm-ascend/pull/24520)、[#25051](https://github.com/vllm-project/vllm-ascend/pull/25051)、[#26184](https://github.com/vllm-project/vllm-ascend/pull/26184) 已合入。复用现有逻辑，分别验证 A3 单槽 packed 和 A3/A5 Triton 路径。 |
| 批大小导致数值差异 | [vLLM #70791](https://github.com/vllm-project/vllm/pull/70791) 改动上游 MoE Triton kernel。Ascend 的 LoRA kernel 和 MiniMax GBSA 需要分别定位。先测未启用 LoRA 的 base，再测零增量和非零 A/B。逐请求 GBSA 仅用于定位，进入生产前要有同环境的吞吐与时延对比。 |
| 包装后重载基座 | [vLLM #74234](https://github.com/vllm-project/vllm/pull/74234) 已进入配套 main，[重载生命周期](https://github.com/vllm-project/vllm/blob/a2bf3a188a584643c9e5ef558afa33badbae3959/vllm/model_executor/model_loader/reload/lifecycle.py#L33-L81) 负责临时解包和恢复。[`v0.36.0`](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/model_executor/model_loader/reload/lifecycle.py#L26-L45) 缺少这部分。固定基座优先，重载单列验证。若 release 仍需兼容，在对应代码标注上游提交和移除条件。 |

### 上游与 Ascend 分工

[vLLM #63323](https://github.com/vllm-project/vllm/pull/63323) 仍是开放草稿。其 [wrapper](https://github.com/vllm-project/vllm/blob/4917985161655ab0ca549f8b6e07ead88338d078/vllm/lora/layers/custom_layer.py#L93-L136) 和 NVIDIA 模型入口实现了五段映射、dense 三段边界和 VL 语言模型接入。优先协助原 PR 同步主线、复用新版重载生命周期，补 M3.1 全稀疏布局与 M3 混合布局的测试。可以参考已合入的 [Step5](https://github.com/vllm-project/vllm/pull/62498) 和 [Muse Spark](https://github.com/vllm-project/vllm/pull/70094) 实现。原 PR 无法继续维护时再考虑接续提交，保留作者归属和关联记录。

Ascend 使用[独立投影类](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/models/minimax_m3/msa_m3.py#L1740-L1794)。BF16 的 Q/K/V 和 Index Q/K 融合在一层内。普通 TP 下 Index Q 跟随 KV，启用 [Indexer CP](https://github.com/vllm-project/vllm-ascend/pull/24194) 后每个 rank 读取全部 Index Q。LoRA B 必须与[基座实际加载规则](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/models/minimax_m3/msa_m3.py#L1879-L1888)一致，Index K 始终复制。优先通过[已有注册入口](https://github.com/vllm-project/vllm-ascend/blob/516655d68d0fc30b5c9d2fa8c4b39fc19b3c685f/vllm_ascend/lora/utils.py#L352-L369) 在模型侧注册。即使 #63323 合入，也要在两套配套中验证具体类型、分片和执行路径后才能删除本地实现。

### 建议执行顺序

1. **P0，恢复模型级回归。** 先验证 TP2 非零 rank 在 Indexer CP 开关下的 Index Q/K 权重值和增量，再覆盖 TP1、TP4。保留原有错误输入断言，更新旧测试构造的配置以匹配当前接口。确认文字和 VL 入口均命中语言模型，确认未启用 LoRA 的路径不变。
2. **P1，验证两个配套。** M3.1-Flash BF16 先用代表性减层权重逐项验证 Q/K/V/O、Indexer、实际存在的 MLP、共享与路由专家，再补 TP2 EP2。M3 用于 dense 与 sparse 共存的回归。用非零低秩权重和零增量对照，验证实际 wrapper、每个 rank 的切片、adapter 切换和输出。独立 BF16 数值参考与同版本、同精度的独立 merged 模型分开记录，逐 token 差异单列。
3. **P2，验证服务。** 先 DP1 做动态加载、卸载、同 ID 更新。再用 AsyncLLM 或 vllm serve 做 TP2 DP2 EP4，静态 A/B 分配不同 ID，预留至少两个槽位。固定同一 prompt 和贪心参数，逐条对比 base/A/B 单发与混批的 token ID，覆盖单边空闲、远端专家和 padding。先验证 eager AllToAll，FULL AllGather 单独报告。单请求结果不能替代混批证据。
4. **P3，按首个分歧定位。** 对照 [MindSpeed-Agent 的 LoRA 验证流程](https://gitcode.com/qq_45570708/MindSpeed-Agent_9400/tree/e0068954ca6acdb40f6a7c734f7059281eca6c1c/skills/model-optimization/validation/vllm-lora-adaptation)，先检查采集器的 adapter 身份、专家证据及清单去重。正式状态、产品数值和服务一致性分开汇报。对仍然复现的公共问题，优先向已有 PR 提供最小复现。

## 修订记录

| 日期 | 修订内容 |
| --- | --- |
| 2026-12-28 | 保留早期调用链基线，补充双版本公共修复盘点、Indexer CP 分片规则、上游协作路线和 BF16 验证计划。 |
