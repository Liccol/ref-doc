# Weight Transfer E2E 重构设计

**每轮更新后，推理服务都应使用本轮指定的权重。** 独立服务从文件加载权重，提供对照结果。在线服务接收权重后，用相同输入推理并比对输出。更新 Draft 时，还要确认主模型保持不变。

测试入口声明组合和轮次，模型适配器提供权重布局与取值规则。公共流程生成权重并校验结果，IPC 和 HCCL 各自管理通信和显存。

[设计 RFC #27539](https://github.com/vllm-project/vllm-ascend/issues/27539) · [测试入口](https://github.com/Liccol/vllm-ascend/tree/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer) · [公共代码](https://github.com/Liccol/vllm-ascend/tree/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer)　以第五阶段草稿为准，各阶段 PR 见[实施顺序](#实施顺序)。

## 主流程

Target 的 IPC 和 HCCL 入口共用 [`pytest_model_cases()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/case.py#L704-L729) 展开组合。收集时只生成参数，执行测试时才调用 [`make_weight_source()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1144-L1152) 创建权重源。两个后端分别声明用例。全套共 **23 个 Target、12 个 Draft**，含跳过项。

### IPC

[Qwen3.8 IPC 入口](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L36-L48) 调用 [`run_npu_ipc_weight_transfer_transaction()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L108-L176)。训练端与 TP2 推理服务共用两张卡，连续两次发送 A，检查每轮休眠、唤醒和重载后的推理结果。

```python
pytest_model_cases(
    backend="npu_ipc",
    model_cases=(QWEN38_CASE,),
    packed_modes=(False,),
    reload_modes=("layerwise",),
    update_sequence=(0, 0),
)
```

![Qwen3.8 IPC 从收集用例到逐轮校验，左侧为主流程和方法，右侧为模型差异](assets/e2e/qwen38-call-flow.png)

[高清图](assets/e2e/qwen38-call-flow.png) · [矢量图](assets/e2e/qwen38-call-flow.svg) · [draw.io 源文件](assets/e2e/qwen38-call-flow.drawio)

### HCCL

[Qwen3.5 BF16 HCCL 入口](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py#L26-L45) 调用 [`run_hccl_weight_transfer_transaction()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/hccl.py#L47-L99)。训练端与 TP1 推理服务各用一张卡。在线服务启动后，调用 [`create_hccl_trainer()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/hccl.py#L102-L118) 建组，三轮更新复用同一个训练端。

```python
pytest_model_cases(
    backend="hccl",
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("direct",),
    update_sequence=(0, 1, 0),
)
```

每轮由[公共循环](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L343-L369)暂停推理，HCCL 发送成功后恢复调度。第二轮推理必须匹配 B 的冷加载结果，第三轮必须再次匹配 A。

![Qwen3.5 HCCL 从创建权重源、冷加载对照、建组到 A、B、A 三轮推理校验](assets/e2e/qwen35-hccl-flow.png)

[高清图](assets/e2e/qwen35-hccl-flow.png) · [矢量图](assets/e2e/qwen35-hccl-flow.svg) · [draw.io 源文件](assets/e2e/qwen35-hccl-flow.drawio)

## 模型差异

[有序权重清单](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L317-L387) 列出每个张量的名称、类型和形状。[写入 checkpoint](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L413-L438) 和 [在线发送](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L288-L299) 都按同一规则生成。在相同布局和设备上，参数名与种子决定随机权重的值，固定 Buffer 不随种子变化。

| IPC 图中步骤 | 公共处理 | 模型适配 |
| --- | --- | --- |
| 02 加载配置 | 读取配置，应用 `hf_overrides` 缩小模型 | Qwen3.5 / 3.8 取 `text_config`。Step5 另取模型实现文件 |
| 03 获取布局 | 默认在 meta 设备构造模型，读取参数和 Buffer | [GLM-5.3 Flash](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L266-L284) 缺少自动映射，通过 `meta_model_builder` 构造。Kimi K3 / K3.1 用 `checkpoint_shape_builder` 直接计算形状 |
| 03 直接读取布局 | 权重源也可直接提供有序 `ParamMeta` | [DeepSeek V4.1](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L941-L1080) 读取分片头并计算 Engram 形状。[Step5](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1091-L1129) 在独立进程读取模型布局 |
| 04 名称与固定值 | 按需添加前缀、展开专家、映射名称，再补充特殊参数 | [MiniMax](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L213-L265) 自定义专家拆分与改名。DeepSeek V4 Vision 补充视觉参数。[Qwen3.8](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L450-L479) 计算 PLE 哈希常量 |
| 05 生成与写盘 | [`_make_tensor()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L224-L269) 优先使用固定 Buffer 和常量，其余张量按种子采样。写盘时复制配置和分词器文件 | Step5 在 CPU 采样，在线传输时才搬到 NPU。[MXFP8](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L514-L602) 把指定的 BF16 投影权重转换为量化权重和缩放因子，写盘与发送使用同一转换 |
| 06–08 推理与校验 | 使用相同输入，对比生成文本和每个 token 的对数概率 | DeepSeek V4 Vision、Step5 增加图片请求。MXFP8 的占位权重缺少有效缩放因子，首轮更新后才推理。其 HCCL 用例还检查图复用及投影权重、缩放因子的地址 |

## 更新与校验

### Target 主模型

Qwen3.5 BF16 的 unpacked 覆盖 `layerwise` 和 `direct`，packed 只声明 `layerwise`。GLM、MiniMax、DeepSeek V4 Vision 的 IPC 用例显式传入 `auto`，由运行时选择重载方式。公共入口保留模型的 `skip_reason` 和 packed 跳过规则。

[`run_target_weight_transfer()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L277-L369) 在同一在线服务中执行全部轮次。`update_sequence` 的每个数字是相对初始种子的偏移量，0 对应 A，1 对应 B。重载方式决定怎样加载权重，更新序列决定每轮发哪份权重。

| 序列 | 典型用例 | 能发现的问题 |
| --- | --- | --- |
| `(0, 0)`　A → A | 普通 IPC、HCCL layerwise | 重复加载后结果异常。两轮权重相同，无法证明第二轮写入了新值 |
| `(0, 1)`　A → B | Kimi K3 / K3.1、DeepSeek V4 BF16 IPC | 第二轮仍在使用 A |
| `(0, 1, 0)`　A → B → A | Qwen3.5 BF16 / MXFP8 HCCL direct | 切到 B 后无法恢复 A |

[冷加载参考](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L145-L204) 按种子和测量条件复用。需要 B 时，先确认 A、B 的参考结果不同。恢复 A 时复用第一份参考。普通用例还要确认占位权重 dummy 的输出与首轮参考不同。任一轮不匹配，立即停止并清理资源。

| 后端 | 每轮暂停推理后的执行顺序 | 原因 |
| --- | --- | --- |
| [IPC](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L179-L207) | 二级休眠 → 唤醒权重 → 双端同步 → 发送 → 两端释放临时显存并同步 → 唤醒 KV Cache | 训练和推理共用设备，恢复 KV Cache 前要确保两端都已释放显存 |
| [HCCL](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/hccl.py#L47-L100) | 发送成功 → 恢复调度 | 训练端使用独立设备，无需通过休眠让出显存 |

### Draft 推测模型

[`pytest_draft_model_cases()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/case.py#L732-L759) 为 IPC 展开模型，为 HCCL 额外展开打包方式。[`run_draft_weight_transfer()`](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/draft.py#L121-L260) 固定主模型 T0，只更新 Draft。二级休眠会丢弃两个模型的权重，因此这里保留主模型常驻。

1. 独立服务加载 T0 + D1，保存参考结果。在线服务加载 T0 + D0，记录初始状态。确认每个 rank 的 D0、D1 权重摘要和提议 token 均可区分。
2. 在同一在线服务执行 D0 → D1 → D0。每轮逐个 rank 检查 T0 权重摘要不变，Draft 权重摘要、提议 token 和推理输出与相应参考一致。
3. 在同一在线进程内检查参数地址稳定、计算图实际重放。DFlash 还要核对派生投影张量的内容和地址。

## 新增模型如何接入

**复用默认权重源和已有 Target 入口时，只需改两处。** 在 [case.py](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/case.py#L38-L83) 声明模型，再把该用例加入 [IPC](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L18-L48) 或 [HCCL](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py#L15-L45) 对应的参数组。若两条链路都要覆盖，分别登记。公共流程不按模型名增加分支。

![接入 Target 模型的改动路径，依次判断是否需要布局适配、专用权重源和新测试文件](assets/e2e/model-onboarding.png)

[高清图](assets/e2e/model-onboarding.png) · [矢量图](assets/e2e/model-onboarding.svg) · [draw.io 源文件](assets/e2e/model-onboarding.drawio)

- **模型适配**　布局转换放在 [checkpoint_adapters.py](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py)，特殊取值或写盘放在 [weight_source.py](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L301-L479)。通过 `case.py` 的对应字段接入。
- **新增文件**　按 [CI 登记规则](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/AGENTS.md#L16-L22) 补充 [estimated_times.yaml](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/.github/workflows/configs/estimated_times.yaml#L165-L177)。A5 专用文件还要配置 [runner_mapping](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/.github/workflows/configs/test_config.yaml#L149-L164)。
- **Draft 模型**　在 [case.py](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/common/rlhf/weight_transfer/case.py#L576-L637) 用 `DraftWeightUpdateCase` 绑定主模型、草稿模型和推测方法，再加入 [IPC Draft](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/draft/test_qwen_ipc.py#L16-L24) 或 [HCCL Draft](https://github.com/Liccol/vllm-ascend/blob/194ff525cdf1caaaf4e8bbba2883faf95f354546/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/draft/test_qwen_hccl.py#L16-L25) 的 `pytest_draft_model_cases()`。沿用 D0 → D1 → D0 校验。

## 实施顺序

| 阶段 | 交付内容 | 对应 PR |
| --- | --- | --- |
| 一 | 集中 GLM 配置，复用 vLLM `ParamMeta` | [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 已合入 |
| 二 | 统一 Target 和 Draft 参数化入口，显式声明有效组合 | [#27814](https://github.com/vllm-project/vllm-ascend/pull/27814) 草稿 |
| 三 | 共用权重遍历、采样和 checkpoint 准备 | [#27263](https://github.com/vllm-project/vllm-ascend/pull/27263) 草稿 |
| 五 | 统一 Target 更新序列和逐轮校验 | [#28621](https://github.com/vllm-project/vllm-ascend/pull/28621) 草稿 · [独立差异](https://github.com/Liccol/vllm-ascend/pull/3/files) |
| 四 | 复用只读文件和同轮观测，减少重复写盘、服务启动和状态读取 | 待验证 |

先固定每轮预期结果，再优化准备耗时。优先复用 Draft 两份 checkpoint 中相同的 T0 文件。默认保留独立冷加载和 dummy 首次同步。单服务方案须先验证能检出错发、漏写，且端到端耗时稳定下降。

## 修订记录

2026-12-26 · 整合重构方案，补充 IPC、HCCL 双链路示例和新增模型接入流程图。
