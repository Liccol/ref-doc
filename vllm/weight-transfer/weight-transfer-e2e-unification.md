# Weight Transfer E2E 重构设计

**每轮更新后，推理服务都应使用本轮指定的权重。** 独立服务从 checkpoint 加载权重，提供参考结果。在线服务接收权重后，用相同输入推理并比对输出。只更新 Draft 时，还要确认主模型保持不变。

## 代码分工

测试入口声明用例组合和更新轮次，公共流程负责生成权重和校验结果。新增模型通过配置或适配函数接入，公共流程不按模型名增加分支。

| 目录 | 职责 |
| --- | --- |
| `tests/e2e/pull_request/two_card/rlhf/weight_transfer/` | 按 `ipc`、`hccl` 和 `target`、`draft` 组织测试文件 |
| `tests/e2e/common/rlhf/weight_transfer/` | 存放模型配置、权重源、传输执行器和校验方法 |

## 主流程 · Qwen3.5 BF16

以下示例采用第五阶段的 `QWEN35_CASE`，统一选取 **unpacked + direct** 组合。A、B 代表用不同种子生成的两份权重。两条链路使用相同的权重生成和校验规则，设备分配与更新序列不同。

| 后端 | 两张卡如何分配 | 更新序列 | 验证目标 |
| --- | --- | --- | --- |
| IPC | 训练端与 TP2 推理服务共用 | A → A | 每次唤醒并重载后，推理结果都匹配 A 的冷加载结果 |
| HCCL | 训练端与 TP1 推理服务各用一张 | A → B → A | 第二轮切换到 B，第三轮恢复 A |

收集时，`case.py` 中的 `pytest_model_cases()` 展开参数，保留模型标记、`skip_reason` 和打包用例的跳过规则。执行时，后端才调用 `make_weight_source()` 创建权重源。

### IPC

`ipc/target/test_qwen_ipc.py` 调用 `npu_ipc.py` 中的 `run_npu_ipc_weight_transfer_transaction()`。下面的参数组会生成两个用例，图中只跟踪 `direct`。

```python
pytest_model_cases(
    backend="npu_ipc",
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("layerwise", "direct"),
    update_sequence=(0, 0),
)
```

每轮先暂停推理并执行二级休眠。唤醒权重后，两个训练进程同步并发送权重。双方释放临时显存并再次同步后，才唤醒 KV Cache 并推理。

![Qwen3.5 BF16 的 IPC direct 用例从权重生成到两次加载 A 的完整流程](assets/e2e/qwen35-ipc-flow.png)

### HCCL

`hccl/target/test_qwen_hccl.py` 调用 `hccl.py` 中的 `run_hccl_weight_transfer_transaction()`。在线服务启动后，`create_hccl_trainer()` 建立通信组，三轮更新共用同一个训练端。

```python
pytest_model_cases(
    backend="hccl",
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("direct",),
    update_sequence=(0, 1, 0),
)
```

训练端独占一张卡，无需让推理服务休眠。每轮暂停推理，`send_weights()` 成功后恢复调度，随即检查本轮结果。

![Qwen3.5 BF16 的 HCCL direct 用例从权重生成、冷加载对照、建组到 A、B、A 三轮推理校验](assets/e2e/qwen35-hccl-flow.png)

## 模型差异

`weight_source.py` 用有序的 `ParamMeta` 清单描述张量的名称、类型和形状。`write_checkpoint()` 写入文件，`iter_full()` 为传输引擎提供张量，两者共用生成规则。在相同布局和采样设备上，参数名与种子决定随机权重的值，固定 Buffer 不随种子变化。

| IPC 图中步骤 | 公共处理 | 模型适配 |
| --- | --- | --- |
| 02 加载配置 | 读取配置，应用 `hf_overrides` 缩小模型 | Qwen3.5 取 `text_config`，保留 4 层。Step5 另取模型实现文件 |
| 03 获取布局 | 默认在 meta 设备构造模型，读取参数和 Buffer | GLM-5.3 Flash 缺少自动映射，用 `meta_model_builder` 构造模型。Kimi K3 / K3.1 用 `checkpoint_shape_builder` 直接计算形状 |
| 03 直接读取布局 | 权重源也可直接提供有序 `ParamMeta` | DeepSeek V4.1 读取分片头并计算 Engram 形状。Step5 在独立进程读取模型布局 |
| 04 名称与固定值 | 按需添加前缀、展开专家、映射名称，再补充特殊参数 | MiniMax 自定义专家拆分与改名。DeepSeek V4 Vision 补充视觉参数。Qwen3.8 计算 PLE 哈希常量 |
| 05 生成与写盘 | `_make_tensor()` 优先使用固定 Buffer 和常量，其余张量按种子采样。写盘时复制配置和分词器文件 | Step5 在 CPU 采样，在线传输时才搬到 NPU。MXFP8 把指定的 BF16 投影权重转换为量化权重和缩放因子，写盘与发送使用同一转换 |
| 06–08 推理与校验 | 使用相同输入，对比生成文本和每个 token 的对数概率 | DeepSeek V4 Vision、Step5 增加图片请求。MXFP8 的占位权重缺少有效缩放因子，首轮更新后才推理。MXFP8 的 HCCL 用例还检查图复用及投影权重、缩放因子的地址是否稳定 |

## 更新与校验

### Target 主模型

**重载模式决定怎样加载，更新序列决定每轮发送哪份权重。** Qwen3.5 BF16 的两个后端都声明了 unpacked 的 `layerwise`、`direct` 组合，packed 只声明 `layerwise`。GLM、MiniMax、DeepSeek V4 Vision 的 IPC 用例传入 `auto`，由运行时选择重载方式。

`reference_check.py` 中的 `run_target_weight_transfer()` 在同一在线服务中执行全部轮次。`update_sequence` 表示相对初始种子的偏移量，0 对应 A，1 对应 B。

| 序列 | 典型用例 | 能发现的问题 |
| --- | --- | --- |
| `(0, 0)`　A → A | 普通 IPC、HCCL layerwise | 重复加载后结果异常。两轮权重相同，无法证明第二轮写入了新值 |
| `(0, 1)`　A → B | Kimi K3 / K3.1、DeepSeek V4 BF16 IPC | 第二轮仍在使用 A |
| `(0, 1, 0)`　A → B → A | Qwen3.5 BF16 / MXFP8 HCCL direct | 切到 B 后无法恢复 A |

1. `reference_signature()` 为每份不同的权重获取冷加载参考。模型、量化配置、种子、显存预算、并行度、设备及服务环境一致时可复用结果。
2. 用到 B 时，先确认 A、B 的参考结果可区分。普通用例还要确认占位权重 dummy 的输出与首轮参考不同。MXFP8 等首轮更新后再推理。
3. 每轮调用 `generation_signature()`，将文本和逐 token 对数概率与本轮参考比较。恢复 A 时复用原参考，任一轮不匹配就停止并清理资源。

### Draft 推测模型

`case.py` 中的 `pytest_draft_model_cases()` 为 IPC 展开模型，为 HCCL 额外展开打包方式。`draft.py` 中的 `run_draft_weight_transfer()` 固定主模型 T0，只更新 Draft。二级休眠会丢弃两个模型的权重，因此这里保持主模型常驻。

1. 独立服务加载 T0 + D1，保存参考结果。在线服务加载 T0 + D0，记录初始状态。确认每个 rank 的 D0、D1 权重摘要和提议 token 均可区分。
2. 在同一在线服务执行 D0 → D1 → D0。每轮逐个 rank 检查 T0 权重摘要不变，Draft 权重摘要、提议 token 和推理输出与相应参考一致。
3. 在同一在线进程内检查参数地址稳定、计算图实际重放。DFlash 还要核对派生投影张量的内容和地址。

## 新增模型如何接入

**使用默认权重源、复用一个已有 Target 入口时，只需改两处。** 在 `case.py` 声明 `WeightUpdateModelCase`，再将模型加入对应测试文件的 `pytest_model_cases()` 参数组。需要覆盖两个后端时，在两个入口分别声明。

![接入 Target 模型的改动路径，依次判断是否需要布局适配、专用权重源和新测试文件](assets/e2e/model-onboarding.png)

| 接入条件 | 修改位置和内容 |
| --- | --- |
| 需要适配模型布局 | 在 `checkpoint_adapters.py` 实现转换函数，通过 `case.py` 的模型构造、形状、改名或专家拆分字段指定 |
| 需要特殊取值或写盘 | 在 `weight_source.py` 复用或实现权重源，通过 `weight_source_factory` 选用。仅固定 Buffer 不同时，继承 `FixedRandomWeightSource` 并覆盖 `_fixed_buffer_values()` |
| 新增 Draft 模型 | 在 `case.py` 用 `DraftWeightUpdateCase` 绑定主模型、草稿模型和推测方法，再加入 `ipc/draft/` 或 `hccl/draft/` 的 `pytest_draft_model_cases()` 参数组 |
| 新建测试文件 | 在 `.github/workflows/configs/estimated_times.yaml` 填写文件路径和预计秒数。A5 专用文件还要在同目录的 `test_config.yaml` 设置 `runner_mapping`，注明设备要求和原因 |

## 实施顺序

第五阶段设计共声明 23 个 Target 和 12 个 Draft 用例，包含跳过项。

| 阶段 | 设计内容 | 状态 |
| --- | --- | --- |
| 一 | 集中 GLM 配置，复用 vLLM `ParamMeta` | 已合入 |
| 二 | 统一 Target 和 Draft 测试入口，显式声明有效组合 | 草稿 |
| 三 | 共用权重遍历、采样和 checkpoint 准备 | 草稿 |
| 五 | 统一 Target 更新序列和逐轮校验 | 草稿 |
| 四 | 复用只读文件和同轮观测，减少重复写盘、服务启动和状态读取 | 待验证 |

先固定每轮预期结果，再优化准备耗时。优先复用 Draft 两份 checkpoint 中相同的 T0 文件。默认保留独立冷加载和 dummy 首次同步。单服务方案须先验证能检出错发、漏写，且端到端耗时稳定下降。

## 修订记录

2026-12-26 · 统一使用 Qwen3.5 BF16 对照 IPC 和 HCCL，补齐模型接入流程，将代码位置和配置要求写入正文。
