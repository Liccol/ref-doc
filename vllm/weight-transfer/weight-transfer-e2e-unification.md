## 1 背景

1. 开箱模型权重更新用例上仓后，模型特异性代码野蛮生长，代码结构零散
2. 当前无清晰的用例上仓代码主干路线，新增模型随意开发各种模型私有方法，进一步扩大代码的混乱程度
3. 需要一个良好的用例分层设计，公共代码负责生成权重、执行传输和推理校验。只在特定范围内进行模型特殊适配

重构对应 [RFC #27539](https://github.com/vllm-project/vllm-ascend/issues/27539)，只涉及 Weight Transfer E2E 测试。生产接口、支持的传输组合和 CI 跳过策略保持不变。

## 2 主线现状

在RL中，训练端定期把新权重同步给推理端，用于生成后续训练样本。当前 vllm-ascend 中主要维护两套传输方式：IPC/HCCL，均在二卡E2E目录下维护。两套方式对应训推共卡和训推分离的场景。

| 场景                 | 二卡使用情况                  | 备注                                                                 |
|--------------------|--------------------------|--------------------------------------------------------------------|
| **训推共卡 · IPC** | TP2 运行推理服务，每张卡上还有一个训练进程  | 同卡的两个进程可以通过 IPC handler 访问同一份设备内存。更新时配合sleep level 2释放权重，加载权重后恢复推理 |
| **训推分离 · HCCL**    | 一张卡运行训练端，另一张卡运行 TP1 推理服务 | 推理卡上没有本地训练进程。训练端通过 HCCL 把张量广播到推理卡，无需推理端为训练释放显存                     |

**如何判断更新成功？** 用相同输入推理，在线更新后的生成文本和逐 token 对数概率应与独立服务从文件加载同一套权重（冷加载）的结果一致。

为控制 CI 成本，多数模型先用 IPC unpacked 验证权重适配，仅以Qwen3.5系列作为代表性模型系列，来验证 IPC/HCCL、packed/unpacked 和 layerwise/direct 的配置组合。

### 2.1 IPC和HCCL测试路径差异，以Qwen3.5系列为例

以主线的 **Qwen3.5 BF16、unpacked、direct reload** 为例。沿图中任一列从上往下读，就是一个完整的测试用例。（A、B 表示用不同种子生成的两套权重，权重参数值本身存在差异，用于模拟权重在训练测已更新）

![Qwen3.5 的八步调用流程。IPC 共卡执行 A → A，HCCL 分卡执行 A → B → A。灰色行是两条路径复用的逻辑](assets/e2e/qwen35-current-flow.png)

#### 01 收集用例
测试公共方法：`tests/e2e/common/rlhf/weight_transfer/`。测试入口：`tests/e2e/pull_request/two_card/rlhf/weight_transfer/`，下设ipc/和hccl/两套目录，目录内各自有target/（主模型）和draft/（草稿模型）目录。
用例执行时，通过`tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py`以及`tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py`触发测试入口，收集到`pytest_qwen_reload_cases`组合出来的用例清单
两个入口的 `@pytest.mark.parametrize`会调用`case.py`中的 `pytest_qwen_reload_cases(backend)`。
`pytest_qwen_reload_cases(backend)`通过 `pytest_model_cases()` 选出模型和打包方式，再补上重载模式。
本例将收集到 `(QWEN35_CASE, False, "direct")`。

#### 02 调用执行器

test文件中显示调用不同的执行器，这部分在用例编写时显式指定：

| 入口文件 | 测试函数 | 执行器 |
| --- | --- | --- |
| `ipc/target/test_qwen_ipc.py` | `test_npu_ipc_weight_transfer_transaction()` | `npu_ipc.py` 的 `run_npu_ipc_weight_transfer_transaction()` |
| `hccl/target/test_qwen_hccl.py` | `test_hccl_weight_transfer_transaction()` | `hccl.py` 的 `run_hccl_weight_transfer_transaction()` |

#### 03 构造权重分布

两套执行器都调用 `weight_source.py` 的 `make_weight_source()`来生成权重。Qwen3.5读取配置后将文本模型缩减到 4 层，根据 `text_config` 构造无实际权重的模型，枚举参数和 Buffer，补前缀、拆分融合专家参数，得到有序的 `ParamMeta` 清单。
此时只知道要生成哪些张量，张量是个什么样子，不会实际生成具体权重，例如生成如下结果：
```python
ParamMeta(
    name="model.layers.0.self_attn.q_proj.weight",
    dtype=torch.bfloat16,
    shape=(2048, 2048),
)
```

#### 04 确定更新轮次

常见的有dummy -> A -> B -> A（HCCL，分离），dummy -> A -> sleep level 2 -> A（IPC，共卡）等方式

#### 05 启动服务（冷加载基线以及更新验证对比）

进入 `reference_check.py` 的 `weight_transfer_servers()`

1. 取 R(A)。 调用 `fixed_startup_checkpoint() → source.write_checkpoint()` 生成并写出权重。启动服务后调用 `generation_signature()` 记录结果并退出，这一部分是为了获取权重A的冷加载基线。
2. 启动在线推理服务，后续来做一系列更新操作。`live_update_serve_args()` 将 `npu_ipc` 或 `hccl` 写入 `--weight-transfer-config`。`rlhf_server()` dummy启动服务，先记录初始输出，供后续确认首次更新生效。所有更新轮次共用这个服务。

#### 06 初始化通信
IPC 由 pytest 进程负责第一张卡，在第二张卡启动 `_ipc_trainer_peer()`。两个训练进程分别调用 `trainer_init()`，用 Gloo 同步并汇总 IPC 句柄。
HCCL 由 pytest 进程调用 `create_hccl_trainer() → trainer_init()`生成训练端，与推理端建立通信组。

#### 07 传输权重
每轮设定 `source.seed`，通过 `post_control()` 暂停推理。两个后端都在 `engine.send_weights()` 中调用 `source.iter_full()` 生成本轮张量，传输时序各有不同：
- **IPC**：先让触发sleep level 2，再唤醒权重内存。训练进程同步后发送句柄，各推理进程取回本卡的张量。训练端释放临时显存并再次同步，最后唤醒 KV Cache，推理服务恢复调度和推理。
- **HCCL**：训练端向推理卡广播张量。发送完成后显式调用 `post_control(server, "resume")` 恢复调度。

#### 08 推理校验。

每次更新后都重新调用生成推理结果，用于后续对比。
IPC：在两轮结束后用 `assert_weight_update_matches_reference()` 集中对比 R(A)、R(A)。
HCCL：按种子查找 R(A)、R(B)、R(A)，每轮更新后得到推理结果，都进行断言。

这里会有个问题：若第二轮仍在使用 A，HCCL 会在这一轮失败，IPC 的重复加载用例无法区分这种情况。这部分的流程调整会在后续说明。

### 2.2 各步骤的模型差异

对照 2.1 的 Qwen3.5 BF16 用例，模型适配主要集中在**构造参数清单（03）、生成权重（05、07）和推理校验（08）**。测试组合和更新轮次由用例选择，同一后端的执行器和通信流程可以复用。

#### 01 收集用例、02 调用执行器

整体问题在于各个模型的测试组合混乱，入口混乱，简单看下当前的测试范围：

Qwen3.8 ：IPC unpacked layerwise
DeepSeek V4.1 ：IPC unpacked layerwise+direct
Step5、DeepSeek V4 BF16 、 Qwen3.5 MXFP8：A5

#### 03 构造权重分布及权重展开

`make_weight_source()` 默认创建 `FixedRandomWeightSource`。只有默认流程无法提供所需权重时，才通过 `weight_source_factory` 指定其他实现。以下调整限定在默认布局构造路径。继续使用同一个 `WeightUpdateModelCase`，暂不引入 `CheckpointLayout` 或模型专属的 Case 子类。

**问题**　`FixedRandomWeightSource.__init__()` 在展开前改前缀、展开后改名。GLM 的模型构造还负责拆卷积，Vision 和 Draft 又分别提供了追加和改写参数列表的入口。新增模型时，同一种转换有多处可选。

下图放大主线的步骤 03，图内独立编号。沿中列看 MiniMax M3 第 3 层的 `gate_up_proj` 如何拆成 16 条记录，再跟踪专家 0 的 gate 投影。右列是同一步骤的其他处理方式，橙色标记对应下方计划。

![MiniMax M3 的参数布局转换。左列是方法，中列追踪一条融合参数的名称、形状和数量，右列列出其他模型的差异](assets/e2e/minimax-m3-parameter-layout.png)

图中第 07、08 步分别计算形状和名称，两者都读取展开后的原名。修正专家宽度时仍需识别 `gate_proj`，不能把改名后的 `w1` 传给 `resize_expert_shape()`。

#### 04 确定更新轮次

同样走 IPC，Qwen3.5 BF16 重复加载 A，Kimi K3 / K3.1 和 DeepSeek V4 BF16 在入口指定 `distinct_updates=True`，执行 dummy → A → B。执行器提前取得 B 的冷加载结果 R(B)，用来检查第二轮是否仍在使用 A。

#### 05 启动服务、06 初始化通信、07 传输权重

冷加载时由 `write_checkpoint()` 写权重。这部分的内容

| 模型 | 05 准备冷加载基线与启动在线服务 | 07 生成并发送本轮权重 |
| --- | --- | --- |
| Qwen3.8 | 将 PLE 固定值随权重分片写盘 | 从 `_buffer_values` 取相同的值发送 |
| Step5 | 在 CPU 上生成权重并分片写盘，部分参数取固定值，如 `.bias` 置零 | 在 CPU 上按相同规则生成，再搬到 NPU 发送 |
| DeepSeek V4.1 | 在 CPU 上采样，写出分片索引供加载器定位 Engram 表。两套服务都启用 Engram 表的 CPU 卸载 | 保持在 CPU 上采样，避免同一种子在不同设备上产生不同的权重 |
| Qwen3.5 MXFP8 | 对指定投影量化并写出缩放因子。在线服务的 dummy 缩放因子尚未初始化，首次更新后才推理 | `MXFPWeightSource` 复用写盘时的量化逻辑，发送量化权重和对应的缩放因子 |

#### 08 推理校验

- **让推理用到被更新的参数。** Step5 和 DeepSeek V4 Vision涉及图片请求。Kimi K3.1 和 MiniMax 使用长输入，来触发稀疏注意力筛选，从而验证indexer等内容。
- **增加校验项。** 低精 HCCL 用例额外启用 `check_graph_reuse` 检查计算图是否复用，启用 `snapshot_mxfp8_projection()` 检查同一投影的权重和缩放因子地址是否保持不变。

## 3 重构细节

### 3.1 步骤 01–02，整改测试入口

**现状**　入口混乱，存在多个小函数控制用例组合：`full_transfer_matrix`、Qwen 包装函数`pytest_qwen_reload_cases`和外层装饰器分别决定部分组合，只看test入口文件无法判断当前用例测了啥组合。

**方案**　去掉隐式分组和模型专用包装函数。IPC、HCCL 各自选择执行器和支持的组合，公共函数只展开声明的组合，生成用例 ID 和标记。

- **Target**　每组向 `pytest_model_cases()` 传入 `model_cases`、`packed_modes`、`reload_modes`。GLM、MiniMax 和 DeepSeek V4 Vision 的 IPC 显式传 `auto`，保留此前测试行为，由生产代码自行判断走哪个模式。
- **Draft**　`pytest_draft_model_cases()` ，参考target实现。
- **跳过规则**　整个 Target 模型不适用时使用 `skip_reason`字段。只影响某个组合或文件的限制留在对应范围内。

**验收** 重构前后触发的用例数量和用例启动配置一致

#### 附：特定问题，ipc和hccl的`backend`判断触发位置

Target 的测试文件通过调用 IPC 或 HCCL 执行器选择后端。`pytest_model_cases()` 只展开组合，不再传 `backend`，从而适应当前ipc/和hccl/目录区分归档的现状。

### 3.2 步骤 03，整改权重分布构造及权重展开

#### 3.2.1 构造权重参数清单

**现状**　无论从模型枚举、按配置推算还是读取分片头，第 03 步都要输出有序的 `ParamMeta` 清单。

**问题**　构造模型、推算形状和替换权重源的适用范围不清。若仅因 Transformers 缺少模型映射就重写权重源，张量生成和写盘逻辑也要重复维护。

**方案**　各模型共用 `WeightUpdateModelCase`。`make_weight_source()` 默认创建 `FixedRandomWeightSource`，只在 `case.py` 指定需要替换的步骤。

| 需求 | 使用的字段 | 现有用例 |
| --- | --- | --- |
| 选择文本子配置 | `meta_config_attribute` | Qwen3.5 读取 `text_config` 后按默认流程建模 |
| 有文本骨干，但缺少 `AutoModelForCausalLM` 映射 | `meta_model_builder` | GLM-5.3 Flash 自行构造文本模型和输出头，仍由公共方法枚举参数 |
| 能推算形状且无需从模型读取 Buffer | `checkpoint_shape_builder` | Kimi 直接生成名称和形状，跳过建模 |
| 需要其他布局来源或隔离模型依赖 | `weight_source_factory` | DeepSeek V4.1 读取分片头，Step5 在独立进程获取布局。两者复用 3.4.1 的张量生成流程 |

**验收**　相同缩模配置下，逐项核对参数和 Buffer 的名称、顺序、形状和类型。

#### 3.2.2 统一参数展开和名称转换

**现状**　2.2 图中，MiniMax M3 的一个融合参数展开为 8 个专家的 16 条记录。下面跟踪专家 0 的 gate 投影。

```text
…mlp.experts.gate_up_proj
    ↓ 拆分专家和投影
…mlp.experts.0.gate_proj.weight
    ↓ 按 checkpoint 规则改名
…block_sparse_moe.experts.0.w1.weight
```

**问题**　MiniMax 若先把 `.mlp.` 改为 `.block_sparse_moe.`，展开函数就认不出融合参数。DeepSeek V4 还要用 `resize_expert_shape()` 将专家中间维度修正为 2048，过早把 `gate_proj` 改为 `w1` 会漏掉这一步。

**方案**　`weight_source.py` 先展开参数，用展开后的原名按需修正形状，再统一改名。`checkpoint_adapters.py` 只实现模型所需的转换。下表对应 2.2 图中的三个标记。

| 标记 | 当前问题 | 修改计划 |
| --- | --- | --- |
| A · 统一改名 | 展开前替换前缀，展开后再改名 | 将 `checkpoint_model_prefix` 并入 `checkpoint_name_map`。Qwen3.5 和 Qwen3.8 共用前缀转换，MiniMax 沿用自己的改名函数。Buffer 和固定值字典同步改名 |
| B · 拆分卷积 | GLM-5.3 Flash 在构造模型时还拆分 KDA 卷积 | 保留 `meta_model_builder`，将 `conv1d.weight` 拆成 Q、K、V 的逻辑移到 `checkpoint_param_expander`。其他参数沿用通用展开 |
| C · 增删参数 | DeepSeek V4 Vision 追加参数和 Draft 增删参数各有一个入口 | 合并参数和 Buffer 后，统一调用 `checkpoint_parameter_adapter`。Vision 在清单末尾追加视觉参数，Draft 按需筛选和补齐。迁移后删除 `extra_param_builder` |

公共方法在整份清单调整完毕后检查参数名唯一、清单非空，再按顺序生成 `ParamMeta`。

**验收**　Qwen 的 `lm_head.weight` 保持原名，MiniMax 的 16 条记录顺序不变，DeepSeek V4 的专家宽度为 2048，Vision 的 `bias_vl` 仍为 FP32。GLM 需核对三个卷积相对其他参数的位置，若原位展开会改变发送顺序，则保留现有拆分方式。

### 3.3 步骤 04，独立指定每轮更新的权重

**现状**　IPC 根据 `distinct_updates` 决定第二轮是否换成 B。HCCL 根据传入的 `reload_mode` 决定轮次，只有显式指定 `direct` 才执行 A → B → A。

**问题**　HCCL 支持 `auto`，但用它替换 2.1 的 `direct` 后，执行器在服务启动前就会选定 A → A。即使 vLLM 最终走 direct，也测不到切换 B 和恢复 A。因此阶段二仍显式指定重载模式。

**方案**　给 `pytest_model_cases()` 增加 `update_sequence`，删除 IPC 的 `distinct_updates` 和 HCCL 按重载模式选择轮次的分支。元组中的每个数都是相对初始种子 `s` 的偏移量。dummy 是服务初始状态，sleep 和 wake 是传输操作，均不占更新轮次。

| 现有用例 | `update_sequence` | 实际发送 | 校验目的 |
| --- | --- | --- | --- |
| Qwen3.5 BF16 的 IPC 两种模式及 HCCL layerwise | `(0, 0)` | A → A | 重复加载同一套权重后推理结果保持一致 |
| Kimi K3 / K3.1、DeepSeek V4 BF16 IPC | `(0, 1)` | A → B | 第二轮确实使用 B |
| Qwen3.5 BF16 HCCL direct | `(0, 1, 0)` | A → B → A | 切换到 B 后能恢复 A |

**验收**　现有用例保留原组合和轮次。固定 `update_sequence=(0, 1, 0)`，改变重载模式时，发送种子始终是 `s`、`s + 1`、`s`。三轮在同一个在线服务内执行，只收集为一个 pytest 用例。

### 3.4 步骤 05–07，统一权重生成和服务准备

#### 3.4.1 写盘和发送共用一套取值规则

**现状**　同一份参数清单要用两次。第 05 步由 `write_checkpoint()` 生成张量并写盘，第 07 步由 `iter_full()` 重新生成本轮张量。

**问题**　默认权重源、Step5 和 DeepSeek V4.1 分别维护遍历和采样逻辑。若 Step5 写盘时在 CPU 采样，发送时改用 NPU，即使种子相同，两套服务拿到的权重也不同。

**方案**　阶段三在 `weight_source.py` 中提取 `_SyntheticWeightSource`。各模型提供自己的参数清单，公共方法按相同规则为写盘和发送生成张量。

| 公共方法 | 统一做什么 | 模型保留什么 |
| --- | --- | --- |
| `_iter_tensors() → _make_tensor()` | 按清单顺序取值，优先使用固定 Buffer，其次取指定常量，其余参数再采样 | Qwen3.8 保留 PLE 的固定值。Step5 的 `.bias` 取 0、`.gamma` 取 0.1 |
| `_sample_tensor()` | 根据参数全名和本轮种子生成随机值，写盘与传输使用相同的采样设备 | Step5 和 DeepSeek V4.1 均在 CPU 采样。Step5 发送时再搬到 NPU |
| `_prepare_checkpoint_dir()` | 创建目录，复制配置和分词器文件 | 各权重源写入缩模配置和对应分片。DeepSeek V4.1 还要写索引供加载器定位 Engram 表 |

Qwen3.5 MXFP8 继续由 `MXFPWeightSource` 包装 BF16 权重源。写盘和发送都对同一组投影做量化，同时输出权重和缩放因子。

**验收**　固定模型和种子，逐项比较写盘与发送的张量内容，包含固定 Buffer 和量化缩放因子。对照重构前后的分片索引及相同打包配置下的分块边界。

#### 3.4.2 共用服务准备，保留各后端的通信时序

**现状**　IPC 和 HCCL 都用 `weight_transfer_servers()` 取得 R(A) 并启动在线服务。需要 B 时，两个执行器各自准备 R(B)，也各自维护更新循环。

**问题**　两套循环重复处理基线和轮次，却不能照搬彼此的恢复流程。IPC 必须等两个训练进程释放临时显存才能唤醒 KV Cache，HCCL 在广播成功后即可恢复调度。

**方案**　由 `reference_check.py` 的 `run_target_weight_transfer()` 统一管理服务和轮次。执行器通过 `transfer_context(server, seeds)` 建立通信，提供本轮的 `send_update()`，退出时释放资源。

1. **05 获取基线。** `reference_signature()` 按种子取冷加载结果。只有用例、量化范围、种子、显存预算、并行度、设备和服务环境一致时才复用基线。涉及 A、B 时先确认 R(A) 与 R(B) 可区分。参考服务释放显存后，用 dummy 启动一个在线服务。
2. **06 初始化通信。** IPC 由 pytest 进程和另一张卡上的训练进程通过 Gloo 同步。HCCL 由 `create_hccl_trainer()` 在独立训练卡上创建训练端。整个更新序列只初始化一次。
3. **07 逐轮发送。** 公共循环设置 `source.seed`、暂停推理并调用 `send_update()`。IPC 执行二级休眠，唤醒权重内存，双端同步后发送，释放临时显存并再次同步，最后唤醒 KV Cache。HCCL 广播成功后显式恢复调度。

**验收**　A → B → A 共发送三次，最后一轮重新发送 A，仅复用 R(A)。中途失败时，IPC 要结束等待同步的对端进程，HCCL 要关闭训练端引擎。

### 3.5 步骤 08，统一逐轮校验

**现状**　IPC 收集两轮结果后集中断言，HCCL 每轮立即断言。

**问题**　IPC 首轮已出错时仍会执行第二轮。即使改为逐轮断言，A → A 也只能验证重复加载后的结果一致，无法证明第二轮真的写入了权重。

**方案**　两个后端共用 `run_target_weight_transfer()` 中的校验逻辑。每轮发送后，用冷加载时的输入调用 `generation_signature()`，对照 `references[seed]` 比较文本和逐 token 对数概率。通过后才进入下一轮。

- **首次更新。** 普通用例先确认 dummy 输出与首轮基线不同。MXFP8 的初始缩放因子尚未就绪，首次更新后才推理。
- **覆盖特定参数。** Step5 和 DeepSeek V4 Vision 使用图片请求，Kimi K3.1 和 MiniMax 使用长输入触发稀疏注意力筛选。输入在 `case.py` 中声明。
- **附加检查。** Qwen3.5 MXFP8 的 HCCL 用例通过 `check_graph_reuse` 检查计算图重放且无重新捕获，通过 `snapshot_mxfp8_projection()` 检查同一投影的权重及缩放因子地址。权重是否生效仍以推理结果为准。

**验收**　在 A → B → A 的第二轮故意重发 A，应在与 R(B) 比较时失败，报出用例、轮次和种子，不进入第三轮。

### 3.6 Draft 步骤 05，减少主模型的重复写盘

**现状**　`draft.py` 的 `run_draft_weight_transfer()` 先冷加载 T0 + D1，再以 T0 + D0 启动在线服务。两次使用相同的主模型 T0，只有草稿模型权重 D1、D0 不同。

**问题**　两次调用 `fixed_startup_checkpoint()` 都会生成并写出 T0。合并两次服务启动又会失去独立的 D1 冷加载基线。

**方案**　在同一用例的临时目录内只写一次 T0，供两套 checkpoint 只读复用。D0、D1 及各自配置独立准备。保留两次服务启动，在线服务从 D0 开始，依次更新到 D1、恢复到 D0。全程只更新草稿模型，避免二级休眠同时丢弃主模型权重。

**验收**　逐个 rank 核对主模型权重不变，草稿模型的权重摘要和提议 token 与对应基线一致。在同一在线服务内检查参数地址稳定、计算图实际重放。比较改造前后的写盘量和用例耗时，再决定是否采用。

## 4 分阶段修改方案

| 阶段 | 对应章节 | 修改范围 | PR 进展 |
| --- | --- | --- | --- |
| 一 · 清理模型配置和元数据 | 3.2 | 将 GLM-5.3 Flash 的用例移到 `case.py`，独立构造模型，复用 vLLM 的 `ParamMeta`，删去中间转换 | `#26932` 已合入 |
| 二 · 统一测试入口 | 3.1 | 在测试文件声明组合，去掉隐式分组和模型专用包装函数。核对收集结果、标记和跳过原因 | `#27814` 评审中 |
| 三 · 统一权重生成 | 3.4.1 | 写盘与发送共用张量遍历和取值规则，保留模型所需的采样设备、固定值和分片格式 | `#27263` 草稿 |
| 四 · 精简 Draft 准备流程 | 3.6 | 仅复用主模型文件，保留独立冷加载基线和草稿模型恢复校验 | 方案待验证 |
| 五 · 统一 Target 更新与校验 | 3.3、3.4.2、3.5 | 入口声明更新序列，公共循环按轮对比，后端负责各自的通信、显存和清理操作 | `#28621` 草稿 |

**实施顺序**　先统一入口和权重生成，再接入 Target 逐轮校验，即阶段二 → 三 → 五。阶段四只影响 Draft，单独验证。

**3.2.2 的 A、B、C 三项仍是修改计划**，尚未纳入阶段三草稿。迁移时逐项对照参数清单，确认一致后再删除旧入口。

## 5 重构后的公共流程与模型适配

仍以 2.1 的 Qwen3.5 BF16、unpacked、direct 为例。两个测试文件各自选择执行器。从第 03 步开始，共用权重源构造、基线准备和逐轮校验。第 06、07 步由执行器提供具体的通信和发送方法。

![重构后的 Target 流程。左侧串联八个步骤和主要方法，右侧标明测试配置、模型差异和后端职责](assets/e2e/qwen35-unified-flow.png)

同一个循环用更新序列决定每轮发送什么、与哪份基线对照。

| 用例 | 04 更新序列 | 05 冷加载基线 | 07 发送 → 08 对照 |
| --- | --- | --- | --- |
| IPC | `(0, 0)` | R(A) | 第一轮 A → R(A)，第二轮 A → R(A) |
| HCCL | `(0, 1, 0)` | R(A)、R(B) | 第一轮 A → R(A)，第二轮 B → R(B)，第三轮 A → R(A) |

**模型适配的边界**　缩模、输入和启动参数在 `case.py` 声明。名称或形状不同，复用或补充 `checkpoint_adapters.py` 的转换。布局来源、取值或导出规则有特殊要求时，再按需扩展 `weight_source.py` 中的权重源。公共循环和执行器无需按模型名分支。

## 6 新增模型如何接入 CI

以新增一个 Qwen 系列纯文本模型为例。假设它使用默认权重源，层数由顶层的 `num_hidden_layers` 控制，测试组合与 Qwen3.5 BF16 的 IPC unpacked 组相同。**这个例子只改两个文件。**

![新增主模型用例的接入流程。先声明模型，按需适配参数清单和张量取值，再选择测试入口并核对 CI 调度](assets/e2e/model-onboarding.png)

### 6.1 在 `case.py` 声明模型

在 `tests/e2e/common/rlhf/weight_transfer/case.py` 新建一个 `WeightUpdateModelCase`。下例的模型仓库名为占位符。

```python
NEW_QWEN_CASE = WeightUpdateModelCase(
    id="qwen-new-text",
    model="org/qwen-new-text",
    hf_overrides={"num_hidden_layers": 4},
)
```

独立声明配置可避免带入 Qwen3.5 特有的 `text_config` 和 `model.language_model.` 前缀。

### 6.2 在测试入口选择组合

在 `ipc/target/test_qwen_ipc.py` 导入 `NEW_QWEN_CASE`，将它追加到已有 unpacked 组的 `model_cases`。以下展示阶段五的完整分组，阶段二尚无 `update_sequence` 参数。

```python
pytest_model_cases(
    model_cases=(QWEN35_CASE, NEW_QWEN_CASE),
    packed_modes=(False,),
    reload_modes=("layerwise", "direct"),
    update_sequence=(0, 0),
)
```

若要检查第二轮是否仍在使用 A，将新模型单列一组并设 `update_sequence=(0, 1)`，保留原组的轮次。需要覆盖 HCCL 时，在 `hccl/target/` 的对应文件单独选择组合，IPC 入口不会自动增加 HCCL 用例。

### 6.3 核对新增用例和 CI 调度

```bash
python -m pytest --collect-only -q tests/e2e/pull_request/two_card/rlhf/weight_transfer
```

本例预期只新增 `unpacked-qwen-new-text-layerwise` 和 `unpacked-qwen-new-text-direct` 两个 IPC 用例。每个用例在同一服务中执行 A → A，packed 和 HCCL 组合保持不变。

- **新建测试文件**　在 `.github/workflows/configs/estimated_times.yaml` 的 `estimated_times` 下登记完整路径和预计秒数。仅支持 A5 时优先复用已有 A5 文件。新建专用文件还需在 `test_config.yaml` 的 `runner_mapping` 中指定与卡数匹配的 `default` 分区并注明原因。
- **新增 Draft 用例**　用 `DraftWeightUpdateCase` 绑定主模型、草稿模型和推测方法。向 `pytest_draft_model_cases()` 传入 `backend` 和 `model_cases`，只有 HCCL 还需传 `packed_modes`。验证流程见 3.6。
- **实机验证**　按仓库指定的 vLLM 主线和发布版本，对支持的组合逐轮核对推理结果。在 PR 中分别记录 IPC、HCCL 下 packed 和 unpacked 的通过、跳过和未测情况。

<details>
<summary>配图源文件（draw.io）</summary>

[主线现状](assets/e2e/qwen35-current-flow.drawio) · [MiniMax 参数展开](assets/e2e/minimax-m3-parameter-layout.drawio) · [重构后流程](assets/e2e/qwen35-unified-flow.drawio) · [新增模型接入](assets/e2e/model-onboarding.drawio)

</details>

---

修订记录 · 2026-12-29　以 Qwen3.5 的八步流程说明 IPC 和 HCCL 的差异，按步骤列出重构方案、验收条件和对应 PR，同步更新目标流程图与新增模型接入图。

修订记录 · 2026-12-28　图解 MiniMax M3 参数布局转换，说明 IPC 与 HCCL 训练端的设备分工及 MXFP8 附加检查。
