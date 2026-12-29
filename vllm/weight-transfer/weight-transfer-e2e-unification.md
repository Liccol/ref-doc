## 1 背景

新增模型时，开发者需要回答两个问题。模型的权重怎样生成？要验证哪些传输场景？当前答案分散在模型配置、pytest 包装函数和执行器里，改一处重载模式还可能改变更新轮次。

重构后，普通模型只需声明 `WeightUpdateModelCase`，再加入对应的测试组。公共流程负责生成权重、传输和校验。模型差异尽量通过已有字段表达，只有参数变换、取值或导出规则不同时才补充局部实现。

重构对应 [RFC #27539](https://github.com/vllm-project/vllm-ascend/issues/27539)，只涉及 Weight Transfer E2E 测试。生产接口、支持的传输组合和 CI 跳过策略保持不变。

## 2 主线现状

在 RL 训练中，训练端定期将新权重同步给推理端，用于生成后续训练样本。下表说明当前双卡 Target 用例如何安排设备。共卡和分卡是这些用例的部署选择，不限定传输协议的适用范围。

| 场景                 | 二卡使用情况                  | 备注                                                                 |
|--------------------|--------------------------|--------------------------------------------------------------------|
| **训推共卡 · IPC** | TP2 推理，每张卡各有一个训练进程 | 每轮先通过二级休眠释放显存，训练端传递 IPC 句柄，推理端从同卡读取张量 |
| **训推分离 · HCCL** | 一张训练卡，另一张卡运行 TP1 推理服务 | 训练端广播张量，推理端暂停和恢复调度，无需为训练端释放显存 |

**如何判断更新成功？** Target 用相同输入推理，比较在线更新和独立冷加载同一套权重得到的文本及逐 token 对数概率。Draft 只更新草稿模型，主模型保持不变，不做二级休眠。提议 token 和各 rank 的权重校验见 3.6。

多数模型先用 IPC unpacked 验证权重适配。Qwen3.5 BF16 在 IPC 和 HCCL 都声明 unpacked 的 layerwise、direct 两组，packed 只声明 layerwise。**当前 packed 用例统一标记为跳过**，收集到用例不代表已经执行。

### 2.1 IPC 和 HCCL 测试路径差异

以主线的 **Qwen3.5 BF16、unpacked、direct reload** 为例。沿图中任一列从上往下读，就是一个完整用例。A、B 是用不同种子生成的两套权重，模拟训练端更新前后的状态。R(A)、R(B) 是对应的冷加载推理结果。

![Qwen3.5 的八步调用流程。IPC 共卡执行 A → A，HCCL 分卡执行 A → B → A。灰色行是两条路径复用的逻辑](assets/e2e/qwen35-current-flow.png)

#### 01 收集用例

公共方法位于 `tests/e2e/common/rlhf/weight_transfer/`。测试入口位于 `tests/e2e/pull_request/two_card/rlhf/weight_transfer/`，按 `ipc/`、`hccl/` 分目录，各自区分 `target/` 和 `draft/`。

两个 Qwen 入口都通过 `@pytest.mark.parametrize` 调用 `case.py` 中的 `pytest_qwen_reload_cases(backend)`。它先用 `pytest_model_cases()` 选出模型和打包方式，再补上重载模式。本例收集到 `(QWEN35_CASE, False, "direct")`。

#### 02 调用执行器

两个测试函数分别调用对应的执行器。

| 入口文件 | 测试函数 | 执行器 |
| --- | --- | --- |
| `ipc/target/test_qwen_ipc.py` | `test_npu_ipc_weight_transfer_transaction()` | `npu_ipc.py` 的 `run_npu_ipc_weight_transfer_transaction()` |
| `hccl/target/test_qwen_hccl.py` | `test_hccl_weight_transfer_transaction()` | `hccl.py` 的 `run_hccl_weight_transfer_transaction()` |

#### 03 构造权重源和参数清单

两个执行器都调用 `make_weight_source()` 创建权重源。Qwen3.5 先把文本模型缩减到 4 层，再取 `text_config`，在 meta 设备上构造无实际权重的模型。枚举参数和 Buffer 后，按 checkpoint 的命名和拆分规则生成有序的 `ParamMeta` 清单。

此时尚未采样 A 或 B。前 3 层使用线性注意力，索引 3 是完整注意力层。Q 投影同时输出查询和门控值，输出维度为 `16 × 256 × 2 = 8192`。

```python
ParamMeta(
    name="model.language_model.layers.3.self_attn.q_proj.weight",
    dtype=torch.bfloat16,
    shape=(8192, 2048),
)
```

#### 04 确定更新轮次

- **IPC**　本例 `distinct_updates=False`，发送 A → A，只需 R(A)。
- **HCCL**　本例显式指定 `direct`，发送 A → B → A。`hccl.py` 先切到 B，调用 `reference_signature()` 取 R(B)，再切回 A 进入第 05 步。

#### 05 获取冷加载基线，启动在线服务

两条路径都进入 `reference_check.py` 的 `weight_transfer_servers()`。

1. **取得 R(A)。** `reference_signature()` 未命中缓存时，通过 `fixed_startup_checkpoint() → source.write_checkpoint()` 生成并写出 A。独立服务从文件加载 A，调用 `generation_signature()` 记录结果并退出。R(B) 也按这条路径取得。
2. **启动在线服务。** `live_update_serve_args()` 将 `npu_ipc` 或 `hccl` 写入 `--weight-transfer-config`。`rlhf_server()` 用 dummy 权重启动，记录初始输出。所有更新轮次共用这一个在线服务。

#### 06 初始化通信

- **IPC**　pytest 进程负责第一张卡，`mp.spawn()` 启动 `_ipc_trainer_peer()` 负责第二张卡。两个训练进程建立 Gloo 进程组并分别调用 `trainer_init()`。发送时再汇总 IPC 句柄。
- **HCCL**　pytest 进程调用 `create_hccl_trainer() → trainer_init()`，与推理端建立通信组。

#### 07 传输权重

每轮设置 `source.seed`，通过 `post_control()` 暂停推理。两个后端都在 `engine.send_weights()` 中调用 `source.iter_full()` 生成本轮张量。

- **IPC**　每轮都先进入二级休眠，再唤醒权重内存。训练进程同步后发送句柄，各推理进程取回本卡的张量。两个训练进程释放临时显存并再次同步，最后唤醒 KV Cache，自动恢复调度。
- **HCCL**　训练端向推理卡广播张量，发送完成后显式调用 `post_control(server, "resume")`。

#### 08 推理校验

每轮更新后调用 `generation_signature()` 取得推理结果。

- **IPC**　两轮结束后用 `assert_weight_update_matches_reference()` 集中对照 R(A)、R(A)。
- **HCCL**　按种子查询 R(A)、R(B)、R(A)，每轮立即断言。

本例第二轮若仍在使用 A，HCCL 会因结果与 R(B) 不同而失败。IPC 本来就期望 A，无法据此排除漏写。区别来自更新序列，和传输协议无关。

### 2.2 各步骤的模型差异

对照 2.1 的 Qwen3.5 BF16 用例，模型适配主要集中在**构造参数清单（03）、生成权重（05、07）和推理校验（08）**。测试组合和更新轮次由用例选择，同一后端的执行器和通信流程可以复用。

#### 01 收集用例、02 调用执行器

不同模型的组合由测试入口、模型字段和装饰器共同决定。下表列出几种有代表性的差异。

| 模型 | 主线声明的 Target 组合 | 特殊限制 |
| --- | --- | --- |
| Qwen3.8 | IPC unpacked，layerwise | 与 Qwen3.5 共用测试文件，单独选组 |
| DeepSeek V4.1 | IPC unpacked，direct 和 layerwise | 外层装饰器指定重载模式 |
| Step5、DeepSeek V4 BF16 | IPC unpacked，分别为 layerwise、direct | 调度至 A5 |
| Qwen3.5 MXFP8 | IPC 和 HCCL，均为 direct | 调度至 A5，packed 跳过 |
| DeepSeek V4 Vision | IPC，未显式指定重载模式 | 同时声明 unpacked 和 packed，packed 跳过 |

#### 03 构造权重分布及权重展开

`make_weight_source()` 默认创建 `FixedRandomWeightSource`。模型通过 `weight_source_factory` 选择其他权重源。下面放大默认路径，展示如何从配置得到参数清单。

**问题**　`FixedRandomWeightSource.__init__()` 在展开前改前缀、展开后改名。GLM 的模型构造还负责拆卷积，Vision 和 Draft 又分别提供了追加和改写参数列表的入口。新增模型时，同一种转换有多处可选。

图内独立编号。沿中列看 MiniMax M3 索引 3（第 4 层）的 `gate_up_proj` 如何拆成 16 条记录，再跟踪专家 0 的 gate 投影。右列列出其他模型的差异，图底部的 A、B、C 是候选方案，取舍见 3.2.2。

![MiniMax M3 的参数布局转换。左列是方法，中列追踪一条融合参数的名称、形状和数量，右列列出其他模型的差异](assets/e2e/minimax-m3-parameter-layout.png)

图中第 07、08 步分别计算形状和名称，两者都读取展开后的原名。修正专家宽度时仍需识别 `gate_proj`，不能把改名后的 `w1` 传给 `resize_expert_shape()`。

#### 04 确定更新轮次

同样走 IPC，Qwen3.5 BF16 重复加载 A，Kimi K3 / K3.1 和 DeepSeek V4 BF16 在入口指定 `distinct_updates=True`，执行 dummy → A → B。执行器提前取得 B 的冷加载结果 R(B)，用来检查第二轮是否仍在使用 A。

#### 05 启动服务、06 初始化通信、07 传输权重

第 05 步通过 `write_checkpoint()` 写出冷加载权重，第 07 步按同一规则重新生成并发送。第 06 步的通信初始化由后端负责，表中只列写盘和发送的差异。

| 模型 | 05 准备冷加载基线与启动在线服务 | 07 生成并发送本轮权重 |
| --- | --- | --- |
| Qwen3.8 | 将 PLE 固定值随权重分片写盘 | 从 `_buffer_values` 取相同的值发送 |
| Step5 | 在 CPU 上生成权重并分片写盘，部分参数取固定值，如 `.bias` 置零 | 在 CPU 上按相同规则生成，再搬到 NPU 发送 |
| DeepSeek V4.1 | 在 CPU 上采样，写出分片索引供加载器定位 Engram 表。两套服务都启用 Engram 表的 CPU 卸载 | 保持在 CPU 上采样，避免同一种子在不同设备上产生不同的权重 |
| Qwen3.5 MXFP8 | 对指定投影量化并写出缩放因子。在线服务的 dummy 缩放因子尚未初始化，首次更新后才推理 | `MXFPWeightSource` 复用写盘时的量化逻辑，发送量化权重和对应的缩放因子 |

#### 08 推理校验

- **让推理用到被更新的参数。** Step5 和 DeepSeek V4 Vision 增加图片请求。Kimi K3.1 和 MiniMax 使用长输入触发稀疏注意力筛选，覆盖索引器参数。
- **增加校验项。** 低精 HCCL 用例额外启用 `check_graph_reuse` 检查计算图是否复用，启用 `snapshot_mxfp8_projection()` 检查同一投影的权重和缩放因子地址是否保持不变。

## 3 重构细节

### 3.1 步骤 01–02，统一测试入口

**现状**　`full_transfer_matrix`、`pytest_qwen_reload_cases()` 和外层装饰器分别决定一部分组合，读测试入口时还要跨文件还原实际覆盖范围。

**方案**　去掉隐式分组和模型专用包装函数。IPC、HCCL 各自选择执行器和支持的组合，公共函数只展开声明的组合，生成用例 ID 和标记。

- **Target**　`pytest_model_cases()` 只接收 `model_cases`、`packed_modes` 和 `reload_modes`。入口调用 IPC 或 HCCL 执行器选择后端，执行器将 `backend` 传给服务，参数化不再重复指定。
- **Draft**　`pytest_draft_model_cases()` 保留 `backend`，因为后端决定 pytest 要传几个参数。IPC 只传草稿用例，HCCL 还传 `packed`，并保留原有的 ACLGraph 用例 ID。
- **跳过规则**　模型级限制使用 `skip_reason`。packed 的跨分块顺序问题（#18726）保留组合级跳过，DeepSeek Draft（#20205）保留文件级跳过。

**运行环境**　GLM、MiniMax 和 DeepSeek V4 Vision 的 IPC 显式设置 `VLLM_RELOAD_MODE=auto`，避免继承外部覆盖值。两个 Target 执行器都移除已冗余的 `VLLM_USE_V2_MODEL_RUNNER=1`。

**验收**　逐组核对模型、后端、打包方式、重载模式、更新顺序、标记和跳过原因。单列 ID 变化，确认按名称筛选的任务仍选中预期用例。

### 3.2 步骤 03，统一参数清单的构造和展开

#### 3.2.1 构造权重参数清单

**现状**　无论从模型枚举、按配置推算还是读取分片头，第 03 步都要输出有序的 `ParamMeta` 清单。

**问题**　构造模型、推算形状和替换权重源的适用范围不清。若仅因 Transformers 缺少模型映射就重写权重源，张量生成和写盘逻辑也要重复维护。

**方案**　各模型共用 `WeightUpdateModelCase`。`make_weight_source()` 默认创建 `FixedRandomWeightSource`，只在 `case.py` 指定需要替换的步骤。

| 需求 | 使用的字段 | 现有用例 |
| --- | --- | --- |
| 选择文本子配置 | `meta_config_attribute` | Qwen3.5 读取 `text_config` 后按默认流程建模 |
| 有文本骨干，但缺少 `AutoModelForCausalLM` 映射 | `meta_model_builder` | GLM-5.3 Flash 自行构造文本模型和输出头，仍由公共方法枚举参数 |
| 能推算形状且无需从模型读取 Buffer | `checkpoint_shape_builder` | Kimi 直接生成名称和形状，跳过建模 |
| 需要其他布局来源或隔离模型依赖 | `weight_source_factory` | DeepSeek V4.1 读取分片头，Step5 在独立进程获取布局。阶段三复用 3.4.1 的张量生成流程 |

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
| A · 统一改名 | 展开前替换前缀，展开后再改名 | 将 `checkpoint_model_prefix` 并入 `checkpoint_name_map`。Qwen3.5 和 Qwen3.8 只把 `model.` 换为 `model.language_model.`。MiniMax 先用 `language_model_checkpoint_name()` 为骨干和输出头加 `language_model.`，再映射投影名。Buffer 和固定值字典使用同一映射 |
| B · 拆分卷积 | GLM-5.3 Flash 在构造模型时还拆分 KDA 卷积 | 保留 `meta_model_builder` 内的拆分。当前 Q、K、V 卷积追加在注意力模块末尾，若在 `checkpoint_param_expander` 原位展开，会把它们提前到 `forget_gate` 之前，改变发送顺序 |
| C · 增删参数 | DeepSeek V4 Vision 追加参数和 Draft 增删参数各有一个入口 | 合并参数和 Buffer 后，统一调用 `checkpoint_parameter_adapter`。Vision 在清单末尾追加视觉参数，Draft 按需筛选和补齐。迁移后删除 `extra_param_builder` |

公共方法在整份清单调整完毕后检查参数名唯一、清单非空，再按顺序生成 `ParamMeta`。

**验收**　Qwen 的 `lm_head.weight` 保持原名，MiniMax 的 16 条记录顺序不变，首条完整名称为 `language_model.model.layers.3.block_sparse_moe.experts.0.w1.weight`。DeepSeek V4 的专家宽度为 2048，Vision 的 `bias_vl` 仍为 FP32。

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
| `_prepare_checkpoint_dir()` | 创建目录，复制原始配置和分词器文件 | 默认 Target 启动时用 `--hf-overrides` 缩模。Step5 写缩减后的配置，Draft 单独写入 `draft/config.json`。DeepSeek V4.1 写分片索引供加载器定位 Engram 表 |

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

**方案**　在同一用例的临时目录内只写一次 T0，供两套 checkpoint 只读复用。D0、D1 及各自配置独立准备。保留两次服务启动，以在线启动时的结果作为 D0 的恢复基线，依次发送 D1、D0。全程只更新草稿模型，不进入会丢弃主模型权重的二级休眠。

**验收**　逐个 rank 核对主模型权重不变，草稿模型的权重摘要和提议 token 与对应基线一致。在同一在线服务内检查参数地址稳定、计算图实际重放。比较改造前后的写盘量和用例耗时，再决定是否采用。

## 4 分阶段修改方案

先明确模型配置和参数类型，再统一入口与权重源，最后接入逐轮校验。阶段二、三可以独立评审，阶段五同时依赖二、三。阶段四单独优化 Draft 准备成本，放在 Target 流程稳定之后。

### 4.1 阶段一 · 清理模型配置和元数据（#26932，已合入）

1. **集中配置。** 将 GLM-5.3 Flash 的模型路径、缩模配置和服务参数移到 `case.py` 的 `GLM53_FLASH_CASE`。测试文件只保留用例选择和执行器调用。
2. **隔离构造。** 在 `checkpoint_adapters.py` 实现 `build_glm53_flash_meta_model()`，通过 `meta_model_builder` 接入。删除收集测试时对 Transformers 的全局注册，其他模型继续走默认构造。
3. **统一元数据。** `weight_source.py` 直接生成 vLLM 的 `ParamMeta`，删除本地 `TensorSpec` 和二次转换。参数全名、顺序、形状和类型是后续阶段的对照基准。

### 4.2 阶段二 · 入口声明测试组合（#27814，评审中）

1. **清理隐式分组。** 在 `case.py` 删除 `full_transfer_matrix`、中间模型列表和 Qwen 专用包装函数。保留单个模型常量和模型级 `skip_reason`。
2. **按组声明。** 在 `ipc/target/`、`hccl/target/` 各自指定组合。以 Qwen3.5 BF16 为例，第一组是 unpacked × 两种重载，第二组是 packed × layerwise 并跳过。合成一组会额外收集 packed direct。
3. **保留调用差异。** Target 由执行器选后端，Draft 按 3.1 保留不同的参数个数。更新引用旧模型列表的辅助 UT，入口改动不改变传输轮次。
4. **验收入口。** 对照重构前后的收集顺序、执行器实参、模型标记和跳过原因。记录新增的重载后缀及 MiniMax 测试函数名变化，按 3.1 核对显式 `auto` 的行为。

### 4.3 阶段三 · 从参数清单生成权重（#27263，草稿）

1. **构造清单。** 在 `case.py` 指定布局来源。`weight_source.py` 负责展开、修正形状、改名和合并 Buffer。3.2.2 的 A、C 是待实施的名称映射和整表适配调整，尚未包含在当前草稿中。B 保留 GLM 当前构造顺序。
2. **生成张量。** 默认权重源、DeepSeek V4.1 和 Step5 按 3.4.1 共用遍历和采样方法。每次写盘或发送时按需生成，不跨轮缓存整套张量。MXFP8 继续包装 BF16 权重源。
3. **导出文件。** 公共方法准备目录、配置和分词器。各权重源按需输出单文件、带索引分片或独立草稿目录。容量估算和打包缓冲区复用同一字节计算方法。
4. **验收数据。** 先逐项对照旧版有序清单，再按固定种子比较写盘和发送的值。重点检查 Qwen3.8 的 PLE、MiniMax 的完整前缀、Vision 的 FP32 偏置及 MXFP8 的权重与缩放因子。

### 4.4 阶段四 · 复用 Draft 主模型文件（方案待验证）

以 Qwen3 EAGLE3 为例。现在两次 `start_server()` 各创建一份完整 checkpoint。计划把 T0 临时目录的生命周期提到两次启动之外。**只复用文件，两次服务仍分别加载 T0。**

| 操作 | 参考服务 | 在线服务 |
| --- | --- | --- |
| 主模型目录 | 首次生成 T0，保持只读 | 指向同一个 T0 目录 |
| 草稿模型目录 | 单独写 D1，退出后删除 | 单独写 D0，退出后删除 |
| 需要保留的结果 | 记录 D1 的冷加载结果 | 记录 D0 的初始结果，发送 D1 后对照冷加载结果，再发送 D0 对照初始结果 |

1. **`weight_source.py`**　将草稿模型写盘和配置覆盖从 `FixedRandomWeightSource.write_checkpoint()` 拆出。主模型沿用原始配置和启动覆盖，草稿模型将自己的覆盖值写入各自的 `config.json`。普通 Target 的写盘路径保持不变。
2. **`reference_check.py`**　`draft_serve_args()` 显式接收草稿模型目录，替换当前由 `checkpoint / "draft"` 拼接的路径。两个服务的主模型路径相同，`--speculative-config` 分别指向 D1、D0。
3. **`draft.py`**　`run_draft_weight_transfer()` 分别构造 T0、D0、D1。外层用 `fixed_startup_checkpoint()` 管理 T0，内层依次准备 D1 和 D0。先退出参考服务，再启动在线服务。异常退出也要回收临时目录，不跨用例缓存。
4. **验证收益和覆盖。** 先用 EAGLE3 对照改造前后的 T0 写盘次数、总写入字节、准备时间和端到端耗时，再覆盖 DFlash 及已有 IPC、HCCL 组合。故意漏发 D1 或恢复时重发 D1，确认相应轮次失败。保留 3.6 的逐 rank 检查和原有跳过策略。若没有可复现的收益，保留现有流程。

### 4.5 阶段五 · 统一 Target 更新与逐轮校验（#28621，草稿）

1. **声明序列。** `pytest_model_cases()` 增加 `update_sequence`。删除 IPC 的 `distinct_updates` 和 HCCL 根据 `reload_mode` 推算轮次的分支。一个序列仍是一个 pytest 用例。
2. **准备对照。** 权重源通过 `SyntheticWeightSource` 提供种子和写盘方法，`_SampledWeightSource` 承接阶段三的采样逻辑。`reference_check.py` 的 `run_target_weight_transfer()` 按不同种子取得冷加载基线，检查结果可区分，再启动唯一的在线服务。第三轮恢复 A 复用 R(A)，仍要重新发送 A。
3. **分工执行。** `npu_ipc.py` 和 `hccl.py` 分别提供 `transfer_context` 和 `send_update()`。公共循环只控制种子、暂停、发送和校验。保留 IPC 的分步唤醒和同步、HCCL 广播成功后的恢复，以及 MXFP8 的附加检查。
4. **验收失败路径。** 除正常序列外，按 3.5 验证第二轮错发 A 时立即停止，检查 IPC 对端退出和 HCCL 引擎关闭。Draft 保留原有独立更新流程。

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

本章使用阶段五的目标接口。以一个使用默认权重源的 Qwen 纯文本模型为例。假设它从顶层 `num_hidden_layers` 缩模，测试组合和轮次与 Qwen3.5 BF16 的 IPC unpacked 组相同。**这个例子只改两个文件。**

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

在 `ipc/target/test_qwen_ipc.py` 导入 `NEW_QWEN_CASE`，将它追加到已有 unpacked 组的 `model_cases`。以下展示阶段五的完整分组。阶段二只传前三个参数，现有主线的入口见 2.1。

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

修订记录 · 2026-12-29　核对主线八步流程、模型配置和组合限制，补充五个阶段的文件改动、依赖关系和验收条件。

修订记录 · 2026-12-28　图解 MiniMax M3 参数布局转换，说明 IPC 与 HCCL 训练端的设备分工及 MXFP8 附加检查。
