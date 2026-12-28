# Weight Transfer E2E 重构设计

**新增模型通常只需声明 `WeightUpdateModelCase` 和测试组合。** 公共代码负责生成权重、执行传输和校验推理。模型有特殊需求时，只为对应步骤提供适配。

本文对应 RFC `#27539`，只涉及 Weight Transfer E2E 测试。生产接口、支持的传输组合和 CI 跳过策略保持不变。

## 1. 主线现状

### 1.1 Qwen3.5 的 IPC 和 HCCL 调用流程

测试要证明**在线更新后的推理结果与独立服务从文件加载相同权重的结果一致**。后者称为冷加载参考。在线服务先用占位权重（dummy）启动，初始输出只用于检查首次更新是否生效。

以 Qwen3.5 BF16 的 unpacked + direct 为例。A、B 是用不同种子生成的两套完整权重。两条链路都使用 direct，发送顺序却不同。

测试入口位于 `tests/e2e/pull_request/two_card/rlhf/weight_transfer/`，公共代码位于 `tests/e2e/common/rlhf/weight_transfer/`。

| 入口文件与测试函数 | 执行器 | 设备与轮次 |
| --- | --- | --- |
| `ipc/target/test_qwen_ipc.py` 中的 `test_npu_ipc_weight_transfer_transaction()` | `npu_ipc.py` 中的 `run_npu_ipc_weight_transfer_transaction()` | 训练端与 TP2 推理服务共用两张卡，A → A |
| `hccl/target/test_qwen_hccl.py` 中的 `test_hccl_weight_transfer_transaction()` | `hccl.py` 中的 `run_hccl_weight_transfer_transaction()` | 训练端和 TP1 推理服务各用一张卡，A → B → A |

![现状。Qwen3.5 BF16 在 IPC 和 HCCL 中的八个步骤及主要函数](assets/e2e/qwen35-current-flow.png)

**训练端在哪里运行？** 两条链路都由 `weight_transfer_servers()` 先取得冷加载参考，再启动在线推理服务。第 06 步的区别在于训练端如何使用设备。

- **HCCL**　pytest 进程在第二张卡上调用 `create_hccl_trainer()`。训练端与第一张卡上的 TP1 推理端建立 HCCL 通信组，不再拉起训练进程。
- **IPC**　TP2 推理端占用两张卡。pytest 进程负责第一张卡，`mp.spawn()` 启动 `_ipc_trainer_peer()` 负责第二张卡。两个训练进程通过 Gloo 汇总句柄，各自在本地生成权重。

### 1.2 跟踪一份权重，从参数名到推理结果

pytest 收集时只确定用例参数。执行时，`make_weight_source()` 读取 `text_config`，在 meta 设备构造无实际权重的模型，取得参数和 Buffer 的名称、形状和类型。下面跟踪第 0 层的 `gate_up_proj`，展开后只看**专家 0 的 gate 投影**。

![Qwen3.5 数据变化。一个融合参数展开为 512 条记录，取出专家 0 的 gate 权重，按种子生成、写盘或传输，最后比较三轮推理结果](assets/e2e/qwen35-weight-data.png)

图中形状取自 Qwen3.5-35B-A3B 的文本配置。用 `s` 和 `s + 1` 表示 A、B 的种子。张量元素、生成文本和对数概率均为示意值。

- **展开布局**　256 个专家各有 gate、up 两个投影，共 512 条 `ParamMeta`。每条只记录名称、形状和类型，实际张量在写盘或发送时才生成。
- **生成与传输**　`fixed_startup_checkpoint()` 准备参考文件，`iter_full()` 发送时按相同规则生成张量。IPC 通过句柄还原张量，HCCL 通过广播接收张量，最终都把 `(name, tensor)` 交给 `load_weights()`。
- **推理校验**　第二轮应使用 B。如果仍使用 A，即使都生成“甲乙”，第二个 token 的对数概率也会从预期的 `-0.73` 变成 `-0.18`。`generation_signature()` 记录文本和逐 token 对数概率，因此能检出这次错误。

### 1.3 各步骤的模型差异

模型差异主要集中在**测试组合、权重生成和推理校验**。同一后端的通信流程可以复用。例如，Step5 在 CPU 上生成权重，发送时仍沿用公共 IPC 流程。

| 图中步骤 | 要解决的问题 | 现有模型如何处理 |
| --- | --- | --- |
| 01 选择组合 | 在哪些设备上测哪些组合？ | Qwen3.5 BF16 覆盖 IPC 和 HCCL，Qwen3.8 只测 IPC 的 unpacked + layerwise。Step5、DeepSeek V4 BF16 和 Qwen3.5 MXFP8 限 A5 |
| 02–03 获取布局 | 从哪里获得参数和 Buffer 的名称、形状、类型？ | Qwen3.5、GLM-5.1 走默认构造。GLM-5.3 Flash 缺少自动映射，需自定义构造。Step5 在子进程建模。Kimi K3 / K3.1 直接算形状，DeepSeek V4.1 读分片头 |
| 03 对齐布局 | 模型参数如何对应到权重文件？ | Qwen 和 Kimi K3.1 补语言模型前缀。GLM-5.3 Flash 拆分 KDA 卷积，MiniMax M3 / M3.1 Flash 拆分融合权重。DeepSeek V4 修正专家宽度，Vision 另补视觉参数 |
| 04–05 准备权重 | 哪些值需要特殊生成或保存？ | Qwen3.8 的 PLE 哈希常量不随种子变化。Step5 和 DeepSeek V4.1 在 CPU 采样，后者还为 Engram 表写出分片索引。Qwen3.5 MXFP8 将指定投影量化并保存缩放因子 |
| 05–08 推理校验 | 如何让推理覆盖特殊权重？ | Kimi K3.1、MiniMax 用长输入触发稀疏注意力。DeepSeek V4 Vision、Step5 增加图片请求。Qwen3.5 MXFP8 在首次更新后才推理，HCCL 还检查图复用及权重和缩放因子的地址 |
| Draft 独立流程 | 只更新草稿模型时要处理哪些参数？ | Qwen3 EAGLE3 / DFlash 与主模型共享嵌入和输出头，DFlash 另查派生投影。DeepSeek V4 MTP / DSpark 将首层映射到 `mtp.0.*`，分别补齐预测层参数 |

现有 packed 用例因跨分块加载顺序问题（`#18726`）跳过，DeepSeek Draft 因已有 CI 失败（`#20205`）按文件跳过。跳过的组合不计为通过。

## 2. 重构方式

入口声明测什么，权重源决定生成什么，公共循环判断每轮是否成功，后端负责传输和资源释放。下文的步骤编号对应第一章流程图。

### 2.1 步骤 01 · 在测试入口声明有效组合

**现状与问题**　`full_transfer_matrix`、Qwen 包装函数和外层装饰器分别决定部分组合。只看入口很难看出 Qwen3.5 BF16 的 unpacked 覆盖两种重载方式，而 packed 只声明 layerwise。直接交叉展开会多出 packed + direct。

**方案**　去掉隐式分组和模型专用包装函数。IPC、HCCL 各自选择执行器和支持的组合，公共函数只展开声明的组合，生成用例 ID 和标记。

- **Target**　每组向 `pytest_model_cases()` 传入 `model_cases`、`packed_modes`、`reload_modes`。GLM、MiniMax 和 DeepSeek V4 Vision 的 IPC 显式传 `auto`，避免继承父进程的设置。
- **Draft**　`pytest_draft_model_cases()` 为 IPC 展开模型，HCCL 还展开打包方式并保留 ACLGraph 标识。
- **跳过规则**　整个 Target 模型不适用时使用 `skip_reason`。只影响某个组合或文件的限制留在对应范围内。

#### 哪一层指定 `backend`

Target 的测试文件通过调用 IPC 或 HCCL 执行器选择后端。`pytest_model_cases()` 只展开组合，无需再传 `backend`。这样可以避免收集时声明 HCCL，执行时却调用 IPC。

- **在线服务**　`npu_ipc.py` 和 `hccl.py` 分别向公共服务逻辑传入 `"npu_ipc"` 和 `"hccl"`。阶段二经 `weight_transfer_servers()`，阶段五经 `run_target_weight_transfer()`，最终都由 `live_update_serve_args()` 写入 `--weight-transfer-config`。冷加载参考服务不配置传输后端。
- **Draft 收集**　`pytest_draft_model_cases()` 根据后端决定返回 `case` 还是 `(case, packed)`，并检查打包配置。删掉这个判断会丢失入口约束。

### 2.2 步骤 02–05 · 统一从参数清单生成权重

#### 2.2.1 构造参数清单（阶段三扩展方案，待实现）

`make_weight_source()` 默认创建 `FixedRandomWeightSource`。只有默认流程无法提供所需权重时，才通过 `weight_source_factory` 指定其他实现。以下调整限定在默认布局构造路径。继续使用同一个 `WeightUpdateModelCase`，暂不引入 `CheckpointLayout` 或模型专属的 Case 子类。

**问题**　`FixedRandomWeightSource.__init__()` 在展开前改前缀、展开后改名。GLM 的模型构造还负责拆卷积，Vision 和 Draft 又分别提供了追加和改写参数列表的入口。新增模型时，同一种转换有多处可选。

下图放大第一章的步骤 02–03，图内独立编号。沿中列看 MiniMax M3 第 3 层的 `gate_up_proj` 如何拆成 16 条记录，再跟踪专家 0 的 gate 投影。右列是同一步骤的其他处理方式，橙色标记对应下方计划。

![MiniMax M3 的参数布局转换。左列是方法，中列追踪一条融合参数的名称、形状和数量，右列列出其他模型的差异](assets/e2e/minimax-m3-parameter-layout.png)

图中第 07、08 步分别计算形状和名称，两者都读取展开后的原名。修正专家宽度时仍需识别 `gate_proj`，不能把改名后的 `w1` 传给 `resize_expert_shape()`。

**修改计划**　`case.py` 声明配置，`checkpoint_adapters.py` 实现局部转换，`weight_source.py` 负责调用顺序。以下四项可独立提交。

| 调整 | 具体改法 | 必须保持的行为 |
| --- | --- | --- |
| 1. 统一名称转换 | 删除 `checkpoint_model_prefix`。Qwen3.5 和 Qwen3.8 共享前缀转换，MiniMax 将前缀处理并入已有的 `checkpoint_name_map` | 参数先展开，再用展开后的原名修正形状，最后改名。Buffer 和固定值字典使用同一映射。Qwen 的 `lm_head.weight` 保持原名 |
| 2. 分离 GLM 构造与拆分 | `meta_model_builder` 只构造文本骨干和输出头。将 KDA 的 `conv1d.weight` 拆为 Q、K、V 的逻辑移至 `checkpoint_param_expander`，其他参数复用通用展开 | 对照原模型注册顺序，检查三个卷积相对其他参数的位置。若原位展开改变顺序且无法简单保持，保留原构造方式 |
| 3. 统一整表适配 | 删除 `extra_param_builder`。DeepSeek V4 Vision 通过 `checkpoint_parameter_adapter` 在已有列表末尾追加视觉参数。Draft 继续用它筛选、增删和调整参数 | 追加项已使用最终名称，不再改名。保持视觉参数的追加顺序及 `bias_vl` 的 FP32 类型 |
| 4. 明确调用顺序 | 将嵌套推导式改为先遍历原始参数、再遍历展开结果的循环。补全整表适配函数的输入和返回类型 | 单参数展开只处理名称和形状。合并 Buffer 后才执行整表适配，最后检查列表非空、名称唯一并按原顺序生成 `ParamMeta` |

**为什么必须先展开？** MiniMax 的融合参数以 `.mlp.experts.gate_up_proj` 结尾。先改成 `.block_sparse_moe.` 会让通用展开函数无法识别它。正确顺序是先拆出 `.mlp.experts.0.gate_proj.weight`，再映射为 `.block_sparse_moe.experts.0.w1.weight`。

**验收**　逐项对照改造前后的有序 `ParamMeta`、固定 Buffer 和同种子张量内容。保持分片索引及相同打包配置下的分块边界一致。对 Qwen3.5 MXFP8 还要核对最终名称匹配到的量化投影。只比较参数数量或名称集合会漏掉顺序变化。

#### 2.2.2 按清单生成张量（阶段三草稿）

**现状与问题**　默认权重源、DeepSeek V4.1 和 Step5 都能提供有序的 `ParamMeta`，却各自维护遍历和采样逻辑。即使种子相同，CPU 和 NPU 的随机序列也不同。若 Step5 写盘和发送时使用的采样设备不同，参考服务和在线服务就会拿到不同权重。

**方案**　阶段三在 `weight_source.py` 中用 `_SyntheticWeightSource` 共享遍历和取值规则。写盘与发送按相同的参数全名、种子和采样设备生成张量，只有传输时才按需搬到训练端设备。

| 环节 | 公共方法 | Step5 的局部处理 |
| --- | --- | --- |
| 获取布局 | `metadata` 提供有序的 `ParamMeta` | `_step5_meta_layout()` 在独立进程获取布局 |
| 生成张量 | `_make_tensor()` 优先取固定 Buffer 或常量，其余交给 `_sample_tensor()` | 在 CPU 采样，指定归一化参数后缀和固定值 |
| 准备文件 | `_prepare_checkpoint_dir()` 创建目录并复制配置、分词器文件 | 写入缩减后的配置和分片索引 |
| 遍历与发送 | `_iter_tensors()` 按顺序生成，`iter_full()` 提供发送所需的张量 | 直接用 CPU 张量写盘，发送时搬到 NPU |

MXFP8 复用 BF16 权重源，在 `MXFPWeightSource` 内完成量化。公共采样方法无需判断模型名称。

### 2.3 步骤 04 · 把更新轮次从后端判断改为用例参数

**现状与问题**　IPC 用 `distinct_updates` 在 A → A 和 A → B 之间选择。HCCL 在服务启动前根据请求的 `reload_mode` 决定轮次。只有显式传入 `direct` 才执行 A → B → A，其余都执行 A → A。

**HCCL 能用 `auto`，为什么还显式指定重载模式？** HCCL 负责传输，vLLM 在运行时选择加载路径。用 `auto` 替换 `direct`，即使最后走了 direct，测试也只会重复发送 A，失去切换到 B 再恢复 A 的检查。因此阶段二保留两种显式模式，分别覆盖 direct 和 layerwise。

**方案**　阶段五用 `update_sequence` 独立声明每轮相对初始种子的偏移量，去掉 IPC 的 `distinct_updates` 和 HCCL 按重载模式选择轮次的分支。整个序列在同一个在线服务中执行。以下是第一章两组用例在阶段五的声明。

```python
# ipc/target/test_qwen_ipc.py 中的 unpacked 组，图中选 direct
pytest_model_cases(
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("layerwise", "direct"),
    update_sequence=(0, 0),
)

# hccl/target/test_qwen_hccl.py 中的 unpacked direct 组
pytest_model_cases(
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("direct",),
    update_sequence=(0, 1, 0),
)
```

例如，`reload_modes=("auto",)` 配合 `update_sequence=(0, 1, 0)` 时，无论实际采用哪条加载路径，都会发送 A → B → A。**第三轮必须重新发送 A，但可以复用第一轮的冷加载参考。** 这个组合仅用来说明接口，现有 CI 未新增 HCCL auto 用例。

| 测试组合 | 偏移量 → 实际发送 | 能检出的错误 |
| --- | --- | --- |
| Qwen3.5 BF16 的 IPC（layerwise 和 direct）及 HCCL layerwise | `(0, 0)` → A → A | 同一份权重再次加载后输出发生变化 |
| Kimi K3 / K3.1、DeepSeek V4 BF16 的 IPC | `(0, 1)` → A → B | 第二轮仍在使用 A |
| Qwen3.5 BF16 的 HCCL direct | `(0, 1, 0)` → A → B → A | 切换到 B 失败，或切回 A 后仍残留 B 的影响 |

### 2.4 步骤 05–08 · 统一逐轮校验，保留后端发送时序

**现状与问题**　IPC 在两轮结束后调用 `assert_weight_update_matches_reference()` 集中比较，即使第一轮加载错误，仍会执行第二轮。HCCL 每轮立即比较，两个后端各自维护参考结果和断言。

**方案**　由 `reference_check.py` 中的 `run_target_weight_transfer()` 管理参考服务、在线服务和逐轮校验。后端提供发送操作，保留各自的同步和清理逻辑。

1. **准备参考**　按种子获取独立冷加载结果。模型、量化范围、种子、显存预算、并行度、设备和服务环境相同时才复用。若有 A 和 B，先确认两者的输出可区分。恢复 A 时复用原参考。
2. **检查初始状态**　在线服务以 dummy 启动。普通用例先确认初始结果与首轮参考不同。MXFP8 的缩放因子尚未初始化，首次更新后再推理。
3. **逐轮发送**　切换种子、暂停调度，调用后端提供的 `send_update()`。IPC 进入二级休眠，先唤醒权重，完成传输和双端同步后再唤醒 KV Cache。HCCL 在发送成功后恢复调度。
4. **立即校验**　调用 `generation_signature()` 比较文本和逐 token 对数概率。结果不符就停止，IPC 清理可能正在等待同步的对端进程，HCCL 关闭训练端引擎。

**Qwen3.5 MXFP8 的 HCCL 附加检查**　用例在服务启动前启用 worker 扩展。`check_graph_reuse` 要求每轮推理都重放已有计算图，且没有重新捕获。`snapshot_method="snapshot_mxfp8_projection"` 对比更新前后同一个投影的权重和缩放因子地址。地址稳定只能说明存储位置没有改变，权重是否生效仍要看推理结果。

A → A 能检查重复加载的稳定性。若第二轮漏写，输出仍可能符合预期。需要检测旧权重重放时，应选择包含 B 的序列。

### 2.5 步骤 05 · 复用 Draft 的主模型文件（待验证）

**现状与问题**　`draft.py` 为参考服务写出 T0 + D1，为在线服务写出 T0 + D0。只有草稿模型 D0、D1 的权重不同，主模型 T0 却生成并写盘两次。

**方案**　同一用例内只生成一次 T0 文件，供两套 checkpoint 只读复用，分别准备 D0 和 D1。两个服务仍独立启动和退出，保持冷加载对照有效。

## 3. 设计范围与合入状态

| 阶段 | 对应 PR | 验收重点 |
| --- | --- | --- |
| 一 · 模型配置与元数据 | `#26932` 已合入 | GLM 构造独立适配，复用 vLLM `ParamMeta`，保持名称、形状、类型和权重内容一致 |
| 二 · 统一测试入口 | `#27814` 草稿 | 保留 Target 和 Draft 的组合、顺序、标记和跳过原因，说明用例 ID 变化 |
| 三 · 统一权重生成 | `#27263` 草稿 | 固定种子下写盘和发送的权重一致。2.2.1 的布局精简另行验证，未包含在该草稿中 |
| 四 · 减少重复准备 | 方案待验证 | 复用只读文件后仍能检出错发和漏写，比较写盘量与端到端耗时 |
| 五 · 统一轮次与校验 | `#28621` 草稿 | 轮次独立于重载模式，误用旧权重时当轮失败，恢复 A 时重新发送 |

实机验证覆盖仓库指定的 vLLM 主线版本和发布版本。IPC、HCCL 分别记录 packed 和 unpacked 的通过、跳过与未测情况，具体结果随对应 PR 维护。

## 4. 重构后的公共流程与模型适配

**普通模型沿左侧公共流程执行。** 右侧标明配置和特殊处理的归属。入口决定测试组合，模型配置决定权重内容。后端只负责设备、通信和资源释放。

![目标流程。左侧是统一的八个步骤，右侧是模型配置、布局、权重源和后端的职责](assets/e2e/qwen35-unified-flow.png)

| 差异 | 优先复用的位置 | 何时才增加局部实现 |
| --- | --- | --- |
| 缩模、输入、启动参数 | `case.py` 的 `hf_overrides`、`prompts`、`image_prompt`、`extra_server_args` | 数值和配置变化只改用例数据 |
| 获取原始布局 | 用 `meta_config_attribute` 选择子配置，默认通过 `AutoModelForCausalLM` 建模 | 缺少自动映射时使用 `meta_model_builder`。能直接推导形状且无需从模型读取 Buffer 时，使用 `checkpoint_shape_builder` 跳过建模 |
| 转换参数布局 | `checkpoint_adapters.py` 中的已有转换函数 | 单项拆分用 `checkpoint_param_expander`，改名用 `checkpoint_name_map`，调整完整清单用 `checkpoint_parameter_adapter` |
| 固定值、布局来源、量化 | `weight_source.py` 的默认权重源与公共采样方法 | 仅固定 Buffer 不同就继承默认权重源并覆盖 `_fixed_buffer_values()`。用 `weight_source_factory` 选择权重源，继续复用公共遍历 |
| 通信、显存、校验 | `npu_ipc.py`、`hccl.py`、`reference_check.py` | 新模型沿用后端时序和判据。确有新观察项时，按需启用独立检查 |

Draft 保留 `draft.py` 的独立流程。冷加载 T0 + D1，在线启动 T0 + D0，记录 D0 后执行 D0 → D1 → D0。每个 rank 都要验证主模型不变、草稿模型的权重与提议 token 匹配、参数地址稳定且计算图实际重放。二级休眠会丢弃两个模型的权重，因此 Draft 不使用它。

## 5. 新增模型如何接入 CI

以下按重构后的接口说明。**新模型独立声明配置，测试组合相同时复用已有入口。** 以新增一个 Qwen 系列纯文本模型为例。假设它支持默认权重源，层数由顶层的 `num_hidden_layers` 控制。模型仓库名为占位符。

**第一步，在 `case.py` 新建 `WeightUpdateModelCase`。** 填写用例 ID、模型路径和该模型的缩模配置，其余字段沿用默认值。

```python
NEW_QWEN_CASE = WeightUpdateModelCase(
    id="qwen-new-text",
    model="org/qwen-new-text",
    hf_overrides={"num_hidden_layers": 4},
)
```

本例直接声明独立配置，避免带入 Qwen3.5 特有的 `text_config` 和 `model.language_model.` 权重前缀。

**第二步，在 `ipc/target/test_qwen_ipc.py` 导入 `NEW_QWEN_CASE`。** 本例与第二章的 Qwen3.5 IPC unpacked 组使用相同的重载模式和更新序列，只需将新模型加入该组的 `model_cases`。

```diff
-    model_cases=(QWEN35_CASE,),
+    model_cases=(QWEN35_CASE, NEW_QWEN_CASE),
```

预期只新增 layerwise 和 direct 两个 IPC 用例，均执行 A → A。packed 和 HCCL 用例保持不变。若重载模式或更新序列不同，单独调用 `pytest_model_cases()` 声明一组。

![新增模型的接入决策。依次判断是否需要布局转换、特殊权重源或新测试文件](assets/e2e/model-onboarding.png)

- **新增 Draft**　在 `case.py` 用 `DraftWeightUpdateCase` 绑定主模型、草稿模型和推测方法，加入 `ipc/draft/` 或 `hccl/draft/` 的 `pytest_draft_model_cases()`。
- **新增测试文件**　在 `.github/workflows/configs/estimated_times.yaml` 的 `estimated_times` 下登记完整路径和预计秒数。复用已有文件时保留其耗时配置。
- **仅支持 A5**　优先复用已调度到 A5 的文件。新建专用文件时，在 `.github/workflows/configs/test_config.yaml` 的 `runner_mapping` 下设置与卡数匹配的 `default` 分区并注明原因。
- **提交前核对**　用 `python -m pytest --collect-only -q tests/e2e/pull_request/two_card/rlhf/weight_transfer` 检查只增加预期节点。按实际支持的后端和打包方式验证更新后的推理结果，分别记录通过、跳过与未测组合。

---

修订记录 · 2026-12-28　图解 MiniMax M3 参数布局转换，说明 IPC 与 HCCL 训练端的设备分工及 MXFP8 附加检查。
