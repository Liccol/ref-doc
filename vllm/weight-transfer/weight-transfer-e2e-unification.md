# Weight Transfer E2E 重构设计

**重构目标**　让新增模型只声明权重布局、特殊取值和测试组合。公共代码负责生成权重、准备参考结果和逐轮校验。IPC 与 HCCL 各自管理通信和显存。

**设计基线**　前半部分的流程图和代码定位基于 [#26932 的 53f221fd7](https://github.com/Liccol/vllm-ascend/tree/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer)。当前进度见[重构方案](#重构方案)和[验证记录](#整改进度)。关联 [RFC #27539](https://github.com/vllm-project/vllm-ascend/issues/27539)。等价重构保持生产接口、测试覆盖和跳过策略不变。单服务方案单独评估。

[用例与覆盖](#用例与覆盖) · [主流程](#主流程) · [模型差异](#模型差异) · [重构方案](#重构方案) · [落地与验收](#落地与验收) · [实测记录](#整改进度) · [上游对照](#6-vllm-权重更新测试设计调研)

## 用例与覆盖

**更新成功的判据是推理用上了本轮权重。** 假设第二轮应加载 B，却重放了 A。即使接口返回成功，只要 A、B 的冷加载结果可区分，在线结果就会暴露错误。Draft 还要证明更新没有改动主模型。下文用 A、B 表示两份权重，T0 表示固定的主模型，D0、D1 表示更新前后的 Draft 权重。

| 测试对象 | 更新前 | 更新动作 | 通过条件 |
| --- | --- | --- | --- |
| Target 主模型 | 独立服务从 checkpoint 得到参考结果；在线服务以 dummy 权重启动 | 更新完整主模型，随后在同一在线服务推理 | dummy 与参考可区分。每轮文本、逐 token logprob 及适用的图片请求与对应冷加载结果一致 |
| Draft 推测模型 | 在线服务同时加载 T0 和 D0，另一个服务冷加载 T0 和 D1 | 只更新 Draft，先 D1 再恢复 D0 | 每个 rank 的目标权重不变，Draft 摘要和提议匹配对应参考，参数地址、派生张量和图复用满足约束 |

<details>
<summary>代码导航 · 测试入口与六组公共模块</summary>

[测试入口](https://github.com/Liccol/vllm-ascend/tree/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/pull_request/two_card/rlhf/weight_transfer)按后端、角色、模型组织。以下文件均位于 `tests/e2e/common/rlhf/weight_transfer/`。先从测试函数读到 runner，再跟进它调用的数据和校验函数。

| 文件 | 现有职责 | 重构后保留的职责 |
| --- | --- | --- |
| [case.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/case.py#L35-L94) | 模型配置、适配函数、启动参数、pytest 组合 | 模型声明和参数展开。后端文件显式选择组合 |
| [checkpoint_adapters.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L29-L162) | 参数改名、专家展开、特殊 meta 模型及 Draft 布局 | 只描述 checkpoint 差异，不启动服务 |
| [weight_source.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L247-L389) | 取资源、建立布局、生成张量、写盘、计算 packed 容量 | 不同布局生产者共用有序遍历、采样及写盘工具 |
| [reference_check.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L134-L188) | 启动参考服务、缓存签名、生成推理结果、采集 worker 状态 | 管理观测条件和通用断言，不决定后端时序 |
| [npu_ipc.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L123-L240) / [hccl.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/hccl.py#L51-L116) | trainer 初始化、权重发送、调度控制、逐轮验证 | 各自持有设备和通信资源，共享轮次描述与结果校验 |
| [draft.py](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/draft.py#L137-L275) | 构造主辅模型对，控制更新角色，验证隔离、地址和图 | 保持独立事务，复用观测与快照计算 |
</details>

### 现有测试矩阵

main 配套与 v0.35.0 均收集到 **29 个节点**（Target 17、Draft 12），其中 11 个默认跳过。其余 18 个为可执行节点，实际通过情况见[实测记录](#整改进度)。

| 入口 | 组合 | 收集 / 默认跳过 |
| --- | --- | --- |
| Target · Qwen3.5 | IPC、HCCL 各有 unpacked × direct/layerwise 和 packed × layerwise | 6 / 2 |
| Target · Qwen3.8、Kimi-K3、Step5 | 各 1 个 IPC unpacked，Kimi 显式使用不同权重，Step5 需要 Ascend 950 | 3 / 0 |
| Target · GLM-5.1、5.3 Flash、MiniMax M3、M3.1 | 各 1 个 IPC unpacked，沿用各自 runner 配置 | 4 / 0 |
| Target · DeepSeek V4.1、V4 Vision | V4.1 的 IPC unpacked 分 direct/layerwise；Vision 的 IPC 分 packed/unpacked | 4 / 1 |
| Draft · Qwen3 EAGLE3、DFlash | 每种架构有 IPC unpacked 和 HCCL unpacked/packed | 6 / 2 |
| Draft · DeepSeek MTP、DSpark | 每种架构各 3 个节点，保留独立限制 | 6 / 6 |

## 主流程

从 [test_qwen_ipc.py:18–23](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L18-L23) 的 Qwen3.8 用例开始。收集时，[pytest_model_cases()](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/case.py#L691-L699) 展开测试参数。执行时，测试函数调用 [IPC runner](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L123-L130)，由它调用 [make_weight_source()](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1120-L1127) 创建权重源。

**权重源先列出要生成的权重。** [Qwen38WeightSource](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L454-L479) 继承 [公共构造流程](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L264-L334)，只重写 PLE 常量初始化。第 04 步结束时，ParamMeta 已列出每个张量的名称、类型和形状，特殊 Buffer 已就绪。第 05 步按清单生成权重并写盘，供参考服务正常加载。第 09 步用同一套规则重新生成并发送权重，最后比对两条路径的推理结果。

长图保留第一阶段基线。第二阶段 [#27814](https://github.com/vllm-project/vllm-ascend/pull/27814) 已将图中第 01 步的 Qwen 包装函数替换为直接调用 `pytest_model_cases()`，见[入口改动](#第二阶段统一测试入口)。

图中深蓝色横条标明五个阶段及其产物。沿左侧读调用顺序，向右看模型和后端差异。编号 01–10 与下方的模型差异表对应。

[查看高清长图](assets/e2e/qwen38-call-flow.png) · [矢量图](assets/e2e/qwen38-call-flow.svg) · [编辑 draw.io 源文件](assets/e2e/qwen38-call-flow.drawio) · [按步骤查模型差异](#模型差异)

<details>
<summary><strong>图片加载失败？展开完整流程表（含 18 个调用节点和源码位置）</strong></summary>

**一   用例收集与执行      /      产物：测试参数  ·  case、packed、reload_mode**

| Qwen3.8 IPC 主流程 | 模型与后端差异 |
| --- | --- |
| **01  收集测试用例**<br>pytest_qwen38_flash_reload_cases()<br>调用 pytest_model_cases() 展开测试组合<br><sub>test_qwen_ipc.py:18–21 · case.py:691</sub> | **Qwen3.8 只测一种组合**<br>IPC 传输，不打包，按层重载<br>Qwen3.5 还覆盖 HCCL 和直接重载<br><sub>case.py:679–699</sub> |
| **01  执行测试用例**<br>test_npu_ipc_weight_transfer_transaction()<br>pytest 传入模型配置、打包方式和重载模式<br><sub>test_qwen_ipc.py:22–23</sub> | **Qwen3.8 的测试配置**<br>QWEN38_CASE 指定缩模规则和权重源工厂<br>这里只传入配置，尚未创建权重源<br><sub>case.py:179–215</sub> |
| **01  启动 IPC 权重更新测试**<br>run_npu_ipc_weight_transfer_transaction()<br>先为训练侧创建权重源，再准备参考结果<br><sub>npu_ipc.py:123–157</sub> | **Kimi-K3 要验证不同权重之间的切换**<br>distinct_updates=True 让两轮使用不同种子<br>Qwen3.8 则重复加载同一份权重 A<br><sub>npu_ipc.py:146–155</sub> |

**二   构造权重源      /      产物：权重源、ParamMeta 清单和特殊 Buffer**

| Qwen3.8 IPC 主流程 | 模型与后端差异 |
| --- | --- |
| **02  创建模型权重源**<br>make_weight_source(case, device)<br>有专用工厂就调用，否则使用公共随机权重源<br><sub>weight_source.py:1120–1127</sub> | **Qwen3.8 只定制特殊 Buffer**<br>_qwen38_weight_source() 创建 Qwen38WeightSource<br>Step5 和 DeepSeek V4.1 各有独立的权重源<br><sub>case.py:96 / 169 / 259</sub> |
| **02  加载并精简模型配置**<br>AutoConfig.from_pretrained()<br>用 _apply_hf_overrides() 缩减测试模型规模<br><sub>weight_source.py:264–276</sub> | **Qwen3.8 只用文本配置推导权重**<br>构造时读取 text_config，缩减层数和 PLE 词表<br>推理服务保留完整架构和位置编码配置<br><sub>case.py:179–215</sub> |
| **03  构造模型结构**<br>AutoModelForCausalLM.from_config()<br>根据配置构造无实际权重的模型，暂不分配权重存储<br><sub>weight_source.py:278–290</sub> | **GLM Flash 缺自动映射，Kimi 直接算形状**<br>GLM 用 build_glm53_flash_meta_model() 构造模型<br>Kimi 用 kimi_k3_parameter_shapes() 直接计算形状<br><sub>checkpoint_adapters.py:266 / 356</sub> |
| **03  获取模型权重布局**<br>named_parameters() · named_buffers()<br>读取参数和 Buffer 的名称、形状和类型等信息<br><sub>weight_source.py:287–293</sub> | **DeepSeek V4.1 和 Step5 从哪里获取布局**<br>V4.1 从分片头读取形状，重新计算 Engram 行数<br>Step5 调用 _step5_meta_layout() 在独立进程构造模型<br><sub>weight_source.py:662 / 934 / 1038</sub> |
| **03  生成模型特有的 Buffer**<br>_fixed_buffer_values()<br>按模型规则生成特殊数据，后续直接复用<br><sub>weight_source.py:291–293</sub> | **Qwen3.8 PLE 要保证哈希寻址正确**<br>_build_layer_multipliers() 计算哈希乘数<br>同时保存各个头的词表大小和偏移量<br><sub>weight_source.py:457–479</sub> |
| **04  转换为 checkpoint 权重布局**<br>_checkpoint_name() → checkpoint_param_expander()<br>按存储格式拆分融合参数、改名并调整形状<br><sub>weight_source.py:295–311</sub> | **GLM Flash 与 MiniMax 的拆分规则不同**<br>GLM 将 KDA 卷积拆成 Q、K、V 并映射名称<br>MiniMax 单独拆分稠密层和共享专家的权重<br><sub>checkpoint_adapters.py:255–294</sub> |
| **04  生成完整的权重清单**<br>ParamMeta(name, dtype, shape)<br>补充参数和 Buffer，检查重名，按序列出权重<br><sub>weight_source.py:312–334</sub> | **Vision 补充参数，Draft 调整整张清单**<br>deepseek_v4_vision_params() 补入视觉参数<br>Draft 省略共享参数，补充自己的投影或预测头<br><sub>checkpoint_adapters.py:87–212</sub> |

**三   准备参考结果      /      产物：临时 checkpoint 和参考推理结果 R(A)**

| Qwen3.8 IPC 主流程 | 模型与后端差异 |
| --- | --- |
| **05  准备参考模型的权重文件**<br>reference_signature() → fixed_startup_checkpoint()<br>未命中缓存时创建临时目录，准备配置和分词器<br><sub>reference_check.py:134–188 · weight_source.py:1132</sub> | **Qwen3.8 将权重分片写入磁盘**<br>write_checkpoint() 调用 _write_sharded_safetensors()<br>按 2 GiB 的分片上限写入权重并生成索引<br><sub>case.py:214 · weight_source.py:426–439</sub> |
| **05  生成随机权重并保存**<br>iter_full() → __iter__() → _make_tensor()<br>按参数名和种子生成权重，特殊 Buffer 直接复用<br><sub>weight_source.py:363–393</sub> | **Step5 写盘时不占用 NPU 存放权重**<br>_cpu_tensors() 在 CPU 上逐个生成张量<br>在线发送时才由 iter_full() 搬到 NPU<br><sub>weight_source.py:1091–1105</sub> |
| **06  获取正确的推理结果**<br>generation_signature()<br>从文件正常加载模型，记录文本和逐 token 对数概率<br><sub>reference_check.py:134–188 / 213–258</sub> | **Kimi-K3 为两份权重分别获取参考结果**<br>先获取 R(B)，再获取 R(A)，两者应可区分<br>才能发现第二轮误用了第一轮权重<br><sub>npu_ipc.py:146–157</sub> |

**四   启动待更新服务      /      产物：在线模型、更新前的输出和传输引擎**

| Qwen3.8 IPC 主流程 | 模型与后端差异 |
| --- | --- |
| **07  启动待更新的推理服务**<br>weight_transfer_servers() → rlhf_server()<br>用占位权重 dummy 启动，记录更新前的输出<br><sub>reference_check.py:276–305</sub> | **Draft 需要保留主模型**<br>run_draft_weight_transfer() 同时加载主模型和 Draft<br>记录初始状态，以便恢复后比对<br><sub>draft.py:137–224</sub> |
| **08  初始化权重传输环境**<br>_ipc_trainer_peer() · trainer_init()<br>启动训练进程、建立通信组并初始化传输引擎<br><sub>npu_ipc.py:69–109 / 165–190</sub> | **HCCL 使用独立训练卡**<br>create_hccl_trainer() 初始化训练端<br>IPC 则由训练进程与推理进程共用设备<br><sub>hccl.py:98–118</sub> |

**五   权重更新与验证      /      产物：每轮推理结果和校验结论**

| Qwen3.8 IPC 主流程 | 模型与后端差异 |
| --- | --- |
| **09  生成并发送新权重**<br>post_control() → engine.send_weights()<br>暂停推理，释放显存，唤醒权重后按相同规则生成并发送<br><sub>npu_ipc.py:192–208</sub> | **Draft 只更新指定模型**<br>_send_draft_ipc_update() 只发送 Draft 权重<br>避免深度休眠丢弃主模型权重<br><sub>npu_ipc.py:253–258</sub> |
| **09  恢复推理并记录结果**<br>empty_cache() → barrier() → 唤醒 KV Cache<br>两端释放临时显存后，用相同输入再次推理<br><sub>npu_ipc.py:215–224</sub> | **DeepSeek Vision 和 Step5 要验证视觉权重**<br>generation_signature() 同时使用图片输入<br>仅用文本无法检验视觉部分是否正确更新<br><sub>case.py:131 / 356 · reference_check.py:213</sub> |
| **10  验证每轮更新是否正确**<br>assert_weight_update_matches_reference()<br>初始结果应与参考不同，两轮更新后均应匹配 R(A)<br><sub>reference_check.py:309–333</sub> | **DFlash 还要检查推理实际使用的派生张量**<br>snapshot_draft_context_projections() 采集摘要和地址<br>对照参考内容，确认在线存储地址保持稳定<br><sub>reference_check.py:420–440 · draft.py:249–273</sub> |

</details>

![Qwen3.8 IPC 从用例收集到逐轮推理校验，右侧为模型适配](assets/e2e/qwen38-call-flow.png)

### 为什么后端和角色要保留独立流程

- **IPC Target**　[执行位置](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L193-L239)。同一批 NPU 上既有 trainer 又有推理 worker。主进程 pause，执行 level 2 sleep，先唤醒 weights。两端同步后发送，再各自释放临时显存、再次同步，最后唤醒 KV 并推理。第二次同步确保对端也释放了显存。不能把释放动作移到 KV 恢复之后。
- **HCCL Target**　[执行位置](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/hccl.py#L66-L115)。训练卡与推理卡分开。按 seed 生成权重，pause、发送、resume 后对比本轮参考。direct 使用 A/B/A，验证从 B 恢复到 A。无须引入 IPC 的共卡内存交接。
- **Draft**　[执行位置](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/draft.py#L150-L275)。以相同 T0 构造两套组合，D0 的 seed 为 0，D1 为 1。冷加载 T0+D1 后记录参考，在线启动 T0+D0 并记录初始状态。只把 D0 改成 D1，再恢复 D0。直接复用初始观测验证恢复，不再冷启动 D0。level 2 sleep 会丢弃两个模型的权重，因此不能用于这个事务。发送失败时保持暂停，清理阶段结束图采集。

## 模型差异

以下五个阶段与长图一一对应。同一编号下的多行表示该步骤内的不同调用。

### 一、用例收集与执行

| 步骤与方法 | 模型或后端差异 | 统一方式 |
| --- | --- | --- |
| **01 收集测试用例**<br>`pytest_model_cases()` | Qwen3.5 分 IPC、HCCL，packed 只配 layerwise。Qwen3.8 只跑 IPC unpacked layerwise。Step5 的 TP2 用例在 Ascend 950 验证 | 共用参数展开，各后端显式声明有效组合，保留 ID 和跳过原因 |
| **01 执行测试用例**<br>`test_npu_ipc_weight_transfer_transaction()` | Qwen3.8 通过 QWEN38_CASE 传入缩模配置和专用工厂。 | 入口只传参，权重源由执行器创建。 |
| **01 启动 IPC 权重更新测试**<br>`run_npu_ipc_weight_transfer_transaction()` | Kimi-K3 指定 distinct_updates=True，Qwen3.8 使用默认重复更新。 | 共享 IPC 执行器，显式保留每个用例的更新策略。 |

### 二、构造权重源

| 步骤与方法 | 模型或后端差异 | 统一方式 |
| --- | --- | --- |
| **02 创建模型权重源**<br>`make_weight_source()` | Qwen3.8 继承公共权重源，Step5 和 V4.1 使用独立实现。 | 按 case 选择工厂，默认使用 FixedRandomWeightSource。 |
| **02 加载并精简模型配置**<br>`AutoConfig.from_pretrained()`<br>`_apply_hf_overrides()` | GLM-5.1 缩层、缩专家。Qwen3.5/3.8 取 text_config，3.8 缩减 PLE。[V4.1 六层用例](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/case.py#L268-L334) 在第 1 号层保留缩小的 Engram | 缩模写在 case。共用配置和 tokenizer 准备，V4.1 额外读取索引与分片头 |
| **03 构造模型结构**<br>`FixedRandomWeightSource.__init__()` | GLM-5.3 Flash 在 Transformers 5.19 缺少自动映射，用 [build_glm53_flash_meta_model()](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L266-L294) 构造骨干和 lm_head。Kimi-K3 用 [kimi_k3_parameter_shapes()](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L295-L374) 推导 KDA、MLA、MoE 形状 | 默认走 HF。缺映射时替换构造函数，能直接给出形状时跳过模型构造。GLM-5.1 沿用默认路径 |
| **03 获取模型权重布局**<br>`_read_layout()`<br>`_step5_meta_layout()` | [V4.1](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L934-L998) 筛选缩减层，从量化存储还原运行布局并计算 Engram 行数。[Step5](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1038-L1112) 在独立进程用官方代码构造模型，从 state_dict 取布局 | 保留布局来源和进程隔离，输出有序 ParamMeta。已有 checkpoint 名称的布局跳过 HF 展开 |
| **03 生成模型特有的 Buffer**<br>`_fixed_buffer_values()` | [Qwen3.8](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L454-L492) 按模型规则生成 PLE 哈希乘数、词表大小和偏移量。 | 按名称保存固定值，生成权重时直接复用。 |
| **04 转换为 checkpoint 权重布局**<br>`_checkpoint_name()`<br>`_apply_name_map()` | Qwen 添加语言模型前缀。GLM Flash 拆 KDA conv1d 的 q/k/v 并映射 HC 名称。[MiniMax M3/M3.1](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L213-L264) 拆 dense 和共享专家的 gate/up | 共用前缀、专家展开和重命名顺序。MiniMax 仅覆盖特殊拆分并检查维度整除，GLM bias 走持久化 buffer 收集 |
| **04 生成完整的权重清单**<br>`extra_param_builder`<br>`checkpoint_parameter_adapter` | [V4 Vision](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L163-L212) 补视觉参数。[EAGLE3、DFlash](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L87-L117) 省略共享参数，EAGLE3 扩大首层输入。[MTP、DSpark](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L118-L162) 把首层映射到 mtp.0，补投影及预测头 | 追加字段与整表改写分开。共享非空及重名检查，避免重复追加文本路由 buffer |

### 三、准备参考结果

| 步骤与方法 | 模型或后端差异 | 统一方式 |
| --- | --- | --- |
| **05 准备参考模型的权重文件**<br>`fixed_startup_checkpoint()` | Qwen3.8 设置 2 GiB 分片上限。 | 共用临时目录和分片工具，保留各模型的配置与索引规则。 |
| **05 生成随机权重并保存**<br>`_make_tensor()`<br>`write_checkpoint()` | Qwen3.8 分片写盘。V4.1 保留 CPU 采样、attn_sink 和整数路由规则。Step5 保留 ssmax_s 精度与常量，在线才搬到 NPU | 共用有序遍历和确定性采样。写盘与在线发送各自选择设备。 |
| **06 获取正确的推理结果**<br>`reference_signature()` | Qwen3.8 两轮共用 R(A)。Kimi-K3 先取 R(B) 再取 R(A)，两份结果必须可区分 | 按配置和 seed 复用参考，缓存未命中时才写盘并冷启动 |

### 四、启动待更新服务

| 步骤与方法 | 模型或后端差异 | 统一方式 |
| --- | --- | --- |
| **07 启动待更新的推理服务**<br>`weight_transfer_servers()` | Target 用 dummy 建立更新前基线。Draft 用真实 T0+D0 启动，另取 T0+D1 参考 | 共用推理观测，分别保留初始状态。恢复 D0 时复用初次观测 |
| **08 初始化权重传输环境**<br>`_ipc_trainer_peer()`<br>`create_hccl_trainer()` | 这一阶段按后端区分。IPC 对端也创建权重源，HCCL 用独立训练卡 | IPC 两端共用 seed 序列，通信组和设备生命周期由各后端管理 |

### 五、权重更新与验证

| 步骤与方法 | 模型或后端差异 | 统一方式 |
| --- | --- | --- |
| **09 生成并发送新权重**<br>`send_weights()` | Qwen3.8 走 A/A，Kimi-K3 走 A/B，HCCL direct 走 A/B/A。Draft 只更新指定角色。 | 共用轮次与期望结果。IPC 保留显存交接，Draft 保留 T0，不能执行双模型 level 2 休眠 |
| **09 恢复推理并记录结果**<br>`generation_signature()` | V4 Vision 和 Step5 需要图片输入。IPC 先释放临时显存，再唤醒 KV Cache。 | 复用图文请求和签名计算，按后端保留恢复顺序。 |
| **10 验证每轮更新是否正确**<br>`assert_weight_update_matches_reference()`<br>`collect_draft_observation()` | Draft 逐 rank 检查主模型、推测提议和图复用。DFlash 还要比对额外的投影张量。 | 共用张量摘要。跨服务比内容，同一在线进程内比地址。 |

## 重构方案

**先验证能否少启动一次服务，再决定是否推广。** 保留已有阶段编号，便于对照 PR 和 RFC。第二阶段收尾后，先在 Qwen3.5 IPC 上做[单服务对照实验](#单服务对照实验)。正式改动建议按 **三 → 五 → 四** 推进，每一步单独评审。实验不需要等第三阶段完成。

| 阶段 | 要解决的问题 | 推进建议与进度 |
| --- | --- | --- |
| [一、清理代码结构](#第一阶段清理代码结构删除冗余定义) | 模型配置和参数描述放在哪里？ | [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 已合入 main（`8ba0c9a10`） |
| [二、统一测试入口](#第二阶段统一测试入口) | 哪些组合会实际执行？ | [#27814](https://github.com/vllm-project/vllm-ascend/pull/27814) 已覆盖 9 个 Target 和 4 个 Draft 入口，见[双版本核对记录](#2026-12-26-第二阶段双版本核对d9d49b4b9) |
| [三、统一权重生成流程](#第三阶段统一权重生成流程) | 同一 seed 写盘和发送的权重是否一致？ | [第三阶段分支](https://github.com/Liccol/vllm-ascend/tree/3659e463f66018b631c1c1da00ed94d47f6cfabc) 只改权重源，保留模型布局与分片逻辑，实机待验 |
| [五、统一多轮更新及结果校验](#第五阶段统一多轮更新及结果校验) | 每轮发送什么，如何判定实际生效？ | [个人仓草稿 PR #3](https://github.com/Liccol/vllm-ascend/pull/3) 以第三阶段为基线。已核对组合和轮次，实机待验 |
| [四、精简准备与执行流程](#第四阶段精简准备与执行流程) | 哪些启动、写盘和观测可以省掉？ | 使用已核对的权重和断言评估服务复用。Draft 文件复用、冷启动排查可独立推进 |

实际分支按二、三、五依次叠加。第四阶段排在最后，先固定每轮权重与预期结果，再评估减少服务启动和重复写盘的收益。

## 第一阶段：清理代码结构，删除冗余定义

**现状**　重构前，GLM Flash 的配置和模型构造散落在测试入口，导入时修改 Transformers 全局注册表。权重源同时维护本地 TensorSpec 和上游 ParamMeta。

**优化方案**　[迁移 GLM 配置](https://github.com/Liccol/vllm-ascend/commit/05437b266)，通过 `meta_model_builder` 在训练进程构造模型，沿用公共路径收集 bias。[复用 ParamMeta](https://github.com/Liccol/vllm-ascend/commit/53f221fd7)，删除 TensorSpec 和重复保存的参数表。保留布局转换所需的临时元组及上游要求的 `metadata` 缓存属性。

**代码位置**　`ipc/target/test_glm_ipc.py`、`case.py`、`checkpoint_adapters.py`、`weight_source.py`。

**预期收益**　收集测试时无需注册模型，后续生成和传输使用同一份权重清单。

**验收标准**　29 个节点 ID 不变。按名称对比 GLM 的 132 个张量，形状、类型和内容摘要一致。已确认 bias 从第 119 位移至第 132 位，其余相对顺序不变。A3 代表用例及 A5 Step5 双版本结果见[实测记录](#整改进度)。

## 第二阶段：统一测试入口

**现状**　[#27814](https://github.com/vllm-project/vllm-ascend/pull/27814) 已合并 main `03ae2adf1`，统一了 9 个 Target 入口和 4 个 Draft 入口。原有 UT 直接引用 `QWEN35_CASE`，不再依赖模型列表的首项。改造前，`full_transfer_matrix` 隐式过滤组合，Qwen 通过两层函数重新包装参数，DeepSeek 又在装饰器中展开重载模式。只看测试入口难以判断实际覆盖范围。

**优化方案**　删除 Qwen 包装函数和隐式开关。由 `pytest_model_cases()` 接收四个参数，一次展开一组有效组合。IPC 和 HCCL 在各自文件中绑定执行器。MiniMax 两个测试函数合并为参数化用例，DeepSeek 将重载模式从外层装饰器移入同一组参数。以 Qwen3.5 IPC 为例，分两次声明可避免意外增加 packed + direct。

```python
# IPC 入口。HCCL 在自身文件中列出组合。
cases = [
    *pytest_model_cases(
        backend="npu_ipc", model_cases=(QWEN35_CASE,),
        packed_modes=(False,), reload_modes=("layerwise", "direct"),
    ),
    *pytest_model_cases(
        backend="npu_ipc", model_cases=(QWEN35_CASE,),
        packed_modes=(True,), reload_modes=("layerwise",),
    ),
]
```

**代码位置**　[pytest_model_cases()](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/common/rlhf/weight_transfer/case.py#L666-L691) · [Qwen IPC](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L19-L43) · [Qwen HCCL](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py#L16-L34) · [MiniMax IPC](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_minimax_ipc.py#L19-L29) · [DeepSeek V4 BF16 IPC](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_deepseek_v4_ipc.py#L11-L21)

**Draft 入口**　[pytest_draft_model_cases()](https://github.com/Liccol/vllm-ascend/blob/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e/tests/e2e/common/rlhf/weight_transfer/case.py#L694-L721) 统一生成 Qwen 和 DeepSeek 的模型标记与节点 ID。IPC 只传模型，HCCL 显式传入 `packed_modes=(False, True)`，按模型依次展开 unpacked 和 packed，保留 ACLGraph 后缀。DeepSeek 的文件级跳过规则和 Target 的 `skip_reason` 仍然有效。

**预期收益**　新增模型只需声明有效组合，测试 ID、模型标记和跳过原因由公共函数生成。

**验收标准**　比较执行器的实际入参、顺序、模型标记与跳过原因。Kimi 和 DeepSeek V4 BF16 使用两份不同权重。GLM 保留默认重载，HCCL 显式指定重载模式。

**当前验证范围**　与 main `03ae2adf1` 相比，两个版本各收集 31 个节点，执行器入参和标记一致。6 个 Target 节点改名。Kimi K3、K3.1 与 Step5 增加 `layerwise` 后缀，DeepSeek V4 BF16 增加 `direct` 后缀，MiniMax 两个函数变为参数化节点。文件调度路径不变，按旧节点全名筛选的命令需更新。

## 第三阶段：统一权重生成流程

**现状**　公共权重源、DeepSeek V4.1 和 Step5 获取布局的方式不同，但都要逐个生成张量、准备目录、写盘和发送。

**优化方案**　模型提供有序的 `ParamMeta`、固定值和特殊取值规则。公共代码负责遍历、采样与写盘准备。

| 公共方法或职责 | 输入和输出 | 不应承担的工作 |
| --- | --- | --- |
| make_weight_source | case、设备 → 专用 factory 或默认 HF source | 不在这里添加模型名称判断链 |
| _make_tensor(meta) | 一条 ParamMeta → 固定 buffer、指定常量或按 seed 采样的张量 | 不推断布局，不修改 seed，不缓存上一轮张量 |
| _iter_tensors() | 按已声明的布局逐个产出名称与原始张量 | 不强制搬到 NPU，不创建全量列表 |
| iter_full() | 对接上游传输接口，按需将在线张量移到 trainer 设备 | 不能让 Step5 落盘也走在线搬运 |
| 公共 checkpoint 准备 | 创建目录、复制配置和 tokenizer、按实际 dtype 计算字节数 | 分片索引、Draft 子目录和特有配置仍由相应 writer 负责 |

**代码位置**　[第三阶段相对第二阶段的差异](https://github.com/Liccol/vllm-ascend/compare/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e...3659e463f66018b631c1c1da00ed94d47f6cfabc) 仅涉及 `weight_source.py`。公共基类 [`_SyntheticWeightSource`](https://github.com/Liccol/vllm-ascend/blob/3659e463f66018b631c1c1da00ed94d47f6cfabc/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L177-L279) 按同一份元数据生成落盘与传输所需的张量。DeepSeek V4.1 保留从 checkpoint 头部获取布局的逻辑。Step5 在 CPU 生成权重，只有传输时才搬到 NPU。

**当前进度**　第三阶段 `3659e463f` 相对阶段二净减 122 行。以下验收项待执行，旧草稿 [#27263](https://github.com/vllm-project/vllm-ascend/pull/27263) 的测试结果不沿用。

**验收标准**　固定 seed 比较重构前后的参数顺序、名称、形状、类型、内容摘要和分片索引。核对写盘与在线传输内容。切换 seed 后，PLE 常量、Engram 形状保持不变，随机权重可区分。

## 第四阶段：精简准备与执行流程

### 时间花在哪里

按日志中 `Starting server` 至 `[READY]` 统计每次服务启动时间，分母为对应 pytest 文件耗时之和。只统计含通过用例的文件，190 重试文件取最终成功记录。两批数据的版本和用例范围不同，均为历史样本。

| 样本 | 通过用例 | 文件累计耗时 | 服务启动累计 | 其中普通 IPC A/A 的第二次启动 |
| --- | ---: | ---: | ---: | ---: |
| [A3 CI #24745](https://github.com/vllm-project/vllm-ascend/actions/runs/48744978070) | 14 | 4,207.37 秒 | 3,055 秒（72.6%） | 8 次，645 秒（15.3%） |
| [190 A3，1ab38ebc9](#2026-12-24-第一阶段合并-main-后的-a3-回归) | 18 | 3,638.57 秒 | 2,831 秒（77.8%） | 10 次，760 秒（20.9%） |

最后一列是候选优化涉及的历史开销。新增检查、缓存和并行调度都会影响最终收益，不能据此承诺 CI 缩短 15%–21%。历史 CI 中 Qwen3.8、GLM5.3 Flash 和 MiniMax M3 的首次启动分别为 310、260、245 秒。单服务仍需首次启动，需单独排查慢在哪一步。

按 [第二阶段 Target 入口](https://github.com/Liccol/vllm-ascend/tree/35aac3f301ffcc39a5234dfd5e4912b1d73d5e62/tests/e2e/pull_request/two_card/rlhf/weight_transfer) 静态统计，A3 和 A5 共 18 个节点，扣除 3 个 packed 跳过后剩 15 个。按各自独立执行、无跨用例缓存计算，当前需启动 33 次服务。全部 A/A 改 A/B 会增至 45 次。若只把 HCCL direct 改为从 A 启动、更新到 B 再恢复 A，复用启动时的 R(A)，则降至 32 次。若 11 个普通 IPC A/A 均适用单服务，其他用例不变，则为 22 次。保留部分双服务回归后，实际能省的次数会更少。以上是方案比较，尚未调整矩阵。

### 单服务对照实验

**待验证假设**　[IPC Target 每轮执行 Level 2 sleep](https://github.com/Liccol/vllm-ascend/blob/35aac3f301ffcc39a5234dfd5e4912b1d73d5e62/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L193-L224)，会丢弃可重写的参数存储。[上游实现](https://github.com/vllm-project/vllm/blob/c966421b26cc6fbb0bbaffdd97eaf24235f0a099/vllm/v1/worker/gpu_worker.py#L326-L365) 允许保留部分状态。尚不能认定同一进程恢复 A 与独立 dummy 服务首次加载 A 具有相同检错能力。

在 190 上选 Qwen3.5 IPC、TP2、unpacked、layerwise。固定提交、配套、设备、输入、图模式和 seed，分别记录冷、热缓存下的多次端到端耗时。

| 方案 | 参考结果来自哪里 | 在线执行什么 |
| --- | --- | --- |
| 双服务基线 | 独立进程正常加载 A，记录 R(A) 后退出 | dummy 启动，确认输出与 R(A) 不同，执行两轮 A |
| 单服务候选 | 开启传输能力的服务从 checkpoint A 启动，在第一次更新前记录 R(A) | 继续使用同一进程，执行两轮 A。每轮保留 pause、sleep(2)、分阶段唤醒、双端同步和完整推理校验 |

1. **先验证能否发现错误。** 在隔离实验中让第二轮实际发送可区分的 B，仍按 A 验收，两个方案都应失败。再模拟一个确定参与推理的参数未被重写，检查旧值是否掩盖遗漏。保留现有断言，不把通信超时当作检出错误权重。
2. **再核对正常结果与耗时。** 两轮文本、逐 token logprob 都应与独立 R(A) 一致。分别记录准备、启动、更新与推理、退出耗时及总耗时。若候选漏检或无稳定收益，保留双服务。
3. **限定推广范围。** 单服务不覆盖 dummy 首次加载和跨进程对照。保留独立的首次同步、Kimi A/B、HCCL direct A/B/A 和 Draft 隔离回归。逐模型说明覆盖变化，单独评审后再迁移。先不改现有跳过策略。

### 其他可独立推进的优化

**优化方案**　保持每轮输入、参考结果和断言不变。优先复用同一用例内的只读数据和同一轮的观测结果，分别保留 IPC、HCCL 和 Draft 的资源管理顺序。

| 优化点 | 最小改法 | 先验证什么 |
| --- | --- | --- |
| Draft 两份 checkpoint 重写相同 T0 | 在单个用例临时目录内复用只读 target 文件，两套 Draft 保持独立。先验证 writer 是否重写共享索引或配置 | 两份 target 内容一致，D0/D1 不同。异常退出无悬挂路径。记录写入字节、准备耗时和总耗时 |
| Qwen 不同 reload 模式重复准备 | 只在同进程、同布局、同资产版本、同 seed 时试验复用 checkpoint 文件。保留不同 reload 条件的独立参考推理 | 同进程复用次数、临时磁盘峰值、模式相关错误能否被检出。无可测收益时不引入跨用例缓存 |
| IPC 双端重复发送代码 | 只提取双方完全相同的同步、发送、释放、同步序列。Target 保留分阶段 wake，Draft 保留角色选择 | peer 超时、发送失败、释放后重新建组。不能在 finally 中无条件执行对端已经无法参与的 barrier |
| Draft 多次读取 worker 状态 | [一次观测](https://github.com/Liccol/vllm-ascend/blob/53f221fd723cc0baf6c1699991eb75b92de78104/tests/e2e/common/rlhf/weight_transfer/draft.py#L113-L133) 已可返回快照、语义结果和运行状态。优先复用同轮数据，确认有重复 RPC 再删 | 跨服务仅比较内容，地址只在同一在线服务中比较。每个 rank 的主辅模型摘要、投影地址、图执行仍要覆盖 |

**代码位置**　`draft.py` 准备主辅模型，`reference_check.py` 管理参考结果，`npu_ipc.py` 和 `hccl.py` 管理通信与设备。

**预期收益**　减少重复写盘和状态读取，降低维护两份 IPC 发送逻辑的成本。实际节省量以同环境对照为准。

**验收标准**　核对原有轮次、签名和断言，覆盖对端超时、发送失败、资源释放及再次建组。固定硬件、软件、模型和输入，分开记录冷、热缓存下的写盘量、RPC 次数、总耗时与峰值占用。新增同步或拷贝时补充端到端性能对照。

## 第五阶段：统一多轮更新及结果校验

**原有流程**　IPC 在同卡训练时释放权重与 KV 缓存，HCCL 使用独立训练卡，推理端权重常驻。两者都需要证明在线推理使用了预期权重。

**实现**　入口通过 `update_sequence` 声明相对初始 seed 的偏移量。例如 `(0, 1, 0)` 在同一用例内依次发送 A、B、A。公共循环为每份权重准备冷加载参考，校验 dummy 与首次权重可区分，随后逐轮暂停、传输、推理并比较文本和 token logprob。多模态用例也检查图片响应。IPC 保留双端同步和显存交接，HCCL 发送成功后才恢复调度。模型配置不保存更新轮次。

| 轮次 | 证明什么 | 不能发现什么 | 使用建议 |
| --- | --- | --- | --- |
| A/A | 同一 payload 重复加载后行为稳定 | 相同版本重放，常驻权重下第二轮漏写 | 保留普通 IPC 的两轮 sleep/wake，不全量升级到 A/B |
| A/B | 第二轮确实替换了第一轮，并匹配独立参考 | 恢复到旧版本是否正确 | Kimi K3、K3.1 和 A5 DeepSeek V4 BF16 |
| A/B/A | 可连续替换并恢复初始权重 | 不能定位具体哪一层错误 | 保留 HCCL direct，第三轮复用 R(A) |
| D1/D0 | 更新 Draft 且不污染 Target | 不能仅凭最终文本判断 | 保留角色、快照、图重用检查 |

**代码位置**　[HCCL 入口](https://github.com/Liccol/vllm-ascend/blob/8e93fc7bfaed136ccfd6bf1adc5af5404b9f39eb/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py#L16-L45) · [公共循环](https://github.com/Liccol/vllm-ascend/blob/8e93fc7bfaed136ccfd6bf1adc5af5404b9f39eb/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L263-L332) · [IPC 显存交接](https://github.com/Liccol/vllm-ascend/blob/8e93fc7bfaed136ccfd6bf1adc5af5404b9f39eb/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L197-L207) · [HCCL 发送与恢复](https://github.com/Liccol/vllm-ascend/blob/8e93fc7bfaed136ccfd6bf1adc5af5404b9f39eb/tests/e2e/common/rlhf/weight_transfer/hccl.py#L61-L88)。

**当前进度**　[第五阶段草稿](https://github.com/Liccol/vllm-ascend/pull/3) 的源码对照覆盖 19 个 Target 组合，包含 3 个既有 packed 跳过组合。15 个组合走 A/A，3 个走 A/B，1 个走 A/B/A，共声明 39 轮。IPC 首次不匹配就退出并清理对端。Draft 独立保留 D1/D0、角色隔离和图复用检查。未运行该分支的 UT 或 E2E，未测量耗时收益。

**验收标准**　先确认 R(A) 与 R(B) 可区分。期望 B 时故意重放 A，第二轮必须失败。正常 A/B/A 的第三轮应恢复 R(A)。Draft 更新与恢复期间 T0 保持不变，D1、D0 的提议匹配各自参考，地址和图复用检查仍有效。以上为计划验证项。

## 落地与验收

每个阶段单独提交，按受影响的模型与路径验证。记录提交、配套版本、硬件、命令和结果，分别列出 IPC/HCCL、packed/unpacked 的实际覆盖。手工调用执行器与默认 pytest 结果分列。跨 chunk 的 packed 问题单独跟踪，保留现有跳过策略。

**新模型接入示例**　若新模型只有 checkpoint 前缀不同，在 case 设置 checkpoint_model_prefix 即可。若多出一个融合矩阵，先检查 expand_fused_expert_params 能否处理；仅为额外矩阵增加精确匹配，其他名称回落公共实现。若不支持 AutoModelForCausalLM，先判断能否用局部 meta_model_builder 或 checkpoint_shape_builder 解决；只有布局来源或生成设备确实不同时才创建专用 source。最后在对应后端入口显式列出组合，并说明可观测的回归风险。

---

## 附录

历史记录沿用当时的阶段编号，当前实施顺序以[重构方案](#重构方案)为准。

以下记录按当时的提交保留。旧版第一阶段包含参数化，旧版 V4.1 关闭了 Engram，均不代表本文基线。

## 整改进度

### 2026-12-26 第二阶段双版本核对（d9d49b4b9）

[阶段二 #27814](https://github.com/vllm-project/vllm-ascend/pull/27814) 的 [d9d49b4b9](https://github.com/Liccol/vllm-ascend/commit/d9d49b4b9ff818d41d28b1fc39799dbb37c9e34e) 合并 main `03ae2adf1` 后，新增的 A5 DeepSeek V4 BF16 测试仍用旧参数调用 `pytest_model_cases()`。入口已改为显式声明 unpacked、direct 和不同权重的两轮更新。两套配套分别与 main 对照，19 个 Target 和 12 个 Draft 节点的顺序、执行器实参、模型标记和跳过原因均一致，只有 [6 个节点改名](#第二阶段统一测试入口)。

| 验证项 | vLLM main 配套 `cd32c411e` | vLLM v0.35.0 `4cc0dd4cb` |
| --- | --- | --- |
| Weight Transfer UT | 200 通过 | 196 通过，4 跳过 |
| Target IPC，TP2 | 12 通过，2 跳过 | 12 通过，2 跳过 |
| Target HCCL，TP1 + 训练卡 | 2 通过，1 跳过 | 2 通过，1 跳过 |
| Draft IPC，TP2 | 2 通过，2 跳过 | 2 通过，2 跳过 |
| Draft HCCL，TP1 + 训练卡 | 2 通过，6 跳过 | 2 通过，6 跳过 |
| **A3 默认 E2E 合计** | **18 通过，11 跳过** | **18 通过，11 跳过** |

**独立验证**　每个版本另跑 4 组，均通过。GLM-5.3 Flash 走 unpacked IPC A/B。Qwen3.5 走 packed IPC layerwise A/B、packed HCCL direct A/B/A 和 packed HCCL layerwise A/A。A/A 只验证重复加载，不能排除旧权重重放。单次专项成功不能排除跨 chunk 乱序，原有跳过策略保留。

**范围与环境**　每组使用两张 A3，CANN 9.3.0.P253、torch 2.13.0+cpu、torch_npu 2.13.0.post1+dev20261216、Transformers 5.19.0。逐文件核对 git 归档与测试目录，复用容器的原生扩展和模型缓存。main 配套首轮 5 个文件因临时目录禁止映射 Triton 动态库失败，切换临时目录后原代码重跑通过。v0.35.0 缺少训练端管理暂停的上游能力，4 个 UT 按标记跳过。Step5 和 DeepSeek V4 BF16 仅收集，仍需 A5 实测。阶段三和五未参与本轮实机验证。

[命令与验证详情](https://github.com/vllm-project/vllm-ascend/pull/27814) · [阶段三实现](https://github.com/Liccol/vllm-ascend/tree/3659e463f66018b631c1c1da00ed94d47f6cfabc) · [第五阶段草稿 PR](https://github.com/Liccol/vllm-ascend/pull/3)

### 2026-12-25 独立精简 Weight Transfer UT（2825ca788）

[UT 分支](https://github.com/Liccol/vllm-ascend/tree/workspace/weight-transfer-ut-cleanup) 基于上游 `16eaa27ee`，与阶段二入口 PR 分开。六处小样本 IPC 测试原来按默认值申请 1 GiB，最大输入只有 20 字节。改用 32 字节后，合并 UUID 检查，最终保留五处小缓冲区。分块和超限用例的容量、生产默认值均未改动。

| 文件 | 静态展开 | 保留的检查 |
| --- | ---: | --- |
| [test_packed_tensor.py](https://github.com/Liccol/vllm-ascend/blob/2825ca788a35d038fdf962f188f892c39891d90a/tests/ut/distributed/weight_transfer/test_packed_tensor.py#L50) | 114 → 110 | 收发分别检查非零源 rank，单 chunk 检查 UUID 与句柄，三块切片的存储彼此独立且不与原缓冲区共用 |
| [test_npu_ipc_engine.py](https://github.com/Liccol/vllm-ascend/blob/2825ca788a35d038fdf962f188f892c39891d90a/tests/ut/distributed/weight_transfer/test_npu_ipc_engine.py#L89) | 18 → 17 | 实际构造时传入 model 并检查基类收到的参数，另有位置传参的调用 |
| [test_hccl_engine.py](https://github.com/Liccol/vllm-ascend/blob/2825ca788a35d038fdf962f188f892c39891d90a/tests/ut/distributed/weight_transfer/test_hccl_engine.py#L173) | 43 → 42 | 发送方覆盖两种打包模式，非发送方用非默认模式检查不发 RPC、不建组，并核对本地打包设置 |

三个文件净减 71 行。核心 UT 目录按源码展开由 202 例减至 196 例。该分支未包含下方阶段二的两例精简。配套 vLLM 为 `cd32c411` 与 `v0.35.0`。仅做静态检查，未运行 UT 或 E2E，未测量内存或耗时。

### 2026-12-25 第二阶段精简参考结果 UT（65b89a73b）

只改 [test_e2e_weight_transfer_oracle.py](https://github.com/Liccol/vllm-ascend/blob/65b89a73bbd901883051a8167322133176f6aff4/tests/ut/distributed/weight_transfer/test_e2e_weight_transfer_oracle.py#L64-L207)。[`07ba2dccb`](https://github.com/Liccol/vllm-ascend/commit/07ba2dccb1e1ca46a0c532b74389c8d3a87665a4) 用 IPC TP2 和 HCCL TP1 共用一套断言，比较冷加载与在线更新的启动参数，并检查两边都不能缺失的配置。[`65b89a73b`](https://github.com/Liccol/vllm-ascend/commit/65b89a73bbd901883051a8167322133176f6aff4) 用“文本与 token ID 混合输入”和“文本加图片”两组场景覆盖输入转换、顺序与图片请求。

按源码展开参数，该文件由 10 例减至 8 例。参考结果缓存、Step5 下载、Vision Buffer 和 E2E 矩阵保持不变。仅做静态检查，未重跑 UT 或 E2E。下方实机记录对应精简前的提交。

### 2026-12-25 第二阶段补齐 Draft 入口（35aac3f30）

`af1ee9f0d` 删除未使用的 `DRAFT_MODEL_CASES` 与 UT 别名 `CASE`。`35aac3f30` 统一 Draft 参数化，未改执行器或权重校验逻辑。

对比上游 `32990265a`、Target 版本 `5857e1f0d` 和最新提交，vLLM `c966421b` 与 v0.35.0 的 12 个 Draft 节点在 ID、顺序、实际调用参数和标记上完全一致。相对 Target 版本，全部 30 个节点保持一致，仍有 11 项标记跳过。35 个相关文件通过三种 Python 目标版本的 mypy。

**A3 实机回归完成。** [阶段二提交 35aac3f30](https://github.com/Liccol/vllm-ascend/commit/35aac3f301ffcc39a5234dfd5e4912b1d73d5e62) 在 Ascend A3 上按文件分配双卡。核对了隔离目录中的 Ascend 生产及测试 Python 源码和两套 vLLM Python 源码，沿用容器已有原生扩展。CANN 9.3.0.P253、torch 2.13.0+cpu、torch_npu 2.13.0.post1+dev20261216、Transformers 5.19.0。Qwen、GLM-5.1 使用本地模型缓存。

| vLLM | Weight Transfer UT | IPC Target TP2 | HCCL Target TP1 + 独立训练卡 | IPC / HCCL Draft | A3 E2E 合计 | 额外验证 |
| --- | --- | --- | --- | --- | --- | --- |
| `c966421b` | 202 通过 | 12 通过 | 2 通过 | 各 2 通过 | 18 通过、11 跳过、0 失败 | 3 通过 |
| v0.35.0 `4cc0dd4cb` | 198 通过、4 跳过 | 12 通过 | 2 通过 | 各 2 通过 | 18 通过、11 跳过、0 失败 | 3 通过 |

两套配套均执行 `TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -rs tests/ut/distributed/weight_transfer`，并在 `tests/e2e/pull_request/two_card/rlhf/weight_transfer` 下对 11 个 A3 文件逐一执行 `python -m pytest -vs -rs <文件>`。A5 Step5 只收集。保留 7 个 packed 和 4 个 DeepSeek Draft 跳过。v0.35.0 另有 4 个 UT 依赖较新的训练端暂停逻辑。

额外直接调用执行器验证 GLM-5.3 Flash unpacked IPC A/B、Qwen3.5 packed IPC layerwise A/B、Qwen3.5 packed HCCL direct A/B/A。各轮均匹配独立参考。单次通过不能排除 packed 跨 chunk 偶发乱序。双版本并发回归与专项合计用时 21 分 37 秒，未运行单服务性能实验。本地日志归档为 `A3-27814-35aac3f30/regression.tar.gz`。

### 2026-12-25 阶段二同步 main 后的 A3 验证（5857e1f0d）

在同一台 A3 上，每个用例分配两张卡。Qwen 与 GLM-5.1 使用本地模型目录。两个版本均完成 IPC、HCCL 的 Target 和 Draft 回归。沿用 7 项 packed 和 4 项 DeepSeek Draft 跳过原因。单独执行 GLM-5.3 Flash IPC unpacked A/B、Qwen3.5 packed IPC layerwise A/B、HCCL direct A/B/A，逐轮结果均匹配独立冷启动参考。单次通过不能排除偶发乱序。[复现命令与环境](https://github.com/vllm-project/vllm-ascend/pull/27814)

修改文件通过 Ruff、编译和差异检查。Weight Transfer 相关 35 个文件通过 mypy 1.11.1 的 Python 3.10、3.11、3.12 检查。NPU 容器全仓 mypy 仍报错，包括依赖类型声明和容器内算子源码问题，与相同环境下 main 的诊断一致。

第一阶段已补齐 A3 代表用例和 A5 Step5 双版本验证，未在同一提交跑完全部 29 个节点。

<details>
<summary>展开实测数据、环境与历次分支调整</summary>

### 2026-12-24 合并 main 8163b83ad 后的 A3 回归（3997c9f78）

[阶段一 PR](https://github.com/vllm-project/vllm-ascend/pull/26932) 的 [GitHub CI](https://github.com/vllm-project/vllm-ascend/actions/runs/51574108127) 通过，ci-basic、ci-e2e 和 ci-gate 均为 success。此次未在私有 A5 复测。

| A3 本地结果 | vLLM c966421b | v0.35.0 |
| --- | --- | --- |
| Weight Transfer UT | 202 通过 | 198 通过、4 跳过 |
| 此前 CI 失败的两组 UT | 22 通过 | 22 通过 |
| E2E 首轮 | 16 通过、2 失败、11 跳过 | 16 通过、2 失败、11 跳过 |
| 使用本地模型目录复测后，按节点去重 | 18 通过、11 跳过 | 18 通过、11 跳过 |
| 下节三项独立 runner 验证 | 3 通过 | 3 通过 |

使用空工作目录时，GLM-5.1 在 ModelScope 国内站获取文件列表返回 404，Qwen3.8 远端加载器请求仓内缺失的 processor_config.json。两处都发生在 dummy 服务启动期间。未修改的 main 8163b83ad 配套 c966421b 在同机复现了两处错误。上次工作目录已有本地模型资产。两版使用对应本地目录都通过，GLM-5.1 切换 ModelScope 国际站也通过。未修改测试或跳过标记。

### 2026-12-24 A3 双版本专项补验（1ab38ebc9）

在 main 配套 1d2250209 和 v0.35.0 上分别调用公共 runner，6 次均通过。GLM-5.3 Flash 开启前缀缓存，使用 IPC unpacked A→B。Qwen3.5 使用 packed，IPC layerwise 验证 A→B，HCCL direct 验证 A→B→A。每轮推理均匹配对应的冷启动结果，且 A、B 输出不同。

[执行方法见 #26932](https://github.com/vllm-project/vllm-ascend/pull/26932)。这些结果单独统计，未修改 pytest 跳过标记。每种 packed 组合在每个版本只跑了一次，无法排除跨流加载时偶发的乱序。

### 2026-12-24 vLLM v0.35.0 A3 补验（1ab38ebc9）

阶段一 [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 配套 vLLM v0.35.0（4cc0dd4cb）。A3 E2E 使用隔离目录，核对了 vllm_ascend、tests/e2e 和 vllm 的 Python 文件哈希（排除生成的 _version.py）。pytest 与推理服务均优先加载该目录，原生扩展和算子沿用容器版本。

- UT 通过 198 项，跳过 4 项。该版本尚未支持 vLLM #69034 引入的训练端暂停功能。
- A3 E2E 通过 18 项，跳过 11 项。IPC Target、HCCL Target、IPC Draft、HCCL Draft 的通过数分别为 12、2、2、2，跳过数分别为 2、1、2、6。
- 加上 A5 Step5，两个配套版本各通过 19 项，跳过 11 项，无失败。7 项 packed 和 4 项 DeepSeek Draft 沿用仓内跳过标记。

### 2026-12-24 Step5 A5 补验（1ab38ebc9）

[阶段一 PR #26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 合并 main 后，在 Ascend 950DT 上用两卡 TP2、IPC unpacked、layerwise 测试 Step-5-Preview-BF16 缩模用例。软件环境同下方 A3，复用 A5 容器的原生扩展。执行 `python -m pytest -vs -rs tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_step5_ipc.py`，另用同一执行器设置 `distinct_updates=True`。

| vLLM 配套 | 原用例 A/A | 额外 A/B |
| --- | --- | --- |
| main 配套 1d2250209 | 通过，309.28 秒 | 通过 |
| v0.35.0（4cc0dd4cb） | 通过，316.01 秒 | 通过 |

每次完成两轮更新和图文推理。A/B 逐轮匹配可区分的冷加载结果。退出时有共享内存清理告警，结束后未观察到 NPU 残留进程。main 配套合计 19 个默认启用节点通过、11 个跳过。额外 A/B 不计入节点数。

### 2026-12-24 第一阶段合并 main 后的 A3 回归

[#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 合入 main `d63ce69e0` 后的 [1ab38ebc9](https://github.com/Liccol/vllm-ascend/commit/1ab38ebc9ebb7140c7952beaca15c9135eb044bd)，配套 vLLM `1d22502093e57b0b8edbe2a4ee9d5c5ad42c80c2`。使用隔离源码及容器已安装的原生扩展。Ascend A3 每组两卡，IPC Target TP2，HCCL Target TP1 加独立训练卡。CANN 9.3.0.P253、torch 2.13.0+cpu、torch_npu 2.13.0.post1+dev20261216、Transformers 5.19.0。

| 范围 | 通过 | 跳过 |
| --- | ---: | ---: |
| Weight Transfer UT | 202 | 0 |
| IPC Target，含新增 Kimi-K3.1 | 12 | 2 |
| HCCL Target | 2 | 1 |
| IPC Draft | 2 | 2 |
| HCCL Draft | 2 | 6 |

E2E 收集 29 项，18 通过、11 跳过、0 失败。7 项因 packed 跨 chunk 同步风险跳过，4 项因 DeepSeek Draft 既有 CI 问题跳过。首轮隔离目录缺少自定义算子路径，接入容器已有 lib 和 _cann_ops_custom/vendors 后，完整复跑 GLM、Kimi、Qwen、DeepSeek V4.1 的 IPC Target 文件，按最后一次结果统计。没有修改用例或解除跳过。本表仅统计 A3 main 配套，A5 双版本结果见上节。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" VLLM_USE_MODELSCOPE=True VLLM_RL_TEST_DEVICE_INDEX=0
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -rs tests/ut/distributed/weight_transfer
p=tests/e2e/pull_request/two_card/rlhf/weight_transfer
python -m pytest --collect-only -q "$p" --ignore="$p/ipc/target/test_step5_ipc.py"
# 按文件分配空闲卡对，复跑用对应文件的完整节点列表
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -vs -rs "$p/ipc/target/test_glm_ipc.py"
```

### 2026-12-22 Step5 补验完成（53f221fd7）

Ascend 950DT，Step-5-Preview-BF16 精简 VL 模型，TP2、IPC unpacked、layerwise。vLLM 99330f377 和 v0.35.0 原用例分别通过，耗时 316.85 秒、528.17 秒。tag 包含下载，耗时不可直接比较。两版另跑不同权重 A/B，均通过。四次运行各完成两轮更新和文本、图像推理。A/B 冷加载输出可区分，更新结果逐轮匹配。下文 A5 待验证为此前历史状态。

隔离部署源码，沿用 nightly 镜像原生扩展。main 使用本地生成的版本信息 0.35.1.dev0+g99330f377，避免误选 tag 专用逻辑，并在隔离目录补装 meteorjson 3.13.0。命令见 [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932)，本地日志 Step5-A5-53f221fd7.tar.gz。

### 2026-12-22 第一阶段最终补测（53f221fd7）

GLM-5.3 Flash 的 e_score_correction_bias 沿用公共持久化 buffer 枚举，修正 metadata 属性说明，保留 self.metadata。相对 77df0e818，两个配套版本的 132 个张量按名称对照，形状、dtype、CPU 内容摘要均一致。bias 从第 119 位移动至第 132 位，其余相对顺序不变。

190 A3 上 vLLM 99330f377 与 v0.35.0 分别通过 202 和 198 项 UT，tag 另跳过 4 项。两版各收集 29 项，节点 ID 未变。每版各通过 5 项双卡 pytest（IPC GLM-5.1、GLM-5.3 Flash、Kimi-K3、DeepSeek V4.1 direct，HCCL Qwen3.5 direct）和 3 项独立调用（GLM-5.3 Flash IPC unpacked A/B、Qwen3.5 IPC packed A/B、HCCL packed direct A/B/A）。未修改 packed 跳过标记。未跑 Step5 A5 和完整矩阵。命令见 [#26932](https://github.com/vllm-project/vllm-ascend/pull/26932)，本地归档 190-26932-53f221fd7.tar.gz。

### 2026-12-22 第一阶段收窄范围

[#26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 基于 ca3ae26a3，仅保留 GLM-5.3 Flash 迁移与构造解耦（58d9ee3a9）、ParamMeta 复用并删除中间 TensorSpec（77df0e818）。恢复上游参数化、后端入口及节点 ID。下文涉及参数化改造及 1de9093fb 的实机数据为历史记录，第三阶段分支尚未同步。

190 上新提交 main 配套 UT 202 通过，tag 198 通过、4 跳过。两版收集 29 项，与基线节点 ID 一致。Ruff、编译及 diff 检查通过，Windows 全仓格式检查未通过。新提交尚未复跑 NPU E2E。

上游调研见 [第 6 节](#6-vllm-权重更新测试设计调研)，对照 vLLM main、配套提交和 v0.35.0。

### 2026-12-21 第一阶段补测

[PR #26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 的 `1de9093fb` 在下述 190 A3 双版本环境继续补测，未修改分支代码。以下结果包含同一提交先前的 Kimi 和 Qwen 记录，每个 vLLM 版本按节点去重。

| 覆盖范围 | main 99330f377 | v0.35.0 |
| --- | --- | --- |
| 原分支 Target，IPC TP2 与 HCCL TP1 加独立训练卡 | 13 通过，Step5 失败 | 13 通过，Step5 失败 |
| 原分支 Draft，EAGLE3、DFlash 的 IPC 和 HCCL | 4 通过 | 4 通过 |
| 仅解除全局 packed 标记的副本，Qwen3.5 IPC/HCCL、DeepSeek V4 Vision IPC | 3 通过 | 3 通过 |

- 29 个节点中 18 个默认执行，11 个默认跳过。另测了上表 3 个 packed Target，余下 8 个跳过的 Draft 本轮未跑。复现命令见 PR 描述。
- GLM-5.1 与 GLM-5.3 Flash 均通过。GLM-5.3 Flash 去掉两个覆盖参数后，参考服务和在线服务均启用前缀缓存，批处理 token 上限为 1024。额外直接调用 IPC runner 传入 distinct_updates=True，A/B 冷加载输出可区分，两轮在线推理分别匹配，不计入 pytest 节点数。
- Step5 在 PR 和上游 ca3ae26a3 的两个版本都在参考服务启动时失败，fused_indexer_qkz_norm_rope 报 No valid triton configs，尚未开始传输。101 个张量两轮 NPU 读回摘要一致且匹配 CPU。仓库指定 Ascend 950，A5 E2E 仍待验证。日志仅在本地归档为 190-26932-1de9093fb.tar.gz。

### 2026-12-21 同步 Kimi-K3 后的基线

先把上游 main `ca3ae26a3` 合入[第一阶段 #26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 并推送 `1de9093fb`，再同步到[第三阶段 #27263](https://github.com/vllm-project/vllm-ascend/pull/27263) 的 `9d0bc324c`。[阶段间差异](https://github.com/Liccol/vllm-ascend/compare/1de9093fb...9d0bc324c) 只有 weight_source.py，+132/−216。文中旧版本数据保留作为历史对照。

- 第一阶段在 `case.py::pytest_model_cases` 声明组合，`target.py` 分派到独立后端。Kimi-K3 用 checkpoint_shape_builder 描述布局，GLM-5.3 Flash 用 meta_model_builder 构造模型。Kimi 的 IPC 用例显式传 distinct_updates=True，沿用上游的 A/B 两次不同更新。HCCL direct 自己负责 A/B/A。
- 第三阶段让实例方法 `_sample_tensor(meta)` 读取权重源配置，移除九参数转发。区分生成设备 `_materialization_device` 和在线传输设备 `_transfer_device`，Step5 写盘不经 NPU。同步更新 DeepSeek 精简布局与工厂方法说明。
- main 基线与两分支各收集 29 项，其中 11 项有 skip 标记。比较 Target 后端实参、模型和跳过标记以及 Draft ID，未丢组合。相对 main，Kimi、Step5 和 MiniMax 两个节点 ID 改变。两个分支的收集结果完全一致。
- 两阶段在 main 配套下比较 CPU 生成结果，Qwen3.5、GLM-5.3 Flash、Qwen3.8、Kimi-K3、Step5、DeepSeek V4.1 共 10,350 个张量的元数据与内容摘要一致。Step5、Qwen3 DFlash（含 draft）、DeepSeek V4.1、Qwen3.8 的 checkpoint 对照一致。

#### 本轮验证

190，Ascend A3，CANN 9.3.0.P253，torch 2.13.0+cpu，torch_npu 2.13.0.post1+dev20261216，Transformers 5.19.0。vLLM 使用 main `99330f377dc502ffdfeec5a9912aa884f61cf871` 与 v0.35.0 `4cc0dd4cb95e7cbe783e2532778520cfda95b914` 的 Python 源码，复用镜像中的原生扩展和算子。main 仍显示镜像版本标签 ebf0f0c00，tag 使用本地版本元数据。每项 E2E 用两张卡，IPC TP2，HCCL TP1 加独立 trainer。以下每一行均按两个版本分别执行，命令见两个 PR 的验证段落。

| 检查 | 第一阶段 | 第三阶段 |
| --- | --- | --- |
| Weight Transfer UT | main 202 通过，tag 198 通过、4 跳过 | 同左。tag 缺 vLLM #69034 的 trainer pause |
| unpacked | Kimi-K3 IPC layerwise A/B、Qwen3.5 HCCL direct A/B/A 通过 | 同左，另验证 DeepSeek V4.1 IPC direct、GLM-5.3 Flash 和 Qwen3.8 IPC layerwise、Qwen3 DFlash HCCL Draft |
| packed 既有用例 | Qwen3.5 IPC 和 HCCL layerwise，在隔离副本中只移除全局 packed 跳过标记 | 同左 |
| packed 独立实验 | Qwen3.5 IPC layerwise A/B、HCCL direct A/B/A，直接调用提交版本的 runner | 同左 |

24 次 pytest E2E 运行全部通过，其中原分支 16 次，单独解除 packed 标记的副本 8 次。另有 8 次直接调用 runner 的 packed 验证全部通过，A/B 分别使用 20260915 和 20260916，逐轮推理匹配各自冷启动参考。A/A 只证明重复加载行为。

分支保留 packed 跳过策略。有限次数的成功不能排除跨 chunk 偶发乱序。A3 未跑 Step5 A5 整模型，本轮也未覆盖全部模型组合。Kimi 两阶段日志均见进程退出时的 shared_memory 清理提示，未据此认定存在持续泄漏。Windows 全仓 format.sh ci 未通过，clang-format 异常退出、缺 /bin/bash 与 shellcheck，部分 Python 钩子启动失败。Ruff、typos、diff 检查通过，独立执行 logger、长函数和符号形状检查通过。日志仅在本地归档为 `190-kimi-9d0bc324c.tar.gz`。

### 第三阶段历史记录，统一生成权重和准备 checkpoint

按当前优先级先做第三阶段，第二阶段的权重序列和断言仍保持原状。[草稿 PR #27263](https://github.com/vllm-project/vllm-ascend/pull/27263) 从第一阶段 #26932 的 `e8251df3b` 分支点开发。[独立差异](https://github.com/Liccol/vllm-ascend/compare/e8251df3b...ce45119c8) 只有 weight_source.py 一处文件，+87/−122。上游 main 比较暂含第一阶段改动。

#### 第三阶段追加的两项统一

[相对 46e594d02 的改动](https://github.com/Liccol/vllm-ascend/compare/46e594d02...ce45119c8) 只涉及 weight_source.py，新增 45 行、删除 61 行。

- [6cb1ee10f](https://github.com/Liccol/vllm-ascend/blob/ce45119c8/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L253-L297) 用一个 _make_tensor(meta) 处理固定 buffer、固定值和随机采样。子类声明采样设备、归一化后缀、路由表后缀及固定值。保留 buffer 的形状和 dtype 检查以及独立拷贝。
- [ce45119c8](https://github.com/Liccol/vllm-ascend/blob/ce45119c8/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L298-L308) 统一 iter_full()。普通 HF 与 V4.1 保持原有 no_grad 作用域。Step5 在 CPU 生成并完成 dtype 转换，写盘直接消费 _iter_tensors()，仅在线传输搬到目标设备。

最终提交 ce45119c8ee2ef0c1658086b92fd78bd7f816d25 对照 46e594d02 复跑下方同一组 CPU 和 A3 验证。10,172 个张量和落盘检查一致。另在 A3 验证 Step5 的 101 个张量，连续两次设备迭代读回摘要与旧提交和 CPU 一致，A5 整模型尚未验证。main 与 tag 各 194 UT 通过、28 项收集、6 项 unpacked 和 2 项临时解除标记的 packed 通过。原有 layerwise 加载告警仍在。全仓 format.sh ci 仍因 Windows 下的 clang-format、Bash、shellcheck 和 Python 启动路径失败。Ruff、typos、diff 及独立执行的 logger、长函数、符号形状检查通过。归档为 190-phase3-ce45119c8.tar.gz，含 25 份退出码、基线摘要及诊断脚本。

#### 前两次提交及验证记录

- [6bbc0ff80](https://github.com/Liccol/vllm-ascend/blob/6bbc0ff80/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L247-L272) 统一 metadata、case_id 和按顺序生成张量的循环。普通 HF 与 V4.1 用 iter_full()，Step5 写盘直接使用 CPU 生成器，在线才搬到设备。只缓存 ParamMeta，每轮重新生成权重。未改变模型特有的 shape、dtype、采样设备和 seed。
- [46e594d02](https://github.com/Liccol/vllm-ascend/blob/46e594d02/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L77-L97) 复用资产复制、目录准备和单张量字节计算。保留单文件、Qwen3.8 generated 分片、V4.1 索引、Step5 配置覆盖与 Draft 子目录。

**与第一阶段对照**　CPU 上分别遍历两次，逐项验证名称、顺序、shape、dtype，比较完整张量字节的 SHA-256 及 packed 缓冲大小。Qwen3.5 3,136 个、Qwen3.8 6,247 个、GLM-5.3 Flash 132 个、V4.1 556 个、Step5 101 个，共 10,172 个，全部一致。另读回 Step5 的 15 个分片、Qwen3.8 的 11 个分片、V4.1 的 2 个分片及 DFlash 主模型和 draft 单文件，配置、适用的索引和张量内容摘要一致。初次读回脚本保留了文件映射，两版均在临时目录清理时报错。释放映射后全部重跑通过。

**硬件验证**　提交 `46e594d02320a7132b78e09f9719da800fbe0123`，复用下节 A3 环境与二进制扩展。vLLM main `d85892a64` 和 v0.35.0 `4cc0dd4cb` 各 194 UT 通过，收集各 28 项。每套运行 6 项 unpacked（IPC TP2 的 GLM-5.3、Qwen3.8、V4.1 direct、V4 Vision，HCCL TP1 加训练卡的 Qwen3.5 direct 和 DFlash）及隔离移除 Target packed 跳过标记的 Qwen3.5 IPC、HCCL layerwise 各 1 项，全部通过。HCCL direct 验证 A/B/A。命令见 PR 正文，本地日志与对照脚本见 `190-phase3-46e594d02.tar.gz`，首次清理失败见 files 日志，最终读回结果见 save 日志。

**边界**　Step5 未运行 A5 硬件。layerwise 日志仍有旋转位置编码、DFlash 等加载告警。Windows 的全仓 format.sh ci 未通过，涉及 typos、clang-format、shellcheck、Bash 和 Python 路径。Ruff、diff、独立执行的 logger、符号形状、长函数和改动文件拼写检查通过。无新增 CI 节点或生产路径改动。


### 合并 main 后的 packed 专项复测

[合并提交 e8251df3b](https://github.com/Liccol/vllm-ascend/commit/e8251df3b1e9c01e22937a215594d6c3da0127be) 纳入 main `96e218c8f` 的 [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162)。沿用 Engram 第 1 层和 CPU offload，显式声明 direct、layerwise。当前收集 28 项，比原 27 项多一个 V4.1 节点。对照 96e218c8f 和 e8251df3b，28 个节点的顺序、Target 执行参数、模型标记和跳过条件一致。MiniMax 两项和 Step5 的节点 ID 变化。13 个文件通过 Ruff 和 diff 检查。第一阶段按 Target 参数化范围已完成。下方的 050c30312 全量 A3 Target 结果只代表合并前。

**结论**　这次没有复现 packed 跨 chunk 乱序或第二轮推理偏差。建议另行恢复已验证的 5 个 packed 节点。不能据此排除所有低概率时序问题，也不能顺带解开 DeepSeek Draft 的 #20205 限制。

**环境与隔离方式**　Ascend A3，软件和配套版本同下方硬件表。核对 git archive 中 2,709 个 Python 文件与隔离基线，复用容器扩展、算子和 vLLM 源码目录。IPC TP2，HCCL TP1 加训练卡。以下是本次专项结果，不包含未重跑的模型。

| 验证项 | main d85892a64 | v0.35.0 4cc0dd4cb | 本地日志前缀 |
| --- | --- | --- | --- |
| 原分支 Weight Transfer UT | 194 通过 | 194 通过 | mgut / mgtut |
| 原分支 V4.1 IPC unpacked，Engram CPU offload | 2 通过 | 2 通过 | mgds / mgtds |
| 原分支 unpacked layerwise，Qwen3.5 HCCL、IPC 和 Qwen3.8 IPC | 3 通过 | 3 通过 | mguh、mgui / mgtuh、mgtui |
| 解除标记，Qwen3.5 HCCL packed layerwise | 5 次独立运行通过 | 1 次通过 | mgh1–5 / mgth |
| 解除标记，Qwen3.5 和 V4 Vision IPC packed | 2 通过 | 2 通过 | mgi、mgv / mgti、mgtv |
| 解除标记，Qwen3 EAGLE3、DFlash HCCL packed | 2 通过 | 2 通过 | mgd / mgtd |
| 临时追加 Qwen3.5 packed direct，HCCL、IPC | 2 通过 | 2 通过 | mghd、mgid / mgthd、mgtid |
| 加强实验，HCCL packed layerwise A/B/A | 无探针和带探针各 1 次通过 | 带探针 1 次通过 | mgaba、mgtrace / mgttrace |

**跨 chunk 证据**　原始 HCCL layerwise 每次用 A/A，第二轮即使保留 A 也可能通过。隔离实验复用 [hccl.py:66–115](https://github.com/Liccol/vllm-ascend/blob/e8251df3b/tests/e2e/common/rlhf/weight_transfer/hccl.py#L66-L115) 的 direct 参考生成逻辑，仍以 layerwise 加载。先确认冷加载 A 与 B 可区分，再按 20260915 → 20260916 → 20260915 更新，每轮比较推理签名。诊断副本只追加回调统计，未增加设备同步。每轮 2 个接收槽、8 次加载回调，共 3,136 个张量，各块分别为 42、549、529、530、549、532、404、1。每次运行内只有一个加载流，三轮各块首尾参数名与数目相同。这是回调与推理层证据，未逐元素比较全部 NPU 内存。

- [vLLM main](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/distributed/weight_transfer/packed_tensor.py#L355-L400) 与 [tag](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/distributed/weight_transfer/packed_tensor.py#L355-L400) 均在复用槽前等待上次完成，解包流等待接收事件，依次执行加载回调。[Ascend 侧](https://github.com/Liccol/vllm-ascend/blob/e8251df3b/vllm_ascend/distributed/weight_transfer/packed_tensor.py#L238-L284) 还对解包结果 clone、记录使用流和完成事件。未单独移除任一保护来归因。
- Qwen3.5 layerwise 两轮的 AscendRotaryEmbedding 告警，packed 与 unpacked 均为 HCCL 2 条、IPC 4 条。[layerwise.py:273–285](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/model_executor/model_loader/reload/layerwise.py#L273-L285) 在期望加载量大于零、实际加载量为零时恢复已有 kernel tensors。告警不具备 packed 特异性，仍需单独确认该层应加载的内容。Qwen3.8 unpacked 的 Qwen4ExpNGramEmbedding、AscendMRotaryEmbedding 和 FusedMMInputNorm 各有 4 条告警。
- 在隔离目录保留模型 skip，仅移除 Target 的 PACKED_LANE_SKIP_REASON 和 Qwen Draft HCCL 的 packed 标记。Qwen packed 参数临时追加 direct。原 PR 保留跳过标记。以下用清洁目录执行 UT、收集、V4.1 和 unpacked 对照，另用隔离目录执行 packed。每条命令单独分配两张卡。日志与实验差异归档在本地 `190-packed-e8251df3b.tar.gz`。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" VLLM_USE_MODELSCOPE=True PYTHONDONTWRITEBYTECODE=1 VLLM_RL_TEST_DEVICE_INDEX=0
p=tests/e2e/pull_request/two_card/rlhf/weight_transfer
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -rs tests/ut/distributed/weight_transfer
python -m pytest -q --collect-only "$p"
python -m pytest -vs -rs "$p/ipc/target/test_deepseek_ipc.py"
for b in hccl ipc; do
  python -m pytest -vs -rs "$p/$b/target/test_qwen_$b.py" -k 'unpacked and layerwise'
done
# Isolated packed runs. Set p and PYTHONPATH in the selected tree.
for b in hccl ipc; do
  for mode in layerwise direct; do
    python -m pytest -vs -rs "$p/$b/target/test_qwen_$b.py" -k "packed and not unpacked and $mode"
  done
done
python -m pytest -vs -rs "$p/ipc/target/test_deepseek_vision_ipc.py" -k 'packed and not unpacked'
python -m pytest -vs -rs "$p/hccl/draft/test_qwen_hccl.py" -k 'packed and not unpacked'
```

### 历史计划与当时的验收条件

以下位置基于 [e8251df3b](https://github.com/Liccol/vllm-ascend/tree/e8251df3b/tests/e2e/common/rlhf/weight_transfer)。各项单独提交。先处理验证可信度，再减少重复实现。旧版第 4.1 节作为原始建议保留。

| 阶段 | 文件与改法 | 验收条件 |
| --- | --- | --- |
| 旧版第一阶段（参数化已撤出） | Target 的模型、backend、packed、reload 参数及 GLM 构造、ParamMeta 已统一。单独评估恢复 packed，保留 DeepSeek Draft 的 #20205 独立限制。 | 合并 main 后 28 项，16 Target、12 Draft。恢复时按实际支持组合逐项检查标记，不扩成全模型笛卡尔积。Step5 留在 A5。 |
| 第二阶段，验证权重是否真的变化 | `reference_check.py:309–330`、`hccl.py:66–115`、`npu_ipc.py:164–215`。统一按每轮期望签名验证 dummy、轮数和结果。给代表用例使用 A/B/A。IPC 两个 trainer 使用同一 seed 序列，避免只改 rank 0。 | A 与 B 冷加载可区分，第二轮错误回放 A 必须失败，恢复结果等于 A。保留其他低成本的重复加载用例，记录额外冷启动成本。 |
| 第三阶段，已提交 #27263 | `weight_source.py:356–445、959–1019、1063–1110`。先统一 _make_tensor(meta) 和按 metadata 顺序遍历，再单独提取目录、资源复制和字节计算。 | 对照完整 name、dtype、shape、顺序和同 seed 内容摘要。保留 Qwen3.8 固定 buffer、V4.1 分片头和 Engram 规则、Step5 CPU 生成及独立进程。核对 checkpoint 索引。 |
| 第四阶段，IPC 生命周期 | `npu_ipc.py:90–98、179–189、228–235`。先合并 barrier、send_weights、empty_cache、barrier，再评估进程组与清理逻辑。 | 两端 barrier 次序相同。保持 Target 的 sleep、分阶段 wake 和 Draft 的 role 切换独立。验证异常、超时及下一次建组。 |
| 第五阶段，Draft | `ipc/draft`、`hccl/draft` 抽取模型 ID 和标记。检查 `draft.py:118–133、223–272` 与 `reference_check.py:417–491` 的重复快照。 | 保留所有 rank 的权重摘要、地址、DFlash 派生张量、图回放和目标模型隔离断言。IPC Draft 当前固定 unpacked，不能仅增加参数就宣称支持 packed。 |

### 合并前记录

第一阶段完成 Target 用例参数化。[本轮差异](https://github.com/Liccol/vllm-ascend/compare/e937b2ff7...050c30312) 基于此前已合并两个 Qwen 包装函数的 `e937b2ff7`。后文流程图和第 1–5 节保留原审查基准。Draft、权重生成和快照逻辑未在本轮调整。

| 提交 | 修改位置与决策 |
| --- | --- |
| `98994f6bf` | [case.py:577–600](https://github.com/Liccol/vllm-ascend/blob/050c30312/tests/e2e/common/rlhf/weight_transfer/case.py#L577-L600) 取消 full_transfer_matrix。调用方选择模型和打包方式。UT 直接引用 QWEN35_CASE，去掉按全局列表下标取模型的依赖。 |
| `6141771dd` | [IPC Target](https://github.com/Liccol/vllm-ascend/tree/050c30312/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target) 合并 MiniMax M3/M3.1 的测试入口。Step5 显式指定 layerwise。Qwen3.5 的 packed 仅保留原有 layerwise 跳过节点，避免为 direct 新增空跑。 |
| `050c30312` | [target.py:9–19](https://github.com/Liccol/vllm-ascend/blob/050c30312/tests/e2e/common/rlhf/weight_transfer/target.py#L9-L19) 按 backend 只导入所需 runner。IPC、HCCL 仍独立调度，分别管理进程和设备。[hccl.py:51–67](https://github.com/Liccol/vllm-ascend/blob/050c30312/tests/e2e/common/rlhf/weight_transfer/hccl.py#L51-L67) 仅在指定模式时设置 VLLM_RELOAD_MODE。 |

**如何声明组合**　`pytest_model_cases(*model_cases, backends=("npu_ipc",), packed_modes=(False,), reload_modes=(None,))` 只在一次调用内做笛卡尔积。None 沿用环境设置。不同模型支持范围不同就分开声明，见 [Qwen IPC:17–28](https://github.com/Liccol/vllm-ascend/blob/050c30312/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L17-L28)。

**自检**　对比前后 pytest 收集结果和拦截的 runner 入参，均为 27 个节点。15 个 Target 的执行参数、顺序、模型标记和跳过规则一致，12 个 Draft 未改。MiniMax 两项及 Step5 的节点 ID 变化，外部按旧 ID 点跑需更新。双后端 × 两种打包 × 两种 reload 的 8 组参数展开检查通过，仅验证参数生成。11 个文件通过 Ruff 检查、格式检查和 git diff --check。

### 合并前第一阶段硬件验证

在 Ascend A3 上验证 `050c3031291cc2c159a31c869cded1fdbed81c55`。CANN 9.3.0.P253、torch 2.13.0+cpu、torch_npu 2.13.0.post1+dev20261216、Transformers 5.19.0。两套环境均按提交核对 Python 源码，复用容器已有二进制扩展及算子。main 的版本字符串仍来自镜像 ebf0f0c00，tag 使用本地生成的版本信息，未从源码重编译。

| 两卡任务 | main d85892a64 | v0.35.0 4cc0dd4cb | 日志编号 |
| --- | --- | --- | --- |
| Weight Transfer UT | 194 通过 | 194 通过 | ut2 / tagut |
| IPC GLM-5.1、5.3 Flash | 2 通过 | 2 通过 | 0 |
| HCCL Qwen3.5 | 2 通过、1 跳过 | 2 通过、1 跳过 | 1 |
| IPC Qwen3.5、3.8 | 3 通过、1 跳过 | 3 通过、1 跳过 | 2 |
| IPC MiniMax M3、M3.1 | 2 通过 | 2 通过 | 3 |
| IPC DeepSeek V4 Vision | 1 通过、1 跳过 | 1 通过、1 跳过 | 4 |
| IPC DeepSeek V4.1，关闭 Engram | 1 通过 | 1 通过 | 5 |

IPC 使用 TP2，HCCL 使用 TP1 和独立训练卡。Qwen3.5 两个后端均运行 layerwise 和 direct。HCCL direct 按 20260915 → 20260916 → 20260915 更新并逐轮对照参考推理结果。同种子重复加载只验证重复路径。三项 packed 沿用仓内跳过标记，原因是接收缓冲跨流读写顺序问题（#18726）。Step5 需要 A5，Draft 仅核对收集结果。尚未满足完整合入验证要求。

首轮隔离环境缺少 examples/rl 和自定义算子 vendors 目录，分别导致 UT 初始化报错和服务启动失败。补齐同提交样例及容器算子后重跑。记录保留在本地 `190-phase1-050c30312.tar.gz`，最终结果见 ut2.log、tagut.log、main0–5.log、tag0–5.log 及对应退出码。以下命令在两套独立源码目录分别执行。

每套 Qwen 日志均有 18 条 Failed to load weights（HCCL 2、IPC 16），各任务退出时还有 resource_tracker 清理提示。推理结果对照通过，未逐张量核验，也未确定资源告警归因。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" VLLM_USE_MODELSCOPE=True PYTHONDONTWRITEBYTECODE=1 VLLM_RL_TEST_DEVICE_INDEX=0
p=tests/e2e/pull_request/two_card/rlhf/weight_transfer
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -rs tests/ut/distributed/weight_transfer
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m pytest -vs -rs "$p/ipc/target/test_glm_ipc.py"
ASCEND_RT_VISIBLE_DEVICES=2,3 python -m pytest -vs -rs "$p/hccl/target/test_qwen_hccl.py"
ASCEND_RT_VISIBLE_DEVICES=4,5 python -m pytest -vs -rs "$p/ipc/target/test_qwen_ipc.py"
ASCEND_RT_VISIBLE_DEVICES=6,7 python -m pytest -vs -rs "$p/ipc/target/test_minimax_ipc.py"
ASCEND_RT_VISIBLE_DEVICES=8,9 python -m pytest -vs -rs "$p/ipc/target/test_deepseek_vision_ipc.py"
ASCEND_RT_VISIBLE_DEVICES=10,11 python -m pytest -vs -rs "$p/ipc/target/test_deepseek_ipc.py"
```

</details>

<details>
<summary>展开初版调研、模型对照和历史改造方案</summary>

审查基准为 [PR #26932](https://github.com/vllm-project/vllm-ascend/pull/26932) 的 [9a907d1c8](https://github.com/Liccol/vllm-ascend/commit/9a907d1c855aaa52526e45811d43c50b0f728da6)，基于 main `1f99dd21f`，配套 vLLM [d85892a64](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/distributed/weight_transfer/base.py#L191-L251)。初版只做源码审查，最新验证见整改进度。节点数按装饰器静态展开，未运行 pytest 或 NPU，不沿用变基前的通过率。

## 初版调研的结论与决策

**优先统一权重源怎样产出张量、Target 怎样对照参考结果、IPC 两个 rank 怎样完成同一轮发送。** 继续保留 `meta_model_builder`。一个模型只需改变构造时，写一个构造函数即可。只有元数据来源、采样或落盘协议确实变化时才用专用 WeightSource。

用两个维度约束改造范围。模型决定“有哪些张量、具体值和输入是什么”，后端决定“何时能发、何时能推理、怎样释放资源”。Target 与 Draft 各自拥有一套测试判据。新模型通常只改 Case 和模型适配函数，无需复制 IPC/HCCL 事务。

### 第一性原理拆解

- **可检验事实**：各训练 rank 必须看到相同、稳定、有序的 metadata。启动权重与在线权重应按同一规则生成。只更新 Draft 时必须保住 Target。证据见上游 `base.py:212–246` 和 [draft.py:237–275](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L237-L275)。
- **未经验证的假设**：所有模型都能构成 HF CausalLM、同 seed 跨 CPU/NPU 就会同值、两次发送相同权重能证明第二次更新生效。三者都不能作为设计前提。
- **硬约束与习惯**：设备容量、跨 rank 同步次序、权重布局和运行中地址复用是约束。文件按模型拆分有 CI 调度价值，但不要求每个文件独立实现参数化和事务。
- **最小方案与证伪**：保留三种布局来源，统一其输出后的遍历。用同一小模型比较改造前后完整有序元数据和逐张量摘要，再用不同 seed 做一次反向对照。任一名称、顺序、dtype、shape、值不一致即停止扩展改造。

## 1. 初版调研时的流程

[![01　从用例导入到随机权重生成](assets/e2e/target-flow.png)](assets/e2e/target-flow.png)

**图 01　从用例导入到随机权重生成**　[编辑源文件](assets/e2e/target-flow.drawio)

**沿 Qwen3.8 走一遍**　[入口文件](https://github.com/Liccol/vllm-ascend/blob/9a907d1c8/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L16-L22) 将 Case 交给 IPC runner。工厂选中 Qwen38WeightSource，读取配置并缩到四层。模型在 meta 设备上只提供布局，PLE 的乘数、词表大小和偏移量按配置生成。其余随机权重等到写盘或发送时才逐个生成。普通 HF 路径无需下载完整预训练权重。

[![02　从参考权重到在线校验](assets/e2e/update-order.png)](assets/e2e/update-order.png)

**图 02　从参考权重到在线校验**　[编辑源文件](assets/e2e/update-order.drawio)

**看一次更新是否生效**　首次需要参考时，测试写入 checkpoint 并冷加载，取得参考签名后释放设备。随后启动 TP2 在线服务，先记录 dummy 签名，再发送相同 seed 对应的权重。Qwen3.8 的两个训练 rank 都要在发送后清缓存并完成同步，才能唤醒 KV。两轮 A 的签名都要与冷启动一致。若第二轮错误地保留第一轮的 A，这组用例无法区分，需另用 A/B 对照。

### 1.1 从 pytest 到在线推理

| 阶段 | 当前行为 | 入口 |
|---|---|---|
| 用例发现 | 两卡目录按后端、角色、模型拆成 11 个测试文件。Target 通过 case、packed、可选 reload_mode 组合。Draft 按算法及后端展开 | [入口目录](https://github.com/Liccol/vllm-ascend/tree/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/two_card/rlhf/weight_transfer)，[case.py:595–637](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L595-L637) |
| 模型配置 | 选择仓库、缩层、专家数、特殊结构、prompt、额外服务参数。服务端通过 HF overrides 和 mp executor 启动 | [case.py:34–90](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L34-L90) |
| 建源 | Target 调 `make_weight_source`，有 factory 则使用，否则走 FixedRandom。Draft 直接构造 FixedRandom，IPC 对端按角色和 seed 重建 | [weight_source.py:1113–1124](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1113-L1124)、[draft.py:150–164](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L150-L164)、[npu_ipc.py:238–264](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L238-L264) |
| 获取布局 | 普通 HF 枚举 meta 参数和 buffer，Step5 从官方模型的 state_dict 提取，V4.1 从索引和分片头提取 | [weight_source.py:272–335](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L272-L335)、[weight_source.py:927–963](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L927-L963)、[weight_source.py:1031–1064](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1031-L1064) |
| 生成权重 | 固定 seed 默认为 20260915，按 seed 和最终名称的 SHA256 派生单张量 seed。每次迭代重新生成。packed 缓冲下限为 1 GiB，最大单张量另加 128 MiB 余量 | [weight_source.py:180–243](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L180-L243)、[weight_source.py:1100–1110](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1100-L1110) |
| 冷启动参考 | 写临时 checkpoint，按实际 TP 等待显存，独立服务冷加载并采集签名，退出后再启动在线服务。Target 按 case.id、seed、显存比例、TP、设备与环境缓存参考 | [weight_source.py:1128–1132](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1128-L1132)、[reference_check.py:127–189](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L127-L189)、[reference_check.py:262–306](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L262-L306) |
| 在线更新 | Target 从 dummy 起步，Draft 从 T0+D0 起步。训练端 `send_weights()` 管理传输事务，测试端控制调度与设备资源 | [npu_ipc.py:105–214](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L105-L214)、[hccl.py:51–116](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/hccl.py#L51-L116)、[draft.py:189–275](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L189-L275) |
| 推理校验 | 文本或 token ID 请求取输出文本和逐 token logprobs。视觉用例再发图文请求。温度 0、seed 0、最多 8 token。Draft 另取逐 rank 运行状态 | [reference_check.py:194–259](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L194-L259)、[draft.py:92–133](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L92-L133) |
| 清理 | 退出训练引擎、回收 peer 和进程组、关闭服务及临时目录。异常时也要执行，且不能在传输失败后恢复调度 | [npu_ipc.py:194–208](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L194-L208)、[npu_ipc.py:295–314](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L295-L314)、[hccl.py:111–116](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/hccl.py#L111-L116)、[draft.py:270–275](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L270-L275) |

### 1.2 传输方式和实际判据

| 路径 | 设备与轮次 | 不可丢的操作 | 能证明什么 |
|---|---|---|---|
| Target IPC | TP2，同卡两训练 rank，dummy → A → A，包括 Qwen3.5 direct | pause → sleep(2) → 仅唤醒 weights → 两 rank 同步、发送、清缓存、再同步 → 唤醒 KV 并自动恢复 | 两轮睡眠、重载与推理都与冷加载 A 一致。相同 A 不能独立识别复用上一轮值 |
| Target HCCL layerwise | 推理 TP1 加独立训练卡，dummy → A → A | pause → send → resume，每轮取签名 | 重复事务结果一致，第二轮不变仍可能过关 |
| Target HCCL direct | 同上，dummy → A → B → A | 先建立 B 和 A 两个独立参考，要求 A、B 签名不同 | 证明更新可区分且能恢复，仍只覆盖请求命中的路径 |
| Draft IPC / HCCL | IPC TP2，HCCL TP1 加训练卡。冷加载 T0+D1，在线 T0+D0 → T0+D1 → T0+D0 | 只 pause/resume，禁止 sleep(2) 丢弃另一模型。IPC 仍需双 rank 同步 | proposal、摘要、推理结果对齐参考。检查 Target 隔离、存储地址、图执行和投机计数 |

Draft 已由 `run_draft_weight_transfer` 统一调度，两个后端只提供 transfer_context。D0 直接取在线启动时的基线，只额外冷启一次 D1。保留这一点。跨服务比内容，同服务内比地址。见 [draft.py:136–275](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L136-L275)、[hccl.py:137–174](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/hccl.py#L137-L174)、[npu_ipc.py:276–334](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L276-L334)。

### 1.3 当前用例矩阵

| 测试范围 | 静态节点数 | 显式 skip | 说明 |
|---|---:|---:|---|
| IPC Target | 12 | 2 | Qwen3.5 3、Qwen3.8 1、GLM 2、MiniMax 2、V4.1 1、V4 Vision 2、Step5 1。跳过 Qwen3.5 和 Vision 的 packed |
| HCCL Target | 3 | 1 | 只有 Qwen3.5 两种 unpacked 模式及一个 packed 占位 |
| IPC Draft | 4 | 2 | Qwen 两种方法，DeepSeek 两种方法整文件跳过 |
| HCCL Draft | 8 | 6 | 四种方法各两种打包选项。DeepSeek 全跳过，Qwen packed 跳过 |
| 合计 | **27** | **11** | 剩余 16 个只是无显式 skip，其中 Step5 由 [A5 规则](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/.github/workflows/configs/test_config.yaml#L137-L139) 调度。设备、资产和运行时条件仍会影响结果 |

- 统计以实际测试入口为准。`MODEL_CASES` 中的 DeepSeek V4 纯文本 case 没有独立 Target 入口。`full_transfer_matrix=True` 也不会主动生成 HCCL 文件。未收集、显式跳过、硬件受限、已通过需分开。
- 最新分支 V4.1 的 `skip_reason` 已撤掉，`engram_layer_ids=[]`。测试文件开头仍提 host-offload，不能据此宣称实测了 Engram。见 [case.py:267–315](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L267-L315) 和 [V4.1 入口](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_deepseek_ipc.py#L4-L24)。
- Packed 的跳过原因见 [case.py:449–458](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L449-L458)。DeepSeek Draft 另有 [模块级跳过](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/draft/test_deepseek_ipc.py#L11-L15)。两种原因重叠时只计一次。旧版 14 通过、12 跳过另加 1 个 A5 未跑，是历史实测。

## 2. 模型特异性逐项对照

| 模型与位置 | 布局、采样或启动特例 | 统一方式与保留边界 |
|---|---|---|
| Qwen3.5 [case.py:138–162](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L138-L162) | 多模态配置中只枚举 text_config，切到 CausalLM，前缀 `model.language_model.`，四层含线性和全注意力 | 复用 HF 路径。两后端均显式测 direct、layerwise，矩阵规则与模型结构分开 |
| Qwen3.8 [case.py:175–222](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L175-L222)、[weight_source.py:447–474](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L447-L474) | 保留条件生成和 MRoPE，源端只建文本。PLE 三张整数表按真实哈希和词表布局生成，2 GiB 分片，禁止图片视频输入 | 继续覆盖 `_fixed_buffer_values`，保留拷贝和形状检查。不能把三个表当普通随机路由表，也不能计入视觉验证 |
| GLM5.1 [case.py:343–351](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L343-L351) | 4 层、8 专家，走默认 HF 枚举和融合专家展开 | 无需子类。模型缩减参数留在 Case |
| GLM5.3 Flash [case.py:353–379](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L353-L379)、[checkpoint_adapters.py:265–298](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L265-L298) | TextModel 加 lm_head，KDA conv1d 拆 q/k/v，gate bias 纳入参数，重命名 HC 和 forget_gate | 保留 `meta_model_builder` 和名称映射，不全局注册。构造与命名职责不同，可放同一模型段落 |
| MiniMax M3 / M3.1 [case.py:386–447](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L386-L447)、[checkpoint_adapters.py:212–263](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L212-L263) | 共享文本前缀、名称映射、dense/shared gate-up 拆分和 640 token 稀疏注意力输入。M3.1 清除量化、四层均用稀疏注意力 | 保留 `replace` 和调用通用专家展开的方式。不要换成短文本或机械合并为一个用例 |
| DeepSeek V4 / Vision [case.py:224–252](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L224-L252)、[case.py:321–341](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L321-L341)、[checkpoint_adapters.py:28–85](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L28-L85)、[checkpoint_adapters.py:162–211](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L162-L211) | 专家 w1/w3/w2、压缩器与 indexer 路径重命名，专家维度修正。Vision 另补视觉参数和图片请求 | 复用名称和维度适配，图片由统一签名方法处理。纯文本定义还供 Draft 派生，不能因无独立入口删除 |
| DeepSeek V4.1 [weight_source.py:495–535](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L495-L535)、[weight_source.py:812–963](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L812-L963) | 从同步索引选分片，只读所需 header。过滤量化附属项，识别 dense INT8 与打包 FP4，按 BF16 运行布局还原。CPU 采样，attn_sink、路由整数表另有规则 | 仅共享布局完成后的遍历和落盘工具。header 已是 checkpoint 名，严禁再走 HF 参数展开。该历史版本关闭 Engram，53f221fd7 已启用缩小的 Engram |
| Step5 VL [case.py:98–136](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L98-L136)、[weight_source.py:1031–1098](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1031-L1098) | 分别下载配置和官方源码，spawn 隔离绝对导入，TP1 取完整 state_dict，保留 FP32 ssmax_s。gamma、ssmax_s 为 1，bias 为 0，CPU 采样写 256 MiB 分片，在线拷至设备，图文验证 | 与 GLM 同样缺标准映射，但跨进程只返回轻量布局。保留专用源和嵌套配置合并 |
| Qwen3 EAGLE3 / DFlash [checkpoint_adapters.py:86–115](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L86-L115)、[reference_check.py:417–438](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L417-L438) | 省略共享 embedding、head，补 fc 和 norm。EAGLE3 首层 Q/K/V 输入翻倍，DFlash 额外跟踪融合 KV、K norm、hidden norm 三个派生张量 | 已共享转换与 Draft 事务。仅将三张量的取值逻辑留在 DFlash，摘要计算通用 |
| DeepSeek MTP / DSpark [checkpoint_adapters.py:117–160](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L117-L160)、[case.py:527–592](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L527-L592) | 只取首层，映射到 mtp.0，保留 FP32 HC。MTP 加双投影和 norm，DSpark 加主投影、Markov 和置信度头，使用 probabilistic | 共用前缀转换，保留方法专有字段及跳过原因，不能写成当前已验证 |

### 2.1 权重生成的固定顺序

HF 参数按 **原名 → namespace 前缀 → 融合专家展开 → checkpoint 名称映射和形状修正 → 补充参数 → Draft 整体适配 → 唯一性检查 → ParamMeta** 处理。注意 [weight_source.py:288–327](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L288-L327) 中形状修正使用展开后的名字，与最终名称映射并列。提前改名会让后缀匹配失效。buffer 单独枚举，持久化浮点和非浮点表各有规则，不走专家展开。固定表的取值键必须和 metadata 用同一套名称转换。

`_sampled_tensor` 已统一基本采样。普通 HF 在设备上按目标 dtype 采样。V4.1、Step5 在 CPU 以 FP32 采样后转换。普通浮点范围为 ±0.02，指定 norm 为 0.9–1.1。路由表按行 top-k 保证不重复，前提是 top_k 不超过专家数。见 [weight_source.py:189–243](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L189-L243)、[weight_source.py:356–373](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L356-L373)、[weight_source.py:965–978](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L965-L978)、[weight_source.py:1067–1082](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1067-L1082)。比较结果时固定采样设备和名称，不能为了减少分支统一搬到 CPU。

## 3. 相似操作、可统一的方法和边界

[![03　整改位置和保留边界](assets/e2e/model-layout.png)](assets/e2e/model-layout.png)

**图 03　整改位置和保留边界**　[编辑源文件](assets/e2e/model-layout.drawio)

下列方法名是建议，非当前已存在接口。优先改已有文件，保持每次提交可以独立回退。

| 优先级 | 相似操作及证据 | 具体改法 | 不能改变的行为 |
|---|---|---|---|
| P1 | HF、V4.1、Step5 均循环 metadata 构造张量。[weight_source.py:374–389](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L374-L389)、[weight_source.py:961–990](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L961-L990)、[weight_source.py:1063–1092](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1063-L1092) | 将普通源 `_make_tensor(name, shape, dtype)` 改为 `_make_tensor(meta)`，再提取 `_iter_tensors(metadata, make_tensor)`。普通源与 V4.1 的 iter_full 使用它。Step5 的 _cpu_tensors 使用它，在线再 .to(device) | cached_property、顺序、固定表、每轮生成新张量、原有 no_grad 范围。先查外部 iter(source) 调用，再决定删不删 __iter__ |
| P1 | 三个 writer 均建目录、复制资源、写 safetensors。[weight_source.py:407–444](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L407-L444)、[weight_source.py:991–1019](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L991-L1019)、[weight_source.py:1092–1098](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1092-L1098) | 将 mkdir 并入已有 `_copy_checkpoint_assets` 或用 `_prepare_checkpoint_dir`，复用 `_write_sharded_safetensors`。将单张量字节计算统一成 `_tensor_nbytes(meta)` 供分片预检与 packed sizing | 普通源可单文件。Qwen3.8 用 generated 前缀和同步释放。V4.1 要 index、model 前缀。Step5 落盘直接消费 CPU 张量。避免引入多布尔参数的万能 writer |
| P1 | 三处 IPC 发送相同。[npu_ipc.py:88–98](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L88-L98)、[npu_ipc.py:166–193](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L166-L193)、[npu_ipc.py:228–236](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L228-L236) | `_send_ipc_weights(engine)` 只做 barrier → send_weights → empty_cache → barrier。Target 主/从及 Draft 共用 | 保留双 barrier。role 与 engine.source 在调用前绑定。sleep、wake、控制请求只由对应事务管理 |
| P1 | IPC rank 0、peer 及 Draft 重复 trainer_init、Gloo 初始化和回收。[npu_ipc.py:59–103](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L59-L103)、[npu_ipc.py:139–207](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L139-L207)、[npu_ipc.py:217–226](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L217-L226)、[npu_ipc.py:238–314](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L238-L314) | 先将已有 `_create_draft_ipc_trainer` 泛化为 `_create_ipc_trainer(client, source, rank, packed, ...)`，显式保持现有参数。另用一个上下文管理进程组生命周期，父进程共用 peer 退出检查 | Target 源由 factory 生成，Draft 需逐轮绑定角色。保留 rank、设备和超时。只有本测试创建的组才能销毁 |
| P1 | 两个 Target 后端均需参考、dummy、逐轮推理、对照。[reference_check.py:262–330](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L262-L330)、[hccl.py:64–115](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/hccl.py#L64-L115)、[npu_ipc.py:166–214](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L166-L214) | 将 `assert_weight_update_matches_reference` 改为按预期 seed 序列校验。公共函数负责推理和比对，后端提供执行一次传输的操作。先统一断言，再视重复量决定是否搬整个循环 | A/B 必须独立冷加载，参考键取实际 source.seed，校验轮数。IPC 不得因 rank 0 提前断言导致 peer 无限等待 |
| P2 | 两个 Qwen reload 参数函数重复，两个 HCCL Draft 文件重复 packed 参数 | 在 [case.py:595–637](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/case.py#L595-L637) 沿用 `pytest_model_cases`，以 `pytest_reload_cases(backend, model_cases, modes)` 代替两份 Qwen 展开。两份 Draft 文件共用参数列表生成方法 | packed 只保留一个 layerwise 占位。`reload_mode=None` 不能改为默认显式 layerwise，后者还会设置 V2 runner。保留 pytest ID、marks、CI 路径 |
| P2 | Draft 拍摄普通参数和派生张量时重复做 digest 与地址。[reference_check.py:417–455](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L417-L455) | 抽 `_tensor_snapshot(tensor)` 返回 digest 与 data_ptr。DFlash 仅列出派生字段 | 保留全部 rank，内容跨服务对比、地址只在同一服务比较。不要为所有 Target 增加全量回传 |
| P2 | Draft 初始源和 D1 重复建立同一 T0 布局。[draft.py:156–164](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/draft.py#L156-L164)、[weight_source.py:330–336](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L330-L336) | 先允许写组合 checkpoint 时显式传入 draft_source，再评估对同一只读 T0 复用 metadata。D0、D1 独立持有 seed | 不缓存实际 NPU 权重，不共享可变 seed，不把 D1 的参考从在线发送结果生成。无实测收益前不做跨进程缓存 |

### 3.1 哪些相似操作不能直接合并

1. **配置覆盖**。[weight_source.py:170–177](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L170-L177) 更新 HF 对象。[weight_source.py:1022–1029](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L1022-L1029) 对原始 JSON 递归合并。[weight_source.py:437–444](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L437-L444) 对 Draft 顶层 update。三者的嵌套字段替换语义不同。应先比较最终 config.json 和实例化后的配置，再决定是否共用。不要把对象序列化回原始 config。
2. **布局构造**。保留 `meta_model_builder` 处理缺少 CausalLM 映射但有 backbone 的模型。`weight_source_factory` 用于完整建源方式变化。无需再增加 metadata_builder 或模型名称判断。配套上游 [ModuleSource](https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/distributed/weight_transfer/base.py#L282-L325) 基于现有模块参数，无法单独提供合成值、改名、额外 buffer 或 header 布局。
3. **启动与恢复**。`_common_serve_args` 已集中 dtype、TP、显存、覆盖项。Draft 有独立 tokenizer、speculative config、图捕获和 worker extension，见 [reference_check.py:495–543](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L495-L543)。保留 Target 和 Draft 两个入口，禁止将全部后端抽成一个带多重角色判断的 runner。
4. **校验深度**。Target 的签名是请求级证据。冷启动与传输共用生成器时，双方都漏掉同一 tensor 仍有盲区。对模型适配改动，应独立比较基线的键集合及布局。Draft 的投机计数、proposal、地址和图执行分别覆盖不同失败模式，不能只留最终文本。

## 4. 具体改造顺序与验证方式

### 4.1 建议分成独立提交

| 顺序 | 建议提交 | 修改点 | 最小验收 |
|---|---|---|---|
| 1 | 统一单张量构造入参 | 仅 `weight_source.py`。三类都接收 ParamMeta，抽有序遍历。保留模型专属值规则 | 同 seed 比对完整元数据与张量哈希，重复迭代无状态漂移。覆盖普通 HF、Qwen3.8、GLM5.3、V4.1 和 Step5 |
| 2 | 复用 checkpoint 准备逻辑 | 仅合并目录准备、资源复制与字节计算，保留已有分片写入器 | 单文件、索引文件、嵌套 draft 目录、Step5 配置和 ssmax_s dtype 与基线一致 |
| 3 | 统一 IPC 发送 | 单独提取四步发送，不移动 sleep 和 wake | TP2 Target 和 Draft 各跑两轮，两卡无提前恢复 |
| 4 | 统一 IPC 初始化与清理 | 抽取 trainer 和进程组公共部分，保留 role、client、packed 差异，限制环境变量作用域 | 正常与超时路径都能收尾，后续用例可建组，异常后不误 resume |
| 5 | 统一 Target 校验 | 将期望 seed 序列和参考签名显式传入，保留现有 A/A 与 A/B/A | HCCL direct 的第二轮若回放 A 必须失败。两后端都检查 dummy、轮数、每轮签名 |
| 6 | 简化收集与快照 | 参数展开和 snapshot 各独立提交。先检查是否有按函数名调度的 CI | 比较收集出的节点、ID、marks，检查 DFlash 三个派生张量和所有 rank 的地址仍被验证 |

建议当前草稿保持 GLM 和 ParamMeta 两个主题。上述 1、2 可作为后续权重源精简。3、4 涉及多进程时序，独立提交。5、6 不与改 seed 或重新启用 packed 混合。无需新增通用注册中心或搬迁全部测试文件。

### 4.2 最小实现示意

```python
# weight_source.py
def _iter_tensors(metadata, make_tensor):
    for meta in metadata:
        yield meta.name, make_tensor(meta)


# npu_ipc.py
def _send_ipc_weights(engine):
    dist.barrier()
    engine.send_weights()
    torch.npu.empty_cache()
    dist.barrier()
```

第一个方法只统一“按顺序生成”。若最终只剩一个调用点，直接保留生成器表达式即可。模型特殊值检查继续放在相应 `_make_tensor`，使用 `with torch.no_grad()` 的调用方继续持有其上下文。第二个方法仅在两端都准备好时调用，失败走有超时的清理路径，不能在 finally 里无条件进入下一道 barrier。

Target 的建议校验接口如下。IPC 在全部发送和 peer 回收后比对，HCCL 可每轮调用同一个单轮断言，保留现有快速失败能力。

```python
def assert_round_matches(case, round_id, seed, actual, references):
    assert actual == references[seed], (
        f"{case.id}: round {round_id} differs from startup seed {seed}"
    )
```

单行断言本身不值得建新层。真正应共用的是“检查 dummy 可区分、检查不同 seed 的参考可区分、核对轮数、按轮定位差异”这一组规则。可直接扩展现有断言函数，用 `zip(..., strict=True)` 防止缺失轮次被截断。不要把所有逻辑移进回调。

### 4.3 单独增强多轮验证

- 首选现有 Qwen3.5 两后端的代表用例，保留首轮 A，第二轮换 B。需要验证恢复的路径使用 A → B → A。仅有 A → A 的场景继续描述为重复加载或生命周期覆盖。若要求每个模型都证明不同权重生效，则每个相关模型都需可区分的 A/B 参考，不能用代表用例替代。
- HCCL direct 已有可复用逻辑。IPC 要将同一个 seed 元组随 `mp.spawn` 传给 peer，两个 rank 在本轮生成前都设置 seed。只改父进程会让同一轮混入不同来源。先完成各冷启动，在线更新期间不并发新起参考服务。
- A、B 必须满足冷启动签名可区分。固定 PLE 表、Step5 常量不要求随 seed 变化。验证第二轮故意重放 A 会被检测到可用于一次性负对照，不把故障注入提交到正常用例。
- 代价是额外的 B 冷启动和 checkpoint 写入。先在现有代表路径评估，不声明节时，不批量新增矩阵。保持原 A/A 断言的纯代码重构不能被描述为完成多轮不同权重验证。

## 5. 风险复核与覆盖边界

| 检查角度 | 证据及反向核查 | 建议 |
|---|---|---|
| 安全与隔离 | [npu_ipc.py:111–121](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L111-L121) 直接给父进程设置 `VLLM_ALLOW_INSECURE_SERIALIZATION`，Draft 在 [npu_ipc.py:317–325](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L317-L325) 用 monkeypatch。独立 pytest 进程退出会清除，但同进程后续用例仍受影响 | 在 Target 的整个 server、spawn 和发送作用域用可恢复环境，保留子进程所需设置。不要把允许反序列化扩展到 HCCL |
| 性能与资源 | [weight_source.py:416–436](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L416-L436) 单文件会把 tensor 汇集到 CPU，分片已有流式写入。[reference_check.py:152–165](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L152-L165) 已缓存参考。既有机制能缓解部分开销，无实测数据证明统一后提速 | 不全量缓存权重，不在默认路径额外生成完整摘要。保留释放时机和单张量大于分片限制时的处理 |
| 边界与正确性 | [weight_source.py:322–327](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L322-L327) 对 HF 做非空、唯一性检查。[weight_source.py:217–234](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L217-L234) 中 top_k 大于专家数时无法同时满足不越界和不重复。未发现现有模型触发 | 如统一布局检查，放在每个源建完 metadata 后一次性执行。只对确认为路由表的张量校验 top_k，不能把 PLE、bit 表归为同种 |
| 异常与时序 | [npu_ipc.py:194–207](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L194-L207) 的 Target 清理顺序与 [npu_ipc.py:295–314](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L295-L314) 的 Draft 不同。正常退出两者均可工作，若 shutdown 抛异常，前者后续回收可能被打断 | 借用 Draft 的嵌套 finally、限时 join 和仍存活才 kill 的顺序。失败优先保留原异常，避免永久等待。未在设备注入异常 |
| 可维护性 | [reference_check.py:134–147](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L134-L147)、[reference_check.py:262–273](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L262-L273) 标注 FixedRandom，但 Target 也接收专用源。上游 WeightSource 本身不保证 seed、case_id、write_checkpoint | 先盘点调用者。若调整类型，用小型测试侧 Protocol 描述实际依赖，或沿用现有具体类型联合。避免仅将类型放宽到上游基类造成误导 |

**目录外关联测试**（不计入 27 个节点）

- [Weight Checker](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/two_card/rlhf/state_transitions/test_weight_checker.py#L200-L258) 与 [HCCL 段](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/two_card/rlhf/state_transitions/test_weight_checker.py#L306-L369) 使用 Qwen3-0.6B，声明两种 packed 参数，检查发送、reset、恢复和 checksum。公共源变更需回归这两条路径。它们不能替代主矩阵的冷启动推理比对，参数声明也不代表已通过。
- [单卡 packed clone](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/one_card/test_packed_clone_order.py#L25-L65) 覆盖跨流顺序及张量生存期，[稀疏 HCCL](https://github.com/Liccol/vllm-ascend/blob/9a907d1c855aaa52526e45811d43c50b0f728da6/tests/e2e/pull_request/four_card/test_sparse_hccl_checkpoint.py#L186-L220) 比较 Qwen3 MoE 的稀疏加载与原生 dense 参考。保留独立检查，不强行复用 Target 生命周期。

### 5.1 执行前后的核对命令

在对应版本环境的仓库根目录执行，前后分别保存输出。以下是待执行的验证步骤。

```bash
p=tests/e2e/pull_request/two_card/rlhf/weight_transfer
git rev-parse HEAD
cat .github/vllm-main-verified.commit
python -m pytest --collect-only -q "$p"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -rs tests/ut/distributed/weight_transfer
python -m pytest -v -s -rs "$p/ipc/target/test_qwen_ipc.py"
python -m pytest -v -s -rs "$p/hccl/target/test_qwen_hccl.py"
python -m pytest -v -s -rs "$p/ipc/draft/test_qwen_ipc.py" "$p/hccl/draft/test_qwen_hccl.py"
```

上述为代表路径。按改动范围继续执行 GLM、MiniMax、DeepSeek Vision、V4.1 和 A5 Step5，分别记录 main 与 tag、设备、TP、后端、模式、权重序列、跳过原因及日志。合入前需补齐受支持的 IPC/HCCL、pack/unpack 和真实多轮更新证据。当前未完成，不建议据本报告判定可合入。

**最终建议**：先做第 1、3 项，两项分别落在权重生成和 IPC 发送，边界清楚且无需扩展 Case。第 2、4、5 项按独立提交推进。第 6 项及 Draft 布局复用在确认维护收益后再决定。保留有各自校验价值的模型与测试，不以删用例数衡量统一效果。


</details>

## 6. vLLM 权重更新测试设计调研

<details>
<summary>展开上游用例与 Ascend 覆盖差异</summary>

**第一阶段建议保持现有实现。** 上游把“数据有没有传对”“模型有没有用上新权重”“重复更新后服务状态是否正常”分给不同测试。对 #26932 最有帮助的是选对验证层次，明确每个用例能发现的错误。现有公共参数入口、按需生成权重和独立冷加载对照都值得保留。

本节只做源码与 CI 配置对照，没有运行上游 GPU 测试，也没有测量 CI 耗时。Ascend 以 [#26932 的 1de9093fb](https://github.com/Liccol/vllm-ascend/commit/1de9093fb895e9259a9c63e48de01d2e8cf521c8) 为准，不计入第三阶段。上游检查了 [调研时 main](https://github.com/vllm-project/vllm/tree/a1fb5e0685e9d88fc56af81305e62a17bc3ea7e7)，[PR 配套 99330f377](https://github.com/vllm-project/vllm/tree/99330f377dc502ffdfeec5a9912aa884f61cf871) 和 [v0.35.0](https://github.com/vllm-project/vllm/tree/4cc0dd4cb95e7cbe783e2532778520cfda95b914)。下列上游链接默认固定到配套提交。与该提交相比，调研时 main 的普通传输、RL 状态、重载、Draft 及 inproc 测试逻辑一致，M2N 测试有一处初始化调用适配。

### 6.1 上游把哪些问题分开测

| 要回答的问题 | 上游入口与具体做法 | 可以发现什么，不能证明什么 |
| --- | --- | --- |
| 调用顺序、元数据是否正确 | [RecordingClient](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L2297-L2326) 记录调用，[脚本化权重源](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L3189-L3268) 故意让声明和实际迭代的顺序、dtype、数量不符。另测[上轮失败后重发元数据](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L3056-L3116)。 | 不用起模型就能暴露协议错误。mock 无法覆盖真实设备上的异步读写顺序。 |
| 张量是否送到正确进程 | [IPC](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L2167-L2207) 在同一 GPU 调度 Ray 进程，区分 ray/http 两种传递方式。[多源 NCCL](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L1152-L1205) 用两个发送方和两个接收方，每个发送方 10 个 8×8 张量，packed/unpacked 各跑两轮。 | 各接收方比较每个名称对应的张量元素之和及加载次数，能发现漏收、重复加载。数值和不能保证元素顺序，也不能证明推理读到了更新。 |
| packed 分块协议能否正确结束 | [IPC 中途结束](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L2271-L2295) 首块带句柄，后续块复用。先检查拼出的实际值，再截断传输，要求 finish 明确报错。 | 能查句柄和结束条件。此处有模拟对象，不能据此推断 NPU 跨流复用缓冲区安全。 |
| HTTP 服务能否跑通 | [Buildkite](https://github.com/vllm-project/vllm/blob/a1fb5e0685e9d88fc56af81305e62a17bc3ea7e7/.buildkite/test_areas/distributed.yaml#L346-L358) 直接运行两个示例。[IPC](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/examples/rl/rlhf_http_ipc.py#L151-L181) 选 unpacked，[NCCL](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/examples/rl/rlhf_http_nccl.py#L162-L195) 选 packed。dummy 启动，真实模型作为训练端权重源，传输后打印生成结果。 | 这两个脚本没有断言更新后的文本等于可信参考。不能因为 CI 跑了示例，就计为全部组合或数值正确性覆盖。 |
| 实际权重能否还原 | [weight_checker](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/entrypoints/e2e/rl/state_transitions/test_weight_checker.py#L96-L147) 先取基线摘要，清零，再通过 CUDA IPC 传回原模型并校验。随后给 norm.weight 加 1，要求再次发送时明确报出对应参数。另有 TP2/DP2 的 worker 覆盖检查。 | 能定位错误参数。后一次故意失败验证的是比较器，不能算成功应用 B 后的推理验证。 |
| 推理是否使用新权重 | [torchrun inproc](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_torchrun_inproc_weight_transfer.py#L24-L87) 在 TP2 下保存冷启动输出，扰动全部参数，执行 sleep 2、唤醒权重、发送、唤醒 KV、重置缓存。要求 token IDs 与累计 logprob 组成的结果发生变化，恢复原参数后精确回到基线。 | 验证恢复路径，但中间只要求不同，错误的 B 也可以满足这一条件。Ascend 的独立 B 冷加载对照更严格。 |
| 重载后是否仍用原地址 | [test_reload_weights](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/model_executor/model_loader/test_reload.py#L1344-L1435) 用同一模型先后加载乘法、加法 checkpoint，要求 “3 4 = 12” 和 “3 4 = 7” 的困惑度排序翻转，同时检查各 rank 地址。[DFlash](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/v1/e2e/spec_decode/draft_model/test_draft_weight_reload.py#L40-L67) 先预热图，再按 direct/layerwise 检查 Draft 地址。 | 这是模型重载测试，不能记作 IPC/NCCL 传输。地址稳定也不能单独说明数值正确。 |
| 出错后能否恢复并复用图 | [M2N](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer_m2n.py#L2129-L2218) 区分初始化失败与首次同步失败，核对 incomplete 状态，销毁重建后检查连续更新和图标识。 | 同一生命周期中检查故障、恢复和后续推理。依赖 CUDA/NCCL M2N，不能直接移植至 HCCL。 |

### 6.2 最有参考价值的三种权重构造

**已有真实模型时，优先用 ModuleSource。** [上游实现](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/vllm/distributed/weight_transfer/base.py#L288-L337) 从 named_parameters() 收集有序 ParamMeta，读取实际参数或聚合 DTensor。适合训练进程已有模型的情况。它不枚举普通 buffer，也不负责按 checkpoint 规则重命名。为了复用它而额外构造一份完整模型，会改变目前的内存使用方式。

**只需要验证传输时，用容易识别的小张量。** 多源 NCCL 用来源和序号确定常量值，M2N 的 [MixedLayoutSource](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer_m2n.py#L1306-L1336) 直接声明行分片和列分片，接收端[检查分片内容](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer_m2n.py#L1518-L1574)。上游自己也保留自定义源。Ascend 的 [FixedRandomWeightSource](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L247-L389) 需要按需生成、重命名和保留特定 buffer，继续遵循 WeightSource 即可。GLM 的 [meta 模型构造](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/case.py#L356-L381) 和 Kimi 的 [checkpoint 形状构造](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/case.py#L395-L419) 分别解决不同输入问题。

**只想知道“新权重有没有生效”时，可以构造输出可预测的小模型。** [M2N 的 OPT 例子](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer_m2n.py#L2101-L2112) 把参数清零，将最终归一化层 bias 和指定 token 的 embedding 行置 1。每轮预期直接写成三个相同的 token，依次为 10、11、12，同时检查图没有更换。好处是不用给每个版本再启动一个参考服务。限制也很具体：依赖 OPT 的结构，漏载大量零参数仍可能通过。不能拿它替代真实 MoE、视觉、路由或 GLM 特殊层的验证。是否减少本仓 CI 耗时还需实测。

### 6.3 对第一阶段的判断

| 决策 | 依据与执行边界 |
| --- | --- |
| 保留显式组合，IPC/HCCL 分开调度 | [上游多源用例](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/distributed/test_weight_transfer.py#L1152-L1162) 只展开 packed 维度，[Draft 用例](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/v1/e2e/spec_decode/draft_model/test_draft_weight_reload.py#L40-L52) 只展开 reload_mode。我们在 [Qwen IPC 入口](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L17-L28) 用多次 pytest_model_cases 声明有效子集是合理的。不要把所有模型统一乘上所有维度，也无需再引入模型包装函数。 |
| 保留 cached_property 和 ParamMeta | [配套 main](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/vllm/distributed/weight_transfer/base.py#L218-L236) 与 [tag](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/distributed/weight_transfer/base.py#L236-L254) 都强制检查 cached_property。上游已验证通用协议，本地重点保留模型布局和设备特性。 |
| 保留独立冷加载参考 | [本仓参考缓存](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L134-L188) 已按 case、seed、并行度、设备及环境区分。实际比对[文本和逐 token logprob](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L213-L258)。跨用例共享活跃服务会连带共享 KV、通信组和更新状态，现有证据不足以支持这种变化。 |
| 明确 A/A、A/B 和 A/B/A 的不同作用 | [上游小型 RDT 示例](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/examples/rl/rlhf_sharded_rdt_small_ep.py#L246-L272) 要求第一次改变、第二次重复相同结果。若第二次发送被忽略，A/A 仍能通过。[Kimi IPC](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L146-L155) 和 [HCCL direct](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/hccl.py#L66-L115) 已有不同权重路径。报告中保留三类结论，暂不把所有模型升级为三轮。 |
| 保留 GLM 默认参数，准确描述缓存覆盖 | [上游缓存测试](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/entrypoints/e2e/rl/state_transitions/test_pause_resume.py#L147-L173) 使用长提示、重复请求和 cached_tokens 检查冷、热、保留、清理。GLM 双版本 A/B 证明开启缓存时更新后的推理正确，没有测到实际命中次数。上游部分 reload 测试关缓存是其控制变量，不能作为本仓统一关闭缓存的理由。 |

### 6.4 可借鉴的专项诊断与版本限制

1. **优先用已有入口复现故障。** 若出现“第二轮仍返回 A”，先用现有 distinct_updates 或 HCCL direct 验证两份冷加载参考不同，再逐轮对照。若出现“仅 packed 失败”，先排查每个 rank 的名称、数值和加载次数，再对比跨 chunk 边界的数据。已有 [HCCL 双轮接收](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/ut/distributed/weight_transfer/test_hccl_engine.py#L395-L431) 和 [IPC 缓冲复用](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/ut/distributed/weight_transfer/test_npu_ipc_engine.py#L281-L346) 覆盖部分逻辑，无需再复制上游通用 UT。当前没有解除 packed 跳过的新增证据。
2. **按参数摘要可作排障工具。** 两个版本都有 [main 测试](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/tests/entrypoints/e2e/rl/state_transitions/test_weight_checker.py#L104-L133) 和 [tag 测试](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/tests/entrypoints/rl/state_transitions/test_weight_checker.py#L104-L133)，路径调整过。若要试用，先在隔离的小模型比较相同布局、相同 rank 的冷加载和在线 worker。避免在线上或共享服务执行 reset。上游 [main](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/vllm/model_executor/model_loader/weight_checksum.py#L37-L74) 涉及同步和主机拷贝，[tag](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/model_loader/weight_checksum.py#L32-L43) 逐参数复制到 CPU。两者都从模型参数出发，不能覆盖全部运行时 buffer。尚未验证 NPU 布局、端点兼容性或开销，不建议全量加入 E2E。
3. **保留后端时序。** [tag HTTP IPC](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/examples/rl/rlhf_http_ipc.py#L172-L189) 显式 pause/resume，[配套 main](https://github.com/vllm-project/vllm/blob/99330f377dc502ffdfeec5a9912aa884f61cf871/examples/rl/rlhf_http_ipc.py#L156-L177) 由 trainer 管理。不能仅凭 main 示例删掉本仓 [IPC 的分阶段唤醒和双端同步](https://github.com/Liccol/vllm-ascend/blob/1de9093fb895e9259a9c63e48de01d2e8cf521c8/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L194-L224)。inproc 脚本和上述 M2N 整模型图复用测试在本次 tag 中不存在，只参考其验证思路。

**结论**　保留 Ascend 实机验证。上游 GPU 测试和 A3 张量读回无法替代 A5 Step5 E2E。后续补测结果见[实测记录](#整改进度)。

</details>

## 修订记录

| 日期 | 内容 | 代码基准 |
|---|---|---|
| 2026-12-18 | 梳理权重更新流程、模型差异与统一建议。补充三张 SVG 流程图、图解导航和原图链接。 | `9a907d1c8` |
| 2026-12-18 | 采用 Draw.io 重绘。图 01、02 串联 12 个测试步骤，横向标明模型差异。图 03 对应整改文件与优先项。 | `9a907d1c8` |
| 2026-12-18 | 合并 Qwen Target reload 参数展开，补充前后收集对比。 | `e937b2ff7` |
| 2026-12-20 | 完成 Target 参数化、独立后端分派，补充节点对照及两套 A3 实测结果。 | 050c30312 |
| 2026-12-20 | 合并 main #22162，补充原分支对照、packed 专项实验和后续阶段验收条件。 | e8251df3b |
| 2026-12-20 | 优先完成第三阶段，补充双版本实测及生成、落盘一致性验证。 | 46e594d02 |
| 2026-12-20 | 统一单张量生成和在线迭代入口，补充 Step5 设备读回以及双配套结果。 | ce45119c8 |
| 2026-12-21 | 同步 Kimi-K3，记录两个分支的新配套验证、独立 packed 多轮推理及覆盖边界。 | 1de9093fb、9d0bc324c |
| 2026-12-21 | 第一阶段双配套补测，记录 GLM A/B 和 Step5 基线对照。 | 1de9093fb |
| 2026-12-21 | 补充第 6 节，调研上游传输、重载、推理断言与版本差异，给出第一阶段建议。 | 1de9093fb |
| 2026-12-22 | 收窄第一阶段，更新双版本 UT 和收集结果。 | 77df0e818 |
| 2026-12-22 | 移除 GLM bias 重注册，记录布局对照和双版本实机验证。 | 53f221fd7 |
| 2026-12-22 | 补齐 Step5 Ascend 950 双版本原用例及 A/B 实测。 | 53f221fd7 |
| 2026-12-22 | 改为重构设计文档，补充十步流程、模型适配决策、可复用方法和分阶段验收。 | 53f221fd7 |
| 2026-12-22 | 增补派生参数与状态的传输边界、DFlash 快照、分阶段复用方案和反例实验设计。 | 53f221fd7 |
| 2026-12-22 | 精简正文，按测试流程衔接模型差异与重构方案，合并反例说明，折叠历史资料。 | 53f221fd7 |
| 2026-12-22 | 三张图对齐正文十步，标注公共方法、模型适配与后端入口，区分现状和建议。 | 53f221fd7 |
| 2026-12-22 | 改用 Qwen3.8 IPC 单条调用链长图，展开权重源内部步骤，标注文件行号和模型适配。 | 53f221fd7 |
| 2026-12-22 | 按十步重排模型适配和复用边界，合并重复流程表，将图片入口移至长图上方。 | 53f221fd7 |
| 2026-12-22 | 长图按五个阶段标注产物，展开模型构造、特殊 Buffer、布局转换和权重清单生成，区分写盘与在线发送。 | 53f221fd7 |
| 2026-12-22 | 在长图上方提供从 draw.io 提取的完整流程表，无需访问图片服务器。 | 53f221fd7 |
| 2026-12-22 | 模型差异按长图五阶段、18 个调用节点排列，移除派生状态独立章节。 | 53f221fd7 |
| 2026-12-23 | 将重构方案按五个阶段重排，分别列出代码位置、收益与验收标准，区分流程精简和校验增强。 | 53f221fd7 |
| 2026-12-23 | 关联第二阶段草稿 [#27814](https://github.com/vllm-project/vllm-ascend/pull/27814)，记录入口实现、双版本对比、节点名称变化和 GLM 合并注意事项。 | 200970245 |
| 2026-12-24 | 补充第一阶段合并 main 后的 A3 验证结果及跳过范围。 | 1ab38ebc9 |
| 2026-12-24 | 补齐阶段一合并后的 Step5 A5 双版本原用例和 A/B 验证。 | 1ab38ebc9 |
| 2026-12-24 | 补齐阶段一 v0.35.0 A3 验证及源码核对记录。 | 1ab38ebc9 |
| 2026-12-24 | 补充双版本 GLM A/B、Qwen packed IPC 与 HCCL 验证。 | 1ab38ebc9 |
| 2026-12-24 | 同步阶段一合并 main 后的双版本回归、远端资产基线对照和 CI 结果。 | 3997c9f78 |
| 2026-12-25 | 第一阶段已合入，更新第二阶段入口、节点改名及双版本 A3 验证。 | 5857e1f0d |
| 2026-12-25 | 统一 Draft 入口，清理未用定义并核对三份代码的双版本参数记录。 | 35aac3f30 |
| 2026-12-25 | 补充 CI 与 190 启动耗时、单服务实验及保留覆盖。建议提前实验，正式重构按三、五、四推进。 | 35aac3f30（设计调整） |
| 2026-12-25 | 补齐第二阶段 A3 双版本 UT、Target、Draft 和专项验证记录，性能实验暂缓。 | 35aac3f30 |
| 2026-12-25 | 合并参考服务启动参数检查，减少重复的输入组合，标注验证范围。 | 07ba2dccb、65b89a73b |
| 2026-12-25 | 独立缩小 IPC 测试缓冲区，合并 6 例重复 UT，区分 main 和阶段二的统计基线。 | 2825ca788 |
| 2026-12-26 | 适配 DeepSeek V4 BF16 入口，记录阶段二双版本 A3 回归及四组专项。更新阶段三分支与阶段五个人仓草稿的代码定位。 | d9d49b4b9、3659e463f、8e93fc7bf |
