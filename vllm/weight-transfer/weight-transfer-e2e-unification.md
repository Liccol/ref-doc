# Weight Transfer E2E 重构设计

**新增模型默认只声明模型配置和测试组合，公共流程保持不变。** 先用现有配置表达差异，再复用已有方法。确实缺少能力时，只替换有差异的那一步。公共方法不按模型名分支，也不为每个模型新增开关。

## 1. 现状

### 1.1 Qwen3.5 的 IPC 和 HCCL 调用流程

以 vllm-ascend `main` 的 `78338356f` 为基准。两条链路都选 Qwen3.5 BF16、unpacked、direct。A 和 B 是用不同种子生成的两份权重。测试要证明**在线更新后的推理结果与独立服务从文件加载相同权重的结果一致**。

测试入口位于 `tests/e2e/pull_request/two_card/rlhf/weight_transfer/`，公共代码位于 `tests/e2e/common/rlhf/weight_transfer/`。

| 入口文件与测试函数 | 执行器 | 设备与轮次 |
| --- | --- | --- |
| `ipc/target/test_qwen_ipc.py` 中的 `test_npu_ipc_weight_transfer_transaction()` | `npu_ipc.py` 中的 `run_npu_ipc_weight_transfer_transaction()` | 训练端与 TP2 推理服务共用两张卡，A → A |
| `hccl/target/test_qwen_hccl.py` 中的 `test_hccl_weight_transfer_transaction()` | `hccl.py` 中的 `run_hccl_weight_transfer_transaction()` | 训练端和 TP1 推理服务各用一张卡，A → B → A |

![现状。Qwen3.5 BF16 在 IPC 和 HCCL 中的八个步骤及主要函数](assets/e2e/qwen35-current-flow.png)

- **01–03**　pytest 收集时只生成参数。实际执行时，`make_weight_source()` 读取配置，默认在 meta 设备构造无实际权重的模型，获得参数和 Buffer 的名称、形状和类型。
- **04–05**　确定轮次后，`reference_signature()` 通过 `fixed_startup_checkpoint()` 调用 `write_checkpoint()`，准备配置、分词器和权重文件。参考服务正常加载并推理后退出，在线服务以占位权重 dummy 启动。
- **06–08**　后端建组，传输引擎通过 `iter_full()` 按相同规则生成并发送权重。每轮推理都要对照参考文本和逐 token 对数概率。

### 1.2 各步骤的模型差异

下表按图中步骤列出现有差异，区分测试组合和模型自身的特殊处理。Draft 另走 `draft.py`，固定主模型 T0，将草稿模型从 D0 更新到 D1 再恢复 D0。

| 步骤 | 模型 | 特殊处理 |
| --- | --- | --- |
| 01 组合 | Qwen3.5 BF16、Qwen3.8、Qwen3.5 MXFP8 | Qwen3.5 BF16 两个后端均有 unpacked 的 layerwise 和 direct，packed 只声明 layerwise。3.8 只测 IPC unpacked layerwise。MXFP8 两个后端均为 direct，限 A5 |
| 01 组合 | GLM、MiniMax、DeepSeek V4 Vision | IPC 入口未指定重载模式，继承环境。MiniMax 两个型号各用一个测试函数，Vision 同时声明 packed 和 unpacked |
| 01 组合 | DeepSeek V4、V4.1、Step5 | V4 Flash BF16 在 A5 上测 IPC direct。V4.1 在 IPC 入口单独展开 direct 和 layerwise。Step5 在 A5 上测 IPC layerwise |
| 02–03 配置和布局 | Qwen3.5 BF16、Qwen3.8 | 从 `text_config` 构造文本模型，补齐 `model.language_model.` 前缀。3.5 保留三层线性注意力和一层全注意力。3.8 缩小 PLE 词表，保留 MRoPE，限制多模态输入并关闭 Engram CPU 卸载 |
| 02–03 配置和布局 | GLM-5.1、GLM-5.3 Flash | 5.1 缩减层数和专家数。5.3 Flash 缺少自动映射，`build_glm53_flash_meta_model()` 组合文本骨干与输出头，拆分 KDA 卷积。另做参数改名，ModelScope 选用含分词器的仓库 |
| 03 参数布局 | Kimi K3、K3.1 | `kimi_k3_parameter_shapes()` 直接计算注意力和专家参数形状，两者启用前缀缓存。K3.1 另加语言模型前缀，设置 DSA 索引参数，增加超过 `index_topk` 的长输入 |
| 03 参数布局 | MiniMax M3、M3.1 Flash | 拆分融合的 gate/up 和专家权重，映射稀疏模块名称。使用原生文本配置和固定 token ID 覆盖多个稀疏块。M3.1 Flash 各层都启用稀疏注意力 |
| 03 参数布局 | DeepSeek V4 BF16、V4 Vision | 共用参数改名和专家宽度修正。Vision 用 `deepseek_v4_vision_params()` 补齐视觉编码器、对齐层和图像标记参数，视觉路由偏置保留 FP32 |
| 03–05 布局和取值 | DeepSeek V4.1 | 从索引和 safetensors 分片头恢复 BF16 测试布局，保留六层及缩小的 Engram 表。CPU 采样，单独处理路由表和 `attn_sink`，启用 Engram CPU 卸载，写盘时生成分片索引 |
| 03–05 布局和取值 | Step5 | 单独获取模型实现，在子进程读取布局。CPU 生成并分片写盘，将 `.gamma`、`.ssmax_s`、`.bias` 分别固定为 0.1、1、0，在线发送时才搬到 NPU |
| 04 更新轮次 | Kimi K3、K3.1、DeepSeek V4 BF16 | Kimi 的 layerwise 和 V4 的 direct 均传 `distinct_updates=True`，发送 A → B。其余 Target IPC 默认 A → A |
| 05 写盘 | Qwen3.8 | 按模型规则生成 PLE 哈希常量，固定 Buffer 不随种子变化。权重按 2 GiB 上限分片并生成索引 |
| 05–08 量化与推理 | Qwen3.5 MXFP8 | 对选定的 BF16 投影生成量化权重和缩放因子。dummy 的缩放因子未初始化，收到 A 后才首次推理。HCCL 还检查图复用和投影权重、缩放因子的地址 |
| 05–08 视觉请求 | DeepSeek V4 Vision、Step5 | 加入图片请求以覆盖视觉权重。Step5 关闭前缀缓存和多模态处理器缓存，限制并发为 1 |
| Draft 布局与隔离 | Qwen3 EAGLE3、DFlash | 共享主模型的嵌入和输出头，补投影与归一化参数。EAGLE3 调整首层 Q/K/V 输入宽度，DFlash 另查派生投影内容与地址 |
| Draft 布局与隔离 | DeepSeek V4 MTP、DSpark | 将首层转换为 `mtp.0.*`。MTP 补输入投影与归一化参数，DSpark 补主投影、Markov 头和置信度头，使用概率采样 |

现有 packed 用例因跨流分块加载的顺序问题保留跳过标记。DeepSeek Draft 因已有 CI 失败按文件跳过。重构保留这些标记和原因，跳过项不计为验证通过。

## 2. 重构方式

### 2.1 步骤 01 和 04 · 让入口决定测什么

当前要先看 `case.py` 中的 `full_transfer_matrix`，再看 `pytest_qwen_reload_cases()`，最后到执行器里找轮次。以同一条 direct 用例为例，IPC 读取 `distinct_updates`，HCCL 判断 `reload_mode == "direct"`。重载方式相同，更新序列却不同。

删除隐式筛选和 Qwen 包装函数，合并 MiniMax 的重复入口。每个入口直接调用 `pytest_model_cases()`，只展开本组允许的组合。`update_sequence` 记录相对初始种子的偏移量，0 对应 A，1 对应 B。一次 pytest 用例执行完整序列。

```python
# ipc/target/test_qwen_ipc.py 中的 unpacked 组，图中选 direct
pytest_model_cases(
    backend="npu_ipc",
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("layerwise", "direct"),
    update_sequence=(0, 0),
)

# hccl/target/test_qwen_hccl.py 中的 unpacked direct 组
pytest_model_cases(
    backend="hccl",
    model_cases=(QWEN35_CASE,),
    packed_modes=(False,),
    reload_modes=("direct",),
    update_sequence=(0, 1, 0),
)
```

HCCL 的 layerwise 仍单独声明 A → A。GLM、MiniMax、DeepSeek V4 Vision 显式传 `auto`，由运行时选择重载方式。Draft 用 `pytest_draft_model_cases()` 展开模型，只有 HCCL 额外展开打包方式。

### 2.2 步骤 02–05 · 让写盘和发送共用权重生成规则

以 Step5 为例。它从独立进程获得布局，写盘用 CPU 张量，发送用 NPU 张量。这三个差异都不要求它自己维护一套遍历和随机采样流程。

| 环节 | 公共方法做什么 | Step5 只提供什么 |
| --- | --- | --- |
| 布局 | `make_weight_source()` 默认选 `FixedRandomWeightSource`，各权重源输出有序 `ParamMeta` | `_step5_meta_layout()` 返回名称、形状和类型 |
| 取值 | `_make_tensor(meta)` 优先取固定 Buffer 和指定常量，其余交给 `_sample_tensor()` 按参数名和种子生成 | CPU 采样、归一化参数后缀和三类固定值 |
| 写盘 | `_prepare_checkpoint_dir()` 准备目录和资源，`_iter_tensors()` 按顺序逐个产出张量 | 写入缩减后的配置，按 256 MiB 分片 |
| 发送 | `iter_full()` 复用相同遍历，按需转到训练端设备 | 指定传输设备，写盘时无需搬到 NPU |

固定种子后，写盘和在线传输的张量名称、顺序、类型、形状、内容都应一致。MXFP8 复用 BF16 权重源，量化转换由 `MXFPWeightSource` 负责，两条路径都使用同一转换。

### 2.3 步骤 05–08 · 公共流程逐轮判定，后端负责发送

把 IPC 的集中断言与 HCCL 的逐轮比较统一到 `reference_check.py` 的 `run_target_weight_transfer()`。

1. 按种子准备独立冷加载参考。模型、量化范围、种子、显存预算、并行度、设备和服务环境一致时复用结果。先确认 A、B 的参考可区分，恢复 A 时无需再次启动参考服务。
2. 启动一个在线服务。普通用例先检查 dummy 与首轮参考不同。MXFP8 保留量化配置，跳过更新前的推理。
3. 每轮设置种子、暂停调度，调用后端的 `send_update()`。IPC 保留二级休眠、先唤醒权重、两端同步和最后唤醒 KV Cache 的顺序。HCCL 发送成功后恢复调度。随后立即调用 `generation_signature()` 对比本轮结果。
4. 本轮不匹配就退出。IPC 清理可能在下一次同步处等待的对端进程，HCCL 关闭训练端引擎。发送失败时不提前恢复调度。

例如第二轮应发 B 却重放 A，A → B 和 A → B → A 都必须在第二轮失败。A → A 只验证重复加载的稳定性，因此保留可区分的更新和恢复用例。

## 3. 分阶段修改方案

| 阶段 | 对应 PR | 修改范围与验收重点 |
| --- | --- | --- |
| 一 · 清理定义 | `#26932` 已合入 | GLM 配置归入 `case.py`，隔离特殊构造，复用 vLLM `ParamMeta`。核对权重名称、形状、类型和内容 |
| 二 · 统一入口 | `#27814` 草稿 | 统一 Target 和 Draft 参数化。核对 23 个 Target、12 个 Draft 的组合、标记、顺序和跳过原因，允许明确说明的 ID 变化 |
| 三 · 统一生成 | `#27263` 草稿 | 共用遍历、采样和写盘准备。固定种子对照权重内容、固定 Buffer、分片和索引 |
| 五 · 统一轮次与校验 | `#28621` 草稿 | 入口声明更新序列，公共循环逐轮比较。核对 23 个 Target 共 49 轮，含跳过项。个人仓 `Liccol/vllm-ascend#3` 只展示第五阶段差异 |
| 四 · 缩短准备流程 | 尚未提 PR | 优先复用 Draft 两份 checkpoint 中相同的 T0 文件及同轮观测。验证错发、漏写仍能检出，再比较耗时 |

第五阶段先于第四阶段实施。先固定每轮应发送什么、如何判定成功，再评估能否减少启动次数。默认保留独立冷加载和 dummy 首次同步覆盖。

## 4. 重构后的理想流程

**普通模型沿左侧公共流程执行。** 右侧标明配置和特殊处理的归属。入口决定测试组合，模型配置决定权重内容。后端只负责设备、通信和资源释放。

![目标流程。左侧是统一的八个步骤，右侧是模型配置、布局、权重源和后端的职责](assets/e2e/qwen35-unified-flow.png)

| 差异 | 优先复用的位置 | 何时才增加局部实现 |
| --- | --- | --- |
| 缩模、输入、启动参数 | `case.py` 的 `hf_overrides`、`prompts`、`image_prompt`、`extra_server_args` | 数值和配置变化只改用例数据 |
| 模型构造、改名、拆分 | `checkpoint_adapters.py` 的已有转换函数 | 缺少自动映射才提供 `meta_model_builder`。只有名称不同就只提供 `checkpoint_name_map` |
| 固定值、布局来源、量化 | `weight_source.py` 的默认权重源与公共采样方法 | 仅固定 Buffer 不同就继承默认权重源并覆盖 `_fixed_buffer_values()`。用 `weight_source_factory` 选择权重源，继续复用公共遍历 |
| 通信、显存、校验 | `npu_ipc.py`、`hccl.py`、`reference_check.py` | 新模型沿用后端时序和判据。确有新观察项时，按需启用独立检查 |

Draft 保留 `draft.py` 的独立流程。冷加载 T0 + D1，在线启动 T0 + D0，记录 D0 后执行 D0 → D1 → D0。每个 rank 都要验证主模型不变、草稿模型的权重与提议 token 匹配、参数地址稳定且计算图实际重放。二级休眠会丢弃两个模型的权重，因此 Draft 不使用它。

## 5. 新增模型如何接入 CI

**默认只改模型声明和对应测试入口。** 以下示例基于第二章的统一入口。新变体与 Qwen3.5 BF16 的布局及缩模配置相同，只测 IPC unpacked 的两种重载模式。模型仓库名为占位符。

在 `case.py` 复用已有声明，使用独立的 ID 和模型路径。

```python
NEW_CASE = replace(QWEN35_CASE, id="new-text-variant", model="org/new-text-variant")
```

在 `ipc/target/test_qwen_ipc.py` 导入 `NEW_CASE`，只改已有 unpacked 参数组中的一行。

```diff
-    model_cases=(QWEN35_CASE,),
+    model_cases=(QWEN35_CASE, NEW_CASE),
```

预期只增加两个 IPC 节点，原有模型、打包组合及 HCCL 用例保持不变。若只需 direct，单独声明一个仅含 direct 的参数组。

![新增模型的接入决策。依次判断是否需要布局转换、特殊权重源或新测试文件](assets/e2e/model-onboarding.png)

- **新增 Draft**　在 `case.py` 用 `DraftWeightUpdateCase` 绑定主模型、草稿模型和推测方法，加入 `ipc/draft/` 或 `hccl/draft/` 的 `pytest_draft_model_cases()`。
- **新增测试文件**　在 `.github/workflows/configs/estimated_times.yaml` 的 `estimated_times` 下登记完整路径和预计秒数。复用已有文件时保留其耗时配置。
- **仅支持 A5**　优先复用已调度到 A5 的文件。新建专用文件时，在 `.github/workflows/configs/test_config.yaml` 的 `runner_mapping` 下设置与卡数匹配的 `default` 分区并注明原因。
- **提交前核对**　用 `python -m pytest --collect-only -q tests/e2e/pull_request/two_card/rlhf/weight_transfer` 检查只增加预期节点。按实际支持的后端和打包方式验证更新后的推理结果，分别记录通过、跳过与未测组合。

---

修订记录 · 2026-12-26　以 Qwen3.5 对照现状与目标流程，按步骤说明复用边界、阶段分工和 CI 接入方式。
