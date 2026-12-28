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

### 1.2 跟踪一份权重，从参数名到推理结果

pytest 收集时只确定用例参数。执行时，`make_weight_source()` 读取 `text_config`，在 meta 设备构造无实际权重的模型，取得参数和 Buffer 的名称、形状和类型。下面跟踪第 0 层的 `gate_up_proj`，展开后只看**专家 0 的 gate 投影**。

![Qwen3.5 数据变化。一个融合参数展开为 512 条记录，取出专家 0 的 gate 权重，按种子生成、写盘或传输，最后比较三轮推理结果](assets/e2e/qwen35-weight-data.png)

图中维度取自 Qwen3.5-35B-A3B 的文本配置，三轮种子取自阶段二 `f42c8add5` 的 A3 HCCL 日志。**张量元素、生成文本和对数概率均为示意值。**

| 步骤 | 这一步的数据 | 下一步如何使用 |
| --- | --- | --- |
| 03 展开 | 256 个专家各有 gate、up 两个投影，共 512 条 `ParamMeta` | 每条记录给出完整名称、形状和类型。此时还没有分配这 512 个张量 |
| 04–05 生成 | A 和 B 是两套完整权重。对专家 0 的 gate 投影，切换种子后，名称和形状不变，变化的是 2 MiB 张量中的数值 | `fixed_startup_checkpoint()` 准备参考文件，`iter_full()` 在线发送时重新生成张量。两条路径都用轮次种子和参数全名确定随机数种子 |
| 06–07 传输 | IPC 用句柄还原张量，HCCL 接收广播的张量值。两者都得到 `(name, tensor)` | `load_weights()` 按名称加载。图中只画了一个投影，实际每轮更新整套权重 |
| 08 校验 | `generation_signature()` 返回每个请求的 `(生成文本, 逐 token 对数概率)` | 将在线输出和本轮的独立冷加载结果逐项比较。即使文本相同，任一 token 的分数不同也会失败 |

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

现有 packed 用例因跨流分块加载的顺序问题跳过，DeepSeek Draft 因已有 CI 失败按文件跳过。重构保留跳过原因，不将这些组合计为通过。

## 2. 重构方式

沿第一章的流程拆分职责。**入口声明测什么，权重源决定生成什么，公共循环判断每轮是否成功，后端负责怎么传。** 先统一这四部分，再评估能否减少重复准备。

### 2.1 步骤 01 · 在测试入口声明有效组合

**现状**　`case.py` 先用 `full_transfer_matrix` 筛选组合，Qwen 包装函数再补重载模式。DeepSeek V4.1 在外层装饰器展开模式，MiniMax 为两个型号分别写测试函数。GLM、MiniMax、DeepSeek V4 Vision 未指定重载模式，沿用环境中的 `VLLM_RELOAD_MODE`。

**为什么改**　只看测试入口无法确认会收集哪些组合。例如 Qwen3.5 BF16 的 unpacked 测两种重载方式，packed 只声明 layerwise。直接把所有参数交叉展开，会多出 packed + direct。

**怎么改**

- 删除 `full_transfer_matrix`、`MODEL_CASES`、`DRAFT_MODEL_CASES` 等隐式分组，以及 `pytest_qwen_reload_cases()`、`pytest_qwen38_flash_reload_cases()`、`pytest_qwen_mxfp_reload_cases()` 三个包装函数。
- Target 统一用 `pytest_model_cases()`。每个后端按有效组合分组，显式传入 `backend`、`model_cases`、`packed_modes`、`reload_modes`。合并 MiniMax 的重复入口，移除 DeepSeek V4.1 的外层重载装饰器。原先未指定模式的入口显式传 `auto`，由运行时选择重载方式。
- Draft 统一用 `pytest_draft_model_cases()`。IPC 只展开模型，HCCL 再展开打包方式。公共入口统一生成用例 ID 和标记，保留 `skip_reason` 及 packed 跳过原因。

### 2.2 步骤 02–05 · 统一从参数清单生成权重

**现状**　默认权重源、DeepSeek V4.1 和 Step5 已共用 `_sampled_tensor()`，但仍各自实现参数遍历、取值和 `iter_full()`。Step5 还维护 `_cpu_tensors()`，写盘走 CPU，发送时再搬到 NPU。

**为什么改**　三种权重源最终都能给出有序的 `ParamMeta` 列表，后面的遍历规则却要维护三份。以 Step5 为例，即使种子相同，CPU 和 NPU 的随机序列也不同。若写盘时在 CPU 采样、发送时改在 NPU 采样，参考服务和在线服务就会拿到不同权重。

**怎么改**　把三种权重源的共同行为收进 `weight_source.py` 的 `_SampledWeightSource`。写盘和发送都按相同的名称、种子和采样设备生成张量。

| 环节 | 删除或统一的代码 | Step5 保留的差异 |
| --- | --- | --- |
| 读取布局 | 统一从 `metadata` 读取有序 `ParamMeta`，删除各子类重复的属性实现 | `_step5_meta_layout()` 在独立进程获取布局 |
| 生成张量 | 删除重复的 `_make_tensor()`。公共实现先取固定 Buffer 或常量，其余交给 `_sample_tensor()` 按名称和种子采样 | 指定 CPU 采样和归一化参数后缀。`.gamma`、`.ssmax_s`、`.bias` 分别固定为 0.1、1、0 |
| 准备文件 | `_prepare_checkpoint_dir()` 统一建目录、复制配置和分词器文件 | 写入缩减后的配置，按 256 MiB 分片 |
| 遍历与发送 | 删除 `_cpu_tensors()` 和重复的遍历循环。`_iter_tensors()` 按顺序生成，`iter_full()` 按需搬到训练端设备 | 写盘直接使用 CPU 张量，只有在线发送才搬到 NPU |

MXFP8 复用 BF16 权重源，在 `MXFPWeightSource` 内完成量化。写盘与发送都调用这套转换，公共采样方法无需识别量化模型。

### 2.3 步骤 04 · 把更新轮次从后端判断改为用例参数

**现状**　`npu_ipc.py` 根据 `distinct_updates` 选择 A → A 或 A → B。`hccl.py` 在 `reload_mode == "direct"` 时执行 A → B → A，其他模式执行 A → A。Qwen3.5 同样使用 direct，两个后端的更新顺序却不同。

**为什么改**　重载模式决定如何加载，更新序列决定每轮发送什么。两者绑定后，给某个模型增加恢复检查也要改后端执行器。

**怎么改**　删除 `distinct_updates`、固定轮数 `UPDATE_ROUNDS` 和 HCCL 按重载模式选轮次的分支。在 2.1 的四个入参之外增加 `update_sequence`，用种子偏移 0、1 表示 A、B。每个参数组合对应一个 pytest 用例，整个序列在同一个在线服务中执行。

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

`update_sequence` 记录相对初始种子的偏移量。以 1.2 节的 HCCL direct 为例，`(0, 1, 0)` 对应 `20260915 → 20260916 → 20260915`。**第三轮要重新发送 A，但可以复用第一轮的冷加载参考。**

| 测试组合 | 偏移量 → 实际发送 | 能检出的错误 |
| --- | --- | --- |
| Qwen3.5 BF16 的 IPC（layerwise 和 direct）及 HCCL layerwise | `(0, 0)` → A → A | 同一份权重再次加载后输出发生变化 |
| Kimi K3 / K3.1、DeepSeek V4 BF16 的 IPC | `(0, 1)` → A → B | 第二轮仍在使用 A |
| Qwen3.5 BF16 的 HCCL direct | `(0, 1, 0)` → A → B → A | 切换到 B 失败，或切回 A 后仍残留 B 的影响 |

### 2.4 步骤 05–08 · 统一逐轮校验，保留后端发送时序

**现状**　IPC 先保存两轮推理结果，最后调用 `assert_weight_update_matches_reference()` 集中比较。HCCL 自己准备参考结果，每轮发送后立即比较。

**为什么改**　如果第一轮就加载了错误权重，IPC 仍会执行第二轮。两处分别维护断言，还容易遗漏新增检查，例如不同权重的参考结果必须可区分。

**怎么改**　删除 IPC 保存各轮结果再集中断言的逻辑，移除 HCCL 自己维护的参考结果和比较循环。把 `weight_transfer_servers()` 的服务管理和两端的校验流程统一到 `reference_check.py` 的 `run_target_weight_transfer()`。

1. **准备参考**　按种子获取独立冷加载结果。模型、量化范围、种子、显存预算、并行度、设备和服务环境相同时才复用。若有 A 和 B，先确认两者的输出可区分。恢复 A 时复用原参考。
2. **检查初始状态**　在线服务以 dummy 启动。普通用例先确认初始结果与首轮参考不同。MXFP8 的缩放因子尚未初始化，首次更新后再推理。
3. **逐轮发送**　切换种子、暂停调度，调用后端提供的 `send_update()`。IPC 进入二级休眠，先唤醒权重，完成传输和双端同步后再唤醒 KV Cache。HCCL 在发送成功后恢复调度。
4. **立即校验**　调用 `generation_signature()` 比较文本和逐 token 对数概率。结果不符就停止，IPC 清理可能正在等待同步的对端进程，HCCL 关闭训练端引擎。

按 1.2 节的示意值，第二轮期望 `("甲乙", (-0.24, -0.73))`，若实际仍为 `("甲乙", (-0.24, -0.18))`，当轮就失败。A → A 期间两轮期望相同，无法识别旧权重重放。

### 2.5 步骤 05 · 复用 Draft 的主模型文件（待验证）

**现状**　`draft.py` 为参考服务写出 T0 + D1，为在线服务写出 T0 + D0。两份 checkpoint 的主模型 T0 配置和种子相同，只有草稿模型 D0、D1 的权重不同。

**为什么改**　同一份 T0 生成两次、写盘两次。直接共用运行中的服务又会失去独立冷加载对照。

**怎么改**　拟在同一用例内只生成一次 T0 文件，供两套 checkpoint 只读复用，分别准备 D0 和 D1。保留两个服务的独立生命周期。对比修改前后的写盘量和端到端耗时，并确认故意错发或漏写仍能被检出，再决定是否采用。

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

**新模型独立声明配置，测试组合相同时复用已有入口。** 以新增一个 Qwen 系列纯文本模型为例。假设它支持默认权重源，层数由顶层的 `num_hidden_layers` 控制。模型仓库名为占位符。

**第一步，在 `case.py` 新建 `WeightUpdateModelCase`。** 填写用例 ID、模型路径和该模型的缩模配置，其余字段沿用默认值。

```python
NEW_QWEN_CASE = WeightUpdateModelCase(
    id="qwen-new-text",
    model="org/qwen-new-text",
    hf_overrides={"num_hidden_layers": 4},
)
```

只有确认变体能沿用原模型的配置和适配逻辑时，才考虑用 `replace()`。例如，直接复制 `QWEN35_CASE` 会带入 `text_config` 和 `model.language_model.` 权重前缀，本例的纯文本模型不需要这两项。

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

修订记录 · 2026-12-26　合并同类模型差异，说明各项重构的原因和改法。新增模型示例改为独立声明 `WeightUpdateModelCase`，明确复用测试组合的条件。

修订记录 · 2026-12-28　补充 Qwen3.5 专家权重从布局展开到推理校验的数据变化图，说明三种更新序列各自覆盖的错误。
