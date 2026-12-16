# Weight Transfer E2E 优化清单与代码定位

基于 vllm-ascend `bcbecaa60`（2026-12-16）。下文所有源码链接固定在该提交，点击即可查看对应行。只涉及 E2E，不涉及 CI 计时、调度、UT 或生产实现。本文是修改建议，尚未改动源码或做 NPU 验证。

**建议先做 1、2、3 和 4，分别提交流程优化与代码精简。** 第 1 项直接减少重复写盘，后面三项降低维护成本。第 5–8 项按条件采用。当前没有足够证据删减实际执行的模型组合。

|顺序|优化位置|具体动作|预期效果|
|---|---|---|---|
|1|draft.py、weight_source.py、reference_check.py|同一 Draft 用例内只生成一份 target|已执行的 4 个 Draft 节点合计少写 4 份 target|
|2|case.py、Qwen target 和四个 Draft 入口|复用参数展开与标记|新增模型无需复制 pytest 参数装饰逻辑|
|3|weight_source.py|直接使用上游 ParamMeta|去掉 TensorSpec 和重复转换|
|4|npu_ipc.py|合并四处 Gloo 初始化|统一 rank、超时和 world size 的传参方式|
|5|test_glm_ipc.py|分离 GLM5.3 布局构造与用例入口|减少对导入顺序和全局注册的依赖|
|6|reference_check.py、Qwen target|有条件复用相同 seed 的磁盘文件|减少同模式组内重复写盘，保留独立参考服务|
|7|checkpoint_adapters.py、weight_source.py|按模型保留必要适配|避免重复实现采样、专家展开和名称映射|
|8|MiniMax 入口、Draft 校验|按需精简短函数|收益小，优先保持选测和诊断稳定|

## 一、流程优化

### 1. Draft 的 target 权重只写一次

**从以下四段按调用顺序看。**

1. [draft.py L156–164](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/draft.py#L156-L164) 的 `run_draft_weight_transfer` 构造 initial_source 和 first_draft_updated。两份 target 都使用 seed 0，只有 draft seed 分别为 0 和 1。
2. [draft.py L173–205](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/draft.py#L173-L205) 的内部函数 `start_server` 每次进入都会调用 fixed_startup_checkpoint。先启动 D1 参考服务，再启动 D0 更新服务。
3. [weight_source.py L977–981](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L977-L981) 每次新建临时目录。[weight_source.py L415–442](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L415-L442) 的 `write_checkpoint` 先写完整 target，再写 draft 子目录并覆盖 draft 配置。因此两次启动都会生成同一份 target。
4. [reference_check.py L495–531](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L495-L531) 的 `draft_serve_args` 将 draft 路径固定为 checkpoint 下的 draft 子目录。这里是独立复用 target 需要改动的连接点。

**建议改法**

|阶段|现在|建议|
|---|---|---|
|构造|两份 target 分别绑定 D0、D1|一份 T0 和独立的 D0、D1 源，显式指定三个 seed|
|写盘|两份目录 T0+D1、T0+D0|每个用例独占一个临时目录，内含 target、draft-0、draft-1|
|参考|从第一份目录启动|使用 target 和 draft-1，采集参考后退出|
|更新|从第二份目录启动|使用 target 和 draft-0，执行 D0→D1→D0|
|清理|每次退出删除整套目录|由外层上下文持有 target，两个服务均退出后清理|

将 [weight_source.py L434–442](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L434-L442) 中写入 draft 配置的逻辑提取为独立函数。给 draft_serve_args 显式传入 draft 目录，将 target 写盘移到两次 start_server 外层。只在当前 pytest 节点内共享只读文件，禁止跨测试复用 live 服务。先检查两次启动是否修改 target 文件，若写入会影响后一次启动，保留独立目录。

**验收**　保留 [draft.py L210–275](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/draft.py#L210-L275) 的输出差异、每个 rank 的参数摘要、地址和图复用断言。核对两个 draft 配置、权重键及同 seed 摘要与基线一致。分别跑 IPC/HCCL 的 EAGLE3 和 DFlash，并验证首次服务异常退出后能够独立重跑。按原样本计算，target 写盘从 8 次降至 4 次，服务仍启动 8 次，不能由此推算节省多少秒。

## 二、公共代码精简

### 2. 合并 pytest 参数构造，保留按模型分文件

**Target**　[case.py L577–596](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/case.py#L577-L596) 已负责后端筛选、packed 跳过和 e2e_model 标记。[case.py L599–619](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/case.py#L599-L619) 的两个 Qwen 函数再分别追加 reload 模式。调用点为 [ipc/target/test_qwen_ipc.py L17–23](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_qwen_ipc.py#L17-L23) 和 [hccl/target/test_qwen_hccl.py L15–17](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/target/test_qwen_hccl.py#L15-L17)。

建议合并为一个显式接收模型集合和 unpacked 模式的函数。以下为示意。

~~~python
def pytest_reload_cases(backend, model_cases, *, unpacked_modes):
    import pytest

    result = []
    for param in pytest_model_cases(backend, model_cases=model_cases):
        case, packed = param.values
        modes = ("layerwise",) if packed else unpacked_modes
        for mode in modes:
            result.append(pytest.param(
                case, packed, mode, marks=param.marks, id=f"{param.id}-{mode}"
            ))
    return result
~~~

Qwen3.5 在两个后端传入 layerwise、direct。仅 IPC 追加 Qwen3.8 的 layerwise。不要给其他模型统一补默认模式，[npu_ipc.py L113–121](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L113-L121) 在传入模式后还会启用 V2 runner。

**Draft**　将以下四段中的 case ID 和 e2e_model 标记构造合并到一个 pytest_draft_cases 函数，参数只需模型集合与可选 ID 后缀。

|入口|应保留的差异|
|---|---|
|[ipc/draft/test_qwen_ipc.py L12–20](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/draft/test_qwen_ipc.py#L12-L20)|原始 case.id，EAGLE3 和 DFlash|
|[ipc/draft/test_deepseek_ipc.py L12–25](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/draft/test_deepseek_ipc.py#L12-L25)|模块级 skip 原因，MTP 和 DSpark|
|[hccl/draft/test_qwen_hccl.py L16–29](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/draft/test_qwen_hccl.py#L16-L29)|ID 后缀 -aclgraph，packed 参数及标记顺序|
|[hccl/draft/test_deepseek_hccl.py L15–33](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/hccl/draft/test_deepseek_hccl.py#L15-L33)|模块级 skip 与 packed skip 同时保留|

**验收**　逐文件比较改造前后的 nodeid、顺序、模型标记和 skip 原因。原 A3 样本为 26 个节点，14 通过、12 跳过。Step5 属于 A5，单独核对。不能直接遍历 [case.py L443](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/case.py#L443-L443) 的 MODEL_CASES 代替各入口列表，该集合没有覆盖全部入口模型。

### 3. 用 ParamMeta 替代重复布局表示

**现有重复**　[weight_source.py L508–514](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L508-L514) 定义 TensorSpec，字段为 name、dtype、shape。[weight_source.py L785–810](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L785-L810) 和 [weight_source.py L906–916](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L906-L916) 分别在 DeepSeek V4.1 与 Step5 构造后又转换为 ParamMeta。上游 [验证版本](https://github.com/vllm-project/vllm/blob/ebf0f0c00c/vllm/distributed/weight_transfer/base.py#L109-L139) 和 [v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/weight_transfer/base.py#L133-L160) 已提供所需字段。

**改法**

1. V4.1 在读取 header 后直接追加 `ParamMeta(name=name, dtype=dtype, shape=shape)`，保留名称排序、空列表检查和裁剪规则。Step5 在父进程恢复 dtype 后构造同一类型。删除本地 TensorSpec 和重复逐项转换。
2. 保留 [WeightSource 的 cached_property 约束](https://github.com/vllm-project/vllm/blob/ebf0f0c00c/vllm/distributed/weight_transfer/base.py#L211-L228)，metadata 返回已构造的列表。只缓存描述信息，每轮按当前 seed 重新生成张量。
3. 普通 HF 源 [weight_source.py L291–325](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L291-L325) 的中间元组顺序为 name、shape、dtype。在全部模型适配结束后再转换，别把它直接按位置传给 ParamMeta。[weight_source.py L372–387](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L372-L387) 的迭代顺序必须与 metadata 一致。
4. [weight_source.py L836–837](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L836-L837) 的 max_tensor_bytes 在该提交的 Python 文件中只查到定义。[weight_source.py L949–959](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L949-L959) 已基于 metadata 计算最大张量及缓冲区余量。确认外部调用方也未使用后再删除前者，不能把带余量的缓冲区大小当成单个张量大小。

**保留差异**　Step5 在 [weight_source.py L916–946](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L916-L946) 用 CPU 生成张量，只有传输时才转设备。V4.1 在 [weight_source.py L839–867](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L839-L867) 使用索引分片并回收 NPU 缓存。不要为了统一循环增加设备搬运或把整模型留在内存中。

**验收**　比较名字、顺序、形状、类型、同 seed 摘要、两轮迭代及 A→B→A 恢复。V4.1 当前跳过，Step5 需 A5，未覆盖的改动独立提交并暂缓合入。

### 4. 只合并 IPC 进程组初始化

四段调用分别位于 target 子进程 [npu_ipc.py L69–75](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L69-L75)、target 父进程 [npu_ipc.py L147–153](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L147-L153)、draft 子进程 [npu_ipc.py L243–249](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L243-L249) 和 draft 父进程 [npu_ipc.py L288–294](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L288-L294)。

建议在 npu_ipc.py 内提取私有函数，父进程传 rank=0，子进程传当前全局 rank。

~~~python
def _init_ipc_process_group(rendezvous, *, rank):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank,
        world_size=TRAINER_WORLD_SIZE,
        timeout=timedelta(seconds=UPDATE_TIMEOUT),
    )
~~~

四个调用点原地替换。target 子进程先创建 source，draft 子进程先初始化进程组；不移动这些步骤。[npu_ipc.py L197–207](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L197-L207) 和 [npu_ipc.py L299–314](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L299-L314) 的异常退出处理存在差异，清理逻辑单独审查。保留 [npu_ipc.py L165–196](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L165-L196) 的二级 sleep、两次 barrier、释放缓存及 KV 唤醒。HCCL 使用独立训练卡，维持 [hccl.py L118–135](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/hccl.py#L118-L135) 的初始化方式。

**验收**　覆盖父子进程正常结束、子进程初始化失败和超时重试，核对通信组已销毁且没有残留 peer。

## 三、需要按模型判断的优化

### 5. 将 GLM5.3 特殊构造移出 pytest 入口

- [ipc/target/test_glm_ipc.py L21–51](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_glm_ipc.py#L21-L51) 定义 meta 模型、拆分 KDA 卷积、转换 gate bias，并在导入时注册 AutoModel。[ipc/target/test_glm_ipc.py L54–95](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_glm_ipc.py#L54-L95) 负责重命名和配置，最后 [ipc/target/test_glm_ipc.py L98–100](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_glm_ipc.py#L98-L100) 才执行测试。
- 建议把 GLM 专用构造和名称映射放到可被 spawn 子进程导入的模块顶层函数。以 [weight_source.py L271–284](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L271-L284) 为接入点，普通模型沿用 AutoModel。GLM 才延迟导入专用依赖并构造相同的 meta 模型。先确认父子两端都能直接调用，再移除全局注册，避免只移动 mapper 导致原注册不再发生。
- 该调整旨在隔离模型依赖。若需要为单个模型增加多层通用接口，优先保留现有实现。验收需核对 q/k/v 顺序、bias 只出现一次、GLM5.1 与 5.3 正反序及 TP2 子进程独立构造。

### 6. Qwen3.5 两种模式可试验共用 checkpoint

[reference_check.py L153–186](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L153-L186) 已按模型、seed、设备、TP 和环境缓存签名。[npu_ipc.py L113–121](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/npu_ipc.py#L113-L121) 与 [hccl.py L56–81](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/hccl.py#L56-L81) 将 reload_mode 写入环境，direct 还需要独立的 B 参考。

只在同一文件、同一后端、同一 TP、相同模型配置和 seed 下试验复用只读 A 文件。由模块级 fixture 管理临时目录，按需创建，单独执行 direct 也能自建。若需跨进程共享或引入复杂缓存即可放弃。不要删除缓存键里的 reload_mode，不跨后端复用签名，不减少 [hccl.py L92–115](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/hccl.py#L92-L115) 的 A→B→A 验证。该项优先级低于 Draft，因跨节点管理文件会增加生命周期复杂度。

### 7. 模型专有逻辑的保留边界

|代码段|已有公共能力|建议|
|---|---|---|
|[weight_source.py L445–472](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L445-L472) Qwen3.8|普通源已调用固定 buffer 方法|保留 PLE 初始化和 int64 表。出现第二个相同需求再抽可选构造函数|
|[checkpoint_adapters.py L226–262](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L226-L262) MiniMax|融合专家公共展开|保留共享专家特例，其他参数继续回落到公共函数|
|[checkpoint_adapters.py L28–83](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L28-L83) 和 [checkpoint_adapters.py L162–209](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/checkpoint_adapters.py#L162-L209) DeepSeek|公共源已经支持名称映射和附加参数|保留索引器、专家名和视觉布局，避免给全部模型新增正则扫描|
|[weight_source.py L171–179](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L171-L179)、[weight_source.py L434–442](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L434-L442)、[weight_source.py L870–876](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L870-L876)|三处都处理配置|分别为 HF 对象更新、draft 顶层覆盖和 Step5 递归合并，不能机械合并|
|[weight_source.py L879–910](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/weight_source.py#L879-L910) Step5|可复用 ParamMeta 与写分片工具|保留子进程隔离、TP1 完整布局枚举和 FP32 常量|

### 8. 低收益精简与不建议删减的用例

- [ipc/target/test_minimax_ipc.py L17–24](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/target/test_minimax_ipc.py#L17-L24) 只有 case 不同，可以使用 pytest_model_cases 参数化。但原函数名会改变，若重跑或外部选测依赖旧 nodeid，建议维持两条入口。
- [reference_check.py L452–475](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L452-L475) 可提取共享权重对枚举，公共循环只比较地址。保留 DSpark 必检项和 MTP 每层 head 的检查。
- [reference_check.py L309–330](https://github.com/vllm-project/vllm-ascend/blob/bcbecaa605ba0184c44f186afe6fe4a549a77411/tests/e2e/common/rlhf/weight_transfer/reference_check.py#L309-L330) 校验 dummy 与参考不同，并逐轮比较。删掉第二轮会丢失重复加载验证。IPC 和 HCCL 的拓扑不同，Draft 两种模型也有独立布局，当前不建议缩减模型与后端组合。

## 四、实施与验收顺序

1. **代码精简**　先做第 2、4 项。分别对照 pytest 收集和进程生命周期，避免一次修改两个故障面。
2. **流程优化**　单独做第 1 项。以 target 生成次数、权重一致性、独立服务和完整断言为验收标准，不依赖 CI 机器计时。
3. **元数据统一**　按第 3 项分别验证 V4.1、Step5 和普通 HF 源。无法实际运行的模型不以收集成功替代验证。
4. **后续可选**　第 5–8 项按独立收益决定，不与前面改造捆绑。合入前按项目要求在 PR 正文或评论记录最新分支本地 IPC/HCCL、pack/unpack 的实际结果。跳过项明确标为未验证。
