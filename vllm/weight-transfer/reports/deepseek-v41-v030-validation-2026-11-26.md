# DeepSeek V4.1 在 v0.30 配套下的权重更新测试与修复报告

报告版本：v1.0.0 · 测试日期：2026-11-26

本报告记录指定 NPU 测试环境中 DeepSeek V4.1 四层 BF16 模型的权重更新验证，覆盖 IPC/HCCL 与 packed/unpacked 四种组合。测试保留 Engram CPU offload，使用独立正常启动加载的参考模型，对比两轮在线更新后的生成文本和逐 token logprobs。

累计修复版本与拆分后的 V4.1 独立分支均已通过四套 E2E。独立分支从 0.30 基线出发，移除 GLM 和 V4 Vision 专用改动；Ascend UT 为 455 passed、5 skipped，vLLM 专项 UT 为 1 passed。四层配置与固定确定性 payload 是本报告结论的范围，不等同于全量模型精度验证或任意 Engram 表内容的在线替换验证。

## 1 测试配置与代码配套

### 1.1 模型与运行配置

| 项目 | 本轮配置 |
| --- | --- |
| 模型 | DeepSeek V4.1，依据发布 checkpoint 的配置和 tensor headers 生成缩减 BF16 权重 |
| 文本层数 | 4 |
| Routed experts | 8 |
| Vision 层数 | 2；正式 E2E 请求为文本，未执行 V4.1 图片生成回归 |
| MTP 层数 | 0 |
| Engram 层 | 第 1 层，`engram_layer_ids=[1]` |
| Engram 配置 | `cpu_offload=true`，`engram_vocab_size=40960` |
| 实际 Engram 表 | `[986214, 256]`；行数由实际 `EngramLayout` 的各 hash head 素数规模决定 |
| Payload tensor 数 | 224 |
| Tensor 总字节数 | 7,265,276,256 bytes |
| Checkpoint 文件总大小 | 7,271,684,520 bytes |
| 最大模型长度 | 1024 |
| Graph 配置 | `FULL_DECODE_ONLY`，capture sizes 为 `[1]` |
| NZ 配置 | `weight_nz_mode=0` |
| 推理参数 | `temperature=0`、`seed=0`、每个请求最多生成 8 tokens，并返回 token logprobs |
| IPC 拓扑 | TP2 推理，按主用例启动 trainer 并通过 NPU IPC 更新 |
| HCCL 拓扑 | TP1 推理，加独立 trainer；使用 0.30 既有 HCCL trainer API |

旧 40 层数据仍保留，但没有混入本报告的四层修复前后对比。

| Checkpoint 身份 | SHA256 |
| --- | --- |
| `config.json` | `24844b36295ef894f47406020799da4b09f76618bbec6d36447072dad6cce677` |
| `model.safetensors.index.json` | `4c3dd4a39342010bb5ac3740b73fe71c2575deb71feb37e713d9da4f6e9e6b5f` |

### 1.2 软件与硬件

| 项目 | 版本或标识 |
| --- | --- |
| NPU SoC | `Ascend910_9382` |
| CANN | 9.2.1 |
| Driver | 26.2.rc1 |
| Firmware | 9.2.0.2.200 |
| Host kernel | `5.10.0-216.0.0.115.oe2203sp4.x86_64` |
| Python | 3.12.16 |
| torch | `2.10.0+cpu`，配合 torch_npu 后端执行 NPU 测试 |
| torch_npu | `2.10.0.post7` |
| Transformers | 5.14.1 |

报告只采用本轮指定节点的结果，不含其他节点的对照结论。

### 1.3 源码身份

| 配套 | vLLM commit | vllm-ascend commit |
| --- | --- | --- |
| v0.30 测试基线 | `ced6857afa0ea7b2e3f0846a62e1394e90f15607` | `c05c5d17991e5d722fec852a922d81303f704fe9` |
| 累计修复并已完成四套验证的版本 | `7b1e29f91c122124c45d1b934f7fd94027e368b9` | `4db1d626fe8bd4bff1cff251872a0d404466a8bb` |
| V4.1 独立分支 | `7b1e29f91c122124c45d1b934f7fd94027e368b9` | `a797c08fa1baaeec179ec4b084ff1364c0e068ed` |

主测试辅助代码固定在 Ascend main 的 `b54afa62e8554caee22715d90ffe6a018d541b42`。每次正式 E2E 启动前校验两仓库 HEAD、工作区状态、生产文件与测试辅助文件 SHA256，以及 checkpoint 配置和索引 SHA256。

使用镜像内已有 native 扩展和依赖执行本轮 Python 修复验证，没有以重新编译 CANN/native 扩展替代代码修复。

## 2 正式用例验证了什么

### 2.1 参考结果与判定标准

参考服务直接按正常启动流程加载确定性权重 W，生成文本与 token logprobs 签名。待更新服务从 dummy 权重启动，先确认其签名与参考不同，使测试能够观察到权重更新的效果。

待更新服务随后执行两轮 W 更新。每轮输出必须与独立启动参考逐项精确一致；不使用浮点容差，也不只比较两轮更新是否彼此一致。后者会漏掉“每轮都以相同方式加载错误”的情况。

测试中的随机 BF16 权重用于验证传输、加载和状态恢复的一致性；生成文本本身不作为预训练模型的语义质量指标。

### 2.2 两种协议的生命周期

| 协议 | 每轮主要调用顺序 | 重点覆盖 |
| --- | --- | --- |
| IPC | `pause` → `sleep(level=2)` → `wake_up(weights)` → trainer 发起完整 START/LOAD/FINISH 更新 → `wake_up(kv_cache)` → 推理与参考比较 | 同卡训练/推理切换、权重池恢复、Engram host backing 和设备指针表恢复、重复 reload |
| HCCL | `pause` → `start_weight_update` → 并行执行 receiver `update_weights` 和 trainer send → `finish_weight_update` → `resume` → 推理与参考比较 | 跨进程 collective 传输、packed/unpacked 加载、保留运行实例的连续更新与推理 |

HCCL 的 HTTP/RPC 返回成功只是传输事务完成的证据，最终仍以独立参考比较判定用例是否通过。

### 2.3 0.30 测试工具适配

main 的 payload 生成、服务参数和比较断言保持原样。外部驱动负责把 main 的模型用例接入 0.30 已有的 `trainer_init`、`trainer_send_weights` 和 HTTP START/LOAD/FINISH API。

这些外部驱动不是新增生产 patch，也没有为了通过测试而修改原始比较断言。四套正式 E2E 始终开启 CPU offload；临时关闭 offload、graph 或 prefix caching 的运行只属于诊断实验。

## 3 问题一 Engram offload 与 reload 生命周期

Engram 的 CPU 表由 Ascend 创建并注册为 NPU 可访问的 host 内存，同时使用 NPU tensor 保存可供 lookup kernel 解引用的地址表。通用 layerwise reload 如果把该模块搬到 meta、重新物化存储，会破坏既有 host mapping 与 tensor 存储的对应关系。

另一方面，level-2 sleep 会释放权重池中的设备分配。设备地址表若只是普通 tensor 属性、没有登记到 `named_buffers()`，就不会进入现有的 buffer 保存/恢复流程。

本轮保留并适配以下上游修复：

| 来源 | 具体修改 | 目的 |
| --- | --- | --- |
| [Ascend #18491](https://github.com/vllm-project/vllm-ascend/pull/18491) | `AscendParallelEngramEmbedding` 在 CPU offload 时设置 `_skip_layerwise_reload=True` | 声明该模块自己管理 host 存储 |
| Ascend #18491 | 将 `_codes_uva`、`_scales_uva` 的 `ptrs` 注册为 nonpersistent buffers | 使 level-2 sleep/wake 能保存和恢复 NPU 地址表，且不新增 checkpoint 参数 |
| Ascend #18491 | V4.1 attention sink 通过 `param.weight_loader` 或默认 loader 写入，保留 TP 切分 | 让 sink 加载进入 reload 的计数与处理流程 |
| [vLLM #68048](https://github.com/vllm-project/vllm/pull/68048) | `initialize_layerwise_reload()` 以及 meta capture、restore、materialize 尊重 `_skip_layerwise_reload` | 让 Ascend 的自管理存储声明在 0.30 的通用加载框架中生效 |
| [Ascend #19328](https://github.com/vllm-project/vllm-ascend/pull/19328) 的共享部分 | 将 `has_weight=False` 的 RMSNorm 既有 weight tensor 注册为 nonpersistent buffer | 保留 V4.1 使用的共享 RMSNorm 状态；独立分支只提取这部分，不携带 V4 Vision 的专用代码 |

`test_offloaded_table_preserves_storage_and_pointer_buffers_on_reload` 使用真实的 reload 入口配合 mocked CANN 分配，执行三轮 checkpoint 内容变化，检查参数、loader 和底层地址保持，设备指针表可被枚举，host backing 内容正确。vLLM 的 `test_self_managed_storage_survives_layerwise_reload` 检查自管理存储在通用 reload/meta 生命周期中得到保留。

这些测试守护生命周期契约。它们没有替代从 RPC 收到不同 Engram 表内容后真正安装该内容的专项验证，相关范围限制见第 9 节。

## 4 问题二 Host UVA 注册返回 107000

### 4.1 复现与参数对照

在同一运行栈，`aclrtMallocHost` 成功，但原来的注册组合被拒绝：

| 分配方式 | 注册 flags | 结果 |
| --- | --- | --- |
| `aclrtMallocHost` | `MAPPED \| PINNED`，`0x10000002` | `aclrtHostRegisterV2` 返回 `107000` |
| 同一类私有分配 | `MAPPED`，`0x2` | 注册、取得 device pointer、注销与释放均成功 |
| 64 KiB 对齐后的私有分配 | `MAPPED \| PINNED` | 仍返回 `107000` |

因此，对齐不能单独修复本轮注册错误。

### 4.2 修复方式与来源

[Ascend #19695](https://github.com/vllm-project/vllm-ascend/pull/19695) 已合入 main，增加私有 host payload 的 64 KiB 对齐，并保留原分配地址供释放。本轮反合它作为设备读取地址的防护。

注册参数修复参考 [Ascend #22287](https://github.com/vllm-project/vllm-ascend/pull/22287)。本轮查询时，该 PR 已关闭且未合入，故这项属于本地适配，不能描述成“反合 main 已合入的注册修复”。

`HostUvaBuffer.__init__()` 只对 `aclrtMallocHost` 创建的私有内存使用 `ACL_HOST_REG_MAPPED`。CANN 的 [Host 锁页内存说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/programug/acldevg/runtime_doc_dev_0006.html) 明确该分配接口提供锁页内存；去掉重复的 PINNED 标志不会把分配变成 pageable 内存。

`SharedUvaBuffer` 来自共享内存映射，其分配契约不同，继续使用原有设备注册参数。没有把 MAPPED-only 推广成所有 host mapping 的全局规则。

### 4.3 真实 NPU 读取与释放实验

注册成功之后，调用生产实现 `HostUvaBuffer` 和 `gather_dequantize_host_uva()`，而非只验证 native API 返回值：

| 表配置 | 检查内容 | 结果 |
| --- | --- | --- |
| BF16，`26544×256` | 三轮 CPU 写入后，NPU gather 与 CPU 参考精确比较 | 通过 |
| BF16，`986214×256`，对应正式用例整表规模 | 同上 | 通过 |
| INT8 codes，`26544×256`，FP32 scales | 三轮写入与反量化读取比较 | 通过 |
| 各配置边界与释放 | 首行、末行、中间行、越界 ID mask；读取排队后调用 `close()`；再次调用 `close()` | 通过 |

这组实验在累计修复分支上完成；独立分支的相关生产文件与该版本一致，独立分支另行执行完整四套 E2E。

UT `test_host_uva_aligns_registration_and_frees_original_allocation` 覆盖 dtype、初始地址偏移、malloc/NULL/register/device-pointer 失败分支，检查注册地址对齐、释放原分配地址、重复 close，以及私有分配使用 MAPPED 的契约。

## 5 问题三 重复推理与 HCCL 输出不一致

### 5.1 注册修复后的失败表现

在累计提交 `3135376ac` 上，IPC packed/unpacked 已通过。HCCL 两套均完成两轮更新事务，但第一轮更新后的文本或 token logprobs 不匹配独立启动参考。

正常加载同一 checkpoint 后，不执行任何权重更新，也未初始化 HCCL，连续三轮相同请求的签名却为 `[一致, 不一致, 不一致]`。后两轮最大 token logprob 差分别约为 `0.610440`、`0.641644`。

分别改为 eager、将 Engram 表放在 NPU、关闭 prefix caching，都未消除差异。这些控制实验表明问题无需权重传输即可出现，不能仅根据 HCCL 用例失败就认定 collective 丢权重。

### 5.2 对应 main 修复与代码链路

main 已合入 [Ascend #20826](https://github.com/vllm-project/vllm-ascend/pull/20826)，上游提交为 `0f9d627996b3be5c67bde3d74a098c836364b3d9`。

0.30 的实际链路为：

1. `WorkerProc` 先调用 `worker.load_model()`，模型保存按既定大小 128 构造的 cache spec。
2. 加载后，worker 再调用 `NPUPlatform.update_block_size_for_backend()`。
3. 未显式指定 block size 时，上游父类按 backend 默认偏好重选；V4.1 cache backend 的默认结果为 16。
4. `AscendDSAV41MetadataBuilder` 又读取 worker 当前的 `cache_config.block_size`，重建长 KV/index spec 的逻辑与存储页大小；实际 cache 仍遵循先前保存的 spec，出现布局不一致。

```mermaid
flowchart TD
    A[模型创建 cache spec 128] --> B[按保存的 spec 创建实际 cache]
    A --> C[加载后 worker 执行 block size 更新]
    C --> D[修复前重选为 16]
    D --> E[长 KV 和 index 元数据按 16 重建]
    B --> F[cache 与元数据布局不一致]
    E --> F
    C --> G[修复后保留既定的 128]
    G --> H[长 KV 和 index 元数据保持 128]
    B --> I[cache 与元数据布局一致]
    H --> I
```

修复位于 `NPUPlatform.update_block_size_for_backend()`：识别 V4.1 后保留既定大小，不在模型构造后重新选择。保护使用现有模型识别方法，没有在所有模型上强制写死 128。0.30 的父类使用 `get_preferred_block_size()`，本轮按该版本 API 适配上游保护语义。

### 5.3 最小对照与最终验证

| 代码与参数 | 三轮文本与 token logprobs 精确一致性 |
| --- | --- |
| 修复前，默认参数 | `[true, false, false]` |
| 修复前，仅额外指定 `--block-size 128` | `[true, true, true]` |
| 修复后，默认参数，不额外指定 block size | `[true, true, true]` |

修复后 RPC 读取确认 worker 的 block size 为 128，长 KV/index group 和各 SWA group 的逻辑 block size 均为 128。compressor-state group 为 32，属于另一种状态布局，没有强行改为 128。

新增 UT `test_backend_block_size_reselection_preserves_v41_cache_geometry` 通过真实父类选择流程，覆盖四个 V4.1 model_type 别名、既定大小 32/128，并用其他模型检查原有重选行为仍然生效。

## 6 修复代码与独立分支

两个仓库使用同名分支 `workspace/v030-dsv41-weight-update-fixes`：

- [Liccol vllm-ascend 分支](https://github.com/Liccol/vllm-ascend/tree/workspace/v030-dsv41-weight-update-fixes)
- [Liccol vllm 分支](https://github.com/Liccol/vllm/tree/workspace/v030-dsv41-weight-update-fixes)

| 仓库 | 独立分支提交 | 来源与内容 |
| --- | --- | --- |
| vllm-ascend | `45e0733bd` | 提取 #19328 的共享 RMSNorm buffer 修复与对应 UT |
| vllm-ascend | `d4d4498c1` | 适配 #18491 的 Engram backing、地址表及 sink reload 修复 |
| vllm-ascend | `a86cb3a9d` | 反合 #19695 私有 Host-UVA 地址对齐与回归测试 |
| vllm-ascend | `2f6ccc581` | 参考未合入的 #22287，本地修复私有已锁页分配的注册 flags |
| vllm-ascend | `a797c08fa` | 适配反合 #20826，保持已选定的 V4.1 cache block size |
| vllm | `7b1e29f91c` | 适配 #68048，让 0.30 reload/meta 尊重自管理存储声明 |

Ascend 相对 `c05c5d179` 的独立分支 diff 为 **9 文件、+237/-13**。生产代码涉及 `ops/layernorm.py`、`models/deepseek_v41/engram/embedding.py`、`engram/npu.py`、`models/deepseek_v41/model.py` 和 `platform.py`；其余为相关 UT。

vLLM 相对 `ced6857afa` 的 diff 为 **4 文件、+63/-3**，包括通用 loader/meta、CPU 回归和已有 layerwise 说明。

Ascend 独立分支未携带 #18199、#19828、GLM 的兼容提交 `facbe46c8`，也未携带 #19328 的 V4 Vision 图像标记改动。保留的提交各自独立，没有 squash。V4.1 相关生产文件与累计通过版本 `4db1d626f` 一致。

## 7 累计分支与独立分支的结果对应

| 验证阶段 | vllm-ascend commit | IPC unpacked | IPC packed | HCCL unpacked | HCCL packed |
| --- | --- | --- | --- | --- | --- |
| 已带生命周期修复，注册仍失败 | `731c65ae3` | Host-UVA 注册失败 | Host-UVA 注册失败 | Host-UVA 注册失败 | Host-UVA 注册失败 |
| 对齐及注册参数修复后 | `3135376ac` | 通过 | 通过 | 参考输出不一致 | 参考输出不一致 |
| 累计加入 #20826 | `4db1d626f` | 通过 | 通过 | 通过 | 通过 |
| V4.1 独立修复组合 | `a797c08fa` | 通过 | 通过 | 通过 | 通过 |

表内四层用例对应的 vLLM 均为 `7b1e29f91c`。失败阶段和通过阶段采用相同四层 checkpoint 与比较规则。

累计分支最终 UT 为 **446 passed、1 个既有 skipped**。相关平台子集 14 passed 已包含在全文件结果中，没有重复计数。

## 8 独立分支最终验收与复现入口

独立分支已单独完成复测，以下结果来自该分支的原始 JUnit XML、进程退出码及运行前后身份校验。

| 验证项 | 结果 |
| --- | --- |
| IPC unpacked | 1 passed，进程退出码 0，175.16 秒 |
| IPC packed | 1 passed，进程退出码 0，183.15 秒 |
| HCCL unpacked | 1 passed，进程退出码 0，135.09 秒 |
| HCCL packed | 1 passed，进程退出码 0，138.09 秒 |
| Ascend 相关 UT | 455 passed、5 skipped，无失败 |
| vLLM 自管理存储 CPU 回归 | 1 passed、47 deselected，无失败或跳过 |
| 默认配置重复推理 | 三轮文本与 token logprobs 精确一致；worker block size 为 128 |
| 代码身份 | 运行前后及每个 E2E 启动前均匹配第 1.3 节的独立分支提交；两仓库工作区干净 |
| 测试输入 | 53 个冻结 main helper、5 个 adapter 及 checkpoint 配置/索引哈希校验通过 |

表中秒数为包含进程启动和清理的单用例耗时，不代表协议性能对比。Ascend 的 5 项跳过分别为：1 项既有 OOT cudagraph_mode 限制、2 项既有 CANN register_kernels SoC 检查、2 项 310P 专用测试；四套正式 E2E 没有跳过。

复现时将 `E2E_ADAPTER` 指向外部 0.30 兼容驱动，四个参数节点为：

```text
${E2E_ADAPTER}::test_main_model_matrix[unpacked-ipc]
${E2E_ADAPTER}::test_main_model_matrix[packed-ipc]
${E2E_ADAPTER}::test_main_model_matrix[unpacked-hccl]
${E2E_ADAPTER}::test_main_model_matrix[packed-hccl]
```

这些节点来自外部 0.30 兼容驱动。复现需要配套的冻结 main helper、adapter、四层 checkpoint 和 tokenizer/header cache；不能把它们视为仅 checkout 生产分支就自动具备的资源。

Ascend 相关 UT 调用：

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q -ra \
  tests/ut/models/test_engram.py \
  tests/ut/models/test_deepseek_v4_weight_loader_reload.py \
  tests/ut/device/test_device_op.py \
  tests/ut/test_platform.py \
  tests/ut/ops/test_layernorm.py
```

vLLM 的独立 CPU 存储生命周期回归调用：

```bash
python -m pytest -q -ra \
  --confcutdir=tests/model_executor/model_loader \
  tests/model_executor/model_loader/test_reload.py -k self_managed
```

静态检查中，Ascend 全仓 Ruff check/format、codespell、typos、clang-format、Markdown 和 Actions workflow 检查通过；vLLM 三个修改的 Python 文件 Ruff check/format 通过。`bash format.sh ci` 未取得完整通过记录：Windows 部分本地脚本 hook 无法解析执行路径，Linux 补跑在检查工具下载/仓库拉取阶段受阻。报告 Markdown 单独检查通过。本节 E2E 和 UT 均为本地实测结果，不表示远端 CI 已通过。

## 9 验证边界与后续工作

本轮通过结果限定在四层、8 experts、BF16、MTP 关闭、IPC TP2 与 HCCL TP1 加 trainer 的配置。没有执行全量模型精度、长上下文、DP/shared-host table、speculative decoding 或 V4.1 图片请求矩阵，也没有给出吞吐性能改进结论。

两轮正式更新使用同一确定性 payload W。当前 Engram loader 仍会从绑定 checkpoint 读取表内容；因此，固定 payload 用例通过不能证明从 RPC 输入一份不同的 Engram rows/scales 后会正确安装这份内容。需要另外覆盖 A 启动、B 表传入、接收侧 backing 与 NPU lookup 检查，再与 B 的独立启动模型比较。

生命周期修复和共享 RMSNorm 修复作为本轮通过组合保留。没有在指定节点逐项删除每个修复，再跑完整 NPU 矩阵，因此该清单不是已经证实的最小依赖集。

## 10 验证证据

仓内提供[独立分支脱敏结果摘要](deepseek-v41-v030-validation-2026-11-26-results.json)，记录完整配套 commit、模型配置、四套 E2E、UT、重复推理结果以及原始 JUnit XML 的 SHA256。

| 证据组 | 内容 |
| --- | --- |
| 四层模型与注册失败 | Checkpoint 配置/索引、模型 tensor 规模、原始错误和用例 XML |
| Host-UVA 注册修复 | Native 参数对照、真实 NPU gather、边界/释放结果及控制实验 |
| #20826 修复 | 修复前后重复推理签名、显式 block size 对照及 worker cache geometry |
| 独立分支重测 | 四套 JUnit XML、UT XML、每例退出码、源码/测试输入哈希、运行前后代码身份 |

完整日志、命令、测试驱动与原始 XML 保留在本地验证归档，未随公开文档上传环境定位信息；仓内 JSON 为汇总证据，不包含原始日志或完整外部驱动。

报告作为 0.30 V4.1 专项记录，不替代 packed tensor 复用 PR 的双配套验证说明。

## 11 版本记录

| 版本 | 日期 | 内容 |
| --- | --- | --- |
| v1.0.0 | 2026-11-26 | 首次发布四层 BF16 测试、三类修复分析、独立分支复测和脱敏结果摘要 |
