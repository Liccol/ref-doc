# vllm-ascend 权重更新 E2E 流程精简方案（2026-12-03）

> 对象：vllm-ascend `main` 上权重更新 E2E 的两个参数化清单——`tests/e2e/common/rlhf/weight_transfer/case.py` 里的 `pytest_model_cases`（模型矩阵：DeepSeek / V4.1 / GLM / MiniMax，只走 unpacked NPU IPC）和 `pytest_qwen_reload_cases`（Qwen：transport × packed × reload_mode），以及调用它们的 `tests/e2e/pull_request/two_card/rlhf/weight_transfer/{hccl,ipc}/` 下的测试文件。
> 依据：逐文件阅读 `case.py`、`hccl.py`、`npu_ipc.py`、`reference_check.py`、`weight_source.py` 和 `pr_e2e_command.yml`、`_selected_tests.yaml`。**本次没有拿到任何一条用例的实测耗时**，下面的“慢在哪”都是代码结构上的重复工作，不是计时结论。

## 1. 现在的流程

每个参数化用例（函数级，没有 session/module 级 fixture）各自完整走一遍：

| 步骤 | 做什么 | 代码位置 |
| --- | --- | --- |
| 1 取参考 | 查进程内缓存 `_REFERENCE_SIGNATURES`；未命中则：重新生成整份 payload → 拷到 CPU → 写 safetensors 到临时目录 → 冷启动一个正常加载的参考服务 → 2 条 prompt 各生成 8 token → 关服务 → 删临时目录 | `reference_check.weight_transfer_servers` → `reference_signature`；`weight_source.fixed_startup_checkpoint` |
| 2 等显存释放 | 每个 TP rank 轮询等待空闲显存 | `wait_for_free_device_memory` |
| 3 起在线服务 | `--load-format dummy` + 传输后端，生成 dummy 签名 | `live_update_serve_args` |
| 4 更新轮 | 每轮：pause → trainer 重新生成 payload 并发送 → resume → 生成签名。layerwise 2 轮同一 payload；direct 3 轮 A→B→A；IPC 每轮多一次 level-2 sleep 和两次 wake | `hccl.py` / `npu_ipc.py` |
| 5 断言 | dummy ≠ 参考；每轮签名与参考**精确相等** | `assert_weight_update_matches_reference` |

## 2. 慢在哪：六处结构性重复

| 编号 | 重复点 | 证据 | 后果 |
| --- | --- | --- | --- |
| D1 | 参考缓存几乎不命中：缓存键含 `env_dict`，而 runner 把 `VLLM_RELOAD_MODE`、`VLLM_USE_V2_MODEL_RUNNER` 放进了 `env_dict` | 键为 `(case.id, payload_seed, gpu_memory_utilization, tensor_parallel_size, device_index, sorted(env_dict))`；`npu_ipc.py` 中 `env_dict.update(VLLM_RELOAD_MODE=reload_mode, ...)` | 同一模型同一 payload，layerwise 和 direct 各冷启动一次参考；Qwen 一个模型在 IPC + HCCL 两个文件里共 5 次参考冷启动 |
| D2 | 参考缓存只在进程内存里 | `_REFERENCE_SIGNATURES` 是模块级 dict | hccl / ipc / 每个模型是不同测试文件、不同进程，互不共享；跨次运行也全部重跑 |
| D3 | 每次未命中都重新生成并写一遍 checkpoint，退出即删 | `fixed_startup_checkpoint` 每次新建 `TemporaryDirectory`，`source.write_checkpoint(dir)` | payload 本身是确定性的（按参数名 SHA-256 派生种子，`FIXED_WEIGHT_SEED`），却没有复用；V4.1 payload 约 49 GiB，每次重采样、重写盘 |
| D4 | `/e2e` 对两个 vLLM 版本各跑一遍 | `pr_e2e_command.yml`：main/dev 分支上 `vllm_versions=["<main-verified>", "<release-tag>"]` | 整套用例的 CI 时间 × 2 |
| D5 | draft HCCL 每个用例 3 次参考冷启动 + 1 次在线服务，各 3 轮；参考不走路由缓存 | `hccl.run_draft_hccl_weight_transfer` | `test_qwen_hccl.py` 的 draft 部分有效 4 例（2 种投机 × eager/图），共 16 次服务启动 |
| D6 | 传输时 payload 每轮、每个 trainer rank 各重算一遍 | `npu_ipc.py` 文档："Each trainer generates the full checkpoint locally"；V4.1 源在 CPU 上 fp32 采样再搬运到 NPU | IPC TP2 一个用例：写 checkpoint 1 次 + 2 个 rank × 2 轮 = 5 次完整生成 |

按代码推算，PR lane 当前有效用例约 13–15 个（packed 与 DeepSeek HCCL 整体 skip 的不计），每个用例至少 1 次参考冷启动 + 1 次在线启动 + 2–3 轮；再乘 D4 的 2。

## 3. 精简做法（按性价比排序）

### 3.1 先加计时，再动手

`_selected_tests.yaml` 已有 `--timing` 开关并上传 `test_timing_data.json`（保留 7 天）。建议在 runner 里给四个阶段分别打点：写 checkpoint、参考冷启动、在线启动、每轮更新。没有这份数据之前，下面每一条能省多少都无法量化。

### 3.2 参考缓存键去掉 `VLLM_RELOAD_MODE`（解决 D1，改动最小）

参考服务的定位是"correctness oracle, never runs the live-update path"，reload 模式理论上不影响正常冷启动的输出。把 `VLLM_RELOAD_MODE` 从 `env_dict` 里拆出来只传给在线服务，缓存键只保留真正影响参考的部分。

**前置验证**：同一 payload 在 layerwise 和 direct 两种环境变量下各冷启动一次，比对签名是否一致。一致才改；不一致说明 reload 模式影响了冷启动，这本身是需要查的问题。

效果：Qwen 在 IPC、HCCL 两个文件里各只剩 1 份 A 参考（HCCL direct 另需 1 份 B）。

### 3.3 生成的 checkpoint 落盘复用（解决 D3）

`fixed_startup_checkpoint` 改为按哈希复用目录，键取（case 的完整配置含 `hf_overrides`、payload seed、采样设备类型、torch 与 torch_npu 版本、分片大小）。采样设备类型必须进键：`weight_source.py` 自己注明 CPU 与 NPU 对同一 seed 产生不同的随机流。

两档可选：
- **进程内共享**（session 级 fixture，session 结束删除）：改动小，只省同一进程里的重复。
- **节点级缓存**（按版本哈希保留）：跨测试文件、跨次运行都复用，代价是常驻几十 GB 的临时盘，需要清理策略。

### 3.4 参考签名落盘（解决 D2）

在 3.2 的键上再加 vLLM SHA 与 vllm-ascend SHA，写到节点级缓存。同一对 SHA 重跑时参考冷启动直接跳过。CI 的两个 vLLM 版本自然得到不同的键，不会串。工作区有未提交改动时禁用，避免脏缓存。

### 3.5 `/e2e` 的双版本矩阵按需触发（解决 D4）

现状是 main/dev 上每次 `/e2e` 都对 verified main 和 release tag 各跑一遍。建议把 release tag 那一路改为显式参数触发，或在 PR 标记可合入时再跑。这涉及 CI 策略，需要维护者同意，不是测试代码能单方面决定的。

### 3.6 draft 用例的参考复用（解决 D5）

三个角色的参考按（spec case，enforce_eager）做进程内缓存。目前 packed 被 skip，eager 和图模式各需一份，眼下省不了几次；等 packed 的 skip 解除后，packed/unpacked 就能共用同一份参考。属于顺手做，不优先。

### 3.7 暂不建议动

- IPC 每轮的 level-2 sleep/wake：这是共卡场景的定义本身，不是开销。
- direct 的 A→B→A 三轮、layerwise 的两轮：第二轮是发现“第二次更新发散”类问题的唯一手段。
- 精确相等比较、独立进程冷启动参考。
- 每轮在 trainer 侧重新生成 payload（D6）：缓存整份 payload 需要与模型同量级的显存或主机内存，不值得。

## 4. 精简前后对比（以 Qwen 一个模型、IPC + HCCL 两个文件为例）

| 项 | 现状 | 做 3.2 后 | 再做 3.3/3.4 后 |
| --- | --- | --- | --- |
| 参考冷启动次数 | 5（IPC layerwise、IPC direct、HCCL layerwise、HCCL direct A、direct B） | 3（IPC A、HCCL A、HCCL B） | 首次 3，同 SHA 重跑 0 |
| checkpoint 生成 + 写盘 | 5 次 | 5 次 | 首次 2 份（A、B），之后复用 |
| CI 整体 | × 2 个 vLLM 版本 | × 2 | 视 3.5 是否被采纳 |

这是次数对比，不是耗时对比；每一步的秒数要等 3.1 的计时数据。

## 5. 建议的落地顺序

1. 3.1 加阶段计时，跑一轮拿到基线。
2. 3.2 去掉缓存键里的 `VLLM_RELOAD_MODE`（先做一次前置验证）。十几行改动。
3. 3.3 的进程内共享版，再视磁盘情况决定是否做节点级缓存。
4. 3.4 参考签名落盘。
5. 3.5 提给维护者讨论。

## 6. 局限

- 没有任何用例的实测耗时；`test_timing_data.json` 需要从 CI artifact 取，本次未取。
- `wait_for_free_device_memory` 的轮询间隔和超时、`rlhf_server` 的启动等待逻辑在 `common.py`，本次未读。
- `case.py` 中 Qwen3.5-35B-A3B 用例是否保留原层数未确认；若是，payload 规模与冷启动时间都要按全量模型估。
- 有效用例数 13–15 是按参数化和 skip 规则推算，`test_deepseek_vision_ipc.py` 和 `test_deepseek_ipc.py` 未逐个核对。
- 第 3 节各条都没有在真机上验证过收益，落地前应先做 3.1。
