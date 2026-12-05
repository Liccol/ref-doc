# vllm-ascend 权重更新用例清单与 CI 实测耗时（2026-12-03）

> 范围：vllm-ascend `main` 上 `tests/e2e/pull_request/two_card/rlhf/weight_transfer/` 下的全部用例，按参数化和 skip 规则展开后的**有效用例**（实际会执行的）与**被 skip 的用例**分开列。相邻的 weight checker、sleep level-2 reload、单测一并列在末尾。
> 用例定义来自 `tests/e2e/common/rlhf/weight_transfer/case.py` 与各测试文件；耗时来自 GitHub Actions 的 job/step 时间戳和 `.github/workflows/scripts/estimated_times.yaml`。

## 1. 总览

| 维度 | 取值 | 有效用例数 |
| --- | --- | --- |
| 精度 | 全部 BF16（payload 由测试生成，`quantization_config: None`）。**低精（量化）权重更新用例为 0** | — |
| 模型形态 | 全部减层（4 层或 6 层，专家数减到 8）。weight_transfer 下**没有全量模型用例** | — |
| 草稿模型 | 仅 HCCL、unpacked、layerwise，Qwen3 两种投机方法 | 4 |
| 非草稿减层 BF16 | Qwen3.5 / Qwen3.8 / GLM-5.1 / GLM-5.3-Flash / MiniMax M3 / M3.1-Flash / DeepSeek V4.1 / V4-Vision | 11 |
| **合计** | | **15 有效，10 skip** |

按传输分：

| 传输 | pack | 有效 | skip | 说明 |
| --- | --- | --- | --- | --- |
| NPU IPC（TP2，trainer 与推理共卡） | unpacked | 10 | 0 | 每轮更新前 level-2 sleep → wake weights → 传输 → wake KV；2 轮同一 payload |
| NPU IPC | packed | 0 | 3 | 共享 skip（`PACKED_LANE_SKIP_REASON`，#18726 / #18763） |
| HCCL（TP1，独立 trainer NPU） | unpacked | 6 | 0 | 不走 sleep；layerwise 2 轮同 payload，direct 3 轮 A→B→A |
| HCCL | packed | 0 | 7 | 同上共享 skip；DeepSeek HCCL 整文件 skip |

**packed 在 weight_transfer 里目前一条有效用例都没有**，主线上只有 weight checker（第 3 节）在跑 packed。

## 2. 逐条用例

所有用例：`dtype bfloat16`、`weight_nz_mode 0`、`max_model_len 1024`（草稿 128）、图模式 `FULL_DECODE_ONLY`（capture size [1]）、每条 prompt 生成 8 token、与独立冷启动参考**精确相等**。

### 2.1 IPC unpacked（`tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/`）

| 用例 ID | 模型与规模 | reload 模式 | 类别 | 状态 | 估计耗时（文件级） |
| --- | --- | --- | --- | --- | --- |
| `unpacked-qwen3.5-35b-a3b-moe-layout-layerwise` | Qwen3.5-35B-A3B，4 层（3 linear + 1 full attention） | layerwise | 减层 BF16 | 有效 | `test_qwen_ipc.py` 760 s，3 例均摊约 253 s |
| `unpacked-qwen3.5-35b-a3b-moe-layout-direct` | 同上 | **direct** | 减层 BF16 | 有效 | 同上 |
| `unpacked-qwen3.8-flash-next-4layers-small-ple-mrope-head128-layerwise` | Qwen3.8-Flash-Next，4 层，PLE hash buffer | layerwise | 减层 BF16 | 有效 | 同上 |
| `packed-qwen3.5-35b-a3b-moe-layout-layerwise` | Qwen3.5 | layerwise | — | **skip** | — |
| `unpacked-glm-5.1-sfa-derived-kv` | GLM-5.1，4 层 / 8 专家 | 默认（未设 reload 模式） | 减层 BF16 | 有效 | `test_glm_ipc.py` 730 s，约 365 s |
| `unpacked-glm-5.3-flash-kda-sfa-mhc` | GLM-5.3-Flash，4 层 / 8 专家，3 linear + 1 indexed attention | 默认 | 减层 BF16 | 有效 | 同上 |
| `test_minimax_m3_ipc_unpacked` | MiniMax M3，4 层 / 8 专家，末层稀疏注意力；640 token 的 token-id prompt | 默认 | 减层 BF16 | 有效 | `test_minimax_ipc.py` 670 s，约 335 s |
| `test_minimax_m31_flash_ipc_unpacked` | M3.1-Flash，4 层全稀疏注意力 | 默认 | 减层 BF16 | 有效 | 同上 |
| `unpacked-deepseek-v4.1-flash-bf16-6l` | DeepSeek V4.1-Flash，6 层 / 8 专家，Engram 关闭（`engram_layer_ids: []`） | 默认 | 减层 BF16 | 有效 | `test_deepseek_ipc.py` 标 20 s，**已过期**（该 lane 在 #23343 之前一直是 skip） |
| `unpacked-deepseek-v4-flash-bf16` | DeepSeek V4-Flash，4 层 / 8 专家 | 默认 | — | **skip**：等 attention-sink 修复（#16355） | — |
| `unpacked-deepseek-v4-flash-vision-bf16-4l-vit2-e8-hash3` | DeepSeek V4-Flash-Vision，4 层 + ViT 2 层 / 8 专家，带 1 条图片请求 | 默认 | 减层 BF16 | 有效 | `test_deepseek_vision_ipc.py` 300 s |
| `packed-deepseek-v4-flash-vision-bf16-4l-vit2-e8-hash3` | 同上 | — | — | **skip** | — |

Qwen 两个文件的用例带 `VLLM_USE_V2_MODEL_RUNNER=1`；GLM / MiniMax / DeepSeek 文件调用 runner 时不传 `reload_mode`。

### 2.2 HCCL unpacked（`.../weight_transfer/hccl/`）

| 用例 ID | 模型与规模 | reload 模式 | 图模式 | 类别 | 状态 | 估计耗时（文件级） |
| --- | --- | --- | --- | --- | --- | --- |
| `unpacked-qwen3.5-35b-a3b-moe-layout-layerwise` | Qwen3.5，4 层 | layerwise | 图 | 减层 BF16 | 有效 | `test_qwen_hccl.py` 1500 s，6 例均摊约 250 s |
| `unpacked-qwen3.5-35b-a3b-moe-layout-direct` | Qwen3.5 | **direct**（A→B→A） | 图 | 减层 BF16 | 有效 | 同上 |
| `unpacked-qwen3-eagle3-eager` | target Qwen3-8B 减到 4 层；draft 1 层 Eagle3 | layerwise | eager | **草稿** | 有效 | 同上 |
| `unpacked-qwen3-eagle3-aclgraph` | 同上 | layerwise | 图 | **草稿** | 有效 | 同上 |
| `unpacked-qwen3-dflash-eager` | 同上，DFlash draft | layerwise | eager | **草稿** | 有效 | 同上 |
| `unpacked-qwen3-dflash-aclgraph` | 同上 | layerwise | 图 | **草稿** | 有效 | 同上 |
| `packed-qwen3.5-35b-a3b-moe-layout-layerwise` | Qwen3.5 | layerwise | — | — | **skip** | — |
| `packed-qwen3-eagle3-{eager,aclgraph}` | 草稿 | — | — | — | **skip**（2 例） | — |
| `packed-qwen3-dflash-{eager,aclgraph}` | 草稿 | — | — | — | **skip**（2 例） | — |

草稿用例流程：3 次参考冷启动（draft-1 / target / draft-2）+ 1 次在线服务，更新顺序 draft → target → draft，校验参数地址不变、图复用计数递增、draft 输出与参考一致。

### 2.3 HCCL DeepSeek 草稿（`test_deepseek_hccl.py`，整文件 skip）

`deepseek-v4-flash-dspark`、`deepseek-v4-flash-mtp` × eager / 图 × unpacked / packed，共 4 例收集、**全部 skip**，原因是 #20205 之后 CI 失败。文件级估计耗时 1200 s 已无参考意义。

## 3. 相邻用例（不是传输 oracle，但覆盖同一套权重更新机制）

| 文件 | 覆盖 | 与权重更新的关系 |
| --- | --- | --- |
| `two_card/rlhf/state_transitions/test_weight_checker.py` | **全量 Qwen3-0.6B**（不减层），BF16：请求校验 ×3、checksum 稳定性、key 覆盖、reset 后 `reload_weights` 恢复、NPU IPC round trip **[unpacked, packed]**、TP2/DP2 每 rank 覆盖、HCCL round trip **[unpacked, packed]** | 主线上**唯一在跑 packed** 的地方；验证的是 checksum，不是生成结果。估计 730 s |
| `two_card/rlhf/state_transitions/test_pause_device_idle.py` | pause 状态切换 | 未细看。估计 120 s |
| `one_card/rlhf/state_transitions/test_sleep_level2_reload.py` | level-2 sleep 丢弃权重后：保留参数不随 sleep 丢失；`reload_weights`（磁盘路径）后输出恢复 | 单卡、磁盘 reload，不走传输。估计 190 s |
| `one_card/rlhf/state_transitions/test_sleep_wake.py` / `test_pause_resume.py` | sleep/wake、pause/resume 状态 | 权重更新流程的前置状态机。估计 380 s / 300 s |
| `tests/ut/distributed/weight_transfer/` | `test_hccl_engine.py`、`test_npu_ipc_engine.py`、`test_packed_tensor.py`（56 KB）、`test_sparse_hccl_engine.py`、`test_rlhf_http_hccl.py`、`test_e2e_weight_transfer_oracle.py` | CPU 单测，传输引擎与 packed 布局 |

`estimated_times.yaml` 里 weight_transfer 7 个文件合计 5180 s（约 86 min），其中 `test_deepseek_ipc.py` 的 20 s 与 `test_deepseek_hccl.py` 的 1200 s 都已过期。

## 4. CI 实测耗时

### 4.1 样本一：#21697（今天合入，新增 Qwen3.8 IPC 用例）

- PR：[#21697](https://github.com/vllm-project/vllm-ascend/pull/21697) `[BugFix][CI] Add Qwen3.8-Flash-Next TP2 unpacked IPC coverage`，合入 2026-12-03 18:30（北京时间）。同时改了生产代码（`hc_fused.py`、`model_state.py`），所以选中的测试不止 weight_transfer。
- 合入前通过的 gate：run `47050316182`，14:34 → 15:45（北京时间），**整体约 70 分钟**。

| Job | 总时长 | 其中：安装 vllm-ascend（带设备） | 其中：执行测试 |
| --- | --- | --- | --- |
| `run-selected-tests / a3-2 card` | 45.0 min | 14:38 | **20:22** |
| `run-selected-tests / a2-1 card` | 33.3 min | 22:43 | 5:23 |
| `run-selected-tests-upstream / e2e-upstream_pr` | 32.7 min | — | — |
| `cpu-ut (vllm@65ada0c)` | 22.4 min | — | — |
| `cpu-ut (vllm@v0.34.0)` | 11.6 min | — | — |

a3-2 job 的 20 分钟测试步骤包含该 PR 全部选中的双卡测试，**无法从公开数据里拆出 `test_qwen_ipc.py` 单占多少**：`Upload timing data` 步骤被 skip，逐用例计时没有上传；日志下载需要登录。

### 4.2 样本二：#23343（12-02 合入，只改测试，修 V4.1 IPC lane）

- PR：[#23343](https://github.com/vllm-project/vllm-ascend/pull/23343)，合入 2026-12-02 09:08（北京时间），test-only，3 个文件。
- Gate：run `46553336893`，`run-selected-tests / a3-2 card` job **11.9 min**：环境准备 3:41，安装 vllm-ascend 1:09，**执行测试 7:53**。只对 verified main（`c410543`）跑了一路。
- 作者本地自报：`test_deepseek_ipc.py::unpacked-deepseek-v4.1-flash-bf16-6l` **1 passed, 206.95 s**（A3 双卡，vLLM 0.34 容器，含参考冷启动、在线服务、两轮 sleep/wake）。

### 4.3 参照：#24224（未合入，单文件 `/e2e`）

`/e2e tests/e2e/pull_request/two_card/rlhf/weight_transfer/ipc/test_step5_ipc.py`，run `47061193629`，a5-4 runner：

- 每个 job 25.6 min：安装 vllm-ascend 约 12 min，**执行测试 10:20 / 10:36**（v0.34.0 / verified main 两路并行）。
- 从发命令到出结果约 29 min。

Step5 IPC 用例不在 main 上，这里只作为"单个 weight_transfer 测试文件在 CI 上跑一遍要多久"的参照。

### 4.4 作者自报的本地耗时（#21697 PR 正文）

Qwen3.8 四层，`reload_mode=layerwise`，IPC TP2 unpacked：A3 **152.44 s**，A5 **156.14 s**；同一模型 ad-hoc（不在 CI 里）：IPC packed 146 / 162 s，HCCL TP2 unpacked 207 s（A3）/ 431 s（A5），HCCL packed 170 / 143 s。更早一次自报是 292 s（A3）/ 242 s（A5）。

## 5. 从这些数字能看出的

1. **单个减层用例本身 2.5–5 分钟**（本地 150–290 s；CI 文件级估计均摊 250–365 s），不是量级上的大头。
2. **CI 里真正长的是环境准备和 gate 结构。** 同一个 a3-2 job，安装 vllm-ascend 在不同 runner 上从 1 分钟到 22 分钟不等；一次 gate 把两个 vLLM 版本 × (cpu-ut + E2E) + 上游 E2E 全跑一遍，整体 70 分钟。
3. **文件级估计值已经失真。** `test_deepseek_ipc.py` 标 20 s、`test_deepseek_hccl.py` 标 1200 s，都对应现在已变化的状态，会误导分片。
4. **主线覆盖的真实宽度很窄**：低精 0、packed 0、草稿只有 HCCL unpacked 的 Qwen3 两种、全量模型 0。packed 唯一还在跑的是 weight checker 的 checksum 校验。
5. `test_qwen_hccl.py` 一个文件 1500 s，一半花在 4 个草稿用例上，每个草稿用例要 4 次服务启动。

## 6. 局限

- 逐用例的 CI 耗时拿不到：timing 上传步骤在三个样本里都是 skip，原始日志需要登录下载。
- #21697 的 a3-2 测试步骤无法拆到单文件，原因同上。
- `test_pause_device_idle.py`、`test_sleep_wake.py` 未读内容，只按文件名归类。
- 在途 PR 里新增的用例（#24224 Step5 IPC、#23930 拆分后的 HCCL、#22941 MXFP8 HCCL e2e、#22615 的全量模型 sleep 矩阵）不在本清单内。
