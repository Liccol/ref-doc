# MiniMax-M3.1-Flash：服务启动、性能与精度测试命令

整理日期：2026-12-10。适用范围：双机 Ascend A5、每机 8 卡、全层 BF16，TP4 / DP4 / EP，每机 DP2。以下按 2026-10-26～29 的归档记录整理，没有重新执行 NPU 测试。所有地址、网卡、环境脚本及文件路径均为占位示例，执行前须替换。

| 场景 | `MODE` | `max-model-len` | `max-num-seqs` | 测试设置 |
| --- | --- | --- | --- | --- |
| 精度 | `accuracy` | 131072 | 16 | AISBench，AIME2026，三轮 |
| 文本性能 | `performance` | 9216 | 48 | 输入 2048 / 输出 6144，请求数与并发均为 128 |

性能命令对应 2026-10-29 已完成的 128 并发补采；早期 160 并发文本和图文测试的参数不同，详见 [全层测试记录](full/README.md)。

## 1. 服务端启动命令

在两机已安装 vLLM / vLLM-Ascend、挂载完整 BF16 权重的容器中分别执行。先启动 head，再在另一终端启动 worker；两机使用相同的 `MODE` 和 `HEAD_RPC_IP`，分别配置本机的 `LOCAL_IP`、`IFACE` 和 `RANK`。从精度切换到性能时，先停止两机原服务，再重新启动。

初始归档版本为 vLLM-Ascend `5666e6616ecc0155fb9ae79d861eb9f9781e6f31`、vLLM `ced6857afa0ea7b2e3f0846a62e1394e90f15607`；该记录不保证所有后续复测实例都使用同一源码版本。

```bash
set -euo pipefail
source /path/to/CANN_ENV_SCRIPT

MODEL=/path/to/MiniMax-M3.1-Flash-BF16
HEAD_RPC_IP="192.0.2.12"  # head 的 DP RPC 可达地址；两机保持一致
LOCAL_IP="192.0.2.10"     # 本机 HCCL 网卡地址；worker 替换为自身地址
IFACE="example_if"

RANK=0          # head=0；worker=1
MODE=accuracy   # 精度=accuracy；文本性能=performance

export GLOO_SOCKET_IFNAME="$IFACE"
export IP_SOCKET_IFNAME="$IFACE"
export HCCL_SOCKET_IFNAME="$IFACE"
export HCCL_IF_IP="$LOCAL_IP" VLLM_HOST_IP="$LOCAL_IP"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'

EXTRA=()
case "$RANK" in
  0) ;;
  1) EXTRA+=(--data-parallel-start-rank 2 --headless) ;;
  *) echo "RANK must be 0 or 1" >&2; exit 2 ;;
esac

case "$MODE" in
  accuracy)
    MAX_MODEL_LEN=131072
    MAX_NUM_SEQS=16
    ;;
  performance)
    MAX_MODEL_LEN=9216
    MAX_NUM_SEQS=48
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    # 两机分别配置可写目录；每轮使用新目录。
    EXTRA+=(--profiler-config \
      '{"profiler":"torch","delay_iterations":3072,"max_iterations":10,"torch_profiler_dir":"/path/to/profile-output","torch_profiler_with_stack":false,"ignore_frontend":true}')
    ;;
  *) echo "MODE must be accuracy or performance" >&2; exit 2 ;;
esac

vllm serve "$MODEL" \
  --host 0.0.0.0 --port 31070 \
  --served-model-name MiniMax-M3.1-Flash-BF16 \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 --data-parallel-size-local 2 \
  --data-parallel-address "$HEAD_RPC_IP" \
  --data-parallel-rpc-port 31071 \
  --enable-expert-parallel \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --dtype bfloat16 --trust-remote-code \
  --generation-config vllm \
  --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  "${EXTRA[@]}"
```

在 head 容器另一个终端确认服务就绪：

```bash
curl -fsS http://127.0.0.1:31070/health
curl -fsS http://127.0.0.1:31070/v1/models
```

参数依据：[归档启动脚本](full/commands/serve.sh)、[历史性能启动命令，第 129 行](full/commands/historical-commands.txt#L129)、[精度运行元数据](full/evidence/accuracy-run-metadata.json)。

## 2. 性能测试命令

两机按 `MODE=performance` 启动后，在 head 容器执行。使用 `vllm bench serve` 的随机文本数据，固定输入 2048、输出 6144，请求数 128、并发 128；开启中段 10 步 profiling。

```bash
set -euo pipefail

curl -fsS -X POST http://127.0.0.1:31070/start_profile

vllm bench serve \
  --backend vllm \
  --base-url http://127.0.0.1:31070 \
  --model MiniMax-M3.1-Flash-BF16 \
  --tokenizer /path/to/MiniMax-M3.1-Flash-BF16 \
  --dataset-name random \
  --random-input-len 2048 \
  --random-output-len 6144 \
  --random-range-ratio 0 \
  --ignore-eos --temperature 0 --top-p 1 \
  --num-prompts 128 --max-concurrency 128

curl -fsS -X POST http://127.0.0.1:31070/stop_profile
```

来源：[全层测试记录：Profiling 与性能补充](full/README.md#profiling-与性能补充)。

## 3. 精度测试命令

两机按 `MODE=accuracy` 启动后，在已安装 AISBench、准备好 AIME2026 数据集的 head 容器执行。使用 `vllm_api_stream_chat`、`aime2026_gen_0_shot_chat_prompt`，batch size 128、temperature 0、seed 1234、最大输出 122880，三轮使用同一题集。

当前归档的 [`configure_accuracy.py`](full/commands/configure_accuracy.py) 实际处理 TextVQA 图片路径，与 AIME 配置用途不符。下面直接在已安装的模型模板末尾追加配置覆盖；这是按归档参数整理的替代入口，未在 NPU 上重跑。

```bash
set -euo pipefail

# 指向 ais_bench --models vllm_api_stream_chat 实际加载的模型配置。
MODEL_CFG=/path/to/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py
test -f "$MODEL_CFG"

# 首次执行时保留原模板，随后追加配置覆盖。
if [[ ! -e "${MODEL_CFG}.minimax-m31.bak" ]]; then
  cp "$MODEL_CFG" "${MODEL_CFG}.minimax-m31.bak"
fi
cat >> "$MODEL_CFG" <<'PY'

models[0].update(
    path="MiniMax-M3.1-Flash-BF16",
    host_ip="127.0.0.1",
    host_port=31070,
    batch_size=128,
    max_out_len=122880,
    generation_kwargs=dict(temperature=0, seed=1234),
)
PY

# 从已配置数据集路径的评测工作目录执行；每轮保留 AISBench 新输出目录。
for round in 1 2 3; do
  ais_bench \
    --models vllm_api_stream_chat \
    --datasets aime2026_gen_0_shot_chat_prompt
done
```

来源：[全层测试记录：全层 AIME2026 三轮](full/README.md#全层-aime2026-三轮)、[精度运行元数据](full/evidence/accuracy-run-metadata.json)。
