# MiniMax-M3.1-Flash：双机启动与测试命令

双机 A5，每机 8 卡，BF16，TP4 / DP4 / EP。示例 head 为 `192.0.2.10`，worker 为 `192.0.2.11`；替换 IP、网卡、CANN 环境脚本和权重路径。启动参数来自[开箱记录](full/README.md)，本页未重新执行 NPU 测试。

## 1. 服务端双机启动

在两机容器内分别执行，先 head、后 worker。

### Head

```bash
source /path/to/CANN_ENV_SCRIPT
export GLOO_SOCKET_IFNAME=example_if IP_SOCKET_IFNAME=example_if HCCL_SOCKET_IFNAME=example_if
export HCCL_IF_IP=192.0.2.10 VLLM_HOST_IP=192.0.2.10
export HCCL_OP_EXPANSION_MODE=CCU_SCHED VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'

vllm serve /path/to/MiniMax-M3.1-Flash-BF16 \
  --host 0.0.0.0 --port 31070 \
  --served-model-name MiniMax-M3.1-Flash-BF16 \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 --data-parallel-size-local 2 \
  --data-parallel-address 192.0.2.10 --data-parallel-rpc-port 31071 \
  --enable-expert-parallel \
  --max-model-len 131072 --max-num-seqs 16 \
  --dtype bfloat16 --trust-remote-code \
  --generation-config vllm --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

### Worker

```bash
source /path/to/CANN_ENV_SCRIPT
export GLOO_SOCKET_IFNAME=example_if IP_SOCKET_IFNAME=example_if HCCL_SOCKET_IFNAME=example_if
export HCCL_IF_IP=192.0.2.11 VLLM_HOST_IP=192.0.2.11
export HCCL_OP_EXPANSION_MODE=CCU_SCHED VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'

vllm serve /path/to/MiniMax-M3.1-Flash-BF16 \
  --host 0.0.0.0 --port 31070 \
  --served-model-name MiniMax-M3.1-Flash-BF16 \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 --data-parallel-size-local 2 \
  --data-parallel-address 192.0.2.10 --data-parallel-rpc-port 31071 \
  --data-parallel-start-rank 2 --headless \
  --enable-expert-parallel \
  --max-model-len 131072 --max-num-seqs 16 \
  --dtype bfloat16 --trust-remote-code \
  --generation-config vllm --gpu-memory-utilization 0.85 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --distributed-executor-backend mp \
  --reasoning-parser minimax_m3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

## 2. AISBench 拉取、改配置、跑精度

### 拉取与安装

在测试客户端执行，Python 使用 3.10 / 3.11 / 3.12。[官方安装说明](https://github.com/AISBench/benchmark#readme)。

```bash
git clone https://github.com/AISBench/benchmark.git
cd benchmark
python3 -m pip install -e . --use-pep517
python3 -m pip install -r requirements/api.txt -r requirements/extra.txt
```

### 修改模型配置

在 `benchmark` 根目录编辑 `ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py`，在 `models` 的 `dict(...)` 中将对应字段改为：

```python
path="MiniMax-M3.1-Flash-BF16",
model="MiniMax-M3.1-Flash-BF16",
host_ip="192.0.2.10",
host_port=31070,
batch_size=128,
max_out_len=122880,
generation_kwargs=dict(
    temperature=0,
    seed=1234,
    ignore_eos=False,
),
```

配置模板：[vllm_api_stream_chat.py](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/models/vllm_api/vllm_api_stream_chat.py)。

### 准备数据集并执行

将 AIME2026 的 `aime2026.jsonl` 放到下面位置，每行包含 `problem`、`answer`。数据来源与格式见 [AISBench AIME2026 说明](https://github.com/AISBench/benchmark/blob/master/ais_bench/benchmark/configs/datasets/aime2026/README.md)。

```bash
# 在 benchmark 根目录执行
mkdir -p ais_bench/datasets/aime2026
cp /path/to/aime2026.jsonl ais_bench/datasets/aime2026/aime2026.jsonl

ais_bench --models vllm_api_stream_chat --datasets aime2026_gen_0_shot_chat_prompt
```

开箱精度测试为三轮，最后一条命令独立执行三次。

## 3. vllm bench serve 性能测试

测性能前，停止两机服务，将上面两条启动命令中的参数改为下面数值，再启动两机：

```text
--max-model-len 9216 --max-num-seqs 48
```

两机启动前增加：

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

在已安装 vLLM、能读取 tokenizer 路径的客户端执行。输入 2048、输出 6144，请求数与并发均为 128。

```bash
vllm bench serve \
  --backend vllm \
  --base-url http://192.0.2.10:31070 \
  --model MiniMax-M3.1-Flash-BF16 \
  --tokenizer /path/to/MiniMax-M3.1-Flash-BF16 \
  --dataset-name random \
  --random-input-len 2048 --random-output-len 6144 \
  --random-range-ratio 0 \
  --ignore-eos --temperature 0 --top-p 1 \
  --num-prompts 128 --max-concurrency 128
```
