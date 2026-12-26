#!/bin/bash
TIMESTAMP=$(TZ='Asia/Shanghai' date +"%Y%m%d_%H%M")
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
if [[ -n "${VLLM_ROOT:-}" ]]; then export PYTHONPATH="${VLLM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"; fi
if [[ -n "${ASCEND_ROOT:-}" ]]; then export PYTHONPATH="${ASCEND_ROOT}${PYTHONPATH:+:$PYTHONPATH}"; fi

MODEL_PATH="${MODEL_PATH:-/data/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3_30B}"
QUANTIZATION="${QUANTIZATION:-}"
QUANTIZATION_ARGS=()
[[ -z "$QUANTIZATION" ]] || QUANTIZATION_ARGS=(--quantization "$QUANTIZATION")

export VLLM_TORCH_PROFILER_DIR="./profiling/${TIMESTAMP}"
# export VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY=1
# export VLLM_TORCH_PROFILER_WITH_STACK=1

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_ASCEND_ENABLE_ACLGRAPH=1
export HCCL_IF_IP="${HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME=lo
export TP_SOCKET_IFNAME=lo
export HCCL_SOCKET_IFNAME=lo
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export VLLM_USE_V1=1
export HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_LOG_STATS_INTERVAL=5.0
export TASK_QUEUE_ENABLE=1
export MC_LOG_LEVEL=ERROR
export GLOG_minloglevel=1
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export VLLM_ASCEND_FUSION_OP_TRANSPOSE_KV_CACHE_BY_BLOCK=0

# Decoder 端开关，0 关、1 开。可直接修改下列默认值或通过环境变量覆盖。
export VLLM_ASCEND_BALANCEROUTE="${VLLM_ASCEND_BALANCEROUTE:-0}"          # BalanceRoute BR-0
export VLLM_ASCEND_KV_BLOCKS_ROUTING="${VLLM_ASCEND_KV_BLOCKS_ROUTING:-0}"  # 按 KV 块负载分发
export VLLM_ASCEND_KV_BLOCKS_LOG="${VLLM_ASCEND_KV_BLOCKS_LOG:-0}"          # 每次请求分发的 KV 快照
export VLLM_ASCEND_KV_BLOCKS_STEP_LOG="${VLLM_ASCEND_KV_BLOCKS_STEP_LOG:-0}" # 每个 step 的 KV 变化
export VLLM_ASCEND_DEVICE_UTIL_LOG="${VLLM_ASCEND_DEVICE_UTIL_LOG:-1}"     # step 记录中附带设备利用率

for key in VLLM_ASCEND_BALANCEROUTE VLLM_ASCEND_KV_BLOCKS_ROUTING VLLM_ASCEND_KV_BLOCKS_LOG VLLM_ASCEND_KV_BLOCKS_STEP_LOG VLLM_ASCEND_DEVICE_UTIL_LOG; do
    case "${!key}" in 0|1) ;; *) echo "$key 只能是 0 或 1" >&2; exit 2 ;; esac
done
if [[ $VLLM_ASCEND_BALANCEROUTE == 1 && ( $VLLM_ASCEND_KV_BLOCKS_ROUTING == 1 || $VLLM_ASCEND_KV_BLOCKS_LOG == 1 ) ]]; then
    echo "BalanceRoute 开启时，请将 VLLM_ASCEND_KV_BLOCKS_ROUTING 和 VLLM_ASCEND_KV_BLOCKS_LOG 都设为 0" >&2
    exit 2
fi
API_ARGS=()
if [[ $VLLM_ASCEND_BALANCEROUTE == 1 || $VLLM_ASCEND_KV_BLOCKS_ROUTING == 1 || $VLLM_ASCEND_KV_BLOCKS_LOG == 1 ]]; then
    API_ARGS=(--api-server-count 1)
fi
RECOMPUTE_SCHEDULER_ENABLE="${RECOMPUTE_SCHEDULER_ENABLE:-false}"
case "$RECOMPUTE_SCHEDULER_ENABLE" in true|false) ;; *) echo "RECOMPUTE_SCHEDULER_ENABLE 需要 true 或 false" >&2; exit 2 ;; esac

vllm serve "$MODEL_PATH" \
  --host "$HCCL_IF_IP" \
  "${API_ARGS[@]}" \
  --port "${DECODER_PORT:-13701}" \
  --tensor-parallel-size 1 \
  --data-parallel-size 8 \
  --data-parallel-size-local 8 \
  --data-parallel-address "$HCCL_IF_IP" \
  --data-parallel-rpc-port 12777 \
  --max-num-seqs 64\
  --block-size 128 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name "$SERVED_MODEL_NAME" \
  --max-model-len 36848  \
  --max-num-batched-tokens 36848  \
  --trust-remote-code \
  "${QUANTIZATION_ARGS[@]}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":256,"cudagraph_capture_sizes":[1,2,4,8,12,16,20,24,28,32,64,128,256]}' \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.9  \
  --additional-config \
  '{"enable_cpu_binding":true,
  "scheduler_config": {
    "recompute_scheduler_enable": '"$RECOMPUTE_SCHEDULER_ENABLE"',
    "dyntra_lb_config": {
      "enabled": true,
      "enable_diagnostics": true,
      "mode": "static",
      "start_step": 0,
      "end_step": -1,
      "bubble_threshold": 1,
      "balance_interval": 1,
      "max_pause_steps": 4,
      "min_run_steps": 4,
      "max_pauses_per_rank": 1,
      "min_throughput_gain": 0.02,
      "step_latency_fixed_us": 20000.0,
      "step_latency_per_block_us": 19.2,
      "step_latency_per_seq_us": 0.0,
      "pause_resume_cost_us": 0.0,
      "gain_horizon_steps": 4,
      "min_balance_gain": null,
      "max_balance_throughput_loss": 0.0
    }
  }
  }' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV1",
  "kv_role": "kv_consumer",
  "kv_port": "30100",
  "engine_id": "1",
  "kv_connector_extra_config": {
            "prefill": {
                    "dp_size": 1,
                    "tp_size": 8
             },
             "decode": {
                    "dp_size": 8,
                    "tp_size": 1
             }
      }
  }'
