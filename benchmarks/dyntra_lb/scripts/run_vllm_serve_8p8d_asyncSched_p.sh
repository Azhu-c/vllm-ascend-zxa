#!/bin/bash
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
if [[ -n "${VLLM_ROOT:-}" ]]; then export PYTHONPATH="${VLLM_ROOT}${PYTHONPATH:+:$PYTHONPATH}"; fi
if [[ -n "${ASCEND_ROOT:-}" ]]; then export PYTHONPATH="${ASCEND_ROOT}${PYTHONPATH:+:$PYTHONPATH}"; fi
# export PYTHONPATH=/usr/local/Ascend/cann-9.0.0/aarch64-linux/include:$PYTHONPATH
# export PYTHONPATH=/usr/local/Ascend/cann-9.0.0/tools/profiler/profiler_tool/analysis/msmodel:$PYTHONPATH

MODEL_PATH="${MODEL_PATH:-/data/Qwen3-30B-A3B}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3_30B}"
QUANTIZATION="${QUANTIZATION:-}"
QUANTIZATION_ARGS=()
[[ -z "$QUANTIZATION" ]] || QUANTIZATION_ARGS=(--quantization "$QUANTIZATION")

# Prefill 不继承仅适用于 kv_consumer 的路由和日志开关，不清理共享内存。
unset VLLM_ASCEND_BALANCEROUTE VLLM_ASCEND_KV_BLOCKS_ROUTING VLLM_ASCEND_KV_BLOCKS_LOG VLLM_ASCEND_KV_BLOCKS_STEP_LOG
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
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
export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1
export HCCL_INTRA_PCIE_ENABLE=1
export VLLM_ASCEND_ENABLE_NZ=1
export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
export VLLM_LOG_STATS_INTERVAL=100.0


vllm serve "$MODEL_PATH" \
  --host "$HCCL_IF_IP" \
  --port "${PREFILL_PORT:-13700}" \
  --tensor-parallel-size 8 \
  --data-parallel-size 1 \
  --data-parallel-start-rank 8\
  --max-num-seqs 64\
  --block-size 128 \
  --seed 1024 \
  --served-model-name "$SERVED_MODEL_NAME" \
  --max-model-len 36848  \
  --max-num-batched-tokens 36848  \
  --trust-remote-code \
  "${QUANTIZATION_ARGS[@]}" \
  --compilation-config '{"cudagraph_mode":"PIECEWISE","max_cudagraph_capture_size":1024,"cudagraph_capture_sizes":[1,32,64,128,256,512,1024]}' \
  --no-enable-prefix-caching \
  --gpu-memory-utilization 0.9  \
  --additional-config '{"enable_cpu_binding":true}' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV1",
  "kv_role": "kv_producer",
  "kv_port": "30000",
  "engine_id": "0",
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
