#!/usr/bin/env bash
set -euo pipefail

LOG_DIR=/home/scd/dspark
LOG_FILE="$LOG_DIR/dspark_serve.log"
RUNTIME_DIR=/vllm-workspace/vllm-ascend
MODEL_DIR=/data/tjl/quant/DeepSeek-V4-Flash-DSpark-W8A8

mkdir -p "$LOG_DIR"
rm -f "$LOG_FILE"

pkill -f "vllm serve $MODEL_DIR" || true

cd "$RUNTIME_DIR"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_PLUGINS=ascend
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:${LD_PRELOAD:-}
export PYTHONPATH=/vllm-workspace/vllm-ascend:/vllm-workspace/vllm:${PYTHONPATH:-}

vllm serve "$MODEL_DIR" \
  --host 0.0.0.0 \
  --port 8911 \
  --served-model-name dspark-test \
  --max-model-len 4096 \
  --max-num-batched-tokens 1024 \
  --max-num-seqs 1 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v4 \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v4 \
  --safetensors-load-strategy prefetch \
  --model-loader-extra-config '{"enable_multithread_load":"true","num_threads":64}' \
  --block-size 128 \
  --speculative-config '{"num_speculative_tokens":1,"method":"dspark","disable_padded_drafter_batch":false}' \
  --enforce-eager \
  --compilation-config '{"cudagraph_mode":"NONE"}' \
  --no-enable-prefix-caching \
  --additional-config '{"enable_cpu_binding": true, "enable_dsa_cp": true, "multistream_overlap_shared_expert": false, "enable_flashcomm1": true, "enable_dspark": true}' \
  2>&1 | tee "$LOG_FILE"
