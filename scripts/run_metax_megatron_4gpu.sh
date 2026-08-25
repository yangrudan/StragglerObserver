#!/usr/bin/env bash
set -Eeuo pipefail

W64_ROOT=${W64_ROOT:-/mnt/zccl-bucket/000987/yangrudan/w64}
OBSERVER_ROOT=${OBSERVER_ROOT:-"$W64_ROOT/straggler-observer"}
MEGATRON_ROOT=${MEGATRON_ROOT:-"$W64_ROOT/Megatron-LM-core_v0.14.0"}
MACA_PATH=${MACA_PATH:-/opt/maca-3.5.3}

[[ -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || {
    echo "ERROR: Megatron entrypoint not found: $MEGATRON_ROOT/pretrain_gpt.py" >&2
    exit 2
}
[[ -x "$OBSERVER_ROOT/rust/target/release/straggler-analyzer" ]] || {
    echo "ERROR: observer release binaries are missing under $OBSERVER_ROOT/rust/target/release" >&2
    exit 2
}

export MACA_PATH
export PATH="$MACA_PATH/bin:$OBSERVER_ROOT/toolchains/cargo/bin:$PATH"
export LD_LIBRARY_PATH="$MACA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MCORE_STRAGGLER_LAUNCHER_MODULE=megatron_straggler_patch.metax_launcher
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=tp1-pp1-ep1-cp1-dp4-metax-v1

RUN_TAG=${RUN_TAG:-"manual4-$(date +%Y%m%d-%H%M%S)-$$"}
export JOB_ID="$RUN_TAG"
export MCORE_STRAGGLER_AGENT_SOCKET=${METAX_STRAGGLER_AGENT_SOCKET:-"$W64_ROOT/$RUN_TAG.sock"}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_TAG"}

cleanup() {
    rm -f -- "$MCORE_STRAGGLER_AGENT_SOCKET"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[metax-megatron] run tag: $RUN_TAG"
echo "[metax-megatron] logs: $LOG_DIR"

MEGATRON_ROOT="$MEGATRON_ROOT" \
SKIP_BUILD=1 \
CXX=/usr/bin/g++ \
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} \
MASTER_PORT=${MASTER_PORT:-6213} \
ANALYZER_ADDR=${ANALYZER_ADDR:-127.0.0.1:39101} \
ANALYZER_BIND=${ANALYZER_BIND:-127.0.0.1:39101} \
TRAIN_ITERS=${TRAIN_ITERS:-2} \
NUM_LAYERS=${NUM_LAYERS:-2} \
HIDDEN_SIZE=${HIDDEN_SIZE:-256} \
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-4} \
SEQ_LEN=${SEQ_LEN:-128} \
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1} \
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-4} \
LOG_DIR="$LOG_DIR" \
bash "$OBSERVER_ROOT/scripts/run_a100_4gpu.sh" "$@"

echo "[metax-megatron] completed successfully"
echo "[metax-megatron] analyzer summary: $LOG_DIR/analyzer.log"
