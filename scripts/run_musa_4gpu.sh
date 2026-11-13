#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OBSERVER_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
source "$SCRIPT_DIR/lib/wandb_exporter.sh"
X1W_ROOT=${X1W_ROOT:-/mnt/zccl-bucket/000987/yangrudan/x10000}
MEGATRON_ROOT=${MEGATRON_ROOT:-"$X1W_ROOT/megatron_async_save/Megatron-LM"}
MUSA_PATCH_ROOT=${MUSA_PATCH_ROOT:-"$X1W_ROOT/megatron_async_save/megatron-lm-musa-patch"}
PYTHON_BIN=${PYTHON_BIN:-python3}

[[ -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || {
    echo "ERROR: MEGATRON_ROOT does not contain pretrain_gpt.py: $MEGATRON_ROOT" >&2
    exit 2
}
[[ -f "$MUSA_PATCH_ROOT/musa_patch/__init__.py" ]] || {
    echo "ERROR: MUSA_PATCH_ROOT does not contain musa_patch: $MUSA_PATCH_ROOT" >&2
    exit 2
}
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: $PYTHON_BIN is not in PATH" >&2; exit 2; }

export MCCL_PROTOS=${MCCL_PROTOS:-2}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MCCL_ALGOS=${MCCL_ALGOS:-1}
export MCCL_BUFFSIZE=${MCCL_BUFFSIZE:-20971520}
export MUSA_BLOCK_SCHEDULE_MODE=${MUSA_BLOCK_SCHEDULE_MODE:-1}
export MCCL_IB_GID_INDEX=${MCCL_IB_GID_INDEX:-3}
export MCCL_NET_SHARED_BUFFERS=${MCCL_NET_SHARED_BUFFERS:-0}
export MCCL_IB_TC=${MCCL_IB_TC:-136}
export MCCL_IB_QPS_PER_CONNECTION=${MCCL_IB_QPS_PER_CONNECTION:-16}
export MCCL_CROSS_NIC=${MCCL_CROSS_NIC:-0}
export MCCL_IB_TIMEOUT=${MCCL_IB_TIMEOUT:-20}
export MCCL_IB_RETRY_CNT=${MCCL_IB_RETRY_CNT:-7}
export MCCL_CHECK_POINTERS=${MCCL_CHECK_POINTERS:-0}
export LOGLEVEL=${LOGLEVEL:-INFO}
export MEGATRON_LOGGING_LEVEL=${MEGATRON_LOGGING_LEVEL:-20}
export MUSA_PRINT_ENV=${MUSA_PRINT_ENV:-1}
export MUSA_EXECUTION_TIMEOUT=${MUSA_EXECUTION_TIMEOUT:-3000000}
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0,1,2,3}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export ACCELERATOR_BACKEND=musa
export MEGATRON_STRAGGLER_GPU_TELEMETRY=${MEGATRON_STRAGGLER_GPU_TELEMETRY:-0}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6000}
TP=${TP:-1}
PP=${PP:-1}

if [[ "$TP" != 1 || "$PP" != 1 || "$GPUS_PER_NODE" != 4 ]]; then
    echo "ERROR: this validation script requires GPUS_PER_NODE=4, TP=1 and PP=1" >&2
    exit 2
fi

RUN_ID=${SLURM_JOB_ID:-${JOB_ID:-"musa-$(date +%Y%m%d-%H%M%S)-$$"}}
export JOB_ID=$RUN_ID
export MCORE_STRAGGLER_AGENT_SOCKET=${MCORE_STRAGGLER_AGENT_SOCKET:-"/tmp/straggler-$RUN_ID.sock"}
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-tp1-pp1-ep1-cp1-dp4-musa-v1}
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=${MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS:-1}
export MCORE_STRAGGLER_QUEUE_CAPACITY=${MCORE_STRAGGLER_QUEUE_CAPACITY:-32}
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=${MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS:-30}
export PYTHONPATH="$OBSERVER_ROOT/python/src:$MUSA_PATCH_ROOT:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ANALYZER_ADDR=${ANALYZER_ADDR:-127.0.0.1:39091}
ANALYZER_BIND=${ANALYZER_BIND:-$ANALYZER_ADDR}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_ID"}
mkdir -p "$LOG_DIR"

if [[ ${SKIP_BUILD:-0} != 1 ]]; then
    command -v cargo >/dev/null 2>&1 || { echo "ERROR: cargo is not in PATH" >&2; exit 2; }
    echo "[straggler] building Rust workspace (release)"
    # The X1W image may carry a malformed /root/.cargo/config.toml. Use an
    # isolated Cargo home by default while keeping an explicit override.
    CARGO_HOME_FOR_BUILD=${CARGO_HOME_FOR_BUILD:-${CARGO_HOME:-/tmp/straggler-cargo-home}}
    CARGO_HOME="$CARGO_HOME_FOR_BUILD" \
        cargo build --release --workspace --manifest-path "$OBSERVER_ROOT/rust/Cargo.toml"
fi

ANALYZER_BIN="$OBSERVER_ROOT/rust/target/release/straggler-analyzer"
AGENT_BIN="$OBSERVER_ROOT/rust/target/release/straggler-node-agent"
[[ -x "$ANALYZER_BIN" && -x "$AGENT_BIN" ]] || {
    echo "ERROR: release binaries are missing; rerun without SKIP_BUILD=1" >&2
    exit 2
}

ANALYZER_PID=
AGENT_PID=
cleanup() {
    local status=$?
    trap - EXIT INT TERM
    [[ -n "$AGENT_PID" ]] && kill "$AGENT_PID" 2>/dev/null || true
    [[ -n "$ANALYZER_PID" ]] && kill "$ANALYZER_PID" 2>/dev/null || true
    [[ -n "$AGENT_PID" ]] && wait "$AGENT_PID" 2>/dev/null || true
    [[ -n "$ANALYZER_PID" ]] && wait "$ANALYZER_PID" 2>/dev/null || true
    straggler_stop_wandb_exporter
    echo "[straggler] logs: $LOG_DIR"
    exit "$status"
}
trap cleanup EXIT INT TERM

source "$SCRIPT_DIR/lib/analyzer_debug_args.sh"
straggler_configure_analyzer_debug_args

echo "[straggler] starting analyzer at $ANALYZER_BIND"
"$ANALYZER_BIN" \
    --bind "$ANALYZER_BIND" \
    --expected-per-cohort 4 \
    --min-samples 4 \
    --window-timeout-ms 5000 \
    --ratio-threshold "${RATIO_THRESHOLD:-1.30}" \
    --robust-z-threshold "${ROBUST_Z_THRESHOLD:-5.0}" \
    --history-windows "${HISTORY_WINDOWS:-5}" \
    --required-bad-windows "${REQUIRED_BAD_WINDOWS:-3}" \
    "${ANALYZER_DEBUG_ARGS[@]}" \
    >"$LOG_DIR/analyzer.log" 2>&1 &
ANALYZER_PID=$!
straggler_start_wandb_exporter \
    "$OBSERVER_ROOT" "$LOG_DIR/analyzer.log" "$RUN_ID" "$ANALYZER_PID" "$LOG_DIR"

echo "[straggler] starting node agent at $MCORE_STRAGGLER_AGENT_SOCKET"
"$AGENT_BIN" \
    --socket-path "$MCORE_STRAGGLER_AGENT_SOCKET" \
    --analyzer-addr "$ANALYZER_ADDR" \
    --batch-size 64 \
    --flush-ms 250 \
    >"$LOG_DIR/node-agent.log" 2>&1 &
AGENT_PID=$!

for _ in {1..100}; do
    [[ -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]] && break
    kill -0 "$AGENT_PID" 2>/dev/null || {
        echo "ERROR: node agent exited; see $LOG_DIR/node-agent.log" >&2
        exit 1
    }
    sleep 0.1
done
[[ -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]] || { echo "ERROR: node agent socket was not created" >&2; exit 1; }
kill -0 "$ANALYZER_PID" 2>/dev/null || { echo "ERROR: analyzer exited; see $LOG_DIR/analyzer.log" >&2; exit 1; }

NUM_LAYERS=${NUM_LAYERS:-12}
HIDDEN_SIZE=${HIDDEN_SIZE:-1024}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-16}
SEQ_LEN=${SEQ_LEN:-1024}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-2}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
TRAIN_ITERS=${TRAIN_ITERS:-100}

echo "[straggler] launching 4-GPU MUSA Megatron job $RUN_ID"
echo "[straggler] alerts will be written to $LOG_DIR/analyzer.log"
cd "$MEGATRON_ROOT"
"$PYTHON_BIN" -m torch.distributed.run \
    --nproc_per_node "$GPUS_PER_NODE" \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    --module megatron_straggler_patch.x1w_native_launcher \
    "$MEGATRON_ROOT/pretrain_gpt.py" \
    --tensor-model-parallel-size "$TP" \
    --pipeline-model-parallel-size "$PP" \
    --num-layers "$NUM_LAYERS" \
    --hidden-size "$HIDDEN_SIZE" \
    --num-attention-heads "$NUM_ATTN_HEADS" \
    --seq-length "$SEQ_LEN" \
    --max-position-embeddings "$SEQ_LEN" \
    --micro-batch-size "$MICRO_BATCH_SIZE" \
    --global-batch-size "$GLOBAL_BATCH_SIZE" \
    --train-iters "$TRAIN_ITERS" \
    --lr-decay-iters "$((TRAIN_ITERS * 4 / 5))" \
    --lr 0.00015 \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --log-interval 1 \
    --eval-interval 500 \
    --eval-iters 10 \
    --vocab-size 32000 \
    --fp16 \
    --transformer-impl local \
    --no-persist-layer-norm \
    --no-gradient-accumulation-fusion \
    --no-masked-softmax-fusion \
    --tokenizer-type NullTokenizer \
    --log-straggler \
    --straggler-minmax-count 2 \
    --mock-data \
    "$@" \
    2>&1 | tee "$LOG_DIR/training.log"
