#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OBSERVER_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
source "$SCRIPT_DIR/lib/wandb_exporter.sh"
MEGATRON_ROOT=${MEGATRON_ROOT:-"$(cd -- "$OBSERVER_ROOT/../Megatron-LM" 2>/dev/null && pwd || true)"}
PYTHON_BIN=${PYTHON_BIN:-python3}

[[ -n "$MEGATRON_ROOT" && -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || {
    echo "ERROR: set MEGATRON_ROOT to a Megatron-LM checkout containing pretrain_gpt.py" >&2
    exit 2
}
command -v cargo >/dev/null 2>&1 || { echo "ERROR: cargo is not in PATH" >&2; exit 2; }
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: $PYTHON_BIN is not in PATH" >&2; exit 2; }

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6000}
TP=${TP:-1}
PP=${PP:-1}

# TP=PP=1 leaves four data-parallel replicas in the same analyzer cohort.
if [[ "$TP" != 1 || "$PP" != 1 || "$GPUS_PER_NODE" != 4 ]]; then
    echo "ERROR: this validation script requires GPUS_PER_NODE=4, TP=1 and PP=1" >&2
    exit 2
fi

RUN_ID=${SLURM_JOB_ID:-${JOB_ID:-"local-$(date +%Y%m%d-%H%M%S)-$$"}}
export JOB_ID=$RUN_ID
export MCORE_STRAGGLER_AGENT_SOCKET=${MCORE_STRAGGLER_AGENT_SOCKET:-"/tmp/straggler-$RUN_ID.sock"}
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-tp1-pp1-ep1-cp1-dp4-a100-v1}
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=${MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS:-1}
export MCORE_STRAGGLER_QUEUE_CAPACITY=${MCORE_STRAGGLER_QUEUE_CAPACITY:-32}
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=${MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS:-30}
export PYTHONPATH="$OBSERVER_ROOT/python/src:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ANALYZER_ADDR=${ANALYZER_ADDR:-127.0.0.1:39091}
ANALYZER_BIND=${ANALYZER_BIND:-$ANALYZER_ADDR}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_ID"}
SUPPRESSED_ANOMALY_LOG=${STRAGGLER_SUPPRESSED_ANOMALY_LOG:-"$LOG_DIR/suppressed-hook-anomalies.jsonl"}
mkdir -p "$LOG_DIR"

if [[ ${SKIP_BUILD:-0} != 1 ]]; then
    echo "[straggler] building Rust workspace (release)"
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
    --suppressed-anomaly-log "$SUPPRESSED_ANOMALY_LOG" \
    --suppressed-anomaly-max-bytes "${STRAGGLER_SUPPRESSED_ANOMALY_MAX_BYTES:-67108864}" \
    --suppressed-anomaly-retained-files "${STRAGGLER_SUPPRESSED_ANOMALY_RETAINED_FILES:-5}" \
    --suppressed-anomaly-max-candidates-per-iteration "${STRAGGLER_SUPPRESSED_ANOMALY_MAX_CANDIDATES_PER_ITERATION:-64}" \
    "${ANALYZER_DEBUG_ARGS[@]}" \
    >"$LOG_DIR/analyzer.log" 2>&1 &
ANALYZER_PID=$!
straggler_start_wandb_exporter \
    "$OBSERVER_ROOT" "$LOG_DIR/analyzer.log" "$RUN_ID" "$ANALYZER_PID" "$LOG_DIR" "$SUPPRESSED_ANOMALY_LOG"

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
LAUNCHER_MODULE=${MCORE_STRAGGLER_LAUNCHER_MODULE:-megatron_straggler_patch.launcher}

echo "[straggler] launching 4-GPU Megatron job $RUN_ID"
echo "[straggler] alerts will be written to $LOG_DIR/analyzer.log"
echo "[straggler] suppressed hook anomalies will be written to $SUPPRESSED_ANOMALY_LOG"
cd "$MEGATRON_ROOT"
"$PYTHON_BIN" -m torch.distributed.run \
    --nproc_per_node "$GPUS_PER_NODE" \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    --module "$LAUNCHER_MODULE" \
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
