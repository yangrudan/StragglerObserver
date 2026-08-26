#!/usr/bin/env bash
set -Eeuo pipefail

OBSERVER_ROOT=${OBSERVER_ROOT:-/home/yang/data2/a100-megatron/straggler-observer}
MEGATRON_ROOT=${MEGATRON_ROOT:-/home/yang/ddp/megatron_test_260806/Megatron-LM}
PYTHON_BIN=${PYTHON_BIN:-python3}
RUN_ID=${RUN_ID:-manual-a100-0826}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_ID"}

[[ -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || {
    echo "ERROR: pretrain_gpt.py not found under MEGATRON_ROOT=$MEGATRON_ROOT" >&2
    exit 2
}
[[ -d "$OBSERVER_ROOT/python/src/megatron_straggler_patch" ]] || {
    echo "ERROR: observer Python package not found under OBSERVER_ROOT=$OBSERVER_ROOT" >&2
    exit 2
}
command -v "$PYTHON_BIN" >/dev/null 2>&1 || {
    echo "ERROR: $PYTHON_BIN is not in PATH" >&2
    exit 2
}

mkdir -p "$LOG_DIR"

export RUN_ID="manual-a100-0826"
export JOB_ID="$RUN_ID"
export MCORE_STRAGGLER_SOCKET=${MCORE_STRAGGLER_SOCKET:-"/tmp/straggler-${RUN_ID}.sock"}
# The patch prefers MCORE_STRAGGLER_AGENT_SOCKET over the legacy socket name.
export MCORE_STRAGGLER_AGENT_SOCKET="$MCORE_STRAGGLER_SOCKET"
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-"tp1-pp1-ep1-cp1-dp4-a100-manual-v1"}
export PYTHONPATH="$OBSERVER_ROOT/python/src:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

[[ -S "$MCORE_STRAGGLER_SOCKET" ]] || {
    echo "ERROR: node-agent socket does not exist: $MCORE_STRAGGLER_SOCKET" >&2
    echo "Start straggler-node-agent before running this script." >&2
    exit 2
}

GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6000}

TP=1
PP=1

NUM_LAYERS=${NUM_LAYERS:-12}
HIDDEN_SIZE=${HIDDEN_SIZE:-1024}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-16}
SEQ_LEN=${SEQ_LEN:-1024}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-2}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
TRAIN_ITERS=${TRAIN_ITERS:-100}

DISTRIBUTED_ARGS=(
    --nproc_per_node "$GPUS_PER_NODE"
    --nnodes 1
    --node_rank 0
    --master_addr "$MASTER_ADDR"
    --master_port "$MASTER_PORT"
)

GPT_ARGS=(
    --tensor-model-parallel-size "$TP"
    --pipeline-model-parallel-size "$PP"
    --num-layers "$NUM_LAYERS"
    --hidden-size "$HIDDEN_SIZE"
    --num-attention-heads "$NUM_ATTN_HEADS"
    --seq-length "$SEQ_LEN"
    --max-position-embeddings "$SEQ_LEN"
    --micro-batch-size "$MICRO_BATCH_SIZE"
    --global-batch-size "$GLOBAL_BATCH_SIZE"
    --train-iters "$TRAIN_ITERS"
    --lr-decay-iters "$((TRAIN_ITERS * 4 / 5))"
    --lr 0.00015
    --min-lr 1.0e-5
    --lr-decay-style cosine
    --log-interval 1
    --eval-interval 500
    --eval-iters 10
    --vocab-size 32000
    --fp16
    --transformer-impl local
    --no-persist-layer-norm
    --no-gradient-accumulation-fusion
    --no-masked-softmax-fusion
    --tokenizer-type NullTokenizer
    --log-straggler
    --straggler-minmax-count 2
    --mock-data
)

echo "[manual] run_id=$RUN_ID"
echo "[manual] observer_root=$OBSERVER_ROOT"
echo "[manual] megatron_root=$MEGATRON_ROOT"
echo "[manual] agent_socket=$MCORE_STRAGGLER_SOCKET"
echo "[manual] training_log=$LOG_DIR/training.log"

cd "$MEGATRON_ROOT"
"$PYTHON_BIN" -m torch.distributed.run \
    "${DISTRIBUTED_ARGS[@]}" \
    --module megatron_straggler_patch.launcher \
    "$MEGATRON_ROOT/pretrain_gpt.py" \
    "${GPT_ARGS[@]}" \
    2>&1 | tee "$LOG_DIR/training.log"
