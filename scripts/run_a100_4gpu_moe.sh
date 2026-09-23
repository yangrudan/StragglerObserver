#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
OBSERVER_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
MEGATRON_ROOT=${MEGATRON_ROOT:-"$(cd -- "$OBSERVER_ROOT/../Megatron-LM" 2>/dev/null && pwd || true)"}
PYTHON_BIN=${PYTHON_BIN:-python3}

[[ -n "$MEGATRON_ROOT" && -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || {
    echo "ERROR: set MEGATRON_ROOT to a Megatron-LM checkout containing pretrain_gpt.py" >&2
    exit 2
}
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: $PYTHON_BIN is not in PATH" >&2; exit 2; }

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-6004}
TP=1
PP=1
EP=1
DP_SIZE=$((GPUS_PER_NODE / TP / PP))

# EP1 deliberately keeps token dispatch local and leaves four comparable DP replicas.
if [[ "$GPUS_PER_NODE" != 4 ]]; then
    echo "ERROR: this validation script requires GPUS_PER_NODE=4" >&2
    exit 2
fi

NUM_EXPERTS=${NUM_EXPERTS:-4}
MOE_ROUTER_TOPK=${MOE_ROUTER_TOPK:-2}
MOE_FFN_HIDDEN_SIZE=${MOE_FFN_HIDDEN_SIZE:-2048}
if (( NUM_EXPERTS < 1 || NUM_EXPERTS % EP != 0 )); then
    echo "ERROR: NUM_EXPERTS=$NUM_EXPERTS must be positive and divisible by EP=$EP" >&2
    exit 2
fi
if (( MOE_ROUTER_TOPK < 1 || MOE_ROUTER_TOPK > NUM_EXPERTS )); then
    echo "ERROR: MOE_ROUTER_TOPK=$MOE_ROUTER_TOPK must be between 1 and NUM_EXPERTS=$NUM_EXPERTS" >&2
    exit 2
fi

MOE_EXPERT_IMPL=${MOE_EXPERT_IMPL:-auto}
TRANSFORMER_IMPL=
EXPERT_IMPL_TAG=
MOE_IMPL_ARGS=()

select_local_experts() {
    TRANSFORMER_IMPL=local
    EXPERT_IMPL_TAG=sequential
    MOE_IMPL_ARGS=(--no-bias-gelu-fusion --no-bias-swiglu-fusion --no-bias-dropout-fusion) 
    export MCORE_STRAGGLER_EXTRA_HOOKS=${MCORE_STRAGGLER_EXTRA_HOOKS:-'[{"path":"megatron.core.transformer.moe.experts:SequentialMLP.forward","region":"local_expert_compute","work_units":"numel","require_execution_context":true}]'}
}

select_te_experts() {
    TRANSFORMER_IMPL=transformer_engine
    EXPERT_IMPL_TAG=tegrouped
    MOE_IMPL_ARGS=(--moe-grouped-gemm --no-bias-dropout-fusion)
}

case "$MOE_EXPERT_IMPL" in
    auto)
        if "$PYTHON_BIN" -c 'import transformer_engine.pytorch' >/dev/null 2>&1; then
            select_te_experts
        else
            echo "[straggler] WARNING: transformer_engine.pytorch is unavailable; falling back to local SequentialMLP" >&2
            select_local_experts
        fi
        ;;
    transformer_engine)
        "$PYTHON_BIN" -c 'import transformer_engine.pytorch' || {
            echo "ERROR: MOE_EXPERT_IMPL=transformer_engine requested, but transformer_engine.pytorch cannot be imported" >&2
            exit 2
        }
        select_te_experts
        ;;
    local)
        select_local_experts
        ;;
    *)
        echo "ERROR: MOE_EXPERT_IMPL must be auto, transformer_engine, or local" >&2
        exit 2
        ;;
esac

RUN_ID=${SLURM_JOB_ID:-${JOB_ID:-"local-moe-$(date +%Y%m%d-%H%M%S)-$$"}}
export JOB_ID=$RUN_ID
export MCORE_STRAGGLER_AGENT_SOCKET=${MCORE_STRAGGLER_AGENT_SOCKET:-"/tmp/straggler-$RUN_ID.sock"}
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-"tp1-pp1-ep1-cp1-dp4-moe${NUM_EXPERTS}-topk${MOE_ROUTER_TOPK}-${EXPERT_IMPL_TAG}-a100-v1"}
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=${MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS:-1}
export MCORE_STRAGGLER_QUEUE_CAPACITY=${MCORE_STRAGGLER_QUEUE_CAPACITY:-32}
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=${MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS:-30}
export PYTHONPATH="$OBSERVER_ROOT/python/src:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ANALYZER_ADDR=${ANALYZER_ADDR:-127.0.0.1:39091}
ANALYZER_BIND=${ANALYZER_BIND:-$ANALYZER_ADDR}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_ID"}
mkdir -p "$LOG_DIR"

if [[ ${SKIP_BUILD:-0} != 1 ]]; then
    command -v cargo >/dev/null 2>&1 || { echo "ERROR: cargo is not in PATH" >&2; exit 2; }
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
    echo "[straggler] logs: $LOG_DIR"
    exit "$status"
}
trap cleanup EXIT INT TERM

source "$SCRIPT_DIR/lib/analyzer_debug_args.sh"
straggler_configure_analyzer_debug_args

echo "[straggler] starting analyzer at $ANALYZER_BIND"
"$ANALYZER_BIN" \
    --bind "$ANALYZER_BIND" \
    --expected-per-cohort "$DP_SIZE" \
    --min-samples "$DP_SIZE" \
    --window-timeout-ms 5000 \
    --ratio-threshold "${RATIO_THRESHOLD:-1.30}" \
    --robust-z-threshold "${ROBUST_Z_THRESHOLD:-5.0}" \
    --history-windows "${HISTORY_WINDOWS:-5}" \
    --required-bad-windows "${REQUIRED_BAD_WINDOWS:-3}" \
    "${ANALYZER_DEBUG_ARGS[@]}" \
    >"$LOG_DIR/analyzer.log" 2>&1 &
ANALYZER_PID=$!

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
[[ -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]] || {
    echo "ERROR: node agent socket was not created" >&2
    exit 1
}
kill -0 "$ANALYZER_PID" 2>/dev/null || {
    echo "ERROR: analyzer exited; see $LOG_DIR/analyzer.log" >&2
    exit 1
}

NUM_LAYERS=${NUM_LAYERS:-12}
HIDDEN_SIZE=${HIDDEN_SIZE:-1024}
NUM_ATTN_HEADS=${NUM_ATTN_HEADS:-16}
SEQ_LEN=${SEQ_LEN:-1024}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-2}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
TRAIN_ITERS=${TRAIN_ITERS:-100}

BATCH_DENOMINATOR=$((MICRO_BATCH_SIZE * DP_SIZE))
if (( GLOBAL_BATCH_SIZE % BATCH_DENOMINATOR != 0 )); then
    echo "ERROR: GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE must be divisible by MICRO_BATCH_SIZE*DP_SIZE=$BATCH_DENOMINATOR" >&2
    exit 2
fi
NUM_MICROBATCHES=$((GLOBAL_BATCH_SIZE / BATCH_DENOMINATOR))

echo "[straggler] launching 4-GPU TP1-PP1-EP1-DP4 MoE job $RUN_ID"
echo "[straggler] experts=$NUM_EXPERTS topk=$MOE_ROUTER_TOPK microbatches=$NUM_MICROBATCHES implementation=$EXPERT_IMPL_TAG"
echo "[straggler] expect analyzer region: local_expert_compute"
echo "[straggler] alerts will be written to $LOG_DIR/analyzer.log"
cd "$MEGATRON_ROOT"
"$PYTHON_BIN" -m torch.distributed.run \
    --nproc_per_node "$GPUS_PER_NODE" \
    --nnodes 1 \
    --node_rank 0 \
    --master_addr "$MASTER_ADDR" \
    --master_port "$MASTER_PORT" \
    --module megatron_straggler_patch.launcher \
    "$MEGATRON_ROOT/pretrain_gpt.py" \
    --tensor-model-parallel-size "$TP" \
    --pipeline-model-parallel-size "$PP" \
    --expert-model-parallel-size "$EP" \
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
    --transformer-impl "$TRANSFORMER_IMPL" \
    --no-persist-layer-norm \
    --no-gradient-accumulation-fusion \
    --no-masked-softmax-fusion \
    "${MOE_IMPL_ARGS[@]}" \
    --tokenizer-type NullTokenizer \
    --num-experts "$NUM_EXPERTS" \
    --moe-layer-freq 1 \
    --moe-ffn-hidden-size "$MOE_FFN_HIDDEN_SIZE" \
    --moe-router-topk "$MOE_ROUTER_TOPK" \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-2 \
    --moe-router-dtype fp32 \
    --moe-token-dispatcher-type alltoall \
    --log-straggler \
    --straggler-minmax-count 2 \
    --mock-data \
    "$@" \
    2>&1 | tee "$LOG_DIR/training.log"
