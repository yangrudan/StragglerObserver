#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

NUM_EXPERTS=${NUM_EXPERTS:-4}
MOE_ROUTER_TOPK=${MOE_ROUTER_TOPK:-2}
MOE_FFN_HIDDEN_SIZE=${MOE_FFN_HIDDEN_SIZE:-2048}
EP=1

if (( NUM_EXPERTS < 1 || NUM_EXPERTS % EP != 0 )); then
    echo "ERROR: NUM_EXPERTS=$NUM_EXPERTS must be positive and divisible by EP=$EP" >&2
    exit 2
fi
if (( MOE_ROUTER_TOPK < 1 || MOE_ROUTER_TOPK > NUM_EXPERTS )); then
    echo "ERROR: MOE_ROUTER_TOPK=$MOE_ROUTER_TOPK must be between 1 and NUM_EXPERTS=$NUM_EXPERTS" >&2
    exit 2
fi

# The MUSA launcher uses transformer-impl=local, whose MoE expert container is
# SequentialMLP rather than TEGroupedMLP. Install the equivalent outer expert
# compute boundary without including router or token-dispatch communication.
export MCORE_STRAGGLER_EXTRA_HOOKS=${MCORE_STRAGGLER_EXTRA_HOOKS:-'[{"path":"megatron.core.transformer.moe.experts:SequentialMLP.forward","region":"local_expert_compute","work_units":"numel","require_execution_context":true}]'}
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-"tp1-pp1-ep1-cp1-dp4-moe${NUM_EXPERTS}-topk${MOE_ROUTER_TOPK}-musa-v1"}

echo "[straggler] enabling MUSA MoE: EP1 DP4 experts=$NUM_EXPERTS topk=$MOE_ROUTER_TOPK"
echo "[straggler] expect analyzer region: local_expert_compute"

exec "$SCRIPT_DIR/run_musa_4gpu.sh" \
    --expert-model-parallel-size "$EP" \
    --num-experts "$NUM_EXPERTS" \
    --moe-layer-freq 1 \
    --moe-ffn-hidden-size "$MOE_FFN_HIDDEN_SIZE" \
    --moe-router-topk "$MOE_ROUTER_TOPK" \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-2 \
    --moe-router-dtype fp32 \
    --moe-token-dispatcher-type alltoall \
    "$@"
