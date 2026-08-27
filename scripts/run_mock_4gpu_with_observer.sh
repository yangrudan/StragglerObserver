#!/usr/bin/env bash
set -Eeuo pipefail

# Keep all model/training arguments in the original script.  This wrapper only
# injects Straggler Observer into its torchrun command.
OBSERVER_ROOT=${OBSERVER_ROOT:-/home/yang/data2/a100-megatron/straggler-observer}
MEGATRON_ROOT=${MEGATRON_ROOT:-/home/yang/ddp/megatron_test_260806/Megatron-LM}
BASE_SCRIPT=${BASE_SCRIPT:-/home/yang/ddp/megatron_test_260806/Megatron-LM/run_mock_4gpu-no-stragger-detector.sh}
PYTHON_BIN=${PYTHON_BIN:-python3}
RUN_ID=${RUN_ID:-manual-a100-0827}
LOG_DIR=${LOG_DIR:-"$OBSERVER_ROOT/logs/$RUN_ID"}

[[ -f "$BASE_SCRIPT" ]] || { echo "ERROR: base script not found: $BASE_SCRIPT" >&2; exit 2; }
[[ -f "$MEGATRON_ROOT/pretrain_gpt.py" ]] || { echo "ERROR: Megatron entrypoint not found: $MEGATRON_ROOT/pretrain_gpt.py" >&2; exit 2; }
[[ -d "$OBSERVER_ROOT/python/src/megatron_straggler_patch" ]] || { echo "ERROR: observer package not found under: $OBSERVER_ROOT" >&2; exit 2; }
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "ERROR: Python not found: $PYTHON_BIN" >&2; exit 2; }

mkdir -p "$LOG_DIR"

export JOB_ID=${JOB_ID:-$RUN_ID}
export MCORE_STRAGGLER_SOCKET=${MCORE_STRAGGLER_SOCKET:-/tmp/straggler-${RUN_ID}.sock}
export MCORE_STRAGGLER_AGENT_SOCKET=${MCORE_STRAGGLER_AGENT_SOCKET:-$MCORE_STRAGGLER_SOCKET}
export MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE=${MCORE_STRAGGLER_MODEL_LAYOUT_SIGNATURE:-tp1-pp1-ep1-cp1-dp4-a100-manual-v1}
export MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS=${MCORE_STRAGGLER_SAMPLE_EVERY_WINDOWS:-1}
export MCORE_STRAGGLER_QUEUE_CAPACITY=${MCORE_STRAGGLER_QUEUE_CAPACITY:-32}
export MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS=${MCORE_STRAGGLER_EVENT_TIMEOUT_SECONDS:-30}
export PYTHONPATH="$OBSERVER_ROOT/python/src:$MEGATRON_ROOT${PYTHONPATH:+:$PYTHONPATH}"

[[ -S "$MCORE_STRAGGLER_AGENT_SOCKET" ]] || {
    echo "ERROR: node-agent socket does not exist: $MCORE_STRAGGLER_AGENT_SOCKET" >&2
    echo "Start straggler-node-agent first with the same RUN_ID." >&2
    exit 2
}

# The unchanged base script calls `torchrun ... pretrain_gpt.py ...`. Exporting
# this Bash function lets its child shell reuse every original argument while
# inserting the observer launcher immediately before the Python entrypoint.
torchrun() {
    local -a argv=("$@")
    local entry_index=-1
    local index

    for index in "${!argv[@]}"; do
        if [[ "${argv[$index]}" == *.py ]]; then
            entry_index=$index
            break
        fi
    done
    (( entry_index >= 0 )) || {
        echo "ERROR: unable to find the Python entrypoint in torchrun arguments" >&2
        return 2
    }

    "$PYTHON_BIN" -m torch.distributed.run \
        "${argv[@]:0:entry_index}" \
        --module megatron_straggler_patch.launcher \
        "${argv[@]:entry_index}" \
        --log-straggler \
        --log-interval 1
}
export -f torchrun
export PYTHON_BIN

echo "[observer] base_script=$BASE_SCRIPT"
echo "[observer] run_id=$RUN_ID"
echo "[observer] socket=$MCORE_STRAGGLER_AGENT_SOCKET"
echo "[observer] training_log=$LOG_DIR/training.log"

cd "$MEGATRON_ROOT"
bash "$BASE_SCRIPT" 2>&1 | tee "$LOG_DIR/training.log"
